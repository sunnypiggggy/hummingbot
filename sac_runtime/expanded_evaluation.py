"""Expanded, retrospective evaluation of one immutable ETHUSDT SAC seed.

No training, exchange client, live configuration or model identity is changed.
The candidate was requested after observing its annual return: results are
robustness checks of a selected candidate, not an untouched selection test.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal, ROUND_DOWN
import gzip
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import re
import shutil
import sys
import time
import uuid

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd

from sac_runtime.cross_pair_evaluation import load_frozen_model, read_result, usdt_identity
from sac_runtime.data import now, sha
from sac_runtime.research import FdusdSACEnv
from sac_runtime.rerun_no_protection import read, write
from scripts.crypto_rl_portfolio_env import PortfolioLedger
from scripts.crypto_rl_reporting import result_fingerprints, save_result, summarize
from scripts.single_pair_rl_env import SinglePairEnv

ROOT = Path(__file__).resolve().parents[1]
SEED = 3
MODEL_SHA256 = "d442fe44211b90f4fa08291da01efac4180358d77e7be25ce26c25189fb70569"
TRAIN_END = pd.Timestamp("2025-01-01T00:00:00Z")
ORIGINAL_START = pd.Timestamp("2025-10-23T00:00:00Z")
ORIGINAL_END = pd.Timestamp("2026-10-23T00:00:00Z")
COSTS = {
    "zero_fee_base": {"fee": 0., "slippage": .0002},
    "zero_fee_stress": {"fee": 0., "slippage": .0005},
    "original_base": {"fee": .001, "slippage": .0002},
    "original_stress": {"fee": .002, "slippage": .0005},
}
FILTERS = {
    "ETHFDUSD": {"step_size": "0.0001", "min_qty": "0.0001", "min_notional": "5", "tick_size": "0.01"},
    "ETHUSDT": {"step_size": "0.0001", "min_qty": "0.0001", "min_notional": "5", "tick_size": "0.01"},
    "BTCUSDT": {"step_size": "0.00001", "min_qty": "0.00001", "min_notional": "5", "tick_size": "0.01"},
}
RUNNER_FILES = ("sac_runtime/expanded_evaluation.py", "scripts/run_eth_sac_expanded.py")


def quote_of(symbol):
    if symbol not in FILTERS:
        raise ValueError("Only declared actual ETHFDUSD, ETHUSDT and BTCUSDT markets are supported")
    return "FDUSD" if symbol.endswith("FDUSD") else "USDT"


class OwnSymbolFilteredLedger(PortfolioLedger):
    """Same flooring/minimum economics as the frozen FDUSD ledger, per market."""
    def __init__(self, *args, symbol, **kwargs):
        quote_of(symbol)
        self.symbol, self.filters, self.skipped = symbol, dict(FILTERS[symbol]), []
        super().__init__(*args, **kwargs)

    def _fill(self, key, quantity, reference, timestamp, side, reason):
        if key != self.symbol:
            raise ValueError("An independent account cannot trade foreign inventory")
        requested = float(quantity)
        if not np.isfinite(requested) or requested < 0:
            raise ValueError("Nonnegative finite order size required")
        step = Decimal(self.filters["step_size"])
        qty = float((Decimal(str(requested)) / step).to_integral_value(rounding=ROUND_DOWN) * step)
        price = reference * (1 + (1 if side == "BUY" else -1) * self.slippage)
        if qty < float(self.filters["min_qty"]) or qty * price < float(self.filters["min_notional"]):
            self.skipped.append({"timestamp": str(timestamp), "side": side, "requested_qty": requested,
                                 "rounded_qty": qty, "reason": "minimum_quantity_or_notional"})
            return None
        return super()._fill(key, qty, reference, timestamp, side, reason)


class ExpandedSinglePairEnv(SinglePairEnv):
    SUPPORTED_SYMBOLS = tuple(FILTERS)

    def __init__(self, dataset, symbol, start, end, *, costs, capital=200.):
        if capital not in (200., 10000.):
            raise ValueError("Only the declared independent 200 and capital-sensitivity 10000 budgets are allowed")
        super().__init__(dataset, symbol, start, end, costs=costs, capital=capital,
                         training=False, episode_days=32, record_history=True)
        self.assets = {symbol: {"symbol": symbol.removesuffix(quote_of(symbol)),
                                "quote": quote_of(symbol), "binance_symbol": symbol}}

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        self.ledger = OwnSymbolFilteredLedger(self.capital, **self.costs, assets=self.assets, symbol=self.symbol)
        return observation, info

    def get_result(self):
        result = super().get_result()
        symbol, quote = self.symbol, quote_of(self.symbol)
        result["metadata"].update(cash_symbol=quote, fee_asset=quote, pair=symbol,
            filters_enabled=True, filter_assumptions=FILTERS[symbol], historical_filter_reconstruction=False,
            protective_stop=False, risk_locked=False, risk_events=[],
            quantity_model="Declared pair-specific filters; historical research assumption",
            skipped_orders=self.ledger.skipped, maker_annual_validated=False, maker_annual_return=None)
        for holding in result["metadata"]["final_holdings"]:
            holding["symbol"] = symbol.removesuffix(quote)
        if len(result["weights"]):
            result["weights"].loc[:, "symbol"] = symbol.removesuffix(quote)
        return result


def make_env(dataset, case):
    if case["symbol"] == "ETHFDUSD" and case["capital"] == 200.:
        # Retain the exact, previously executed accounting implementation.
        return FdusdSACEnv(dataset, case["start"], case["end_exclusive"], costs=COSTS[case["scenario"]],
                           capital=200., filters_enabled=True, protective_stop=False, record_history=True)
    return ExpandedSinglePairEnv(dataset, case["symbol"], case["start"], case["end_exclusive"],
                                 costs=COSTS[case["scenario"]], capital=case["capital"])


def _stamp(value):
    value = pd.Timestamp(value)
    if value.tzinfo is None:
        raise ValueError("Dates must explicitly specify UTC timezone")
    return value.tz_convert("UTC")


def normalize_case(case):
    case = json.loads(json.dumps(case))
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,120}", case["id"]):
        raise ValueError("Case id must be a safe, unique directory name")
    quote_of(case["symbol"])
    start, end = _stamp(case["start"]), _stamp(case["end_exclusive"])
    if start < TRAIN_END or start >= end or start != start.normalize() or end != end.normalize():
        raise ValueError("Require complete UTC days after the frozen training cutoff")
    if case["scenario"] not in COSTS or case.get("capital", 200.) not in (200., 10000.):
        raise ValueError("Unknown frozen costs or capital scenario")
    if not isinstance(case.get("period_role"), str) or not case["period_role"].strip():
        raise ValueError("Every retrospective period must declare its selection/overlap role")
    case.update(start=start.isoformat(), end_exclusive=end.isoformat(), capital=float(case.get("capital", 200.)),
        days=(end-start).days, quote=quote_of(case["symbol"]),
        cross_asset_exploration=case["symbol"].startswith("BTC"),
        overlaps_used_validation=start < ORIGINAL_START and end > TRAIN_END,
        overlaps_observed_test=start < ORIGINAL_END and end > ORIGINAL_START,
        post_original_test_days=max(0, (end-max(start, ORIGINAL_END)).days),
        untouched_forward_test=False)
    dataset = case["dataset"]
    if dataset.get("format") not in ("pickle_gzip", "ohlcv_csv"):
        raise ValueError("A pinned local pickle_gzip or timestamp/OHLCV CSV is required")
    for key in ("file", "manifest_file"):
        dataset[key] = str(Path(dataset[key]).resolve())
    for key in ("sha256", "manifest_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", dataset.get(key, "")):
            raise ValueError("Both dataset and source manifest hashes are required")
    if case.get("baseline_directory"):
        case["baseline_directory"] = str(Path(case["baseline_directory"]).resolve())
    return case


def load_case_data(case):
    supplied, symbol = case["dataset"], case["symbol"]
    path, manifest_path = Path(supplied["file"]), Path(supplied["manifest_file"])
    if sha(path) != supplied["sha256"] or sha(manifest_path) != supplied["manifest_sha256"]:
        raise ValueError("Frozen source dataset or manifest changed")
    manifest = read(manifest_path)
    declared = manifest.get("symbols", [manifest.get("symbol")])
    if symbol not in declared:
        raise ValueError("Source manifest does not declare this actual market")
    if supplied["format"] == "pickle_gzip":
        with gzip.open(path, "rb") as stream:
            dataset = pickle.load(stream)  # Only explicitly checksum-pinned, trusted local research data.
        if symbol not in dataset.get("assets", {}):
            raise ValueError("Actual dataset asset identity is missing; column renaming is forbidden")
        selected = {"assets": {symbol: dataset["assets"][symbol]}}
        for field in ("open", "high", "low", "close", "volume"):
            frame = dataset["hourly_"+field]
            if list(frame.columns).count(symbol) != 1:
                raise ValueError("Actual selected market column must exist exactly once")
            selected["hourly_"+field] = frame.loc[frame.index < _stamp(case["end_exclusive"]), [symbol]].copy()
    else:
        frame = pd.read_csv(path, float_precision="round_trip")
        if list(frame.columns) != ["timestamp", "open", "high", "low", "close", "volume"]:
            raise ValueError("Portable market CSV requires timestamp and ordered OHLCV columns")
        frame.index = pd.to_datetime(frame.pop("timestamp"), utc=True)
        frame = frame.loc[frame.index < _stamp(case["end_exclusive"])]
        selected = {"assets": {symbol: {"symbol": symbol.removesuffix(quote_of(symbol)),
                     "quote": quote_of(symbol), "binance_symbol": symbol}},
                     **{"hourly_"+f: frame[[f]].rename(columns={f:symbol}) for f in frame}}
    frame = pd.concat([selected["hourly_"+f][symbol].rename(f)
                       for f in ("open","high","low","close","volume")],axis=1)
    evaluation = frame.loc[frame.index >= _stamp(case["start"])]
    if (not np.isfinite(evaluation.to_numpy()).all() or
            (evaluation[["open","high","low","close"]] <= 0).any().any() or
            (evaluation.volume < 0).any() or
            (evaluation.high < evaluation[["open","close","low"]].max(axis=1)).any() or
            (evaluation.low > evaluation[["open","close","high"]].min(axis=1)).any()):
        raise ValueError("Actual evaluation OHLCV must be finite and internally consistent")
    return selected


def prepare(usdt_study, matrix, output):
    matrix = read(matrix) if isinstance(matrix, (str, Path)) else matrix
    source = usdt_identity(usdt_study)
    if source["models"][str(SEED)]["model_sha256"] != MODEL_SHA256:
        raise ValueError("This expanded study must use the requested immutable seed3 model")
    cases = [normalize_case(c) for c in matrix["cases"]]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Require nonempty, unique explicitly frozen cases")
    output = Path(output).resolve()
    protected = [Path(usdt_study).resolve()]
    protected += [Path(c["dataset"]["file"]).parent for c in cases]
    protected += [Path(c["baseline_directory"]) for c in cases if c.get("baseline_directory")]
    if any(output == p or output.is_relative_to(p) for p in protected):
        raise ValueError("Expanded evaluation must not overwrite original data/model/results")
    # No window is silently truncated, removed or interpolated.
    for case in cases:
        env = make_env(load_case_data(case), case)
        env.reset(seed=SEED)
        if case.get("baseline_directory"):
            baseline = Path(case["baseline_directory"])
            case["baseline_fingerprints"] = read(baseline/"fingerprints.json")
            case["baseline_summary_sha256"] = sha(baseline/"summary.json")
    source_names = set(source["deserialization_source_sha256"]) | set(RUNNER_FILES) | {
        "sac_runtime/research.py", "sac_runtime/cross_pair_evaluation.py", "sac_runtime/rerun_no_protection.py",
        "sac_runtime/data.py"}
    spec = {"schema": "immutable-ethusdt-sac-seed3-expanded-v1", "prepared_at": now(),
        "study_run_uuid": str(uuid.uuid4()), "research_only": True, "seed": SEED,
        "model_sha256": MODEL_SHA256, "trained_symbol": "ETHUSDT", "training_end": TRAIN_END.isoformat(),
        "selected_after_observing_test_return": True, "selection_reason": "User requested the observed +32.47% zero-fee candidate",
        "untouched_forward_test": False, "training_performed": False, "protective_stop": False,
        "source_model_identity_changed": False, "live_authorization": False, "device": "cpu",
        "closed_loop_inference": True, "maker_annual_validated": False, "maker_annual_return": None,
        "actual_account_commission_verified": False,
        "execution_assumption": "Full fills at daily00UTC reductions and01UTC buys, declared adverse slippage; no maker queue model",
        "filters": FILTERS, "historical_filter_reconstruction": False,
        "cash_floor": .05, "max_asset_weight": .95, "rebalance_band": .025, "reward_drawdown_penalty": .25,
        "costs": COSTS, "cases": cases, "expected_accounts": len(cases), "expected_repeats": len(cases),
        "inputs": {"source_usdt": source},
        "source_sha256": {name: sha(ROOT/name) for name in sorted(source_names)}}
    output.mkdir(parents=True, exist_ok=True)
    write(output/"protocol.json", spec, exclusive=True)
    write(output/"protocol_receipt.json", {"at":now(), "protocol_sha256":sha(output/"protocol.json")}, exclusive=True)
    for name in source_names:
        destination = output/"frozen_source"/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, destination)
    return spec


def _assert_result(result, case):
    meta = result["metadata"]
    required = {"initial_capital":case["capital"], "pair":case["symbol"], "cash_symbol":case["quote"],
        "fee_asset":case["quote"], "cash_floor_target":.05, "max_asset_weight_target":.95,
        "rebalance_band":.025, "drawdown_penalty":.25, "observation_dim":13, "action_dim":1,
        "filters_enabled":True, "protective_stop":False, "risk_locked":False, "risk_events":[]}
    if any(meta.get(k) != v for k,v in required.items()):
        raise AssertionError("Independent funds, genuine market or frozen execution rules changed")
    expected = pd.date_range(case["start"], case["end_exclusive"], freq="h", inclusive="left")
    if not result["equity"].index.equals(expected):
        raise AssertionError("Complete, aligned hourly equity is required")
    fills = result["fills"]
    if len(fills) and (set(fills.asset_key) != {case["symbol"]} or
            not fills.reason.isin(["target_increase", "target_reduction"]).all()):
        raise AssertionError("Unexpected foreign or protective trade")


def execute_account(task):
    import torch
    from scripts.single_pair_rl_models import parameter_digest
    torch.set_num_threads(1)
    output, case = Path(task["output"]), task["case"]
    spec = read(output/"protocol.json")
    model, pinned, identity = load_frozen_model("source_usdt", SEED, spec)
    counters = [model.num_timesteps, model._n_updates]
    started, timer = now(), time.perf_counter()
    data, costs = load_case_data(case), COSTS[case["scenario"]]
    directory = output/"accounts"/case["id"]
    directory.mkdir(parents=True, exist_ok=False)

    def evaluate(pass_number):
        env = make_env(data, case)
        obs, _ = env.reset(seed=SEED)
        actions = []
        while not env._done:
            action = model.predict(obs, deterministic=True)[0]
            actions.append({"date":env.current_date.isoformat(), "observation":obs.tolist(),
                "action":np.asarray(action).tolist(), "target_weights":env.action_to_weights(action).tolist()})
            obs, _, terminated, truncated, _ = env.step(action)
            if len(actions) % 90 == 0:
                write(directory/"progress.json", {"at":now(), "pass":pass_number, "decisions":len(actions)})
        if len(actions) != case["days"] or env.current_date != _stamp(case["end_exclusive"]) or not terminated or truncated:
            raise AssertionError("The complete declared nontraining interval must execute")
        result = env.get_result()
        result["metadata"].update(trained_symbol="ETHUSDT", evaluation_symbol=case["symbol"], seed=SEED,
            model_sha256=MODEL_SHA256, model_training_identity=identity, source_model_identity_changed=False,
            training_performed=False, research_only=True, closed_loop_inference=True,
            cross_asset_exploration=case["cross_asset_exploration"], period_role=case["period_role"],
            selected_after_observing_test_return=True, untouched_forward_test=False,
            maker_annual_validated=False, maker_annual_return=None)
        _assert_result(result, case)
        return result, actions

    result, actions = evaluate(1)
    repeated, repeated_actions = evaluate(2)
    fingerprints = result_fingerprints(result)
    if fingerprints != result_fingerprints(repeated) or actions != repeated_actions:
        raise AssertionError("Repeated full closed-loop evaluation changed")
    if (sha(Path(pinned["directory"])/"model.zip") != MODEL_SHA256 or
            parameter_digest(model,"sac") != pinned["parameter_sha256"] or
            model._single_pair_identity != identity or [model.num_timesteps,model._n_updates] != counters or
            torch.cuda.is_initialized()):
        raise AssertionError("Inference changed the original model, identity, counters or device")
    if case.get("baseline_fingerprints") and fingerprints != case["baseline_fingerprints"]:
        raise AssertionError("Original annual seed3 financial fingerprints did not reproduce")
    save_result(directory, result)
    row, daily, monthly = summarize(result,run_id=case["id"],strategy="immutable_ethusdt_sac_seed3",seed=SEED,
        scenario=case["scenario"],split=case["period_role"],start=case["start"],end=case["end_exclusive"],capital=case["capital"],**costs)
    row.update(id=case["id"],window=case.get("window",case["period_role"]),capital=case["capital"],
        symbol=case["symbol"],evaluation_symbol=case["symbol"],trained_symbol="ETHUSDT",quote=case["quote"],
        period_role=case["period_role"],days=case["days"],protective_stop=False,training_performed=False,
        filters_enabled=True,model_sha256=MODEL_SHA256,closed_loop_inference=True,maker_annual_validated=False,
        maker_annual_return=None,cross_asset_exploration=case["cross_asset_exploration"],
        overlaps_used_validation=case["overlaps_used_validation"],overlaps_observed_test=case["overlaps_observed_test"],
        untouched_forward_test=False,skipped_orders=len(result["metadata"]["skipped_orders"]))
    daily.to_csv(directory/"daily_equity.csv",index=False)
    monthly.to_csv(directory/"monthly_returns.csv",index=False)
    write(directory/"actions.json",actions,exclusive=True)
    write(directory/"summary.json",row,exclusive=True)
    write(directory/"repeat_audit.json",{"passed":True,"fresh_execution":True,"passes":2,
        "decisions_each_pass":len(actions),"fingerprints":fingerprints,"repeat_fingerprints":result_fingerprints(repeated),
        "original_baseline_match": bool(case.get("baseline_fingerprints"))},exclusive=True)
    write(directory/"execution.json",{"started_at":started,"completed_at":now(),"elapsed_seconds":time.perf_counter()-timer,
        "pid":os.getpid(),"device":"cpu","model_sha256":MODEL_SHA256,"original_identity_before":identity,
        "original_identity_after":model._single_pair_identity,"learner_counters_before":counters,
        "learner_counters_after":[model.num_timesteps,model._n_updates],"parameter_sha256_after":parameter_digest(model,"sac"),
        "training_performed":False,"gpu_initialized":torch.cuda.is_initialized(),"new_evaluation_decisions":2*len(actions),
        "new_account_runs":2,"hourly_marks_per_pass":24*len(actions),"closed_loop_inference":True,
        "python":sys.version,"torch":torch.__version__,"stable_baselines3":importlib.metadata.version("stable-baselines3")},exclusive=True)
    baselines = [execute_baseline(data,case,output,kind) for kind in ("cash","buy_hold95")]
    return {"model":row,"baselines":baselines}


def execute_baseline(data, case, output, kind):
    if kind not in ("cash","buy_hold95"):
        raise ValueError("Unknown baseline")
    env = make_env(data,case)
    env.reset(seed=SEED)
    day = 0
    while not env._done:
        target = np.array([.95,.05]) if kind == "buy_hold95" and day == 0 else None
        env.step_target(target)
        day += 1
    result = env.get_result()
    result["metadata"].update(baseline=kind,model_free=True,training_performed=False,
        research_only=True,maker_annual_validated=False,maker_annual_return=None,
        baseline_rule="Initial95% target buy at01UTC, then hold with no rebalancing" if kind=="buy_hold95" else "Own quote cash only")
    _assert_result(result,case)
    directory = Path(output)/"baselines"/case["id"]/kind
    directory.mkdir(parents=True,exist_ok=False)
    save_result(directory,result)
    row,daily,monthly = summarize(result,run_id=case["id"]+"__"+kind,strategy=kind,
        scenario=case["scenario"],split=case["period_role"],start=case["start"],end=case["end_exclusive"],
        capital=case["capital"],**COSTS[case["scenario"]])
    row.update(id=case["id"],parent_run_id=case["id"],baseline=kind,symbol=case["symbol"],quote=case["quote"],
        window=case.get("window",case["period_role"]),capital=case["capital"],period_role=case["period_role"],days=case["days"],
        protective_stop=False,filters_enabled=True,training_performed=False,model_free=True,
        maker_annual_validated=False,maker_annual_return=None)
    write(directory/"summary.json",row,exclusive=True)
    daily.to_csv(directory/"daily_equity.csv",index=False)
    monthly.to_csv(directory/"monthly_returns.csv",index=False)
    return row


def audit(output):
    output = Path(output)
    spec, rows = read(output/"protocol.json"), read(output/"summary.json")
    if {r["run_id"] for r in rows} != {c["id"] for c in spec["cases"]} or len(rows) != len(spec["cases"]):
        raise AssertionError("Require every unique frozen case")
    fill_checks = baseline_matches = 0
    for case in spec["cases"]:
        directory = output/"accounts"/case["id"]
        result, row = read_result(directory), read(directory/"summary.json")
        _assert_result(result,case)
        recalculated, _, _ = summarize(result,run_id=case["id"],strategy=row["strategy"],seed=SEED,
            scenario=case["scenario"],split=case["period_role"],start=case["start"],end=case["end_exclusive"],
            capital=case["capital"],**COSTS[case["scenario"]])
        for key in ("net_return","max_drawdown","fees","final_equity","turnover","slippage_cost"):
            if abs(recalculated[key]-row[key]) > 1e-9:
                raise AssertionError("Saved summary does not reconcile")
        repeat, execution = read(directory/"repeat_audit.json"), read(directory/"execution.json")
        fingerprints = result_fingerprints(result)
        if not repeat["passed"] or repeat["fingerprints"] != fingerprints or repeat["repeat_fingerprints"] != fingerprints:
            raise AssertionError("Saved repeat evidence or financial rows changed")
        if case.get("baseline_fingerprints"):
            if fingerprints != case["baseline_fingerprints"]:
                raise AssertionError("Original financial baseline differs")
            baseline_matches += 1
        cash, owned, costs = case["capital"], 0., COSTS[case["scenario"]]
        for fill in result["fills"].itertuples():
            notional = fill.qty*fill.price
            if fill.side == "BUY":
                cash -= notional+fill.fee
                owned += fill.qty
            else:
                if fill.qty > owned+1e-10:
                    raise AssertionError("A sale borrowed foreign inventory")
                cash += notional-fill.fee
                owned -= fill.qty
            if cash < -1e-8 or owned < -1e-10 or abs(fill.cash_after-cash)>1e-8 or abs(fill.quantity_after-owned)>1e-10 or abs(fill.fee-notional*costs["fee"])>1e-10:
                raise AssertionError("Independent fill cash/inventory/fee reconciliation failed")
            fill_checks += 1
        if execution["training_performed"] or execution["original_identity_before"] != execution["original_identity_after"] or execution["learner_counters_before"] != execution["learner_counters_after"] or execution["new_evaluation_decisions"] != 2*case["days"]:
            raise AssertionError("Execution changed frozen policy or did not perform fresh inference")
    baseline_rows = read(output/"baseline_summary.json")
    if len(baseline_rows) != 2*len(rows):
        raise AssertionError("Each model case must have independent cash and buy-and-hold benchmarks")
    for row in baseline_rows:
        case = next(c for c in spec["cases"] if c["id"] == row["parent_run_id"])
        result = read_result(output/"baselines"/case["id"]/row["baseline"])
        _assert_result(result,case)
        calculated,_,_ = summarize(result,run_id=row["run_id"],strategy=row["strategy"],scenario=case["scenario"],
            split=case["period_role"],start=case["start"],end=case["end_exclusive"],capital=case["capital"],**COSTS[case["scenario"]])
        for key in ("net_return","max_drawdown","fees","final_equity"):
            if abs(calculated[key]-row[key])>1e-9:
                raise AssertionError("Baseline financial summary does not reconcile")
        if row["baseline"] == "cash" and (row["fills"] or row["net_return"] or row["max_drawdown"]):
            raise AssertionError("Cash benchmark traded or changed equity")
        if row["baseline"] == "buy_hold95" and (row["sell_fills"] or row["buy_fills"]>1):
            raise AssertionError("Buy-and-hold benchmark rebalanced after its initial entry")
    receipt = {"at":now(),"passed":True,"accounts":len(rows),"repeats":len(rows),"fill_checks":fill_checks,
        "baseline_accounts":len(baseline_rows),"baseline_model_inference":False,
        "original_annual_baseline_matches":baseline_matches,"new_account_runs":2*len(rows),
        "new_daily_decisions":2*sum(c["days"] for c in spec["cases"]),
        "new_hourly_valuations":48*sum(c["days"] for c in spec["cases"]),
        "training_performed":False,"source_model_identity_changed":False,"live_authorization":False,
        "maker_annual_validated":False,"maker_annual_return":None,"untouched_forward_test":False,
        "protocol_sha256":sha(output/"protocol.json"),"summary_sha256":sha(output/"summary.json")}
    write(output/"financial_audit.json",receipt,exclusive=True)
    return receipt


def run(output, workers=None):
    output = Path(output).resolve()
    spec = read(output/"protocol.json")
    if read(output/"protocol_receipt.json")["protocol_sha256"] != sha(output/"protocol.json"):
        raise ValueError("Prepared protocol hash changed")
    for name, expected in spec["source_sha256"].items():
        if sha(ROOT/name) != expected:
            raise ValueError("Frozen execution dependency changed: "+name)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count()
    workers = min(workers or cpus,cpus,len(spec["cases"]))
    if workers < 1:
        raise ValueError("Positive worker count required")
    write(output/"execution_start.json",{"at":now(),"pid":os.getpid(),"workers":workers,"available_cpus":cpus,
        "device":"cpu","training_performed":False},exclusive=True)
    rows, baseline_rows, failures = [], [], []
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(execute_account,{"output":str(output),"case":c}):c for c in spec["cases"]}
        for future in as_completed(futures):
            case = futures[future]
            try:
                completed = future.result()
                rows.append(completed["model"])
                baseline_rows.extend(completed["baselines"])
            except Exception as error:
                failures.append({"case":case["id"],"error":str(error)})
            write(output/"evaluation_status.json",{"at":now(),"completed":len(rows),"total":len(futures),"failures":failures})
    if failures:
        raise RuntimeError("Expanded evaluation failed; preserve artifacts and inspect evaluation_status.json")
    rows.sort(key=lambda r:r["run_id"])
    write(output/"summary.json",rows,exclusive=True)
    pd.DataFrame(rows).to_csv(output/"summary.csv",index=False,float_format="%.17g")
    baseline_rows.sort(key=lambda r:r["run_id"])
    write(output/"baseline_summary.json",baseline_rows,exclusive=True)
    pd.DataFrame(baseline_rows).to_csv(output/"baseline_summary.csv",index=False,float_format="%.17g")
    # Recheck immutable sources after all workers complete.
    for name, expected in spec["source_sha256"].items():
        if sha(ROOT/name) != expected:
            raise AssertionError("A frozen financial dependency changed during evaluation")
    receipt = audit(output)
    write(output/"execution_complete.json",{**receipt,"completed_at":now(),"research_only":True},exclusive=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usdt-study",type=Path)
    parser.add_argument("--matrix",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--run-prepared",action="store_true")
    args = parser.parse_args()
    if not args.run_prepared:
        if not args.usdt_study or not args.matrix:
            parser.error("--usdt-study and --matrix are required when preparing")
        prepare(args.usdt_study,args.matrix,args.output)
    if not args.prepare_only:
        print(json.dumps(run(args.output,args.workers)))


if __name__ == "__main__":
    main()
