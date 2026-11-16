"""Fresh365-day ETHFDUSD evaluation without the optional10% protection.

No training, private exchange endpoint, live configuration, or original result
is modified. Five historical checkpoints each execute a fresh200FDUSD account
at two fixed cost assumptions, and each account is independently executed twice.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU inference; no pointless GPU work or training.

import numpy as np
import pandas as pd

from sac_runtime.data import load, sha, now
from sac_runtime.research import FdusdSACEnv, FEATURE_VERSION, SYMBOL
from scripts.crypto_rl_reporting import clean_json, result_fingerprints, save_result, summarize

ROOT = Path(__file__).resolve().parents[1]
START = pd.Timestamp("2025-10-23T00:00:00Z")
END = pd.Timestamp("2026-10-23T00:00:00Z")
SEEDS = tuple(range(5))
COSTS = {"base": {"fee": .001, "slippage": .0002}, "stress": {"fee": .002, "slippage": .0005}}
RUNNER_FILES = ("sac_runtime/rerun_no_protection.py", "scripts/run_eth_fdusd_sac_no_protection.py")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(clean_json(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)


def run_id(seed, scenario):
    if type(seed) is not int or seed not in SEEDS or scenario not in COSTS:
        raise ValueError("Only historical seeds0..4 at the two original costs are allowed")
    return f"historical_evaluation_seed{seed}_{scenario}_filters_no_protection"


def require_unprotected(result):
    meta = result["metadata"]
    required = {"pair": SYMBOL, "cash_symbol": "FDUSD", "fee_asset": "FDUSD", "initial_capital": 200.,
                "protective_stop": False, "filters_enabled": True, "risk_locked": False, "risk_events": [],
                "cash_floor_target": .05, "max_asset_weight_target": .95, "rebalance_band": .025,
                "drawdown_penalty": .25, "observation_dim": 13, "action_dim": 1}
    if any(meta.get(k) != expected for k, expected in required.items()):
        raise AssertionError("Protected/incorrect account was passed off as an unprotected rerun")
    expected = pd.date_range(START, END, freq="h", inclusive="left")
    actual = result["equity"].index
    if len(actual) != 8760 or len(expected.difference(actual)) or len(actual.difference(expected)):
        raise AssertionError("Every account must cover the complete fixed365days and8760hours")
    fills = result["fills"]
    if len(fills):
        if not fills.reason.isin(["target_increase", "target_reduction"]).all():
            raise AssertionError("Unexpected protective or other non-SAC trade reason")
        if set(fills.asset_key) != {SYMBOL}:
            raise AssertionError("Account traded foreign inventory")


def source_identity(source_root, dataset_dir):
    """Read-only pinning of the original model/data/protocol and executed code."""
    source_root, dataset_dir = Path(source_root).resolve(), Path(dataset_dir).resolve()
    spec = read(source_root / "protocol.json")
    if read(source_root / "protocol_receipt.json")["sha256"] != sha(source_root / "protocol.json"):
        raise ValueError("Original study protocol no longer matches its receipt")
    if (spec.get("symbol") != SYMBOL or spec.get("quote") != "FDUSD" or spec.get("capital_quote") != 200
            or spec.get("seeds") != list(SEEDS) or spec.get("primary_seed") != 0
            or spec.get("costs") != COSTS or spec.get("splits", {}).get("historical", {}).get("evaluation") !=
                ["2025-10-23T00:00:00Z", "2026-10-23T00:00:00Z"]):
        raise ValueError("This rerun cannot change the frozen year, budget, model cohort or costs")
    for name, expected in spec["sources"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen original financial source changed: " + name)
    data_manifest = read(dataset_dir / "manifest.json")
    if (sha(dataset_dir / "dataset.pkl.gz") != spec["dataset_sha256"] or
            sha(dataset_dir / "manifest.json") != spec["dataset_manifest_sha256"] or
            data_manifest.get("symbol") != SYMBOL):
        raise ValueError("Original ETHFDUSD-only dataset or manifest changed")
    models = {}
    for seed in SEEDS:
        folder = source_root / "models/historical" / f"seed{seed}"
        manifest, record = read(folder / "manifest.json"), read(folder / "record.json")
        if (manifest.get("cohort") != "historical" or manifest.get("seed") != seed or
                manifest.get("symbol") != SYMBOL or manifest.get("trained_symbol") != SYMBOL or
                manifest.get("source_dataset_symbol") != SYMBOL or manifest.get("feature_inputs") != [SYMBOL] or
                manifest.get("feature_version") != FEATURE_VERSION or manifest.get("observation_dim") != 13 or
                manifest.get("action_dim") != 1 or manifest.get("capital_quote") != 200 or
                manifest.get("dataset_sha256") != spec["dataset_sha256"] or
                manifest.get("training_costs") != COSTS["base"] or
                manifest.get("timesteps") != 32768 or pd.Timestamp(manifest["training_end"]) > START or
                pd.Timestamp(manifest["evaluation_start"]) != START or pd.Timestamp(manifest["evaluation_end"]) != END):
            raise ValueError("A recent/future-trained or foreign model cannot be used for the full year")
        if (record.get("model_sha256") != sha(folder / "model.zip") or
                record.get("manifest_sha256") != sha(folder / "manifest.json") or
                manifest.get("model_sha256") != sha(folder / "model.zip") or
                record["counters"]["environment_steps"] != 32768 or
                record["counters"]["gradient_update_rounds"] != 32256 or
                pd.Timestamp(record["maximum_input_hour"]) >= pd.Timestamp(manifest["training_end"])):
            raise ValueError("Original trained model bytes, actual counters or input cutoff changed")
        models[str(seed)] = {"cohort": "historical", "seed": seed, "training_start": manifest["training_start"],
            "training_end": manifest["training_end"], "maximum_training_input_hour": record["maximum_input_hour"],
            "model_sha256": sha(folder / "model.zip"), "manifest_sha256": sha(folder / "manifest.json"),
            "record_sha256": sha(folder / "record.json"), "directory": str(folder)}
    return {"source_study": str(source_root), "source_protocol_sha256": sha(source_root / "protocol.json"),
        "source_protocol_receipt_sha256": sha(source_root / "protocol_receipt.json"),
        "dataset_directory": str(dataset_dir), "dataset_sha256": spec["dataset_sha256"],
        "dataset_manifest_sha256": spec["dataset_manifest_sha256"],
        "original_financial_source_sha256": dict(spec["sources"]), "models": models}


def prepare(source_root, dataset_dir, output):
    identity = source_identity(source_root, dataset_dir)
    output = Path(output).resolve()
    if output == Path(source_root).resolve() or output.is_relative_to(Path(source_root).resolve()):
        raise ValueError("New evaluations must never write inside the original study")
    output.mkdir(parents=True, exist_ok=True)
    spec = {"schema": "eth-fdusd-sac-no-protection-rerun-v1", "study_run_uuid": str(uuid.uuid4()),
        "prepared_at": now(), "symbol": SYMBOL, "quote": "FDUSD", "capital_quote": 200.,
        "start": START.isoformat(), "end_exclusive": END.isoformat(), "days": 365, "hours_per_account": 8760,
        "seeds": list(SEEDS), "primary_seed": 0, "cohort": "historical", "costs": COSTS,
        "filters_enabled": True, "protective_stop": False, "training_performed": False,
        "normal_sac_exits_retained": True, "cash_floor": .05, "max_asset_weight": .95,
        "rebalance_band": .025, "reward_drawdown_penalty": .25,
        "observation_dim": 13, "action_dim": 1, "device": "cpu", "gpu_compute_required": False,
        "models_reused": 5, "expected_accounts": 10, "expected_repeats": 10,
        "old_protection_results_overwritten": False, "maker_annual_validated": False,
        "live_authorization": False, "source_identity": identity,
        "runner_source_sha256": {name: sha(ROOT / name) for name in RUNNER_FILES}}
    write(output / "protocol.json", spec, exclusive=True)
    write(output / "protocol_receipt.json", {"at": now(), "protocol_sha256": sha(output / "protocol.json")}, exclusive=True)
    for name in (*identity["original_financial_source_sha256"], *RUNNER_FILES):
        dest = output / "frozen_source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    return spec


def execute_account(task):
    started_at, started_ns = now(), time.time_ns()
    started_perf = time.perf_counter()
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1)
    seed, scenario = task["seed"], task["scenario"]
    output, source = Path(task["output"]), Path(task["source"])
    spec = read(output / "protocol.json")
    checkpoint = source / "models/historical" / f"seed{seed}"
    pinned = spec["source_identity"]["models"][str(seed)]
    if sha(checkpoint / "model.zip") != pinned["model_sha256"] or sha(checkpoint / "manifest.json") != pinned["manifest_sha256"]:
        raise ValueError("Pinned historical checkpoint changed before loading")
    manifest = read(checkpoint / "manifest.json")
    model = SAC.load(checkpoint / "model.zip", device="cpu")
    expected_identity = {k: manifest[k] for k in ("symbol", "feature_version", "dataset_sha256", "training_end", "seed")}
    if (getattr(model, "sac_runtime_identity", None) != expected_identity or model.observation_space.shape != (13,) or
            model.action_space.shape != (1,) or model.learning_rate != .0003 or model.gamma != .995 or
            str(next(model.policy.parameters()).device) != "cpu"):
        raise ValueError("Loaded model is not the pinned CPU historical ETHFDUSD policy")
    dataset, _ = load(task["dataset"])
    # Removing unused future rows is numerically neutral for the frozen causal features.
    cropped = {"assets": dataset["assets"], **{k:v.loc[v.index < END].copy()
               for k,v in dataset.items() if k.startswith("hourly_")}}
    maximum_input_hour = cropped["hourly_close"].index[-1]
    if maximum_input_hour >= END:
        raise AssertionError("Evaluation input extends beyond its fixed year")
    name = run_id(seed, scenario)
    case = output / "accounts" / name
    case.mkdir(parents=True, exist_ok=False)
    counters_before = (model.num_timesteps, model._n_updates)

    def run(pass_number):
        env = FdusdSACEnv(cropped, START, END, costs=COSTS[scenario], capital=200.,
                         filters_enabled=True, protective_stop=False, record_history=True)
        observation, _ = env.reset(seed=seed)
        actions = []
        while not env._done:
            day = env.current_date
            if env.protective_stop or env.risk_locked or env.risk_events:
                raise AssertionError("Hard protection unexpectedly became active")
            action = model.predict(observation, deterministic=True)[0]
            actions.append({"date": day.isoformat(), "observation": observation.tolist(),
                            "action": np.asarray(action).tolist(), "target_weights": env.action_to_weights(action).tolist()})
            observation, _, terminated, truncated, info = env.step(action)
            if len(actions) % 60 == 0:
                write(case / "progress.json", {"at": now(), "pid": os.getpid(), "pass": pass_number,
                      "decisions": len(actions), "expected": 365, "protective_stop": False})
        if len(actions) != 365 or env.current_date != END or not terminated or truncated:
            raise AssertionError("A fresh full365-day nontraining account did not finish")
        result = env.get_result()
        require_unprotected(result)
        return result, actions

    result, actions = run(1)
    first_fingerprints = result_fingerprints(result)
    repeat_started_at = now()
    repeated, repeated_actions = run(2)
    repeat_fingerprints = result_fingerprints(repeated)
    if first_fingerprints != repeat_fingerprints or actions != repeated_actions:
        raise AssertionError("Fresh repeated evaluation has different fills, equity or model decisions")
    if counters_before != (model.num_timesteps, model._n_updates) or torch.cuda.is_initialized():
        raise AssertionError("Inference rerun unexpectedly trained or initialized GPU computation")
    if sha(checkpoint / "model.zip") != pinned["model_sha256"]:
        raise AssertionError("Evaluation modified the source checkpoint")
    save_result(case, result)
    row, daily, monthly = summarize(result, run_id=name, strategy="sac_eth_fdusd", seed=seed,
        scenario=scenario, split="historical:evaluation", start=START, end=END, capital=200., **COSTS[scenario])
    row.update(cohort="historical", phase="evaluation", variant="filters_no_protection", symbol=SYMBOL, quote="FDUSD",
        protective_stop=False, filters_enabled=True, risk_locked=False, risk_triggers=0, training_performed=False,
        skipped_orders=len(result["metadata"]["skipped_orders"]), study_run_uuid=spec["study_run_uuid"])
    daily.to_csv(case / "daily_equity.csv", index=False)
    monthly.to_csv(case / "monthly_returns.csv", index=False)
    write(case / "actions.json", actions, exclusive=True)
    write(case / "summary.json", row, exclusive=True)
    write(case / "repeat_audit.json", {"passed": True, "fresh_execution": True, "passes": 2,
        "first_decisions": len(actions), "repeat_decisions": len(repeated_actions),
        "repeat_started_at": repeat_started_at, "fingerprints": first_fingerprints,
        "repeat_fingerprints": repeat_fingerprints, "protective_stop": False, "risk_events": [], "risk_locked": False}, exclusive=True)
    write(case / "execution.json", {"study_run_uuid": spec["study_run_uuid"], "run_id": name,
        "started_at": started_at, "completed_at": now(), "started_time_ns": started_ns,
        "elapsed_seconds": time.perf_counter()-started_perf, "pid": os.getpid(), "device": "cpu",
        "model_sha256": pinned["model_sha256"], "manifest_sha256": pinned["manifest_sha256"],
        "new_evaluation_decisions": 730, "new_account_runs": 2, "hourly_marks_per_pass": 8760,
        "maximum_evaluation_input_hour": str(maximum_input_hour), "training_performed": False,
        "learner_counters_before": list(counters_before), "learner_counters_after": [model.num_timesteps, model._n_updates],
        "torch": torch.__version__, "python": sys.version,
        "stable_baselines3": importlib.metadata.version("stable-baselines3"),
        "gpu_initialized": torch.cuda.is_initialized(), "old_summary_copied": False}, exclusive=True)
    return row


def audit(output):
    """Re-read new artifacts and independently replay fills into cash/ETH."""
    output = Path(output)
    rows = read(output / "summary.json")
    if len(rows) != 10 or {r["run_id"] for r in rows} != {run_id(s,c) for s in SEEDS for c in COSTS}:
        raise ValueError("Exactly10 fresh unprotected accounts are required")
    checks = 0
    for row in rows:
        case = output / "accounts" / row["run_id"]
        def frame(name, index=False):
            f = pd.read_csv(case / name, float_precision="round_trip")
            if "timestamp" in f:
                f["timestamp"] = pd.to_datetime(f.timestamp, utc=True)
                if index:
                    f = f.set_index("timestamp")
            if "date" in f:
                f["date"] = pd.to_datetime(f.date, utc=True)
            return f
        result = {"equity": frame("equity_1h.csv.gz", True), "fills": frame("fills.csv"),
            "weights": frame("weights.csv"), "boundary_equity": frame("boundary_equity.csv", True),
            "metadata": read(case / "metadata.json")}
        require_unprotected(result)
        repeated = read(case / "repeat_audit.json")
        fingerprints = result_fingerprints(result)
        if (not repeated["passed"] or repeated["first_decisions"] != 365 or repeated["repeat_decisions"] != 365
                or repeated["fingerprints"] != fingerprints or repeated["repeat_fingerprints"] != fingerprints):
            raise AssertionError("Saved account does not match its fresh independent repeat")
        costs = COSTS[row["scenario"]]
        calculated, _, _ = summarize(result, run_id=row["run_id"], strategy=row["strategy"], seed=row["seed"],
            scenario=row["scenario"], split=row["split"], start=START, end=END, capital=200., **costs)
        for field in ("net_return", "max_drawdown", "fees", "slippage_cost", "turnover", "final_equity", "net_liquidation_return"):
            if not np.isclose(row[field], calculated[field], atol=1e-10, rtol=1e-11):
                raise AssertionError("New summary failed independent financial readback: " + field)
            checks += 1
        cash, eth = 200., 0.
        for fill in result["fills"].itertuples(index=False):
            notional = fill.qty*fill.price
            if fill.side == "BUY":
                cash -= notional+fill.fee
                eth += fill.qty
            else:
                if fill.qty > eth+1e-10:
                    raise AssertionError("Sold more than owned ETH")
                cash += notional-fill.fee
                eth -= fill.qty
            if (cash < -1e-8 or eth < -1e-10 or not np.isclose(cash,fill.cash_after,atol=1e-8)
                    or not np.isclose(eth,fill.quantity_after,atol=1e-10)
                    or not np.isclose(fill.fee,notional*costs["fee"],atol=1e-10)):
                raise AssertionError("Independent fee/cash/ownedETH fill replay failed")
            checks += 1
        execution = read(case / "execution.json")
        if (execution["new_evaluation_decisions"] != 730 or execution["training_performed"]
                or execution["gpu_initialized"] or execution["learner_counters_before"] != execution["learner_counters_after"]):
            raise AssertionError("Fresh evaluation/training/device evidence failed")
    result = {"at": now(), "passed": True, "accounts": 10, "repeats": 10, "checks": checks,
        "new_account_runs": 20, "new_daily_decisions": 7300, "new_hourly_valuations": 175200,
        "protective_stop": False, "training_performed": False, "live_authorization": False,
        "protocol_sha256": sha(output / "protocol.json"), "summary_sha256": sha(output / "summary.json")}
    write(output / "financial_audit.json", result, exclusive=True)
    write(output / "state_audit.json", {"at": now(), "passed": True, "accounts": 10,
        "explicit_protective_stop_false": True, "all_risk_events_empty": True, "all_risk_locked_false": True,
        "no_protective_trade_reasons": True, "all_filters_enabled": True, "all_full365_days": True,
        "unchanged_original_sac_exits": True, "old_results_written": False}, exclusive=True)
    return result


def run(source_root, dataset_dir, output, workers=10):
    if workers != 10:
        raise ValueError("This authorized rerun uses ten independent CPU accounts in parallel")
    spec = prepare(source_root, dataset_dir, output)
    output = Path(output).resolve()
    cpus = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count()
    if cpus < 10:
        raise RuntimeError("Fewer than10 available CPUs; do not oversubscribe or stop another task")
    write(output / "rerun_execution.json", {"started_at": now(), "controller_pid": os.getpid(),
        "study_run_uuid": spec["study_run_uuid"], "available_cpus": cpus, "workers": 10,
        "gpu_work_requested": False, "training_performed": False, "source_read_only": True}, exclusive=True)
    tasks = [{"seed":s,"scenario":c,"output":str(output),"source":str(Path(source_root).resolve()),
              "dataset":str(Path(dataset_dir).resolve())} for s in SEEDS for c in COSTS]
    rows, failures = [], []
    with ProcessPoolExecutor(max_workers=10,mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(execute_account,t):t for t in tasks}
        for future in as_completed(futures):
            task=futures[future]
            try:
                rows.append(future.result())
            except Exception as error:
                failures.append({"seed":task["seed"],"scenario":task["scenario"],"error":str(error)})
            write(output / "evaluation_status.json", {"at":now(),"completed":len(rows),"failures":failures,"total":10})
    if failures:
        raise RuntimeError("Fresh no-protection evaluation failed; preserve all attempts")
    rows.sort(key=lambda r:r["run_id"])
    write(output / "summary.json", rows, exclusive=True)
    pd.DataFrame(rows).to_csv(output / "summary.csv",index=False,float_format="%.17g")
    final_identity=source_identity(source_root,dataset_dir)
    if final_identity != spec["source_identity"]:
        raise AssertionError("Original model/data/source changed during the new evaluation")
    checked=audit(output)
    write(output / "execution_complete.json", {"at":now(),"passed":True,"accounts":10,"repeats":10,
        "new_daily_decisions":7300,"training_performed":False,"protective_stop":False,
        "original_inputs_unchanged":True,"financial_audit_sha256":sha(output / "financial_audit.json"),
        "state_audit_sha256":sha(output / "state_audit.json"),"live_authorization":False},exclusive=True)
    return checked


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-study",type=Path,required=True)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=10)
    a=parser.parse_args()
    print(json.dumps(run(a.source_study,a.dataset,a.output,a.workers),ensure_ascii=False))


if __name__=="__main__":
    main()
