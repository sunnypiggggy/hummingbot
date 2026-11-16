"""Research-only transfer of frozen ETHUSDT SAC policies to real ETHFDUSD.

The original checkpoint identity is retained. This module never trains, exports
a live model, changes a live model validator, or invokes an exchange endpoint.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd

from sac_runtime.data import load, now, sha
from sac_runtime.research import FdusdSACEnv, SYMBOL
from sac_runtime.rerun_no_protection import (
    START, END, SEEDS, COSTS, read, write, require_unprotected,
    source_identity as fdusd_identity,
)
from scripts.crypto_rl_reporting import result_fingerprints, save_result, summarize

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("source_usdt", "native_fdusd")
RUNNER_FILES = ("sac_runtime/cross_pair_evaluation.py", "scripts/run_eth_usdt_sac_on_fdusd.py",
                "sac_runtime/rerun_no_protection.py", "scripts/single_pair_rl_models.py")


def run_id(group, seed, scenario):
    if group not in GROUPS or type(seed) is not int or seed not in SEEDS or scenario not in COSTS:
        raise ValueError("Require one of two frozen model groups, seeds0..4 and base/stress")
    return f"{group}_seed{seed}_{scenario}"


def usdt_identity(study):
    study = Path(study).resolve()
    protocol = read(study / "protocol.json")
    if (read(study / "protocol_receipt.json")["protocol_sha256"] != sha(study / "protocol.json")
            or protocol["train"] != ["2020-01-01T00:00:00Z", "2025-01-01T00:00:00Z"]
            or protocol["test"] != ["2025-10-23T00:00:00Z", "2026-10-23T00:00:00Z"]
            or protocol["costs"] != COSTS or protocol["primary_seed"] != 0):
        raise ValueError("Original ETHUSDT training cutoff, year, primary seed or costs changed")
    for name, expected in protocol["sources"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Original ETHUSDT deserialization dependency changed: " + name)
    models = {}
    for seed in SEEDS:
        directory = study / f"training/ETHUSDT/sac/seed{seed}"
        manifest = read(directory / "checkpoint/single_pair_model.json")
        record = read(directory / "record.json")
        check_usdt_manifest(manifest, record, seed)
        for name, digest in record["files"].items():
            if Path(name).is_absolute() or ".." in Path(name).parts or sha(directory / name) != digest:
                raise ValueError("Original ETHUSDT recorded checkpoint bytes changed")
        if (manifest["checkpoint_files"]["model.zip"] != sha(directory / "checkpoint/model.zip")
                or manifest["recipe"] != protocol["recipes"]["sac"]
                or manifest["adapter_sha256"] != sha(ROOT / "scripts/single_pair_rl_models.py")):
            raise ValueError("Original native SAC recipe or adapter no longer matches")
        models[str(seed)] = {"seed": seed, "directory": str(directory / "checkpoint"),
            "model_sha256": sha(directory / "checkpoint/model.zip"),
            "manifest_sha256": sha(directory / "checkpoint/single_pair_model.json"),
            "record_sha256": sha(directory / "record.json"), "parameter_sha256": manifest["parameter_sha256"],
            "trained_symbol": "ETHUSDT", "training_start": protocol["train"][0],
            "training_end": protocol["train"][1], "maximum_training_input_hour": record["maximum_input_hour"]}
    return {"study": str(study), "protocol_sha256": sha(study / "protocol.json"),
        "protocol_receipt_sha256": sha(study / "protocol_receipt.json"),
        "deserialization_source_sha256": dict(protocol["sources"]), "models": models}


def check_usdt_manifest(manifest, record, seed):
    if (manifest.get("symbol") != "ETHUSDT" or manifest.get("algorithm") != "sac"
            or manifest.get("seed") != seed or manifest.get("observation_shape") != [13]
            or manifest.get("action_shape") != [1] or manifest.get("independent_account") is not True
            or manifest.get("multi_model_target_average") is not False
            or record.get("symbol") != "ETHUSDT" or record.get("seed") != seed
            or manifest["training"]["actual_steps"] != 32768
            or record["training"]["actual_steps"] != 32768
            or manifest["training"]["counters"]["gradient_update_rounds"] != 32256
            or pd.Timestamp(record["maximum_input_hour"]) >= pd.Timestamp("2025-01-01T00:00:00Z")):
        raise ValueError("Require the original past-trained independent ETHUSDT SAC checkpoint identity")


def inputs(usdt_study, fdusd_study, dataset, baseline):
    current = fdusd_identity(fdusd_study, dataset)
    baseline = Path(baseline).resolve()
    previous = read(baseline / "protocol.json")
    if (previous["source_identity"]["dataset_sha256"] != current["dataset_sha256"]
            or previous["protective_stop"] is not False or previous["filters_enabled"] is not True
            or previous["capital_quote"] != 200 or previous["costs"] != COSTS
            or read(baseline / "execution_complete.json")["passed"] is not True):
        raise ValueError("Previous unprotected FDUSD comparison is incompatible")
    baselines = {}
    for seed in SEEDS:
        for scenario in COSTS:
            case = baseline / f"accounts/historical_evaluation_seed{seed}_{scenario}_filters_no_protection"
            key = run_id("native_fdusd", seed, scenario)
            baselines[key] = {"fingerprints": read(case / "fingerprints.json"),
                "fingerprints_file_sha256": sha(case / "fingerprints.json"),
                "summary_file_sha256": sha(case / "summary.json")}
    return {"source_usdt": usdt_identity(usdt_study), "native_fdusd": current,
        "baseline": {"directory": str(baseline), "protocol_sha256": sha(baseline / "protocol.json"),
            "summary_sha256": sha(baseline / "summary.json"), "cases": baselines}}


def prepare(usdt_study, fdusd_study, dataset, baseline, output):
    pinned = inputs(usdt_study, fdusd_study, dataset, baseline)
    output = Path(output).resolve()
    for source in (usdt_study, fdusd_study, dataset, baseline):
        if output == Path(source).resolve() or output.is_relative_to(Path(source).resolve()):
            raise ValueError("New research cannot write into an original model, data or result directory")
    output.mkdir(parents=True, exist_ok=True)
    spec = {"schema": "eth-usdt-sac-on-fdusd-research-v1", "study_run_uuid": str(uuid.uuid4()),
        "prepared_at": now(), "research_only": True, "evaluation_symbol": SYMBOL, "quote": "FDUSD",
        "trained_symbols": {"source_usdt": "ETHUSDT", "native_fdusd": SYMBOL},
        "capital_quote": 200., "start": START.isoformat(), "end_exclusive": END.isoformat(),
        "days": 365, "hours_per_account": 8760, "seeds": list(SEEDS), "primary_seed": 0,
        "groups": list(GROUPS), "costs": COSTS, "filters_enabled": True, "protective_stop": False,
        "training_performed": False, "models_reused": 10, "expected_accounts": 20, "expected_repeats": 20,
        "feature_mapping": "Same causal 13-input formula/order; market inputs are exclusively actual ETHFDUSD",
        "source_model_identity_changed": False, "cash_floor": .05, "max_asset_weight": .95,
        "rebalance_band": .025, "reward_drawdown_penalty": .25,
        "observation_dim": 13, "action_dim": 1, "device": "cpu", "live_authorization": False,
        "maker_annual_validated": False, "inputs": pinned,
        "runner_source_sha256": {name: sha(ROOT / name) for name in RUNNER_FILES}}
    write(output / "protocol.json", spec, exclusive=True)
    write(output / "protocol_receipt.json", {"at": now(), "protocol_sha256": sha(output / "protocol.json")}, exclusive=True)
    for name in (*pinned["native_fdusd"]["original_financial_source_sha256"],
                 *pinned["source_usdt"]["deserialization_source_sha256"], *RUNNER_FILES):
        destination = output / "frozen_source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    return spec


def load_frozen_model(group, seed, spec):
    import torch
    from stable_baselines3 import SAC
    from scripts.single_pair_rl_models import parameter_digest
    pinned = spec["inputs"][group]["models"][str(seed)]
    folder = Path(pinned["directory"])
    manifest_name = "single_pair_model.json" if group == "source_usdt" else "manifest.json"
    if sha(folder / "model.zip") != pinned["model_sha256"] or sha(folder / manifest_name) != pinned["manifest_sha256"]:
        raise ValueError("Pinned checkpoint changed before loading")
    model = SAC.load(folder / "model.zip", device="cpu")
    if (model.observation_space.shape != (13,) or model.action_space.shape != (1,)
            or model.learning_rate != .0003 or model.gamma != .995
            or str(next(model.policy.parameters()).device) != "cpu"):
        raise ValueError("Loaded SAC architecture, recipe or device changed")
    if group == "source_usdt":
        expected = {"symbol": "ETHUSDT", "observation_shape": [13], "action_shape": [1],
            "independent_account": True, "multi_model_target_average": False, "algorithm": "sac", "seed": seed}
        if getattr(model, "_single_pair_identity", None) != expected:
            raise ValueError("Loaded original USDT identity was renamed or changed")
        if parameter_digest(model, "sac") != pinned["parameter_sha256"]:
            raise ValueError("Original USDT model tensors changed")
        identity_before = json.loads(json.dumps(model._single_pair_identity))
    else:
        manifest = read(folder / manifest_name)
        expected = {k: manifest[k] for k in ("symbol", "feature_version", "dataset_sha256", "training_end", "seed")}
        if getattr(model, "sac_runtime_identity", None) != expected:
            raise ValueError("Loaded current model is not the original historical FDUSD policy")
        identity_before = json.loads(json.dumps(model.sac_runtime_identity))
    model.policy.set_training_mode(False)
    return model, pinned, identity_before


def execute_account(task):
    import torch
    torch.set_num_threads(1)
    started, started_perf = now(), time.perf_counter()
    group, seed, scenario = (task[k] for k in ("model_group", "seed", "scenario"))
    output = Path(task["output"])
    spec = read(output / "protocol.json")
    model, pinned, identity_before = load_frozen_model(group, seed, spec)
    counters = [model.num_timesteps, model._n_updates]
    data, _ = load(task["dataset"])
    cropped = {"assets": data["assets"], **{k: v.loc[v.index < END].copy() for k,v in data.items() if k.startswith("hourly_")}}
    name = run_id(group, seed, scenario)
    case = output / "accounts" / name
    case.mkdir(parents=True, exist_ok=False)

    def evaluate(pass_number):
        env = FdusdSACEnv(cropped, START, END, costs=COSTS[scenario], capital=200.,
            filters_enabled=True, protective_stop=False, record_history=True)
        observation, _ = env.reset(seed=seed)
        actions = []
        while not env._done:
            if env.protective_stop or env.risk_locked or env.risk_events:
                raise AssertionError("Unprotected comparison became protected or locked")
            action = model.predict(observation, deterministic=True)[0]
            actions.append({"date": env.current_date.isoformat(), "observation": observation.tolist(),
                "action": np.asarray(action).tolist(), "target_weights": env.action_to_weights(action).tolist()})
            observation, _, terminated, truncated, _ = env.step(action)
            if len(actions) % 90 == 0:
                write(case / "progress.json", {"at": now(), "pid": os.getpid(), "pass": pass_number, "decisions": len(actions)})
        if len(actions) != 365 or env.current_date != END or not terminated or truncated:
            raise AssertionError("A complete 365-day nontraining run is required")
        result = env.get_result()
        result["metadata"].update(model_group=group, trained_symbol=spec["trained_symbols"][group],
            evaluation_symbol=SYMBOL, research_only=True, training_performed=False,
            native_usdt_checkpoint_reused=group == "source_usdt", model_sha256=pinned["model_sha256"],
            model_training_identity=identity_before, source_model_identity_changed=False)
        require_unprotected(result)
        return result, actions

    result, actions = evaluate(1)
    repeated, repeated_actions = evaluate(2)
    fingerprints = result_fingerprints(result)
    if fingerprints != result_fingerprints(repeated) or actions != repeated_actions:
        raise AssertionError("Fresh repeated actions, fills or equity changed")
    identity_after = model._single_pair_identity if group == "source_usdt" else model.sac_runtime_identity
    if (counters != [model.num_timesteps, model._n_updates] or identity_before != identity_after
            or sha(Path(pinned["directory"]) / "model.zip") != pinned["model_sha256"] or torch.cuda.is_initialized()):
        raise AssertionError("Inference changed learner counters, identity, checkpoint or initialized a GPU")
    if group == "native_fdusd" and fingerprints != spec["inputs"]["baseline"]["cases"][name]["fingerprints"]:
        raise AssertionError("Current FDUSD rerun no longer reproduces previous unprotected financial results")
    save_result(case, result)
    row, daily, monthly = summarize(result, run_id=name, strategy=f"sac_{group}", seed=seed,
        scenario=scenario, split="historical:evaluation", start=START, end=END, capital=200., **COSTS[scenario])
    row.update(model_group=group, trained_symbol=spec["trained_symbols"][group], evaluation_symbol=SYMBOL,
        symbol=SYMBOL, quote="FDUSD", research_only=True, training_performed=False, protective_stop=False,
        filters_enabled=True, risk_locked=False, risk_triggers=0, model_sha256=pinned["model_sha256"],
        skipped_orders=len(result["metadata"]["skipped_orders"]), study_run_uuid=spec["study_run_uuid"])
    daily.to_csv(case / "daily_equity.csv", index=False)
    monthly.to_csv(case / "monthly_returns.csv", index=False)
    write(case / "summary.json", row, exclusive=True)
    write(case / "actions.json", actions, exclusive=True)
    write(case / "repeat_audit.json", {"passed": True, "fresh_execution": True, "passes": 2,
        "first_decisions": 365, "repeat_decisions": 365, "fingerprints": fingerprints,
        "repeat_fingerprints": result_fingerprints(repeated)}, exclusive=True)
    write(case / "execution.json", {"started_at": started, "completed_at": now(), "pid": os.getpid(),
        "elapsed_seconds": time.perf_counter() - started_perf, "model_group": group,
        "trained_symbol": spec["trained_symbols"][group], "evaluation_symbol": SYMBOL,
        "device": "cpu", "model_sha256": pinned["model_sha256"], "original_identity_before": identity_before,
        "original_identity_after": identity_after, "learner_counters_before": counters,
        "learner_counters_after": [model.num_timesteps, model._n_updates], "training_performed": False,
        "gpu_initialized": torch.cuda.is_initialized(), "new_evaluation_decisions": 730,
        "new_account_runs": 2, "hourly_marks_per_pass": 8760,
        "torch": torch.__version__, "stable_baselines3": importlib.metadata.version("stable-baselines3"),
        "python": sys.version, "old_summary_copied": False}, exclusive=True)
    return row


def read_result(case):
    case = Path(case)
    def frame(name, indexed=False):
        value = pd.read_csv(case / name, float_precision="round_trip")
        for column in ("timestamp", "date"):
            if column in value:
                value[column] = pd.to_datetime(value[column], utc=True)
        return value.set_index("timestamp") if indexed else value
    return {"equity": frame("equity_1h.csv.gz", True), "fills": frame("fills.csv"),
        "weights": frame("weights.csv"), "boundary_equity": frame("boundary_equity.csv", True),
        "metadata": read(case / "metadata.json")}


def audit(output):
    output = Path(output)
    spec = read(output / "protocol.json")
    rows = read(output / "summary.json")
    expected = {run_id(g,s,c) for g in GROUPS for s in SEEDS for c in COSTS}
    if len(rows) != 20 or {r["run_id"] for r in rows} != expected:
        raise AssertionError("Require exactly 20 new paired accounts")
    checks, current_matches = 0, 0
    for row in rows:
        case = output / "accounts" / row["run_id"]
        result = read_result(case)
        require_unprotected(result)
        meta, group = result["metadata"], row["model_group"]
        if (meta["trained_symbol"] != spec["trained_symbols"][group] or meta["evaluation_symbol"] != SYMBOL
                or not meta["research_only"] or meta["native_usdt_checkpoint_reused"] != (group == "source_usdt")
                or meta["source_model_identity_changed"]):
            raise AssertionError("Cross-pair model source/evaluation identity became misleading")
        repeated = read(case / "repeat_audit.json")
        fingerprints = result_fingerprints(result)
        if not repeated["passed"] or repeated["fingerprints"] != fingerprints or repeated["repeat_fingerprints"] != fingerprints:
            raise AssertionError("Repeated execution or persisted financial fingerprints changed")
        if group == "native_fdusd":
            if fingerprints != spec["inputs"]["baseline"]["cases"][row["run_id"]]["fingerprints"]:
                raise AssertionError("Current comparison account differs from previous current-model result")
            current_matches += 1
        calculated, _, _ = summarize(result, run_id=row["run_id"], strategy=row["strategy"], seed=row["seed"],
            scenario=row["scenario"], split=row["split"], start=START, end=END, capital=200., **COSTS[row["scenario"]])
        for field in ("net_return", "max_drawdown", "fees", "slippage_cost", "turnover", "final_equity", "net_liquidation_return"):
            if not np.isclose(row[field], calculated[field], atol=1e-10, rtol=1e-11):
                raise AssertionError("Financial summary readback failed: " + field)
            checks += 1
        cash, eth = 200., 0.
        for fill in result["fills"].itertuples(index=False):
            amount = fill.qty * fill.price
            if fill.side == "BUY":
                cash -= amount + fill.fee
                eth += fill.qty
            elif fill.side == "SELL":
                if fill.qty > eth + 1e-10:
                    raise AssertionError("Sale exceeds independently reconstructed own ETH")
                cash += amount - fill.fee
                eth -= fill.qty
            else:
                raise AssertionError("Unknown trade side")
            if (cash < -1e-8 or eth < -1e-10 or not np.isclose(cash, fill.cash_after, atol=1e-8)
                    or not np.isclose(eth, fill.quantity_after, atol=1e-10)
                    or not np.isclose(fill.fee, amount * COSTS[row["scenario"]]["fee"], atol=1e-10)):
                raise AssertionError("Independent cash, own ETH or actual cost replay failed")
            checks += 1
        execution = read(case / "execution.json")
        if (execution["training_performed"] or execution["gpu_initialized"] or execution["new_evaluation_decisions"] != 730
                or execution["learner_counters_before"] != execution["learner_counters_after"]
                or execution["original_identity_before"] != execution["original_identity_after"]):
            raise AssertionError("Actual inference-only execution identity/counters changed")
    financial = {"at": now(), "passed": True, "accounts": 20, "repeats": 20, "checks": checks,
        "new_account_runs": 40, "new_daily_decisions": 14600, "new_hourly_valuations": 350400,
        "current_accounts_matching_prior_fingerprints": current_matches, "research_only": True,
        "training_performed": False, "live_authorization": False, "protocol_sha256": sha(output / "protocol.json"),
        "summary_sha256": sha(output / "summary.json")}
    write(output / "financial_audit.json", financial, exclusive=True)
    write(output / "state_audit.json", {"at": now(), "passed": True, "accounts": 20,
        "explicit_protective_stop_false": True, "all_risk_events_empty": True, "all_risk_locked_false": True,
        "all_full365_days": True, "all_filters_enabled": True, "source_identity_preserved": True,
        "current_baseline_matches": current_matches, "old_results_written": False}, exclusive=True)
    return financial


def run(usdt_study, fdusd_study, dataset, baseline, output, workers=20):
    spec = prepare(usdt_study, fdusd_study, dataset, baseline, output)
    output = Path(output).resolve()
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    workers = min(workers, 20, cpus)
    if workers < 1:
        raise ValueError("Positive available CPU worker count required")
    write(output / "execution_start.json", {"at": now(), "pid": os.getpid(), "workers": workers,
        "available_cpus": cpus, "training_performed": False, "device": "cpu"}, exclusive=True)
    tasks = [{"model_group": g, "seed": s, "scenario": c, "dataset": str(Path(dataset).resolve()),
        "output": str(output)} for g in GROUPS for s in SEEDS for c in COSTS]
    rows, failures = [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(execute_account, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                rows.append(future.result())
            except Exception as error:
                failures.append({**task, "error": str(error)})
            write(output / "evaluation_status.json", {"at": now(), "completed": len(rows), "total": 20, "failures": failures})
    if failures:
        raise RuntimeError("Paired research execution failed; preserve all attempt artifacts")
    rows.sort(key=lambda row: row["run_id"])
    write(output / "summary.json", rows, exclusive=True)
    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False, float_format="%.17g")
    if inputs(usdt_study, fdusd_study, dataset, baseline) != spec["inputs"]:
        raise AssertionError("Original inputs changed during inference")
    financial = audit(output)
    write(output / "execution_complete.json", {"at": now(), "passed": True, "accounts": 20, "repeats": 20,
        "new_daily_decisions": 14600, "training_performed": False, "protective_stop": False,
        "original_inputs_unchanged": True, "source_model_identity_changed": False, "research_only": True,
        "financial_audit_sha256": sha(output / "financial_audit.json"),
        "state_audit_sha256": sha(output / "state_audit.json"), "live_authorization": False}, exclusive=True)
    return financial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("usdt-study", "fdusd-study", "dataset", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(run(args.usdt_study, args.fdusd_study, args.dataset, args.baseline, args.output, args.workers)))


if __name__ == "__main__":
    main()
