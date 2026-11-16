"""Frozen SAC fee sensitivity; never claims to simulate maker queue fills."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.metadata
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd

from sac_runtime.data import load, now, sha
from sac_runtime.research import FdusdSACEnv, SYMBOL
from sac_runtime.rerun_no_protection import START, END, SEEDS, read, write, require_unprotected
from sac_runtime.cross_pair_evaluation import usdt_identity, load_frozen_model, read_result
from scripts.crypto_rl_reporting import result_fingerprints, save_result, summarize

ROOT = Path(__file__).resolve().parents[1]
COSTS = {
    "original_base": {"fee": .001, "slippage": .0002},
    "zero_fee_base": {"fee": 0., "slippage": .0002},
    "original_stress": {"fee": .002, "slippage": .0005},
    "zero_fee_stress": {"fee": 0., "slippage": .0005},
}
RUNNER_FILES = ("sac_runtime/zero_fee_evaluation.py", "scripts/run_eth_sac_zero_fee.py",
                "sac_runtime/cross_pair_evaluation.py", "sac_runtime/rerun_no_protection.py")


def run_id(seed, scenario):
    if type(seed) is not int or seed not in SEEDS or scenario not in COSTS:
        raise ValueError("Only the five frozen seeds and four declared fee scenarios are allowed")
    return f"source_usdt_seed{seed}_{scenario}"


def inputs(usdt_study, dataset, prior):
    prior, dataset = Path(prior).resolve(), Path(dataset).resolve()
    previous = read(prior / "protocol.json")
    complete = read(prior / "execution_complete.json")
    if (read(prior / "protocol_receipt.json")["protocol_sha256"] != sha(prior / "protocol.json")
            or previous["evaluation_symbol"] != SYMBOL or previous["capital_quote"] != 200
            or previous["start"] != START.isoformat() or previous["end_exclusive"] != END.isoformat()
            or previous["protective_stop"] is not False or previous["training_performed"] is not False
            or previous["seeds"] != list(SEEDS) or previous["primary_seed"] != 0
            or not complete["passed"] or complete["accounts"] != 20
            or not read(prior / "financial_audit.json")["passed"]):
        raise ValueError("Prior completed cross-pair study does not match this frozen sensitivity")
    current = usdt_identity(usdt_study)
    for seed in SEEDS:
        for key in ("model_sha256", "manifest_sha256", "record_sha256", "parameter_sha256"):
            if current["models"][str(seed)][key] != previous["inputs"]["source_usdt"]["models"][str(seed)][key]:
                raise ValueError("Original source policy changed since the previous study")
    original_data = previous["inputs"]["native_fdusd"]
    if (sha(dataset / "dataset.pkl.gz") != original_data["dataset_sha256"]
            or sha(dataset / "manifest.json") != original_data["dataset_manifest_sha256"]):
        raise ValueError("ETHFDUSD-only dataset or manifest changed")
    for name, digest in original_data["original_financial_source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Original financial source changed: " + name)
    baseline = {}
    for seed in SEEDS:
        for scenario in ("base", "stress"):
            case = prior / "accounts" / f"source_usdt_seed{seed}_{scenario}"
            baseline[run_id(seed, "original_" + scenario)] = {
                "fingerprints": read(case / "fingerprints.json"),
                "fingerprints_sha256": sha(case / "fingerprints.json"),
                "summary_sha256": sha(case / "summary.json"),
            }
    return {"source_usdt": current, "dataset_directory": str(dataset),
        "dataset_sha256": original_data["dataset_sha256"],
        "dataset_manifest_sha256": original_data["dataset_manifest_sha256"],
        "financial_source_sha256": dict(original_data["original_financial_source_sha256"]),
        "prior": {"directory": str(prior), "protocol_sha256": sha(prior / "protocol.json"),
            "summary_sha256": sha(prior / "summary.json"), "cases": baseline}}


def prepare(usdt_study, dataset, prior, output):
    pinned = inputs(usdt_study, dataset, prior)
    output = Path(output).resolve()
    for source in (usdt_study, dataset, prior):
        if output == Path(source).resolve() or output.is_relative_to(Path(source).resolve()):
            raise ValueError("Never overwrite an original source, data or result directory")
    output.mkdir(parents=True, exist_ok=True)
    spec = {"schema": "eth-usdt-sac-fdusd-zero-fee-sensitivity-v1", "study_run_uuid": str(uuid.uuid4()),
        "prepared_at": now(), "research_only": True, "trained_symbol": "ETHUSDT", "evaluation_symbol": SYMBOL,
        "trained_symbols": {"source_usdt": "ETHUSDT"}, "quote": "FDUSD", "capital_quote": 200.,
        "start": START.isoformat(), "end_exclusive": END.isoformat(), "days": 365, "hours_per_account": 8760,
        "seeds": list(SEEDS), "primary_seed": 0, "model_group": "source_usdt", "costs": COSTS,
        "filters_enabled": True, "protective_stop": False, "training_performed": False,
        "models_reused": 5, "expected_accounts": 20, "expected_repeats": 20,
        "cash_floor": .05, "max_asset_weight": .95, "rebalance_band": .025, "reward_drawdown_penalty": .25,
        "observation_dim": 13, "action_dim": 1, "device": "cpu", "only_fee_changed": True,
        "execution_assumption": "Original full-fill simulation at00UTC sells/01UTC buys with adverse slippage; no queue or maker fill-rate model",
        "fee_zero_is_assumption": True, "actual_account_commission_verified": False,
        "closed_loop_inference": True, "static_fee_addback": False,
        "maker_annual_validated": False, "maker_annual_return": None,
        "source_model_identity_changed": False, "live_authorization": False, "inputs": pinned,
        "runner_source_sha256": {name: sha(ROOT / name) for name in RUNNER_FILES}}
    write(output / "protocol.json", spec, exclusive=True)
    write(output / "protocol_receipt.json", {"at": now(), "protocol_sha256": sha(output / "protocol.json")}, exclusive=True)
    for name in (*pinned["financial_source_sha256"], *pinned["source_usdt"]["deserialization_source_sha256"], *RUNNER_FILES):
        destination = output / "frozen_source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    return spec


def execute_account(task):
    import torch
    from scripts.single_pair_rl_models import parameter_digest
    torch.set_num_threads(1)
    started, timer = now(), time.perf_counter()
    seed, scenario, output = task["seed"], task["scenario"], Path(task["output"])
    spec = read(output / "protocol.json")
    model, pinned, identity_before = load_frozen_model("source_usdt", seed, spec)
    counters = [model.num_timesteps, model._n_updates]
    data, _ = load(task["dataset"])
    cropped = {"assets": data["assets"], **{k:v.loc[v.index < END].copy() for k,v in data.items() if k.startswith("hourly_")}}
    name, costs = run_id(seed, scenario), COSTS[scenario]
    case = output / "accounts" / name
    case.mkdir(parents=True, exist_ok=False)

    def evaluate(pass_number):
        env = FdusdSACEnv(cropped, START, END, costs=costs, capital=200., filters_enabled=True,
                         protective_stop=False, record_history=True)
        observation, _ = env.reset(seed=seed)
        actions = []
        while not env._done:
            if env.protective_stop or env.risk_locked or env.risk_events:
                raise AssertionError("Hard protection became active")
            action = model.predict(observation, deterministic=True)[0]
            actions.append({"date": env.current_date.isoformat(), "observation": observation.tolist(),
                "action": np.asarray(action).tolist(), "target_weights": env.action_to_weights(action).tolist()})
            observation, _, terminated, truncated, _ = env.step(action)
            if len(actions) % 90 == 0:
                write(case / "progress.json", {"at": now(), "pid": os.getpid(), "pass": pass_number, "decisions": len(actions)})
        if len(actions) != 365 or env.current_date != END or not terminated or truncated:
            raise AssertionError("Full365-day nontraining evaluation required")
        result = env.get_result()
        result["metadata"].update(model_group="source_usdt", trained_symbol="ETHUSDT", evaluation_symbol=SYMBOL,
            research_only=True, training_performed=False, native_usdt_checkpoint_reused=True,
            model_sha256=pinned["model_sha256"], model_training_identity=identity_before,
            source_model_identity_changed=False, fee_scenario=scenario, fee_zero_is_assumption=scenario.startswith("zero_fee_"),
            execution_assumption=spec["execution_assumption"], maker_annual_validated=False,
            maker_annual_return=None, closed_loop_inference=True, static_fee_addback=False)
        require_unprotected(result)
        return result, actions

    result, actions = evaluate(1)
    repeat, repeat_actions = evaluate(2)
    fingerprints = result_fingerprints(result)
    if fingerprints != result_fingerprints(repeat) or actions != repeat_actions:
        raise AssertionError("Independent repeated closed-loop runs changed")
    if (counters != [model.num_timesteps, model._n_updates] or identity_before != model._single_pair_identity
            or sha(Path(pinned["directory"]) / "model.zip") != pinned["model_sha256"]
            or parameter_digest(model, "sac") != pinned["parameter_sha256"] or torch.cuda.is_initialized()):
        raise AssertionError("Original model, identity, optimizer counters or device changed")
    if scenario.startswith("original_") and fingerprints != spec["inputs"]["prior"]["cases"][name]["fingerprints"]:
        raise AssertionError("Original cost baseline no longer matches the prior actual execution")
    save_result(case, result)
    row, daily, monthly = summarize(result, run_id=name, strategy="sac_source_usdt", seed=seed,
        scenario=scenario, split="historical:evaluation", start=START, end=END, capital=200., **costs)
    row.update(model_group="source_usdt", trained_symbol="ETHUSDT", evaluation_symbol=SYMBOL,
        symbol=SYMBOL, quote="FDUSD", research_only=True, training_performed=False, protective_stop=False,
        filters_enabled=True, risk_locked=False, risk_triggers=0, model_sha256=pinned["model_sha256"],
        fee_rate=costs["fee"], slippage_assumption=costs["slippage"], maker_annual_validated=False,
        maker_annual_return=None, closed_loop_inference=True, static_fee_addback=False,
        skipped_orders=len(result["metadata"]["skipped_orders"]), study_run_uuid=spec["study_run_uuid"])
    daily.to_csv(case / "daily_equity.csv", index=False)
    monthly.to_csv(case / "monthly_returns.csv", index=False)
    write(case / "summary.json", row, exclusive=True)
    write(case / "actions.json", actions, exclusive=True)
    write(case / "repeat_audit.json", {"passed": True, "fresh_execution": True, "passes": 2,
        "first_decisions": 365, "repeat_decisions": 365, "fingerprints": fingerprints,
        "repeat_fingerprints": result_fingerprints(repeat)}, exclusive=True)
    write(case / "execution.json", {"started_at": started, "completed_at": now(), "pid": os.getpid(),
        "elapsed_seconds": time.perf_counter()-timer, "device": "cpu", "model_sha256": pinned["model_sha256"],
        "original_identity_before": identity_before, "original_identity_after": model._single_pair_identity,
        "learner_counters_before": counters, "learner_counters_after": [model.num_timesteps,model._n_updates],
        "parameter_sha256_after": parameter_digest(model, "sac"), "training_performed": False,
        "gpu_initialized": torch.cuda.is_initialized(), "new_evaluation_decisions": 730,
        "new_account_runs": 2, "hourly_marks_per_pass": 8760, "closed_loop_inference": True,
        "static_fee_addback": False, "torch": torch.__version__,
        "stable_baselines3": importlib.metadata.version("stable-baselines3"), "python": sys.version}, exclusive=True)
    return row


def audit(output):
    output = Path(output)
    spec, rows = read(output / "protocol.json"), read(output / "summary.json")
    if len(rows) != 20 or {r["run_id"] for r in rows} != {run_id(s,c) for s in SEEDS for c in COSTS}:
        raise AssertionError("Require all20 unique declared accounts")
    checks, matches, zero_fee_accounts = 0, 0, 0
    for row in rows:
        case, costs = output / "accounts" / row["run_id"], COSTS[row["scenario"]]
        result = read_result(case)
        require_unprotected(result)
        meta, repeated = result["metadata"], read(case / "repeat_audit.json")
        if (meta["trained_symbol"] != "ETHUSDT" or meta["evaluation_symbol"] != SYMBOL
                or not meta["native_usdt_checkpoint_reused"] or meta["source_model_identity_changed"]
                or meta["maker_annual_return"] is not None or meta["maker_annual_validated"]
                or not meta["closed_loop_inference"] or meta["static_fee_addback"]
                or meta["fee_rate"] != costs["fee"] or meta["slippage"] != costs["slippage"]):
            raise AssertionError("Fee sensitivity was mislabeled or changed its execution contract")
        fingerprints = result_fingerprints(result)
        if not repeated["passed"] or repeated["fingerprints"] != fingerprints or repeated["repeat_fingerprints"] != fingerprints:
            raise AssertionError("Persisted or repeated financial fingerprints changed")
        if row["scenario"].startswith("original_"):
            if fingerprints != spec["inputs"]["prior"]["cases"][row["run_id"]]["fingerprints"]:
                raise AssertionError("Prior baseline changed")
            matches += 1
        else:
            if row["fees"] != 0 or result["fills"].fee.sum() != 0:
                raise AssertionError("Zero-fee case contains a commission")
            zero_fee_accounts += 1
        calculated, _, _ = summarize(result, run_id=row["run_id"], strategy=row["strategy"], seed=row["seed"],
            scenario=row["scenario"], split=row["split"], start=START, end=END, capital=200., **costs)
        for key in ("net_return","max_drawdown","fees","slippage_cost","turnover","final_equity","net_liquidation_return"):
            if not np.isclose(row[key], calculated[key], atol=1e-10, rtol=1e-11):
                raise AssertionError("Financial readback mismatch: " + key)
            checks += 1
        cash, eth = 200., 0.
        for fill in result["fills"].itertuples(index=False):
            notional = fill.qty*fill.price
            if fill.side == "BUY":
                cash -= notional+fill.fee
                eth += fill.qty
            elif fill.side == "SELL":
                if fill.qty > eth+1e-10:
                    raise AssertionError("Sale exceeds ownedETH")
                cash += notional-fill.fee
                eth -= fill.qty
            else:
                raise AssertionError("Unknown side")
            if (cash < -1e-8 or eth < -1e-10 or not np.isclose(cash,fill.cash_after,atol=1e-8)
                    or not np.isclose(eth,fill.quantity_after,atol=1e-10)
                    or not np.isclose(fill.fee,notional*costs["fee"],atol=1e-10)):
                raise AssertionError("Independent cash/ETH/fee readback failed")
            checks += 1
        execution = read(case / "execution.json")
        if (execution["training_performed"] or execution["gpu_initialized"] or execution["new_evaluation_decisions"] != 730
                or execution["learner_counters_before"] != execution["learner_counters_after"]
                or execution["original_identity_before"] != execution["original_identity_after"]
                or not execution["closed_loop_inference"] or execution["static_fee_addback"]):
            raise AssertionError("Actual model execution evidence changed")
    feedback = []
    for seed in SEEDS:
        for grain in ("base", "stress"):
            original = read(output / "accounts" / run_id(seed,"original_"+grain) / "actions.json")
            zero = read(output / "accounts" / run_id(seed,"zero_fee_"+grain) / "actions.json")
            feedback.append({"seed":seed,"slippage_scenario":grain,
                "changed_observations":sum(a["observation"] != b["observation"] for a,b in zip(original,zero)),
                "changed_actions":sum(a["action"] != b["action"] for a,b in zip(original,zero)),
                "closed_loop_inference":True,"static_fee_addback":False})
    write(output / "closed_loop_audit.json", {"passed":True,"pairs":feedback}, exclusive=True)
    financial = {"at":now(),"passed":True,"accounts":20,"repeats":20,"checks":checks,
        "new_account_runs":40,"new_daily_decisions":14600,"new_hourly_valuations":350400,
        "original_accounts_matching_prior_fingerprints":matches,"zero_fee_accounts":zero_fee_accounts,
        "zero_fee_commissions_all_zero":True,"closed_loop_inference":True,"static_fee_addback":False,
        "training_performed":False,"maker_annual_validated":False,"maker_annual_return":None,
        "protocol_sha256":sha(output/"protocol.json"),"summary_sha256":sha(output/"summary.json"),"live_authorization":False}
    write(output / "financial_audit.json", financial, exclusive=True)
    write(output / "state_audit.json", {"at":now(),"passed":True,"accounts":20,
        "explicit_protective_stop_false":True,"all_risk_events_empty":True,"all_risk_locked_false":True,
        "all_full365_days":True,"all_filters_enabled":True,"source_identity_preserved":True,
        "original_baseline_matches":matches,"original_inputs_written":False,"maker_annual_validated":False}, exclusive=True)
    return financial


def run(usdt_study, dataset, prior, output, workers=20):
    spec = prepare(usdt_study,dataset,prior,output)
    output = Path(output).resolve()
    cpus = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count()
    workers = min(workers,20,cpus)
    if workers < 1:
        raise ValueError("Positive available worker count required")
    write(output / "execution_start.json", {"at":now(),"pid":os.getpid(),"workers":workers,
        "available_cpus":cpus,"training_performed":False,"device":"cpu"}, exclusive=True)
    tasks = [{"seed":s,"scenario":c,"dataset":str(Path(dataset).resolve()),"output":str(output)} for s in SEEDS for c in COSTS]
    rows, failures = [], []
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(execute_account,t):t for t in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                rows.append(future.result())
            except Exception as error:
                failures.append({**task,"error":str(error)})
            write(output / "evaluation_status.json", {"at":now(),"completed":len(rows),"total":20,"failures":failures})
    if failures:
        raise RuntimeError("Fee sensitivity execution failed; preserve all attempt artifacts")
    rows.sort(key=lambda r:r["run_id"])
    write(output / "summary.json", rows, exclusive=True)
    pd.DataFrame(rows).to_csv(output / "summary.csv",index=False,float_format="%.17g")
    if inputs(usdt_study,dataset,prior) != spec["inputs"]:
        raise AssertionError("Original inputs changed during evaluation")
    financial = audit(output)
    write(output / "execution_complete.json", {"at":now(),"passed":True,"accounts":20,"repeats":20,
        "new_daily_decisions":14600,"training_performed":False,"protective_stop":False,
        "original_inputs_unchanged":True,"source_model_identity_changed":False,
        "maker_annual_validated":False,"maker_annual_return":None,"closed_loop_inference":True,
        "static_fee_addback":False,"research_only":True,"financial_audit_sha256":sha(output/"financial_audit.json"),
        "state_audit_sha256":sha(output/"state_audit.json"),"live_authorization":False}, exclusive=True)
    return financial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("usdt-study","dataset","prior","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=20)
    args=parser.parse_args()
    print(__import__("json").dumps(run(args.usdt_study,args.dataset,args.prior,args.output,args.workers)))


if __name__ == "__main__":
    main()
