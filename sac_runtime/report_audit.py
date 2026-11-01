"""Independent readback of FDUSD financial artifacts and deterministic actions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sac_runtime.data import load, sha, write_json, now
from sac_runtime.research import FdusdSACEnv, SYMBOL
from sac_runtime.training import SPLITS, SEEDS, COSTS, STEPS
from scripts.crypto_rl_reporting import result_fingerprints, summarize


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def financial_readback(root):
    root = Path(root)
    completion = read(root / "evaluation_complete.json")
    if completion["accounts"] != 120 or completion["repeat_audits"] != 120:
        raise ValueError("Complete FDUSD study requires 120 accounts and repeat audits")
    rows = read(root / "summary.json")
    expected = {f"{c}_{p}_seed{s}_{cost}_{v}"
        for c in SPLITS for p in ("validation", "evaluation") for s in SEEDS for cost in COSTS
        for v in ("legacy_fractional", "filters", "filters_protection10")}
    if len(rows) != 120 or {row["run_id"] for row in rows} != expected:
        raise ValueError("Account grid is incomplete or duplicated")
    pins = {"protocol.json": sha(root / "protocol.json"), "summary.json": sha(root / "summary.json")}
    checks, history, monthly = 0, [], []
    for row in rows:
        case = root / "accounts" / row["run_id"]
        def frame(name, indexed=False):
            result = pd.read_csv(case / name, float_precision="round_trip")
            if indexed:
                result["timestamp"] = pd.to_datetime(result.timestamp, utc=True)
                result = result.set_index("timestamp")
            elif "timestamp" in result:
                result["timestamp"] = pd.to_datetime(result.timestamp, utc=True)
            elif "date" in result:
                result["date"] = pd.to_datetime(result.date, utc=True)
            return result
        result = {"equity": frame("equity_1h.csv.gz", True), "fills": frame("fills.csv"),
                  "weights": frame("weights.csv"), "boundary_equity": frame("boundary_equity.csv", True),
                  "metadata": read(case / "metadata.json")}
        fingerprints = result_fingerprints(result)
        if fingerprints != read(case / "fingerprints.json") or fingerprints != read(case / "repeat_audit.json")["fingerprints"]:
            raise ValueError("Saved financial bytes fail repeated-run fingerprints: " + row["run_id"])
        costs = COSTS[row["scenario"]]
        recalc, daily, months = summarize(result, run_id=row["run_id"], strategy=row["strategy"], seed=row["seed"],
            scenario=row["scenario"], split=row["split"], start=row["start"], end=row["end_exclusive"],
            capital=200., **costs)
        for name in ("net_return", "max_drawdown", "fees", "turnover", "net_liquidation_return", "final_equity"):
            if not np.isclose(row[name], recalc[name], atol=1e-10, rtol=1e-11):
                raise AssertionError("Summary/curve financial reconciliation failed: " + row["run_id"] + ":" + name)
            checks += 1
        cash, eth = 200., 0.
        for fill in result["fills"].itertuples(index=False):
            notional = fill.qty * fill.price
            if fill.asset_key != SYMBOL or fill.qty <= 0 or not np.isclose(fill.fee, notional * costs["fee"]):
                raise AssertionError("Trade identity/fee differs")
            if fill.side == "BUY":
                cash -= notional + fill.fee
                eth += fill.qty
            elif fill.side == "SELL":
                if fill.qty > eth + 1e-10:
                    raise AssertionError("Sold foreign/unowned ETH")
                cash += notional - fill.fee
                eth -= fill.qty
            else:
                raise ValueError("Unexpected trade side")
            if (cash < -1e-8 or eth < -1e-10 or not np.isclose(cash, fill.cash_after, atol=1e-8)
                    or not np.isclose(eth, fill.quantity_after, atol=1e-10)):
                raise AssertionError("Independent cash/ETH fill bridge failed")
            checks += 1
        if not np.isclose(cash, recalc["final_cash"], atol=1e-8):
            raise AssertionError("Final cash differs from independent fill replay")
        if row["seed"] == 0:
            history.extend(daily.assign(cohort=row["cohort"], phase=row["phase"], variant=row["variant"]).to_dict("records"))
        monthly.extend(months.assign(cohort=row["cohort"], phase=row["phase"], variant=row["variant"]).to_dict("records"))
        for name in ("fingerprints.json", "repeat_audit.json", "metadata.json", "summary.json"):
            rel = (case / name).relative_to(root).as_posix()
            pins[rel] = sha(case / name)
    models = []
    for cohort in SPLITS:
        for seed in SEEDS:
            directory = root / "models" / cohort / f"seed{seed}"
            record = read(directory / "record.json")
            manifest = read(directory / "manifest.json")
            if (record["model_sha256"] != sha(directory / "model.zip") or
                record["manifest_sha256"] != sha(directory / "manifest.json") or
                record["counters"]["environment_steps"] != STEPS or
                record["counters"]["gradient_update_rounds"] != STEPS-512 or
                pd.Timestamp(record["maximum_input_hour"]) >= pd.Timestamp(manifest["training_end"])):
                raise AssertionError("Training identity, counters, cutoff or bytes mismatch")
            models.append({"cohort": cohort, "seed": seed, "steps": STEPS,
                "updates": record["counters"]["gradient_update_rounds"],
                "train_end": manifest["training_end"], "maximum_input_hour": record["maximum_input_hour"],
                "cpu_gpu_max_error": manifest["cpu_action_max_abs_error"],
                "primary_candidate": manifest["primary_candidate"], "model_sha256": manifest["model_sha256"]})
            for name in ("record.json", "manifest.json", "model.zip", "action_parity.npz"):
                pins[(directory / name).relative_to(root).as_posix()] = sha(directory / name)
    audit = {"at": now(), "passed": True, "accounts": len(rows), "repeat_audits": 120,
             "checks": checks, "models": 10, "input_sha256": pins,
             "maker_annual_validated": False, "live_authorization": False}
    write_json(root / "financial_audit.json", audit)
    return rows, history, monthly, models, audit


def runtime_action_audit(root, dataset_dir):
    """Check actual evaluation states plus explicit numerical boundary probes."""
    import torch
    from stable_baselines3 import SAC
    from sac_runtime.model import daily_features
    torch.set_num_threads(1)
    root = Path(root)
    dataset, _ = load(dataset_dir)
    hourly = pd.concat([dataset["hourly_"+f][SYMBOL].rename(f)
                       for f in ("open", "high", "low", "close", "volume")], axis=1)
    records = []
    for cohort in SPLITS:
        for seed in SEEDS:
            directory = root / "models" / cohort / f"seed{seed}"
            cpu = SAC.load(directory / "model.zip", device="cpu")
            env = FdusdSACEnv(dataset, *SPLITS[cohort]["evaluation"], record_history=False)
            obs, _ = env.reset(seed=seed)
            probes, feature_error = [], 0.
            while not env._done:
                runtime = daily_features(hourly, env.current_date, cash=env.ledger.cash,
                    eth=env.ledger.positions.get(SYMBOL, 0.), high_water=env._high_water)
                error = float(np.max(np.abs(obs-runtime)))
                feature_error = max(feature_error, error)
                if error > 2e-7:
                    raise AssertionError("Runtime/training causal daily features differ")
                probes.append(obs.copy())
                obs, _, _, _, _ = env.step(cpu.predict(obs, deterministic=True)[0])
            if cohort == "recent" and seed == 0:
                # The recent evaluation contains only91 daily decisions. Add the
                # separately executed stress account's91 real states, not invented
                # additional days, to provide>100 actual financial observations.
                stress = FdusdSACEnv(dataset, *SPLITS[cohort]["evaluation"], record_history=False,
                                    costs=COSTS["stress"])
                observation, _ = stress.reset(seed=seed)
                while not stress._done:
                    runtime = daily_features(hourly, stress.current_date, cash=stress.ledger.cash,
                        eth=stress.ledger.positions.get(SYMBOL, 0.), high_water=stress._high_water)
                    error = float(np.max(np.abs(observation-runtime)))
                    feature_error = max(feature_error, error)
                    if error > 2e-7:
                        raise AssertionError("Stress runtime/training features differ")
                    probes.append(observation.copy())
                    observation, _, _, _, _ = stress.step(cpu.predict(observation, deterministic=True)[0])
            actual_count = len(probes)
            probes = np.vstack([*probes, np.zeros((1,13),dtype=np.float32),
                                np.full((1,13),-10,dtype=np.float32), np.full((1,13),10,dtype=np.float32)])
            cpu_actions = cpu.predict(probes, deterministic=True)[0]
            gpu = SAC.load(directory / "model.zip", device="cuda:0")
            gpu_actions = gpu.predict(probes, deterministic=True)[0]
            parity_error = float(np.max(np.abs(cpu_actions-gpu_actions)))
            if parity_error > 2e-6 or not np.isfinite(gpu_actions).all():
                raise AssertionError("Evaluation/extreme CPU/GPU action parity differs")
            np.savez_compressed(directory / "evaluation_action_parity.npz", observations=probes,
                                cpu_actions=cpu_actions, gpu_actions=gpu_actions)
            if cohort == "recent" and seed == 0:
                write_json(directory / "cpu_reference.json", {"schema": "eth-fdusd-sac-cpu-reference-v1",
                    "observations": probes.tolist(), "actions": cpu_actions.reshape(-1).tolist(),
                    "actual_evaluation_observations": actual_count, "boundary_probes": 3,
                    "observation_scope": "Recent evaluation base+stress filtered account states; final3 are numerical boundary tests",
                    "model_sha256": sha(directory / "model.zip"), "max_abs_tolerance": 1e-6,
                    "target_coin_weights": (.95*np.maximum(cpu_actions.reshape(-1),0)).tolist()})
            records.append({"cohort": cohort, "seed": seed, "actual_evaluation_observations": actual_count,
                            "explicit_boundary_probes": 3, "feature_max_abs_error": feature_error,
                            "action_max_abs_error": parity_error,
                            "nonzero_actions": int(np.count_nonzero(np.abs(cpu_actions[:actual_count])>1e-9))})
            del gpu
            torch.cuda.empty_cache()
    audit = {"at": now(), "passed": True, "models": len(records), "records": records,
             "runtime_feature_source_sha256": sha(Path(__file__).with_name("model.py")),
             "runtime_contract_sha256": sha(Path(__file__).with_name("contracts.py"))}
    write_json(root / "runtime_action_audit.json", audit)
    return audit
