"""Predeclared native ModSAC +.25,+.5,+1 against fixed ModSAC0 and SAC.

All accounts are independent ETHUSDT10000, and all fixed checkpoints keep their
original identities. Reused evidence is copied byte for byte and indexed with
explicit comparison aliases. No production or private exchange interface exists.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import importlib.metadata
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd

from sac_runtime import modsac_usdt_experiment as old
from sac_runtime.modsac_usdt_economic_v2 import target_weights, TARGET_TOLERANCE, MATH_TOLERANCE
from sac_runtime import modsac_revision_audit as mathematics
from scripts.crypto_rl_reporting import result_fingerprints, save_result, summarize
from scripts.single_pair_rl_env import SinglePairEnv

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"sac": {"native_algorithm": "sac", "target_entropy": -1., "source_algorithm": "sac"},
          "modsac0": {"native_algorithm": "modsac", "target_entropy": 0., "source_algorithm": "modsac"},
          "modsac_p025": {"native_algorithm": "modsac", "target_entropy": .25, "source_algorithm": None},
          "modsac_p05": {"native_algorithm": "modsac", "target_entropy": .5, "source_algorithm": None},
          "modsac_p1": {"native_algorithm": "modsac", "target_entropy": 1., "source_algorithm": None}}
SOURCE_FILES = tuple(dict.fromkeys((*old.SOURCE_FILES,
    "sac_runtime/modsac_usdt_economic_v2.py", "sac_runtime/modsac_usdt_economic_audit.py",
    "sac_runtime/modsac_entropy_positive_experiment.py", "sac_runtime/modsac_entropy_positive_model.py",
    "sac_runtime/modsac_entropy_positive_audit.py", "scripts/run_eth_usdt_modsac_entropy_positive.py",
    "sac_runtime/modsac_entropy_model.py")))
NEW_GROUPS = ("modsac_p025", "modsac_p05", "modsac_p1")
read, write, sha, now = old.read, old.write, old.sha, old.now


def affinity77(cpus=None):
    if not hasattr(os, "sched_getaffinity"): raise RuntimeError("This research executes on the Linux V100 host")
    before = sorted(os.sched_getaffinity(0)); chosen = sorted(cpus) if cpus is not None else before[:77]
    if len(chosen) != 77 or not set(chosen).issubset(before): raise RuntimeError("77 allowed CPUs must actually be available")
    os.sched_setaffinity(0, chosen); actual = sorted(os.sched_getaffinity(0))
    if actual != chosen: raise RuntimeError("Actual CPU affinity differs from the fixed77 set")
    return {"at": now(), "available_before_count": len(before), "available_before": before,
        "affinity": actual, "affinity_count": 77, "threads_per_worker": 1, "pool_limit": 77}


def cpu_threads():
    import torch
    torch.set_num_threads(1)
    try: torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads() != 1: raise


def activity_stats(records, configured):
    events = []
    for row in records:
        events.extend([(pd.Timestamp(row["started_at"]).value, 1), (pd.Timestamp(row["completed_at"]).value, -1)])
    active = peak = 0
    for _, delta in sorted(events, key=lambda item: (item[0], item[1])):
        active += delta; peak = max(peak, active)
    return {"configured_pool_limit": configured, "actual_max_active_tasks": peak,
        "actual_worker_pids": sorted({row["pid"] for row in records}),
        "actual_worker_processes": len({row["pid"] for row in records}),
        "all_observed_affinity_counts": sorted({len(row["affinity"]) for row in records})}


def plan(smoke=False):
    return {"schema": "ethusdt10000-modsac-entropy-positive-grid-v1", "role": "diagnostic_smoke" if smoke else "fixed_entropy_ablation",
        "groups": deepcopy(GROUPS), "seeds": [3] if smoke else list(range(30)), "steps": 1024 if smoke else 32768,
        "train": deepcopy(old.TRAIN), "validation": deepcopy(old.VALIDATION), "evaluation": deepcopy(old.YEAR),
        "new_models": 3 if smoke else 90, "reused_models": 2 if smoke else 60,
        "expected_accounts": 10 if smoke else 600, "new_accounts": 10 if smoke else 360,
        "reused_accounts": 0 if smoke else 240, "symbol": "ETHUSDT", "capital": 10000., "filters_enabled": False,
        "shared_parameters": deepcopy(old.PARAMETERS), "only_changed_learning_parameter": {"target_entropy": {"from": 0., "to": [.25, .5, 1.]}},
        "entropy_sign_caveat": "Mod native gradient=T-E[logpi]; SB3 gradient=-E[logpi]-T. Native positive T implies H=-T; +1 aligns the entropy constraint only with SB3 -1.",
        "alpha_formula_unchanged": "mean(alpha_log*(target_entropy-logprob).detach())",
        "episode_days": 32, "cash_floor": .05, "max_asset_weight": .95, "rebalance_band": .025,
        "drawdown_penalty": .25, "protective_stop": False, "costs": deepcopy(old.COSTS), "training_costs": deepcopy(old.COSTS["base"]),
        "feature_dim": 13, "action_dim": 1, "feature_normalization": "Original fixed scales; no fitted normalization",
        "canonical_inference": "Unchanged FP64 mathematical actor, original FP32 observations and action API",
        "target_gate_threshold": TARGET_TOLERANCE, "independent_math_threshold": MATH_TOLERANCE,
        "raw_action_threshold_diagnostic": 2e-6, "raw_action_status_never_hidden": True,
        "numeric_scope": "Uniform150models times65saved training probes; no global or future equivalence claim",
        "cpu_affinity_count": 77, "cpu_pool_limit": 77, "threads_per_worker": 1, "fresh_gpu_processes": True,
        "parameter_search": True, "seed_selection": False,
        "selection_rule": {"scope": "ModSAC0,+.25,+.5,+1 only; SAC is a control",
            "inputs": "validation base cost, all30 seeds; never annual",
            "sort": ["net_return_median_desc", "drawdown_median_asc", "net_return_p10_desc", "target_entropy_asc"],
            "pareto": ["net_return_median_max", "drawdown_median_min"],
            "validation_selection_frozen_before_new_annual": True}, "no_train_validation_merge": True,
        "fresh_holdout": False, "test_year_already_observed": True, "private_requests": 0, "real_orders": 0}


def model_dir(output, group, seed):
    return Path(output) / "models" / group / f"seed{seed}"


def case_id(group, seed, window, scenario):
    return f"{group}__seed{seed}__{window}__{scenario}"


def prepare(output, dataset, source, vendor, smoke=False):
    output, dataset, source, vendor = map(lambda p: Path(p).resolve(), (output, dataset, source, vendor))
    if (output / "protocol.json").exists(): return verify(output)
    for protected in (dataset.parent, source, vendor):
        if output == protected or output.is_relative_to(protected): raise ValueError("Preserve all original evidence and models")
    output.mkdir(parents=True, exist_ok=True); resources = affinity77()
    p = plan(smoke); data = old.load_usdt(dataset); env = old.make_train_env(data)
    audit = read(source / "independent_final_audit.json")
    if not audit["passed"] or audit["models"] != 60 or audit["cases"] != 360: raise ValueError("Require the closed audited original comparison")
    if audit["original_raw_passed_models"] != 59 or audit["original_raw_failed_models"] != 1: raise ValueError("Original raw status must be preserved")
    source_protocol = read(source / "protocol.json")
    if (source_protocol["plan"]["train"] != old.TRAIN or source_protocol["plan"]["parameters"] != old.PARAMETERS
            or source_protocol["plan"]["costs"] != old.COSTS): raise ValueError("Reference scientific parameters differ")
    from sac_runtime import modsac_entropy_positive_model as learner
    upstream = learner.verify_vendor(vendor)
    rows = read(source / "summary.json"); old_cases = {}; old_models = {}
    for group in ("sac", "modsac0"):
        native = GROUPS[group]["source_algorithm"]
        for seed in p["seeds"]:
            folder = source / "models" / native / f"seed{seed}"
            manifest = read(folder / "manifest.json")
            old_models[f"{group}/seed{seed}"] = {"directory": str(folder), "model_file": manifest["model_file"],
                "model_sha256": sha(folder / manifest["model_file"]), "source_manifest_sha256": sha(folder / "manifest.json"),
                "source_files_sha256": {f.name: sha(f) for f in folder.iterdir() if f.is_file()}}
            if not smoke:
                for window in ("validation", "evaluation"):
                    for scenario in old.COSTS:
                        row = next(r for r in rows if r["market"] == "ethusdt10000" and r["algorithm"] == native
                            and r["seed"] == seed and r["window_id"] == window and r["scenario"] == scenario)
                        folder = source / "accounts" / row["run_id"]
                        old_cases[case_id(group, seed, window, scenario)] = {"source_directory": str(folder),
                            "source_run_id": row["run_id"], "source_files_sha256": {f.name: sha(f) for f in folder.iterdir() if f.is_file()}}
    write(output / "study_plan.json", p, exclusive=True)
    # Preserve the original prepared grid and its existing NaNs byte for byte.
    portable_source = Path(source_protocol["portable_usdt"]["path"])
    shutil.copyfile(portable_source, output / "hourly_ethusdt.csv.gz")
    frozen_names = tuple(n for n in SOURCE_FILES if not (smoke and n == "sac_runtime/modsac_entropy_positive_audit.py" and not (ROOT / n).exists()))
    protocol = {"prepared_at": now(), "study_uuid": str(uuid.uuid4()), "plan": p, "resources": resources,
        "plan_sha256": sha(output / "study_plan.json"), "source_sha256": {n: sha(ROOT / n) for n in frozen_names},
        "external_auditor_not_yet_frozen_for_diagnostic_smoke": len(frozen_names) != len(SOURCE_FILES),
        "dataset": {"path": str(dataset), "dataset_sha256": sha(dataset), "manifest_sha256": sha(dataset.parent / "manifest.json")},
        "portable_market": {"path": str(output / "hourly_ethusdt.csv.gz"), "sha256": sha(output / "hourly_ethusdt.csv.gz")},
        "old_source": {"directory": str(source), "protocol_sha256": sha(source / "protocol.json"),
            "summary_sha256": sha(source / "summary.json"), "final_audit_sha256": sha(source / "independent_final_audit.json"),
            "auditor_source_sha256": audit["auditor_source_sha256"], "revision_sha256": sha(source / "economic_inference_revision.json")},
        "old_models": old_models, "old_cases": old_cases, "vendor": upstream,
        "training_window_quality": env.training_window_metadata,
        "eligible_dates_sha256": old.canonical_hash([str(x) for x in env._eligible_starts])}
    write(output / "protocol.json", protocol, exclusive=True)
    write(output / "protocol_receipt.json", {"protocol_sha256": sha(output / "protocol.json")}, exclusive=True)
    for name in frozen_names:
        target = output / "frozen_source" / name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / name, target)
    return protocol


def verify(output):
    output = Path(output); p = read(output / "protocol.json")
    affinity77(p["resources"]["affinity"])
    if sha(output / "protocol.json") != read(output / "protocol_receipt.json")["protocol_sha256"]: raise ValueError("Protocol changed")
    if p["plan"] != plan(p["plan"]["role"] == "diagnostic_smoke") or sha(output / "study_plan.json") != p["plan_sha256"]:
        raise ValueError("Scientific plan changed")
    for name, digest in p["source_sha256"].items():
        if sha(ROOT / name) != digest: raise ValueError("Frozen source changed: " + name)
    d = Path(p["dataset"]["path"])
    if sha(d) != p["dataset"]["dataset_sha256"] or sha(d.parent / "manifest.json") != p["dataset"]["manifest_sha256"]:
        raise ValueError("Original ETHUSDT data changed")
    if sha(p["portable_market"]["path"]) != p["portable_market"]["sha256"]: raise ValueError("Portable market changed")
    source = Path(p["old_source"]["directory"])
    for name, field in (("protocol.json", "protocol_sha256"), ("summary.json", "summary_sha256"), ("independent_final_audit.json", "final_audit_sha256")):
        if sha(source / name) != p["old_source"][field]: raise ValueError("Original audited comparison changed")
    return p


def comparison_manifest(output, group, seed):
    output = Path(output); p = read(output / "protocol.json"); folder = model_dir(output, group, seed)
    source = read(folder / "manifest.json"); definition = GROUPS[group]
    parameters = deepcopy(source["parameters"]) | {"target_entropy": definition["target_entropy"]}
    return {"group": group, "algorithm": group, "native_algorithm": definition["native_algorithm"],
        "target_entropy": definition["target_entropy"], "seed": seed, "trained_symbol": "ETHUSDT", "capital": 10000.,
        "model_file": source["model_file"], "model_sha256": sha(folder / source["model_file"]),
        "source_manifest_sha256": sha(folder / "manifest.json"), "comparison_protocol_sha256": sha(output / "protocol.json"),
        "new_training_this_study": group in NEW_GROUPS, "source_reused": group not in NEW_GROUPS,
        "original_source": p["old_models"].get(f"{group}/seed{seed}"), "parameters": parameters,
        "comparison_recipe_sha256": old.canonical_hash({"native_algorithm": definition["native_algorithm"], "parameters": parameters}),
        "native_recipe_sha256": source.get("recipe_sha256")}


def import_model(task):
    started = now(); output, group, seed = Path(task[0]), task[1], task[2]; p = verify(output)
    origin = p["old_models"][f"{group}/seed{seed}"]; source = Path(origin["directory"]); dest = model_dir(output, group, seed)
    for name, digest in origin["source_files_sha256"].items():
        if sha(source / name) != digest: raise ValueError("Reference model evidence changed")
    shutil.copytree(source, dest)
    write(dest / "comparison_manifest.json", comparison_manifest(output, group, seed), exclusive=True)
    return {"group": group, "seed": seed, "pid": os.getpid(), "affinity": sorted(os.sched_getaffinity(0)), "new_training": False,
        "started_at": started, "completed_at": now()}


def canonical_summary(row, group, source_reused=False):
    row = deepcopy(row); original_id = row["run_id"]
    row.update(run_id=case_id(group, row["seed"], row["window_id"], row["scenario"]), algorithm=group, group=group,
        native_algorithm=GROUPS[group]["native_algorithm"], target_entropy=GROUPS[group]["target_entropy"],
        source_run_id=original_id if source_reused else None, source_reused=source_reused,
        market="ethusdt10000", role="primary", capital_quote=10000., trained_symbol="ETHUSDT", evaluation_symbol="ETHUSDT", quote="USDT",
        filters_enabled=False, protective_stop=False, training_performed=False, risk_locked=False)
    return row


def import_case(task):
    started = now(); output, run_id = Path(task[0]), task[1]; p = verify(output); origin = p["old_cases"][run_id]
    source = Path(origin["source_directory"]); dest = output / "accounts" / run_id
    for name, digest in origin["source_files_sha256"].items():
        if sha(source / name) != digest: raise ValueError("Reference account changed")
    shutil.copytree(source, dest); row = read(dest / "summary.json"); group = run_id.split("__")[0]
    write(dest / "comparison_case.json", {"canonical_run_id": run_id, "group": group,
        "native_algorithm": GROUPS[group]["native_algorithm"], "target_entropy": GROUPS[group]["target_entropy"],
        "seed": row["seed"], "window_id": row["window_id"], "scenario": row["scenario"],
        "source_reused": True, **origin, "comparison_protocol_sha256": sha(output / "protocol.json"),
        "pid": os.getpid(), "affinity": sorted(os.sched_getaffinity(0)), "started_at": started, "completed_at": now()}, exclusive=True)
    canonical = canonical_summary(row, group, True)
    canonical["comparison_model_manifest_sha256"] = sha(model_dir(output, group, row["seed"]) / "comparison_manifest.json")
    return canonical


def reuse(output, workers=77):
    output = Path(output); p = verify(output); tasks = [(str(output), g, s) for g in ("sac", "modsac0") for s in p["plan"]["seeds"]]
    with ProcessPoolExecutor(max_workers=min(workers, 77, len(tasks)), mp_context=mp.get_context("spawn")) as pool:
        models = list(pool.map(import_model, tasks))
    rows = []
    if p["old_cases"]:
        tasks = [(str(output), name) for name in p["old_cases"]]
        with ProcessPoolExecutor(max_workers=min(workers, 77, len(tasks)), mp_context=mp.get_context("spawn")) as pool:
            rows = list(pool.map(import_case, tasks))
    write(output / "reused_summary.json", rows, exclusive=True)
    write(output / "reuse_complete.json", {"passed": True, "models": len(models), "accounts": len(rows),
        "new_training": 0, "configured_pool_limit": min(workers, 77), "model_checks": models,
        "model_copy_activity": activity_stats(models, min(workers, 77)),
        "case_copy_activity": activity_stats([read(output / "accounts" / name / "comparison_case.json") for name in p["old_cases"]], min(workers, 77)),
        "at": now()}, exclusive=True)


def target_registration(folder, native_algorithm, model_sha):
    with np.load(folder / "action_parity.npz", allow_pickle=False) as values:
        obs = values["observations_float32"].copy(); gpu = values["original_gpu32_daily_actions"].copy()
        cpu = values["cpu64_daily_api_actions_float32"].copy(); raw = values["cpu64_daily_actions_raw"].copy()
        gpu64 = values["gpu64_daily_actions_raw"].copy()
    state = mathematics.checkpoint_actor(str(folder / ("model.zip" if native_algorithm == "sac" else "checkpoint.pt")), native_algorithm)
    math_error = float(np.max(np.abs(mathematics.mathematical_actor(state, native_algorithm, obs) - raw)))
    target_error = float(np.max(np.abs(target_weights(gpu) - target_weights(cpu))))
    cross_error = float(np.max(np.abs(raw - gpu64))); original = read(folder / "inference_registration.json")
    passed = bool(target_error <= TARGET_TOLERANCE and max(math_error, cross_error,
        original["cpu64_single_batch_raw_max_error"], original["gpu64_single_batch_raw_max_error"]) <= MATH_TOLERANCE)
    return {"passed": passed, "target_max_error": target_error, "target_tolerance": TARGET_TOLERANCE,
        "math_max_error": math_error, "cpu64_gpu64_max_error": cross_error, "math_tolerance": MATH_TOLERANCE,
        "raw_gate_passed": original["passed"], "raw_max_error": original["original_gpu32_daily_to_cpu64_output_max_error"],
        "raw_tolerance_diagnostic": 2e-6, "model_sha256": model_sha, "observations": len(obs),
        "raw_registration_sha256": sha(folder / "inference_registration.json"), "arrays_sha256": sha(folder / "action_parity.npz")}


def train_one(task):
    os.environ["CUDA_VISIBLE_DEVICES"] = task["gpu"]
    output = Path(task["output"]); p = verify(output); cpu_threads()
    from sac_runtime import modsac_entropy_positive_model as learner
    from sac_runtime.modsac_inference_v2 import validate_parity
    group = task["group"]; target = GROUPS[group]["target_entropy"]
    folder = model_dir(output, group, task["seed"]); folder.mkdir(parents=True, exist_ok=False)
    started = now(); clock = time.perf_counter()
    try:
        env = old.make_train_env(old.load_usdt(p["dataset"]["path"]))
        model = learner.create_model(env, task["seed"], vendor=p["vendor"]["directory"], target_entropy=target, device="cuda:0",
            trace_path=folder / "update_trace.jsonl.gz")
        model.experiment_identity = {"comparison_group": group, "protocol_sha256": sha(output / "protocol.json"),
            "trained_symbol": "ETHUSDT", "target_entropy": target, "recipe_sha256": learner.recipe_digest(model),
            "dataset_sha256": p["dataset"]["dataset_sha256"], "seed": task["seed"], "training": old.TRAIN}
        device = old.device_evidence(task["gpu"])
        native = learner.train_model(model, env, p["plan"]["steps"], task["seed"], folder / "progress.json")
        write(folder / "native_training_record.json", native, exclusive=True)
        learner.save_model(model, folder / "checkpoint.pt", include_replay=True)
        source = Path(p["old_models"][f"modsac0/seed{task['seed']}"]["directory"])
        complete = lambda rows: [(r["start"], r["end_exclusive"]) for r in rows if r["completed_steps"] == 32]
        if complete(native["training_episodes"]) != complete(read(source / "record.json")["training_episodes"])[:p["plan"]["steps"] // 32]:
            raise AssertionError("Same-seed32day sampling calendar changed")
        parity, arrays = validate_parity(model, "modsac", np.asarray(native["parity_observations"], dtype=np.float32),
            gpu="cuda:0", source_model_sha256=sha(folder / "checkpoint.pt"))
        np.savez_compressed(folder / "action_parity.npz", **arrays)
        write(folder / "inference_registration.json", parity, exclusive=True)
        numeric = target_registration(folder, "modsac", sha(folder / "checkpoint.pt"))
        write(folder / "target_registration.json", numeric, exclusive=True)
        if not numeric["passed"]: raise AssertionError("Predeclared target or mathematical inference gate failed; no automatic tolerance change")
        cpu = learner.load_model(folder / "checkpoint.pt", vendor=p["vendor"]["directory"], device="cpu")
        if learner.recipe_digest(cpu) != learner.recipe_digest(model) or learner.parameter_digest(cpu) != learner.parameter_digest(model):
            raise AssertionError("CPU reload changed actual entropy recipe or network")
        manifest = {"algorithm": "modsac", "native_algorithm": "modsac", "group": group, "seed": task["seed"],
            "trained_symbol": "ETHUSDT", "target_entropy": target, "capital": 10000., "model_file": "checkpoint.pt",
            "model_sha256": sha(folder / "checkpoint.pt"), "parameters": deepcopy(model.parameters),
            "parameter_sha256": learner.parameter_digest(model), "recipe_sha256": learner.recipe_digest(model),
            "training": old.TRAIN, "steps": p["plan"]["steps"], "protocol_sha256": sha(output / "protocol.json"),
            "new_training": True, "source_reused": False, "private_requests": 0, "real_orders": 0}
        write(folder / "manifest.json", manifest, exclusive=True)
        write(folder / "record.json", {"started_at": started, "completed_at": now(), "elapsed_seconds": time.perf_counter() - clock,
            "pid": os.getpid(), "device": device, "affinity": sorted(os.sched_getaffinity(0)), "threads": 1,
            "target_entropy_actual": model.agent.target_entropy, "recipe_sha256": learner.recipe_digest(model),
            "counters": learner.actual_counters(model), "training_episodes": native["training_episodes"],
            "training_window_quality": env.training_window_metadata, "maximum_input_hour": str(env._frames["close"].index[-1]),
            "model_sha256": manifest["model_sha256"], "manifest_sha256": sha(folder / "manifest.json")}, exclusive=True)
        write(folder / "comparison_manifest.json", comparison_manifest(output, group, task["seed"]), exclusive=True)
        write(folder / "complete.json", {"passed": True, "target_gate_passed": True, "raw_gate_passed": parity["passed"],
            "model_sha256": manifest["model_sha256"], "manifest_sha256": sha(folder / "manifest.json")}, exclusive=True)
    except Exception as exc:
        write(folder / "failed.json", {"at": now(), "error": str(exc)}, exclusive=True); raise


def fit(output):
    output = Path(output); p = verify(output)
    if p["plan"]["role"] != "diagnostic_smoke" and not read(output / "independent_preflight_audit.json")["passed"]:
        raise ValueError("Preflight must pass before new training")
    query = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    inventory = [[s.strip() for s in line.split(",")] for line in query.stdout.splitlines()]
    if len(inventory) != 2 or min(int(r[1]) for r in inventory) < 10000:
        raise RuntimeError("Both V100s need measured memory headroom; do not displace other work")
    tasks = [{"output": str(output), "group": group, "seed": seed, "gpu": inventory[i % 2][0]}
        for i, (group, seed) in enumerate((g, s) for s in p["plan"]["seeds"] for g in NEW_GROUPS)]
    concurrency = min(44, len(tasks))
    write(output / "fit_start.json", {"at": now(), "tasks": tasks, "workers": concurrency,
        "fresh_interpreter_per_job": True, "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "gpu_inventory": inventory, "queue_policy": "At most22 fresh jobs per16GB GPU; next task on same free GPU"}, exclusive=True)
    folder = output / "tasks"; folder.mkdir(exist_ok=True); running = {}; results = []; failures = []; pending = list(tasks)
    while running or pending:
        for gpu in (row[0] for row in inventory):
            capacity = 22 - sum(t[1]["gpu"] == gpu for t in running.values())
            for task in [t for t in pending if t["gpu"] == gpu][:capacity]:
                pending.remove(task); name = f"{task['group']}__seed{task['seed']}"; path = folder / (name + ".json")
                write(path, task, exclusive=True); log = (folder / (name + ".log")).open("x")
                child = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts/run_eth_usdt_modsac_entropy_positive.py"), "worker", "--task", str(path)],
                    cwd=ROOT, env=os.environ | {"CUDA_VISIBLE_DEVICES": gpu}, stdout=log, stderr=subprocess.STDOUT)
                running[child.pid] = (child, task, log)
        for pid, (child, task, log) in list(running.items()):
            if child.poll() is None: continue
            log.close(); del running[pid]
            (results if child.returncode == 0 else failures).append({"task": task, "pid": pid, "exit_code": child.returncode})
        write(output / "fit_status.json", {"at": now(), "completed": len(results), "total": len(tasks),
            "running": len(running), "queued": len(pending), "failures": failures})
        if failures and not running:
            raise RuntimeError("Training/numeric failure; preserve successful progress and queued tasks")
        if failures: pending.clear()
        time.sleep(1)
    if failures: raise RuntimeError("Entropy training/numeric gate failed; evidence retained")
    write(output / "fit_complete.json", {"passed": True, "new_models": len(tasks), "models": len(tasks), "at": now()}, exclusive=True)


def register_one(task):
    started = now(); os.environ["CUDA_VISIBLE_DEVICES"] = ""; output, group, seed = Path(task[0]), task[1], task[2]; p = verify(output); cpu_threads()
    folder = model_dir(output, group, seed); manifest = read(folder / "comparison_manifest.json")
    numeric = target_registration(folder, GROUPS[group]["native_algorithm"], manifest["model_sha256"])
    row = numeric | {"group": group, "seed": seed,
        "target_entropy": GROUPS[group]["target_entropy"], "comparison_protocol_sha256": sha(output / "protocol.json"),
        "pid": os.getpid(), "affinity": sorted(os.sched_getaffinity(0)), "threads": 1, "started_at": started, "completed_at": now()}
    write(folder / "comparison_target_registration.json", row, exclusive=True)
    if not numeric["passed"]: raise AssertionError("One of the150 uniform training-probe gates failed")
    return row


def register(output, workers=77):
    output = Path(output); p = verify(output)
    tasks = [(str(output), group, seed) for group in GROUPS for seed in p["plan"]["seeds"]]
    with ProcessPoolExecutor(max_workers=min(workers, 77, len(tasks)), mp_context=mp.get_context("spawn")) as pool:
        rows = list(pool.map(register_one, tasks))
    write(output / "registration_complete.json", {"passed": True, "models": len(rows), "model_checks": rows,
        "configured_pool_limit": min(workers, 77), "activity": activity_stats(rows, min(workers, 77)),
        "target_threshold": TARGET_TOLERANCE, "at": now()}, exclusive=True)


def new_tasks(output, window_filter=None):
    output = Path(output); p = read(output / "protocol.json"); smoke = p["plan"]["role"] == "diagnostic_smoke"
    windows = {"smoke_validation": [old.VALIDATION[0], "2025-01-04T00:00:00Z"]} if smoke else {"validation": old.VALIDATION, "evaluation": old.YEAR}
    return [{"output": str(output), "group": group, "seed": seed, "window_id": window, "bounds": bounds,
        "scenario": scenario, "run_id": case_id(group, seed, window, scenario)}
        for group in (GROUPS if smoke else NEW_GROUPS) for seed in p["plan"]["seeds"]
        for window, bounds in windows.items() if window_filter is None or window == window_filter for scenario in old.COSTS]


def evaluate_one(task):
    started = now(); os.environ["CUDA_VISIBLE_DEVICES"] = ""; output = Path(task["output"]); p = verify(output); cpu_threads()
    from stable_baselines3 import SAC
    from sac_runtime import modsac_entropy_positive_model as learner
    from sac_runtime.modsac_inference_v2 import create_inference
    import torch
    group = task["group"]; folder = model_dir(output, group, task["seed"]); meta = read(folder / "comparison_manifest.json")
    path = folder / meta["model_file"]
    raw = (SAC.load(path, device="cpu") if group == "sac" else old.native_module().load_model(path, vendor=p["vendor"]["directory"], device="cpu")
        if group == "modsac0" else learner.load_model(path, vendor=p["vendor"]["directory"], device="cpu"))
    model = create_inference(raw, GROUPS[group]["native_algorithm"], "cpu"); bounds = task["bounds"]
    data = old.crop(old.load_usdt(p["dataset"]["path"]), bounds[1])
    counters = (raw.num_timesteps, raw._n_updates) if group == "sac" else old.native_module().actual_counters(raw) if group == "modsac0" else learner.actual_counters(raw)
    def replay():
        env = SinglePairEnv(data, "ETHUSDT", *bounds, costs=old.COSTS[task["scenario"]], capital=10000., training=False, episode_days=32)
        obs, _ = env.reset(seed=task["seed"]); actions = []
        while not env._done:
            action = model.predict(obs, deterministic=True)[0]
            actions.append({"date": env.current_date.isoformat(), "observation": obs.tolist(), "action": action.tolist(),
                "target_weights": env.action_to_weights(action).tolist()})
            obs, _, _, _, _ = env.step(action)
        return env.get_result(), actions
    result, actions = replay(); repeated, again = replay(); fingerprints = result_fingerprints(result)
    if fingerprints != result_fingerprints(repeated) or actions != again: raise AssertionError("Repeated fixed-policy replay differs")
    after = (raw.num_timesteps, raw._n_updates) if group == "sac" else old.native_module().actual_counters(raw) if group == "modsac0" else learner.actual_counters(raw)
    if after != counters or sha(path) != meta["model_sha256"] or torch.cuda.is_initialized(): raise AssertionError("Inference changed learning/weights or initialized CUDA")
    case = output / "accounts" / task["run_id"]; case.mkdir(parents=True, exist_ok=False)
    result["metadata"].update(group=group, native_algorithm=GROUPS[group]["native_algorithm"], target_entropy=GROUPS[group]["target_entropy"],
        trained_symbol="ETHUSDT", evaluation_symbol="ETHUSDT", protective_stop=False, training_performed=False,
        source_identity_changed=False, transfer=False, model_sha256=meta["model_sha256"], capital_quote=10000.)
    save_result(case, result)
    row, daily, monthly = summarize(result, run_id=task["run_id"], strategy=group, seed=task["seed"], scenario=task["scenario"],
        split=task["window_id"], start=pd.Timestamp(bounds[0]), end=pd.Timestamp(bounds[1]), capital=10000., **old.COSTS[task["scenario"]])
    row.update(window_id=task["window_id"], model_sha256=meta["model_sha256"], model_manifest_sha256=sha(folder / "manifest.json"))
    row = canonical_summary(row, group, False)
    row["comparison_model_manifest_sha256"] = sha(folder / "comparison_manifest.json")
    daily.to_csv(case / "daily_equity.csv", index=False); monthly.to_csv(case / "monthly_returns.csv", index=False)
    write(case / "summary.json", row, exclusive=True); write(case / "actions.json", actions, exclusive=True)
    write(case / "repeat_audit.json", {"passed": True, "passes": 2, "actions_equal": True, "fingerprints": fingerprints}, exclusive=True)
    write(case / "execution.json", {"passed": True, "started_at": started, "completed_at": now(), "pid": os.getpid(),
        "affinity": sorted(os.sched_getaffinity(0)), "threads": 1, "native_algorithm": GROUPS[group]["native_algorithm"],
        "target_entropy": GROUPS[group]["target_entropy"], "model_sha256": meta["model_sha256"], "counters_before": counters,
        "counters_after": after, "uniform_inference": model.certificate, "training_performed": False,
        "gpu_initialized": False, "private_requests": 0, "real_orders": 0}, exclusive=True)
    write(case / "comparison_case.json", {"canonical_run_id": task["run_id"], "group": group,
        "native_algorithm": GROUPS[group]["native_algorithm"], "target_entropy": GROUPS[group]["target_entropy"],
        "source_reused": False, "comparison_protocol_sha256": sha(output / "protocol.json")}, exclusive=True)
    return row


def evaluate(output, workers=77, window_filter=None):
    output = Path(output); p = verify(output); smoke = p["plan"]["role"] == "diagnostic_smoke"
    if not read(output / "registration_complete.json")["passed"]:
        raise ValueError("All uniform numeric gates must pass")
    if not smoke and not read(output / "independent_training_audit.json")["passed"]:
        raise ValueError("Actual target/replay audit must pass before performance replay")
    if not smoke and window_filter == "evaluation":
        selection = read(output / "validation_selection.json")
        if not selection["passed"] or sha(output / "validation_selection.json") != read(output / "validation_selection_receipt.json")["sha256"]:
            raise ValueError("Validation-only parameter selection must be frozen before annual replay")
        selection_audit = read(output / "independent_selection_audit.json")
        if (not selection_audit["passed"] or selection_audit["selection_sha256"] != sha(output / "validation_selection.json")
                or selection_audit["protocol_sha256"] != sha(output / "protocol.json")):
            raise ValueError("Independent validation selection audit must pass for this exact selection and protocol")
    tasks = new_tasks(output, window_filter); rows = []; failures = []
    name = "smoke" if smoke else window_filter
    with ProcessPoolExecutor(max_workers=min(workers, 77, len(tasks)), mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(evaluate_one, task): task for task in tasks}
        for future in as_completed(futures):
            try: rows.append(future.result())
            except Exception as exc: failures.append({"task": futures[future], "error": str(exc)})
            write(output / f"{name}_status.json", {"at": now(), "completed_new": len(rows), "new_total": len(tasks), "failures": failures})
    if failures: raise RuntimeError("New-account replay failed; evidence retained")
    if smoke:
        combined = rows
    elif window_filter == "validation":
        combined = rows + [r for r in read(output / "reused_summary.json") if r["window_id"] == "validation"]
    else:
        combined = rows + read(output / "validation_summary.json") + [r for r in read(output / "reused_summary.json") if r["window_id"] == "evaluation"]
    combined.sort(key=lambda r: r["run_id"])
    summary_file = "summary.json" if smoke or window_filter == "evaluation" else "validation_summary.json"
    write(output / summary_file, combined, exclusive=True)
    pd.DataFrame(combined).to_csv(output / summary_file.replace('.json', '.csv'), index=False, float_format="%.17g")
    write(output / ("evaluation_complete.json" if smoke or window_filter == "evaluation" else "validation_complete.json"),
        {"passed": True, "accounts": len(combined), "new_accounts": len(tasks), "window_id": window_filter,
        "reused_accounts": sum(r["source_reused"] for r in combined), "configured_pool_limit": min(workers, 77),
        "activity": activity_stats([read(output / "accounts" / t["run_id"] / "execution.json") for t in tasks], min(workers, 77)),
        "summary_sha256": sha(output / summary_file), "protocol_sha256": sha(output / "protocol.json"), "at": now()}, exclusive=True)


def select_parameters(output):
    output = Path(output); p = verify(output)
    audit = read(output / "independent_validation_audit.json")
    if not audit["passed"]: raise ValueError("Validation-only audit must pass before selecting parameters")
    if any((output / "accounts" / case_id(g, seed, "evaluation", c)).exists()
        for g in NEW_GROUPS for seed in p["plan"]["seeds"] for c in old.COSTS):
        raise ValueError("New annual outputs already exist before parameter selection")
    rows = read(output / "validation_summary.json")
    if len(rows) != 300 or any(r["window_id"] != "validation" for r in rows):
        raise ValueError("Only all300 validation rows may enter selection")
    candidates = []
    for group in ("modsac0", *NEW_GROUPS):
        cases = [r for r in rows if r["group"] == group and r["scenario"] == "base"]
        if sorted(r["seed"] for r in cases) != list(range(30)):
            raise ValueError("All30 seeds must be present, without seed selection")
        values = [r["net_return"] for r in cases]; drawdowns = [abs(r["max_drawdown"]) for r in cases]
        candidates.append({"group": group, "target_entropy": GROUPS[group]["target_entropy"], "seeds": 30,
            "net_return_median": float(np.median(values)), "drawdown_median": float(np.median(drawdowns)),
            "net_return_p10": float(np.quantile(values, .1)), "source_case_ids": sorted(r["run_id"] for r in cases)})
    candidates.sort(key=lambda r: (-r["net_return_median"], r["drawdown_median"], -r["net_return_p10"], r["target_entropy"]))
    for rank, row in enumerate(candidates, 1):
        row["rank"] = rank
        row["pareto"] = not any(q["net_return_median"] >= row["net_return_median"] and q["drawdown_median"] <= row["drawdown_median"]
            and (q["net_return_median"] > row["net_return_median"] or q["drawdown_median"] < row["drawdown_median"]) for q in candidates)
    selection = {"passed": True, "at": now(), "rule": p["plan"]["selection_rule"],
        "protocol_sha256": sha(output / "protocol.json"), "validation_summary_sha256": sha(output / "validation_summary.json"),
        "validation_audit_sha256": sha(output / "independent_validation_audit.json"),
        "ranked_candidates": candidates, "selected_group": candidates[0]["group"],
        "selected_target_entropy": candidates[0]["target_entropy"], "seed_selection": False,
        "annual_values_read": False, "annual_new_accounts_present": 0, "all_candidates_remain_reported": True,
        "allowed_input_hashes": {name: sha(output / name) for name in (
            "protocol.json", "study_plan.json", "validation_summary.json", "independent_validation_audit.json")}}
    write(output / "validation_selection.json", selection, exclusive=True)
    write(output / "validation_selection_receipt.json", {"sha256": sha(output / "validation_selection.json"), "at": now()}, exclusive=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "reuse", "fit", "worker", "register", "validation", "select", "evaluate", "smoke-evaluate"))
    parser.add_argument("--output", type=Path); parser.add_argument("--dataset", type=Path); parser.add_argument("--source", type=Path)
    parser.add_argument("--vendor", type=Path); parser.add_argument("--task", type=Path); parser.add_argument("--workers", type=int, default=77)
    parser.add_argument("--smoke", action="store_true"); args = parser.parse_args()
    if args.phase == "prepare": prepare(args.output, args.dataset, args.source, args.vendor, args.smoke)
    elif args.phase == "worker": train_one(read(args.task))
    elif args.phase == "reuse": reuse(args.output, args.workers)
    elif args.phase == "fit": fit(args.output)
    elif args.phase == "register": register(args.output, args.workers)
    elif args.phase == "select": select_parameters(args.output)
    else: evaluate(args.output, args.workers, "validation" if args.phase == "validation" else "evaluation" if args.phase == "evaluate" else None)


if __name__ == "__main__": main()
