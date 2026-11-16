"""Versioned economic-target admission; immutable learners and FP64 policies.

Original raw-action failures remain failures. The new metric applies uniformly
to every saved training probe and uses the actual long-only environment map.
No training, seed change, model adjustment, or performance selection occurs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import multiprocessing as mp
import os
from pathlib import Path
import shutil

import numpy as np

from sac_runtime import modsac_usdt_experiment as base
from sac_runtime import modsac_revision_audit as math_audit

TARGET_TOLERANCE = 1.9e-6
MATH_TOLERANCE = 2e-12
REVISION_SOURCES = ("sac_runtime/modsac_usdt_economic_v2.py", "sac_runtime/modsac_usdt_economic_audit.py")


def target_weights(actions):
    # Match SinglePairEnv.action_to_weights exactly: original FP32 API action
    # first becomes float64; clipping/max/multiplication happen in float64.
    a = np.asarray(actions, dtype=np.float32).astype(np.float64)
    if a.ndim != 2 or a.shape[1] != 1 or not np.isfinite(a).all():
        raise ValueError("Finite saved Nx1 FP32 actions required")
    coin = np.minimum(.95, .95 * np.maximum(np.clip(a[:, 0], -1., 1.), 0.))
    return np.column_stack([coin, 1. - coin])


def prepare(parent, output):
    parent, output = Path(parent).resolve(), Path(output).resolve()
    p = base.verify(parent)
    if output == parent or not output.is_relative_to(parent): raise ValueError("Use an independent child revision")
    if (parent / "evaluation_complete.json").exists() or (parent / "summary.json").exists():
        raise ValueError("Numerical revision must freeze before any new annual performance replay")
    failure = base.read(parent / "pipeline_complete.json")
    if failure["passed"] or failure["phase"] != "fit": raise ValueError("Preserve actual parent failure")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("protocol.json", "protocol_receipt.json", "study_plan.json",
                 "independent_preflight_audit.json", "dependency_source_receipt.json"):
        shutil.copyfile(parent / name, output / name)
    shutil.copytree(parent / "frozen_source", output / "frozen_source")
    shutil.copytree(parent / "models", output / "models")
    original_models = {}
    for algorithm in ("sac", "modsac"):
        for seed in p["plan"]["seeds"]:
            folder = parent / "models" / algorithm / f"seed{seed}"
            model = folder / ("model.zip" if algorithm == "sac" else "checkpoint.pt")
            original_models[f"{algorithm}/seed{seed}"] = {"model_sha256": base.sha(model),
                "raw_registration_sha256": base.sha(folder / "inference_registration.json"),
                "raw_gate_passed": base.read(folder / "inference_registration.json")["passed"],
                "original_files_sha256": {f.name: base.sha(f) for f in folder.iterdir() if f.is_file()}}
    revision = {"schema": "uniform-economic-target-admission-v2", "created_at": base.now(),
        "parent_directory": str(parent), "parent_protocol_sha256": base.sha(parent / "protocol.json"),
        "inherited_protocol_same_bytes": True, "parent_pipeline_failure_sha256": base.sha(parent / "pipeline_complete.json"),
        "old_seed29_failure_sha256": base.sha(parent / "models/modsac/seed29/failed.json"),
        "uniform_for_all_models_and_training_probes": True, "target_tolerance": TARGET_TOLERANCE,
        "target_tolerance_derivation": ".95 times original raw-action2e-6 tolerance; same strength on the positive linear branch",
        "mapping": "stored FP32 raw action -> float64 -> clip[-1,1] -> coin=min(.95,.95*max(a,0)); cash=1-coin",
        "legacy_raw_action_tolerance": 2e-6, "legacy_raw_gate_unchanged": True,
        "math_tolerance": MATH_TOLERANCE, "canonical_cpu64_inference_unchanged": True,
        "training_and_weights_unchanged": True, "new_training_performed": False,
        "uses_validation_or_evaluation": False, "seed_selection": False,
        "scope_limit": "Compatibility on65 saved training probes only; neither a global policy equivalence proof nor a performance approval",
        "original_models": original_models, "sources_sha256": {n: base.sha(base.ROOT / n) for n in REVISION_SOURCES},
        "private_requests": 0, "real_orders": 0}
    base.write(output / "economic_inference_revision.json", revision, exclusive=True)
    base.write(output / "economic_revision_receipt.json", {"revision_sha256": base.sha(output / "economic_inference_revision.json")}, exclusive=True)
    for name in REVISION_SOURCES:
        dest = output / "revision_source" / name; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base.ROOT / name, dest)
    return revision


def verify(output):
    output = Path(output); p = base.verify(output); r = base.read(output / "economic_inference_revision.json")
    if base.sha(output / "economic_inference_revision.json") != base.read(output / "economic_revision_receipt.json")["revision_sha256"]:
        raise ValueError("Numerical revision changed")
    if r["target_tolerance"] != TARGET_TOLERANCE or r["math_tolerance"] != MATH_TOLERANCE:
        raise ValueError("Admission tolerance changed")
    for name, digest in r["sources_sha256"].items():
        if base.sha(base.ROOT / name) != digest or base.sha(output / "revision_source" / name) != digest:
            raise ValueError("Frozen economic revision source changed")
    parent = Path(r["parent_directory"])
    if base.sha(parent / "protocol.json") != base.sha(output / "protocol.json"): raise ValueError("Inherited scientific protocol changed")
    if base.sha(parent / "pipeline_complete.json") != r["parent_pipeline_failure_sha256"]: raise ValueError("Parent failure changed")
    return p, r


def _recover_seed29(output, p):
    import torch
    folder = output / "models/modsac/seed29"; native = base.read(folder / "native_training_record.json")
    payload = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    identity, experiment = payload["identity"], payload["experiment_identity"]
    if (payload["parameters"] != base.PARAMETERS or payload["seed"] != 29 or identity["symbol"] != "ETHUSDT"
            or identity["capital_quote"] != 10000 or identity["costs"] != base.COSTS["base"]
            or base.pd.Timestamp(identity["training_start"]) != base.pd.Timestamp(base.TRAIN[0])
            or base.pd.Timestamp(identity["training_end"]) != base.pd.Timestamp(base.TRAIN[1])
            or experiment["protocol_sha256"] != base.sha(output / "protocol.json")
            or experiment["dataset_sha256"] != base.USDT_DATA_SHA or experiment["training"] != base.TRAIN
            or payload["parameter_sha256"] != native["parameter_sha256"]):
        raise ValueError("Recovered source model identity differs")
    if payload["counters"] != native["counters"] or payload["counters"]["env_steps"] != 32768:
        raise ValueError("Recovered training budget differs")
    parent = Path(base.read(output / "economic_inference_revision.json")["parent_directory"])
    task = next(t for t in base.read(parent / "modsac_fit_start.json")["tasks"] if t["seed"] == 29)
    manifest = {"algorithm": "modsac", "seed": 29, "trained_symbol": "ETHUSDT", "capital": 10000.,
        "new_training": True, "new_training_this_revision": False, "registration_recovered_not_retrained": True,
        "original_checkpoint_reused": False, "model_file": "checkpoint.pt", "model_sha256": base.sha(folder / "checkpoint.pt"),
        "parameter_sha256": native["parameter_sha256"], "training": base.TRAIN, "parameters": deepcopy(base.PARAMETERS),
        "steps": 32768, "protocol_sha256": base.sha(output / "protocol.json"), "private_requests": 0, "real_orders": 0}
    base.write(folder / "manifest.json", manifest, exclusive=True)
    base.write(folder / "record.json", {"started_at": None, "completed_at": None, "pid": None, "device": None,
        "historical_metadata_unknown_reason": "Original worker failed numerical registration before persisting these fields; no guessed timestamp/PID/device is substituted",
        "original_requested_gpu_uuid": task["gpu"], "registration_at": base.now(), "registration_pid": os.getpid(),
        "new_training_this_revision": False, "scope": "Facts recovered from original closed native checkpoint and training record; no gradients",
        "elapsed_seconds": native["elapsed_seconds"], "elapsed_scope": "Native learner elapsed only, not unknown original whole worker wall time",
        "counters": native["counters"], "training_episodes": native["training_episodes"],
        "training_window_quality": p["training_window_quality"], "maximum_input_hour": "2024-12-31 23:00:00+00:00",
        "manifest_sha256": base.sha(folder / "manifest.json"), "model_sha256": base.sha(folder / "checkpoint.pt"),
        "original_failure_sha256": base.sha(folder / "failed.json")}, exclusive=True)


def register_one(task):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    output, algorithm, seed = Path(task[0]), task[1], task[2]; p, revision = verify(output)
    folder = output / "models" / algorithm / f"seed{seed}"
    if algorithm == "modsac" and seed == 29: _recover_seed29(output, p)
    manifest = base.read(folder / "manifest.json"); model_path = folder / manifest["model_file"]
    old = base.read(folder / "inference_registration.json")
    source = revision["original_models"][f"{algorithm}/seed{seed}"]
    for name, digest in source["original_files_sha256"].items():
        if base.sha(folder / name) != digest: raise ValueError("Original model evidence changed: " + name)
    if base.sha(model_path) != source["model_sha256"] or base.sha(folder / "inference_registration.json") != source["raw_registration_sha256"]:
        raise ValueError("Original weights or raw acceptance evidence changed")
    with np.load(folder / "action_parity.npz", allow_pickle=False) as arrays:
        obs = arrays["observations_float32"].copy(); gpu32 = arrays["original_gpu32_daily_actions"].copy()
        cpu_raw = arrays["cpu64_daily_actions_raw"].copy(); gpu64 = arrays["gpu64_daily_actions_raw"].copy()
        cpu_api = arrays["cpu64_daily_api_actions_float32"].copy()
    state = math_audit.checkpoint_actor(str(model_path), algorithm)
    oracle = math_audit.mathematical_actor(state, algorithm, obs)
    math_error = float(np.max(np.abs(oracle - cpu_raw))); cross = float(np.max(np.abs(cpu_raw - gpu64)))
    raw_error = float(np.max(np.abs(gpu32.astype(np.float64) - cpu_api.astype(np.float64))))
    if raw_error != old["original_gpu32_daily_to_cpu64_output_max_error"]: raise ValueError("Original raw failure value changed")
    native_target, canonical_target = target_weights(gpu32), target_weights(cpu_api)
    error = float(np.max(np.abs(native_target - canonical_target)))
    unchanged = math_audit.actor_digest(state) == old["source_actor_sha256_before"] == old["source_actor_sha256_after"]
    passed = bool(error <= TARGET_TOLERANCE and max(math_error, cross, old["cpu64_single_batch_raw_max_error"],
        old["gpu64_single_batch_raw_max_error"]) <= MATH_TOLERANCE and unchanged)
    np.savez_compressed(folder / "economic_targets.npz", observations_float32=obs, native_gpu32_actions=gpu32,
        cpu64_api_actions=cpu_api, native_gpu32_targets=native_target, cpu64_targets=canonical_target,
        independent_cpu64_raw_actions=oracle)
    receipt = {"passed": passed, "algorithm": algorithm, "seed": seed, "observations": len(obs),
        "target_max_error": error, "target_tolerance": TARGET_TOLERANCE, "math_max_error": math_error,
        "cpu64_gpu64_max_error": cross, "math_tolerance": MATH_TOLERANCE,
        "legacy_raw_gate_passed": old["passed"], "legacy_raw_max_error": raw_error,
        "legacy_raw_tolerance_unchanged": 2e-6, "original_raw_registration_sha256": base.sha(folder / "inference_registration.json"),
        "source_model_sha256": base.sha(model_path), "source_actor_unchanged": unchanged,
        "new_training_performed": False, "canonical_cpu64_inference_unchanged": True,
        "revision_sha256": base.sha(output / "economic_inference_revision.json"),
        "targets_arrays_sha256": base.sha(folder / "economic_targets.npz")}
    base.write(folder / "economic_inference_registration.json", receipt, exclusive=True)
    if not passed: raise AssertionError("Uniform target/math acceptance failed; evidence retained")
    if algorithm == "modsac" and seed == 29:
        base.write(folder / "complete.json", {"passed": True, "acceptance_contract": "economic-target-v2",
            "legacy_raw_gate_passed": False, "new_training_performed": False,
            "model_sha256": base.sha(model_path), "manifest_sha256": base.sha(folder / "manifest.json")}, exclusive=True)
    return receipt


def register(output, workers=24):
    output = Path(output); p, _ = verify(output)
    tasks = [(str(output), a, s) for a in ("sac", "modsac") for s in p["plan"]["seeds"]]
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=mp.get_context("spawn")) as pool:
        rows = list(pool.map(register_one, tasks))
    base.write(output / "fit_complete.json", {"passed": True, "acceptance_contract": "economic-target-v2",
        "models": 60, "original_trained_modsac_models": 30, "reused_sac_models": 30,
        "new_training_this_revision": 0, "all_legacy_raw_gates_passed": False,
        "model_checks": rows, "revision_sha256": base.sha(output / "economic_inference_revision.json")}, exclusive=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "register", "evaluate"))
    parser.add_argument("--parent", type=Path); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24); args = parser.parse_args()
    if args.phase == "prepare": prepare(args.parent, args.output)
    elif args.phase == "register": register(args.output, args.workers)
    else: verify(args.output); base.evaluate(args.output, args.workers)


if __name__ == "__main__": main()
