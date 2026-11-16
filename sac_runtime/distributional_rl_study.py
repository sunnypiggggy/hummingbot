"""Frozen ETHUSDT study: DSAC-T, author-mechanism REDQ and original SAC.

Research only. The existing cash/inventory environment is reused unchanged.
Final training checkpoints are fixed in advance; validation never changes seeds,
training budgets or recipes. Annual evaluation requires a validation audit.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import importlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("dsact", "redq")
MODULES = {"dsact": "sac_runtime.dsact_study_model", "redq": "sac_runtime.redq_study_model"}
TRAIN = ["2020-01-01T00:00:00Z", "2025-01-01T00:00:00Z"]
VALIDATION = [TRAIN[1], "2025-10-23T00:00:00Z"]
YEAR = [VALIDATION[1], "2026-10-23T00:00:00Z"]
COSTS = {"base": {"fee": .001, "slippage": .0002}, "stress": {"fee": .002, "slippage": .0005}}
DATA_SHA = "415d74119995d2814d7cd900e01373ae059715e3b471748cebf744eb4c4ee705"
PINNED_UPSTREAM = {
    "upstream/dsact/dsac_v2.py": "e407804f8fe2e34ecd53f33f7e5ef51f334530f3527dd0ab9d90c571cbee0dde",
    "upstream/dsact/networks/mlp.py": "a03834337109c23bb680b82a52059d2e51b298b15350dd4051a3f3e47ec834f4",
    "upstream/dsact/utils/act_distribution_cls.py": "0ac5b173b6e7e88c0983e00e93c0819e5b348e01cb91a47702f121e6e4d65018",
    "upstream/dsact/utils/common_utils.py": "d2bbc0fc63471e787002fda87386ef1b4df622f3a1e61edda0914f09201b1525",
    "upstream/dsact/example_train/main.py": "ce9887982461e58b5606418ba10e7aaf16ed09cf213273b06813b0a980ae4afa",
    "upstream/dsact/example_train/dsacv2_mlp_mujoco_offserial.py": "0531981277c22ca31fe6f6977e739820cee5a79be7243f8e1c0a585c464d0123",
    "upstream/dsact/training/trainer.py": "5070bc8ff222596b40ec1f99365ef5f3cb04b51bb594b34a6fae981599fe8e61",
    "upstream/dsact/training/off_sampler.py": "aaab75dc796ecdbfbfc324e16d1905ebba2dd6bc3f779caf42e70fa9ee553ad3",
    "upstream/redq/LICENSE": "58e71a4694af7cc9c908b3456e12baddd4cda15f185523975a42361ab2ff8a49",
    "upstream/redq/README.md": "988e6154dde02b33d9d503665646654c5d105f98e51b3c62fb5b11fd53ff23a9",
    "upstream/redq/experiments/train_redq_sac.py": "7ab78bed53b02ae343884771937d3ea9b4ee9f2144a9a11022d6fb754baae710",
    "upstream/redq/redq/algos/core.py": "cb2ff8dd198a8531d06048bd26872f2606da16c53135b3609ca9d7b22a92dc35",
    "upstream/redq/redq/algos/redq_sac.py": "0a113f8910e12fc8a2adcbb7b7d8b53882db43fa9bace8cc85583d897f31ed58",
}


def validate_upstream(upstream):
    if any(upstream.get(relative) != expected for relative, expected in PINNED_UPSTREAM.items()):
        raise ValueError("Both complete, pinned algorithm source references are required")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def clean(value):
    import numpy as np
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not __import__("math").isfinite(value):
        return None
    return value


def write(path, value, exclusive=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(clean(value), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    else:
        temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        temporary.write_text(content, encoding="utf-8"); temporary.replace(path)


def case_id(group, seed, window, scenario):
    return f"{group}__seed{seed}__{window}__{scenario}"


def digest(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def model_set_digest(root, p):
    return digest({f"{g}/seed{s}": sha(model_dir(root, g, s) / "manifest.json")
                   for g in p["groups"] for s in p["seeds"]})


def training_gate(root, p):
    root = Path(root)
    audit = read(root / "independent_training_audit.json")
    if (not audit["passed"] or audit["protocol_sha256"] != sha(root / "protocol.json")
            or audit["fit_complete_sha256"] != sha(root / "fit_complete.json")
            or audit["model_set_sha256"] != model_set_digest(root, p)):
        raise ValueError("This exact frozen model set requires its independent training audit")
    return audit


def annual_gate(root, p):
    training_gate(root, p)
    root = Path(root); audit = read(root / "independent_validation_audit.json")
    if (not audit["passed"] or audit["protocol_sha256"] != sha(root / "protocol.json")
            or audit["validation_summary_sha256"] != sha(root / "validation_summary.json")
            or audit["training_audit_sha256"] != sha(root / "independent_training_audit.json")
            or audit["model_set_sha256"] != model_set_digest(root, p)):
        raise ValueError("Annual execution requires the audited validation summary and unchanged model set")
    return audit


def model_dir(root, group, seed):
    return Path(root) / "models" / group / f"seed{seed}"


def threads():
    import torch
    torch.set_num_threads(1)
    # A worker executes exactly once, so this never runs after a prior task.
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def affinity(cpus=None):
    available = sorted(os.sched_getaffinity(0))
    chosen = available[:77] if cpus is None else sorted(cpus)
    if not chosen or len(chosen) > 77 or not set(chosen) <= set(available):
        raise ValueError("Invalid research CPU affinity")
    os.sched_setaffinity(0, chosen)
    return chosen


def adapter(group):
    return importlib.import_module(MODULES[group])


def network_capacity(model):
    """Actual stored network capacity; targets/checkpoints are named explicitly."""
    import torch
    objects = {"model": model}
    if hasattr(model, "agent"):
        objects["agent"] = model.agent
    seen, named = {}, {}
    for prefix, obj in objects.items():
        for name, value in vars(obj).items():
            if isinstance(value, torch.nn.Module):
                parameters = list(value.parameters())
                named[prefix + "." + name] = sum(p.numel() for p in parameters)
                for p in parameters:
                    seen[id(p)] = p.numel()
    return {"named_network_parameters": named,
            "unique_network_parameters_including_targets_and_snapshots": sum(seen.values()),
            "scope": "Actual stored nn.Module parameters; named aliases may overlap; targets/checkpoints included explicitly"}


def replay_worker_limit(requested, available_bytes, training_peak_rss):
    """Limit simultaneous interpreters by measured memory, keeping CPU affinity."""
    if requested < 1 or available_bytes <= 0 or training_peak_rss <= 0:
        raise ValueError("Measured positive memory and worker limits are required")
    per_worker = int(training_peak_rss * 1.25) + 256 * 1024 ** 2
    reserve = max(8 * 1024 ** 3, int(available_bytes * .08))
    limit = min(requested, 77, max(0, (available_bytes - reserve) // per_worker))
    if limit < 1:
        raise RuntimeError("Insufficient available memory for audited CPU replay; preserve all trained models")
    return {"selected_workers": limit, "requested_workers_upper_bound": requested,
            "available_memory_bytes": available_bytes, "reserved_memory_bytes": reserve,
            "maximum_training_peak_rss_bytes": training_peak_rss,
            "estimated_worker_bytes": per_worker, "learning_or_account_rules_changed": False}


def process_gpu_memory_mib():
    rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True)
    own = []
    for line in rows.splitlines():
        values = line.split(",")
        if values[0].strip() == str(os.getpid()):
            try:
                own.append(float(values[1].strip()))
            except ValueError:
                return None
    return max(own) if own else None


def checkpoint_arg(folder, group):
    return Path(folder) / "checkpoint.pt"


def checkpoint_files(folder, group):
    path = checkpoint_arg(folder, group)
    paths = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    return {p.relative_to(folder).as_posix(): sha(p) for p in paths}


def prepare(root, parent, dataset, probe_plan, *, smoke=False, gpu_workers=8, probe_root=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from sac_runtime import modsac_usdt_experiment as old
    root, parent = Path(root).resolve(), Path(parent).resolve()
    if root == parent or root.is_relative_to(parent):
        raise ValueError("Preserve the prior immutable study")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "protocol.json").exists():
        raise FileExistsError("Never overwrite a frozen study protocol")
    if sha(dataset) != DATA_SHA:
        raise ValueError("Use exactly the original preserved training data")
    prior = read(parent / "protocol.json")
    data = old.load_usdt(dataset); env = old.make_train_env(data)
    eligible_digest = old.canonical_hash([str(x) for x in env._eligible_starts])
    if eligible_digest != prior["eligible_dates_sha256"]:
        raise ValueError("Training eligible calendar changed")
    recipes = {g: deepcopy(adapter(g).RECIPE) for g in GROUPS}
    technical_probe = None
    if not smoke:
        if probe_root is None:
            raise ValueError("A formally audited unique technical probe is required")
        probe_root = Path(probe_root).resolve()
        previous = read(probe_root / "protocol.json")
        audit = read(probe_root / "independent_probe_audit.json")
        if (not audit["passed"] or audit["protocol_sha256"] != sha(probe_root / "protocol.json")
                or previous["role"] != "diagnostic_unique_probe" or previous["recipes"] != recipes
                or previous["probe_plan_sha256"] != sha(probe_plan)):
            raise ValueError("Technical probe does not bind these unchanged recipes and probe plan")
        technical_probe = {"directory": str(probe_root), "audit_sha256": sha(probe_root / "independent_probe_audit.json"),
                           "protocol_sha256": sha(probe_root / "protocol.json")}
    sources = set(old.SOURCE_FILES) | {"sac_runtime/distributional_rl_study.py", "scripts/run_eth_distributional_rl_study.py",
        "sac_runtime/distributional_rl_study_audit.py", "test/test_distributional_rl_study_audit.py",
        "scripts/run_eth_distributional_rl_pipeline.py", "test/test_distributional_rl_pipeline.py", "test/test_distributional_rl_study_resources.py"}
    sources |= {MODULES[g].replace(".", "/") + ".py" for g in GROUPS}
    sources |= {"test/test_dsact_study_model.py", "test/test_redq_study_model.py"}
    for relative in sorted(sources):
        if not (ROOT / relative).is_file():
            raise FileNotFoundError(relative)
    models = {}
    seeds = [0] if smoke else list(range(30))
    for seed in seeds:
        folder = parent / "models/sac" / f"seed{seed}"
        manifest = read(folder / "manifest.json")
        if sha(folder / manifest["model_file"]) != manifest["model_sha256"]:
            raise ValueError("Original SAC checkpoint changed")
        models[str(seed)] = {"directory": str(folder), "model_sha256": manifest["model_sha256"],
                             "manifest_sha256": sha(folder / "manifest.json"),
                             "record_sha256": sha(folder / "record.json")}
    baseline_cases = []
    for seed in seeds:
        if smoke:
            continue
        for window in ("validation", "evaluation"):
            for cost in COSTS:
                run_id = case_id("sac", seed, window, cost)
                case = parent / "accounts" / run_id
                baseline_cases.append({"run_id": run_id, "seed": seed, "window": window, "scenario": cost,
                    "directory": str(case), "summary_sha256": sha(case / "summary.json")})
    vendor_files = {}
    upstream = {p.relative_to(root).as_posix(): sha(p) for p in (root / "upstream").rglob("*")
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    validate_upstream(upstream)
    # The executable package itself is a new, task-owned source tree.
    frozen = root / "frozen_source"
    frozen.mkdir(exist_ok=False)
    for relative in sorted(sources):
        dest = frozen / relative; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, dest)
    for name in ("sac_runtime", "scripts"):
        (frozen / name / "__init__.py").write_text("", encoding="utf-8")
    source_hashes = {n: sha(frozen / n) for n in sorted(sources)}
    source_hashes.update({f"{n}/__init__.py": sha(frozen / n / "__init__.py") for n in ("sac_runtime", "scripts")})
    if technical_probe is not None and source_hashes != previous["source_sha256"]:
        raise ValueError("Execution source differs from the independently audited technical probe")
    if sha(prior["portable_market"]["path"]) != prior["portable_market"]["sha256"]:
        raise ValueError("Independent portable market evidence changed")
    protocol = {"schema": "ethusdt-dsact-redq-fixed-recipes-v1", "prepared_at_utc": now(),
        "role": "diagnostic_unique_probe" if smoke else "formal30seed_fixed_recipe_comparison",
        "seeds": seeds, "groups": ["sac", *GROUPS], "new_groups": list(GROUPS),
        "steps": 1024 if smoke else 32768, "episode_days": 32,
        "train": TRAIN, "validation": VALIDATION, "evaluation": YEAR,
        "recipes": recipes, "symbol": "ETHUSDT", "capital": 10000., "costs": COSTS,
        "training_costs": COSTS["base"], "protective_stop": False, "filters_enabled": False,
        "feature_dim": 13, "action_dim": 1, "max_target_coin_weight": .95, "cash_floor": .05,
        "rebalance_band": .025, "drawdown_penalty": .25, "sell_hour_utc": 0, "buy_hour_utc": 1,
        "feature_policy": "Original fixed13 causal features; no extra fitted market normalization",
        "parameter_search": False, "checkpoint_selection": "Final model after exact32768 environment steps for every seed; no checkpoint or seed selection",
        "seed_selection": False, "validation_gate": "Numerical, source, cash-ledger and isolation audit only; no performance cutoff or parameter changes",
        "annual_gate": "All seeds retained; fixed recipes/final checkpoints; independent validation audit before annual execution",
        "test_year_already_observed": True, "fresh_holdout": False,
        "dataset": {"path": str(Path(dataset).resolve()), "sha256": DATA_SHA,
            "manifest_sha256": sha(Path(dataset).parent / "manifest.json")},
        "training_window_quality": env.training_window_metadata,
        "eligible_dates_sha256": eligible_digest,
        "portable_market": {**prior["portable_market"], "source_dataset_sha256": DATA_SHA},
        "technical_probe": technical_probe,
        "parent": {"directory": str(parent), "protocol_sha256": sha(parent / "protocol.json"),
            "summary_sha256": sha(parent / "summary.json"), "final_audit_sha256": sha(parent / "independent_final_audit.json")},
        "original_sac_models": models, "baseline_cases": baseline_cases,
        "annual_performance_values_read_during_preparation": False,
        "source_directory": str(frozen), "source_sha256": source_hashes, "vendor_sha256": vendor_files,
        "upstream_sha256": upstream,
        "probe_plan_sha256": sha(probe_plan), "numeric_gates": {"native32_target_abs": 2e-5, "math64_abs": 2e-12},
        "resource_policy": {"cpus": affinity(), "cpu_pool_limit": 77, "threads_per_worker": 1,
            "gpu_workers_per_device_initial": gpu_workers, "balanced_devices": True,
            "fresh_interpreter_per_training_and_replay_job": True, "no_unrelated_process_interruptions": True},
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "numpy", "pandas", "gymnasium", "stable-baselines3")},
        "python": sys.version, "private_requests": 0, "real_orders": 0, "production_changes": False}
    write(root / "protocol.json", protocol, True)
    write(root / "protocol_receipt.json", {"at": now(), "sha256": sha(root / "protocol.json")}, True)
    return protocol


def verify(root, *, dataset=False):
    root = Path(root); p = read(root / "protocol.json")
    expected_entry = Path(p["source_directory"]) / "sac_runtime/distributional_rl_study.py"
    if Path(__file__).resolve() != expected_entry.resolve():
        raise ValueError("Execute this study only from its actual frozen source tree")
    if sha(root / "protocol.json") != read(root / "protocol_receipt.json")["sha256"]:
        raise ValueError("Frozen protocol changed")
    for relative, digest in p["source_sha256"].items():
        if sha(Path(p["source_directory"]) / relative) != digest:
            raise ValueError("Frozen execution source changed: " + relative)
    for relative, digest in p["vendor_sha256"].items():
        if sha(root / relative) != digest:
            raise ValueError("Frozen vendor changed")
    if dataset and sha(p["dataset"]["path"]) != p["dataset"]["sha256"]:
        raise ValueError("Frozen data changed")
    if p["technical_probe"] is not None:
        probe = p["technical_probe"]
        if (sha(Path(probe["directory"]) / "independent_probe_audit.json") != probe["audit_sha256"]
                or sha(Path(probe["directory"]) / "protocol.json") != probe["protocol_sha256"]):
            raise ValueError("Technical probe evidence changed")
    return p


def load_new(root, group, seed, device="cpu"):
    p = verify(root); module = adapter(group); path = checkpoint_arg(model_dir(root, group, seed), group)
    return module.load_model(path, device=device)


def numeric_registration(module, model, restored, observations, gates):
    import numpy as np
    digest = module.parameter_digest(model)
    cpu = module.create_inference(restored, device="cpu")
    gpu = module.create_inference(model, device="cuda:0")
    obs = np.asarray(observations, dtype=np.float32)
    # Single-observation API is the common trading API across both new sources.
    native = np.stack([np.asarray(model.predict(row, deterministic=True)[0], dtype=np.float32).reshape(1) for row in obs])
    cpu64 = np.stack([np.asarray(cpu.raw_actions(row), dtype=np.float64).reshape(1) for row in obs])
    gpu64 = np.stack([np.asarray(gpu.raw_actions(row), dtype=np.float64).reshape(1) for row in obs])
    api = np.stack([np.asarray(cpu.predict(row, deterministic=True)[0], dtype=np.float32).reshape(1) for row in obs])
    if not all(np.isfinite(x).all() for x in (native, cpu64, gpu64, api)):
        raise FloatingPointError("Nonfinite policy action")
    target = lambda x: .95 * np.clip(x, 0., 1.)
    math_error = float(np.max(np.abs(cpu64 - gpu64)))
    target_error = float(np.max(np.abs(target(native.astype(float)) - target(api.astype(float)))))
    source_unchanged = module.parameter_digest(model) == digest and module.parameter_digest(restored) == digest
    result = {"passed": source_unchanged and math_error <= gates["math64_abs"] and target_error <= gates["native32_target_abs"],
        "observations": len(obs), "source_unchanged": source_unchanged, "cpu64_gpu64_max_abs": math_error,
        "native32_vs_cpu64_target_max_abs": target_error, "gates": gates,
        "scope": "Saved initial-account and actual training observations; no global or future equivalence claim"}
    return result, {"observations": obs, "native_gpu32": native, "canonical_cpu64": cpu64,
                    "canonical_gpu64": gpu64, "canonical_cpu_api32": api}


def train_one(task):
    os.environ["CUDA_VISIBLE_DEVICES"] = task["gpu"]
    import numpy as np
    import torch
    from sac_runtime import modsac_usdt_experiment as old
    root = Path(task["root"]); p = verify(root, dataset=True); affinity(p["resource_policy"]["cpus"]); threads()
    group, seed = task["group"], task["seed"]; module = adapter(group)
    folder = model_dir(root, group, seed); folder.mkdir(parents=True, exist_ok=False)
    started, clock = now(), time.monotonic()
    try:
        env = old.make_train_env(old.load_usdt(p["dataset"]["path"]))
        config = None
        model = module.create_model(env, seed, device="cuda:0", config=config)
        if clean(model.config) != clean(module.PARAMETERS):
            raise AssertionError("Actual learner configuration differs from the fixed shared recipe")
        device = old.device_evidence(task["gpu"])
        record = module.train_model(model, env, p["steps"], seed, progress_path=folder / "progress.json")
        history = record["training_episodes"]
        expected = read(Path(p["original_sac_models"][str(seed)]["directory"]) / "record.json")["training_episodes"]
        calendar = lambda rows: [(e["start"], e["end_exclusive"]) for e in rows if e["completed_steps"] == 32]
        if calendar(history) != calendar(expected)[:p["steps"] // 32]:
            raise AssertionError("Training episode calendar differs from original same-seed SAC")
        counters = module.actual_counters(model)
        if int(counters["environment_steps"]) != p["steps"]:
            raise AssertionError("Actual environment-step budget differs")
        expected_updates = (p["steps"] - 512) * (20 if group == "redq" else 1)
        if counters["gradient_update_rounds"] != expected_updates:
            raise AssertionError("Actual algorithm-specific gradient budget differs")
        capacity = network_capacity(model)
        path = checkpoint_arg(folder, group)
        module.save_model(model, path, include_replay=True)
        write(folder / "training_record.json", record, True)
        restored = load_new(root, group, seed)
        if module.parameter_digest(restored) != module.parameter_digest(model):
            raise AssertionError("Full checkpoint reload changed model parameters")
        completed = [e for e in history if e["completed_steps"] == 32]
        indices = np.linspace(0, len(completed) - 1, min(65, len(completed)), dtype=int)
        import pandas as pd
        probes = np.stack([np.r_[env._features[pd.Timestamp(completed[i]["start"])], 0., 1., 0.] for i in indices]).astype(np.float32)
        actual_observations = np.asarray(record["parity_observations"], dtype=np.float32)
        if actual_observations.ndim != 2 or actual_observations.shape[1] != 13 or not np.isfinite(actual_observations).all():
            raise ValueError("Finite actual training observations are required for inference certification")
        actual_indices = np.linspace(0, len(actual_observations) - 1, min(65, len(actual_observations)), dtype=int)
        probes = np.concatenate([probes, actual_observations[actual_indices]])
        parity, arrays = numeric_registration(module, model, restored, probes, p["numeric_gates"])
        parity.update({"initial_account_observations": len(indices),
                       "actual_training_observations": len(actual_indices),
                       "initial_completed_episode_indices": indices.tolist(),
                       "actual_training_probe_indices": actual_indices.tolist()})
        arrays.update({"initial_completed_episode_indices": indices,
                       "actual_training_probe_indices": actual_indices})
        np.savez_compressed(folder / "action_parity.npz", **arrays)
        write(folder / "numeric_registration.json", parity, True)
        if not parity["passed"]:
            raise AssertionError("Predeclared policy transfer gate failed; no automatic tolerance changes")
        manifest = {"group": group, "seed": seed, "trained_symbol": "ETHUSDT", "capital": 10000.,
            "checkpoint_argument": str(path.relative_to(folder)), "checkpoint_files_sha256": checkpoint_files(folder, group),
            "parameter_digest": module.parameter_digest(model), "recipe": p["recipes"][group],
            "actual_parameters": clean(model.config),
            "actual_network_capacity": capacity,
            "steps": p["steps"], "training": TRAIN, "protocol_sha256": sha(root / "protocol.json"),
            "full_training_state_saved": True, "new_training": True, "private_requests": 0, "real_orders": 0}
        write(folder / "manifest.json", manifest, True)
        write(folder / "execution.json", {"started_at": started, "completed_at": now(),
            "elapsed_seconds": time.monotonic() - clock, "pid": os.getpid(), "device": device,
            "affinity": sorted(os.sched_getaffinity(0)), "torch_threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            "current_process_gpu_memory_mib": process_gpu_memory_mib(),
            "peak_rss_bytes": __import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss * 1024,
            "maximum_input_hour": str(env._frames["close"].index[-1]), "counters": counters,
            "model_manifest_sha256": sha(folder / "manifest.json"), "parameter_digest": manifest["parameter_digest"]}, True)
        write(folder / "complete.json", {"passed": True, "at": now(), "manifest_sha256": sha(folder / "manifest.json")}, True)
    except Exception as error:
        write(folder / "failed.json", {"at": now(), "error_type": type(error).__name__, "error": str(error)[:2000]}, True)
        raise


def evaluate_one(task):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # Match the target environment's NumPy/BLAS initialization order used in training.
    import numpy as np
    import torch
    from sac_runtime import modsac_usdt_experiment as old
    from scripts.single_pair_rl_env import SinglePairEnv
    from scripts.crypto_rl_reporting import result_fingerprints, save_result, summarize
    root = Path(task["root"]); p = verify(root, dataset=True); affinity(p["resource_policy"]["cpus"]); threads()
    if task["window"] not in ("validation", "evaluation"):
        raise ValueError("Explicit audited evaluation window required")
    training_gate(root, p)
    if task["window"] == "evaluation":
        annual_gate(root, p)
    group, seed = task["group"], task["seed"]; module = adapter(group)
    folder = model_dir(root, group, seed); manifest = read(folder / "manifest.json")
    if checkpoint_files(folder, group) != manifest["checkpoint_files_sha256"]:
        raise ValueError("Training checkpoint bytes changed")
    native = load_new(root, group, seed); before = deepcopy(module.actual_counters(native))
    if clean(native.config) != manifest["actual_parameters"]:
        raise ValueError("Loaded checkpoint configuration differs from its certified parameters")
    policy = module.create_inference(native, device="cpu")
    bounds = p[task["window"]]; data = old.crop(old.load_usdt(p["dataset"]["path"]), bounds[1])
    def replay():
        env = SinglePairEnv(data, "ETHUSDT", *bounds, costs=COSTS[task["scenario"]], capital=10000., training=False, episode_days=32)
        obs, _ = env.reset(seed=seed); actions = []
        while not env._done:
            action = policy.predict(obs, deterministic=True)[0]
            actions.append({"date": env.current_date.isoformat(), "observation": obs.tolist(),
                            "action": action.tolist(), "target_weights": env.action_to_weights(action).tolist()})
            obs, _, _, _, _ = env.step(action)
        return env.get_result(), actions
    result, actions = replay(); repeat, again = replay(); fingerprints = result_fingerprints(result)
    if fingerprints != result_fingerprints(repeat) or actions != again:
        raise AssertionError("Repeated frozen-checkpoint financial replay differs")
    if before != module.actual_counters(native) or module.parameter_digest(native) != manifest["parameter_digest"] or torch.cuda.is_initialized():
        raise AssertionError("CPU evaluation changed training state or initialized CUDA")
    run_id = case_id(group, seed, task["window"], task["scenario"])
    case = root / "accounts" / run_id; case.mkdir(parents=True, exist_ok=False)
    result["metadata"].update(group=group, trained_symbol="ETHUSDT", evaluation_symbol="ETHUSDT",
        protective_stop=False, training_performed=False, filters_enabled=False,
        model_manifest_sha256=sha(folder / "manifest.json"), inference_contract="Canonical FP64 mathematical actor; original FP32 observation/action API")
    save_result(case, result)
    import pandas as pd
    row, _, _ = summarize(result, run_id=run_id, strategy=group, seed=seed, scenario=task["scenario"],
        split=task["window"], start=pd.Timestamp(bounds[0]), end=pd.Timestamp(bounds[1]), capital=10000., **COSTS[task["scenario"]])
    row.update(group=group, window_id=task["window"], source_reused=False,
               model_manifest_sha256=sha(folder / "manifest.json"), protective_stop=False)
    write(case / "actions.json", actions, True); write(case / "summary.json", row, True)
    write(case / "execution.json", {"passed": True, "at": now(), "pid": os.getpid(),
        "affinity": sorted(os.sched_getaffinity(0)), "repeated_equal": True,
        "result_fingerprints": fingerprints, "counters_before": before, "counters_after": module.actual_counters(native),
        "model_manifest_sha256": sha(folder / "manifest.json"), "protocol_sha256": sha(root / "protocol.json"),
        "private_requests": 0, "real_orders": 0}, True)
    return row


def spawn_task(root, phase, task, task_name):
    root = Path(root); p = verify(root); path = root / "tasks" / (task_name + ".json")
    write(path, task, True)
    log = root / "logs" / (task_name + ".log"); log.parent.mkdir(exist_ok=True)
    env = {**os.environ, "PYTHONPATH": p["source_directory"], "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    with log.open("x", encoding="utf-8") as stream:
        proc = subprocess.Popen([sys.executable, "-m", "sac_runtime.distributional_rl_study", phase, "--task", str(path)],
            cwd=p["source_directory"], env=env, stdout=stream, stderr=subprocess.STDOUT)
        code = proc.wait()
    if code:
        raise RuntimeError(f"{task_name} exited{code}; preserve its log and partial state")
    return task_name


def reuse(root):
    root = Path(root); p = verify(root); parent = Path(p["parent"]["directory"])
    source_hashes = {}
    for seed in p["seeds"]:
        src = Path(p["original_sac_models"][str(seed)]["directory"])
        original = p["original_sac_models"][str(seed)]
        manifest = read(src / "manifest.json")
        if (sha(src / "manifest.json") != original["manifest_sha256"]
                or sha(src / manifest["model_file"]) != original["model_sha256"]
                or sha(src / "record.json") != original["record_sha256"]):
            raise ValueError("Original SAC source changed between preparation and import")
        target = model_dir(root, "sac", seed); target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, target)
        for f in src.rglob("*"):
            if f.is_file():
                relative = f.relative_to(src)
                if sha(target / relative) != sha(f):
                    raise AssertionError("Baseline copy changed source bytes")
                source_hashes[str(f)] = sha(f)
    copied_cases = [] if p["role"] == "diagnostic_unique_probe" else p["baseline_cases"]
    for row in copied_cases:
        src = Path(row["directory"])
        if sha(src / "summary.json") != row["summary_sha256"]:
            raise ValueError("Original baseline summary changed")
        shutil.copytree(src, root / "accounts" / row["run_id"])
        for f in src.rglob("*"):
            if f.is_file():
                if sha(root / "accounts" / row["run_id"] / f.relative_to(src)) != sha(f):
                    raise AssertionError("Baseline account copy changed source bytes")
                source_hashes[str(f)] = sha(f)
    write(root / "baseline_reuse.json", {"passed": True, "at": now(), "models": len(p["seeds"]),
        "accounts": len(copied_cases), "source_files_sha256": source_hashes,
        "protocol_sha256": sha(root / "protocol.json"), "new_training": False}, True)


def fit(root, gpu_workers=None):
    root = Path(root); p = verify(root); affinity(p["resource_policy"]["cpus"])
    if p["role"] != "diagnostic_unique_probe" and p["technical_probe"] is None:
        raise ValueError("Formal training cannot bypass the independent technical probe")
    query = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True)
    devices = [line.strip() for line in query.splitlines() if line.strip()]
    if len(devices) != 2:
        raise ValueError("This resource contract requires two verified V100 GPUs")
    jobs = {gpu: [] for gpu in devices}
    for i, seed in enumerate(p["seeds"]):
        for j, group in enumerate(GROUPS):
            gpu = devices[(i + j) % 2]
            jobs[gpu].append({"root": str(root), "group": group, "seed": seed, "gpu": gpu})
    workers = gpu_workers or p["resource_policy"]["gpu_workers_per_device_initial"]
    write(root / "fit_launch.json", {"at": now(), "pid": os.getpid(), "devices": devices,
        "workers_per_device": workers, "affinity": sorted(os.sched_getaffinity(0)),
        "jobs_per_device": {gpu: len(items) for gpu, items in jobs.items()}, "models": len(p["seeds"]) * len(GROUPS)}, True)
    def run_device(gpu):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(spawn_task, root, "train-worker", task,
                        f"fit_{task['group']}_seed{task['seed']}") for task in jobs[gpu]]
            for future in as_completed(futures):
                future.result()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(run_device, gpu) for gpu in devices]
        for future in as_completed(results):
            future.result()
    write(root / "fit_complete.json", {"passed": True, "at": now(), "models": len(p["seeds"]) * len(GROUPS),
        "model_set_sha256": model_set_digest(root, p),
        "protocol_sha256": sha(root / "protocol.json")}, True)


def evaluate(root, window, workers=77):
    root = Path(root); p = verify(root)
    if window not in ("validation", "evaluation"):
        raise ValueError("Explicit validation or annual window required")
    if not read(root / "fit_complete.json")["passed"]:
        raise ValueError("All fixed-seed training must finish")
    training_gate(root, p)
    if window == "evaluation":
        annual_gate(root, p)
    tasks = [{"root": str(root), "group": group, "seed": seed, "window": window, "scenario": cost}
             for group in GROUPS for seed in p["seeds"] for cost in COSTS]
    memory = {line.split(":")[0]: int(line.split()[1]) * 1024
              for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")}
    peak_rss = max(read(model_dir(root, group, seed) / "execution.json")["peak_rss_bytes"]
                   for group in GROUPS for seed in p["seeds"])
    resource_plan = replay_worker_limit(workers, memory["MemAvailable"], peak_rss)
    resource_plan.update(at_utc=now(), protocol_sha256=sha(root / "protocol.json"),
                         affinity=p["resource_policy"]["cpus"], window=window,
                         training_audit_sha256=sha(root / "independent_training_audit.json"),
                         training_execution_sha256={f"{g}/seed{s}": sha(model_dir(root, g, s) / "execution.json")
                                                    for g in GROUPS for s in p["seeds"]})
    write(root / (window + "_resource_plan.json"), resource_plan, True)
    # One interpreter per case avoids cross-job thread/device/cache state.
    with ThreadPoolExecutor(max_workers=resource_plan["selected_workers"]) as pool:
        futures = [pool.submit(spawn_task, root, "eval-worker", task,
                    f"{window}_{task['group']}_seed{task['seed']}_{task['scenario']}") for task in tasks]
        for future in as_completed(futures):
            future.result()
    rows = [read(root / "accounts" / case_id(t["group"], t["seed"], window, t["scenario"]) / "summary.json") for t in tasks]
    for original in p["baseline_cases"]:
        if original["window"] == window:
            row = read(root / "accounts" / original["run_id"] / "summary.json")
            row.update(group="sac", window_id=window, source_reused=True)
            rows.append(row)
    write(root / (window + "_summary.json"), sorted(rows, key=lambda r: r["run_id"]), True)
    write(root / (window + "_complete.json"), {"passed": True, "at": now(), "new_accounts": len(tasks),
        "reused_accounts": len(p["seeds"]) * 2, "accounts": len(rows),
        "summary_sha256": sha(root / (window + "_summary.json")), "protocol_sha256": sha(root / "protocol.json")}, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "reuse", "fit", "validation", "evaluation", "train-worker", "eval-worker"])
    parser.add_argument("--root", type=Path); parser.add_argument("--parent", type=Path)
    parser.add_argument("--dataset", type=Path); parser.add_argument("--probe-plan", type=Path)
    parser.add_argument("--probe-root", type=Path)
    parser.add_argument("--task", type=Path); parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gpu-workers", type=int, default=8); parser.add_argument("--workers", type=int, default=77)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.root, args.parent, args.dataset, args.probe_plan, smoke=args.smoke,
                gpu_workers=args.gpu_workers, probe_root=args.probe_root)
    elif args.phase == "reuse": reuse(args.root)
    elif args.phase == "fit": fit(args.root, args.gpu_workers)
    elif args.phase in ("validation", "evaluation"): evaluate(args.root, args.phase, args.workers)
    elif args.phase == "train-worker": train_one(read(args.task))
    elif args.phase == "eval-worker": evaluate_one(read(args.task))


if __name__ == "__main__":
    main()
