"""Fixed ETHUSDT10000 ModSAC replication with immutable original SAC controls.

The repaired learner is privately loaded from its frozen source. Only its
FDUSD-specific environment identity guard is replaced; no learning code changes.
Every CUDA job is a fresh interpreter. No private exchange request is available.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import csv
import gzip
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import pandas as pd

from sac_runtime.data import load as load_fdusd, now, sha
from sac_runtime.research import FdusdSACEnv
from scripts.single_pair_rl_env import SinglePairEnv
from scripts.crypto_rl_reporting import clean_json, result_fingerprints, save_result, summarize

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(30))
TRAIN = ["2020-01-01T00:00:00Z", "2025-01-01T00:00:00Z"]
VALIDATION = [TRAIN[1], "2025-10-23T00:00:00Z"]
YEAR = [VALIDATION[1], "2026-10-23T00:00:00Z"]
COSTS = {"base": {"fee": .001, "slippage": .0002}, "stress": {"fee": .002, "slippage": .0005}}
PARAMETERS = dict(learning_rate=.0003, gamma=.995, net_dims=[128, 128], batch_size=128,
                  buffer_size=100000, learning_starts=512, tau=.005, critic_tau=.995)
USDT_DATA_SHA = "415d74119995d2814d7cd900e01373ae059715e3b471748cebf744eb4c4ee705"
FROZEN_MODEL_SHA = "0b8439e9cbfbd18330a13a769033b9bcf4e56416955aeb63ced861221c60f62a"
SOURCE_FILES = (
    "sac_runtime/modsac_usdt_experiment.py", "scripts/run_eth_usdt_modsac_comparison.py",
    "sac_runtime/modsac_usdt_audit.py", "sac_runtime/modsac_model.py", "sac_runtime/modsac_inference_v2.py",
    "sac_runtime/data.py", "sac_runtime/research.py", "scripts/single_pair_rl_env.py",
    "scripts/btceth_rl_env.py", "scripts/crypto_rl_portfolio_env.py", "scripts/crypto_rl_reporting.py",
    "scripts/crypto_rl_data.py", "scripts/backtest_btceth_rl.py", "scripts/single_pair_rl_models.py",
    "sac_runtime/modsac_audit.py", "sac_runtime/modsac_revision_audit.py",
    "scripts/backtest_single_pair_rl.py", "scripts/audit_single_pair_rl.py",
    "scripts/btceth_rl_td3.py", "scripts/btceth_rl_droq.py",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value, *, exclusive=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(clean_json(value), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8", newline="\n") as stream: stream.write(text)
    else:
        tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(text, encoding="utf-8"); tmp.replace(path)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(clean_json(value), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def plan(smoke=False):
    return {"schema": "ethusdt10000-modsac-frozen-original-sac-v1", "symbol": "ETHUSDT",
        "role": "diagnostic_smoke" if smoke else "fixed_recipe_comparison", "seeds": [3] if smoke else list(SEEDS),
        "new_training_models": 1 if smoke else 30, "reused_original_sac_models": 1 if smoke else 30,
        "train": TRAIN, "validation": VALIDATION, "evaluation": YEAR,
        "steps": 1024 if smoke else 32768, "episode_days": 32, "parameters": deepcopy(PARAMETERS),
        "shared_learning_schedule": {"warmup_transitions": 512, "critic_updates_per_subsequent_transition": 1,
            "gradient_steps": 1, "train_freq": "one environment step", "gradient_update_budget": 512 if smoke else 32256},
        "primary": {"market": "ethusdt10000", "symbol": "ETHUSDT", "capital": 10000., "filters": False},
        "secondary": {"market": "ethfdusd200_transfer", "symbol": "ETHFDUSD", "capital": 200., "filters": True},
        "costs": deepcopy(COSTS), "training_costs": deepcopy(COSTS["base"]),
        "cash_floor": .05, "max_asset_weight": .95, "rebalance_band": .025, "drawdown_penalty": .25,
        "feature_dim": 13, "action_dim": 1, "feature_normalization": "Original fixed scales and clip[-10,10]; no fitted normalization",
        "protective_stop": False, "parameter_search": False, "seed_selection": False,
        "no_train_validation_merge": True, "test_year_already_observed": True, "fresh_holdout": False,
        "identity_adapter": "Private copy of frozen ModSAC module; replace only _identity with strict native SinglePairEnv ETHUSDT10000 guard. Never disguise FDUSD identity.",
        "implementation_difference": "Shared learning parameters match original SAC; ModSAC retains8 shared Q/GELU ActorFixSAC/entropy target0/gradient clipping3/adaptive actor gate vs SB3 twinQ/ReLU/entropy target-1.",
        "target_entropy_user_choice": "Explicit user choice: preserve native ModSAC target_entropy0; original SAC remains-1. No -1 variant is trained.",
        "critic_ema_tau_source": "Previously repaired default.995 retained without new validation/year search",
        "private_requests": 0, "real_orders": 0, "production_deployment_authorized": False}


def crop(data, end):
    cutoff = pd.Timestamp(end)
    return {"assets": deepcopy(data["assets"]), **{k: v.loc[v.index < cutoff].copy()
        for k, v in data.items() if k.startswith("hourly_")}}


def _usdt_identity(env):
    expected = (type(env) is SinglePairEnv and env.symbol == "ETHUSDT" and env.SYMBOLS == ("ETHUSDT",)
        and env.observation_space.shape == (13,) and env.action_space.shape == (1,)
        and env.capital == 10000. and env.episode_days == 32 and env.training
        and env.cash_floor == .05 and env.max_asset_weight == .95 and env.rebalance_band == .025
        and env.drawdown_penalty == .25 and env.costs == COSTS["base"]
        and env.start == pd.Timestamp(TRAIN[0]) and env.end == pd.Timestamp(TRAIN[1])
        and not hasattr(env, "filters_enabled") and not getattr(env, "protective_stop", False))
    if not expected: raise ValueError("Exact original SinglePairEnv ETHUSDT10000 training contract required")
    return {"symbol": "ETHUSDT", "capital_quote": 10000., "observation_shape": [13], "action_shape": [1],
        "protective_stop": False, "filters_enabled": False, "training_start": str(env.start),
        "training_end": str(env.end), "costs": dict(env.costs)}


def native_module():
    path = ROOT / "sac_runtime/modsac_model.py"
    if sha(path) != FROZEN_MODEL_SHA: raise ValueError("Frozen learning source changed")
    name = "_ethusdt_modsac_identity_only_" + FROZEN_MODEL_SHA[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path); module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module; spec.loader.exec_module(module)
        module._identity = _usdt_identity
    return sys.modules[name]


def make_train_env(data):
    return SinglePairEnv(crop(data, TRAIN[1]), "ETHUSDT", *TRAIN, capital=10000., training=True,
        episode_days=32, cash_floor=.05, max_asset_weight=.95, rebalance_band=.025,
        drawdown_penalty=.25, costs=COSTS["base"], record_history=False)


def load_usdt(dataset):
    from scripts.backtest_btceth_rl import load_dataset
    dataset = Path(dataset)
    if sha(dataset) != USDT_DATA_SHA: raise ValueError("Only frozen original USDT training data allowed")
    return load_dataset(dataset)


def export_hourly(data, symbol, path, dataset_sha):
    path = Path(path)
    frame = pd.concat([data["hourly_" + k][symbol].rename(k) for k in ("open", "high", "low", "close", "volume")], axis=1)
    frame.index.name = "timestamp"
    with path.open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            zipped.write(frame.to_csv(float_format="%.17g", na_rep="").encode())
    return {"path": str(path), "sha256": sha(path), "rows": len(frame), "dataset_sha256": dataset_sha,
        "index_preserved_without_new_rows": True, "missing_values_preserved": True, "interpolation": False}


def prepare(output, dataset, fdusd_dataset, original, vendor, smoke=False):
    output, dataset, fdusd_dataset, original, vendor = map(lambda p: Path(p).resolve(),
        (output, dataset, fdusd_dataset, original, vendor))
    if output.exists() and (output / "protocol.json").exists(): return verify(output)
    for protected in (dataset.parent, fdusd_dataset, original, vendor):
        if output == protected or output.is_relative_to(protected): raise ValueError("Preserve original research/data")
    output.mkdir(parents=True, exist_ok=True)
    scientific = plan(smoke); data = load_usdt(dataset); fd_data, fm = load_fdusd(fdusd_dataset)
    old = read(original / "protocol.json")
    if (old["train"] != TRAIN or old["validation"] != VALIDATION or old["test"] != YEAR
            or old["capital_per_account"] != 10000. or old["costs"] != COSTS):
        raise ValueError("Original SAC comparison protocol differs")
    native = native_module(); upstream = native.verify_vendor(vendor); env = make_train_env(data)
    quality = env.training_window_metadata
    if (quality["eligible_windows"], quality["covered_training_days"]) != (1217, 1403):
        raise ValueError("Original eligible training calendar differs")
    frozen_sources = {name: sha(ROOT / name) for name in SOURCE_FILES}
    baseline = {}
    for seed in scientific["seeds"]:
        folder = original / f"training/ETHUSDT/sac/seed{seed}"
        baseline[str(seed)] = {"directory": str(folder), "model_sha256": sha(folder / "checkpoint/model.zip"),
            "manifest_sha256": sha(folder / "checkpoint/single_pair_model.json"), "record_sha256": sha(folder / "record.json")}
    write(output / "study_plan.json", scientific, exclusive=True)
    portable = export_hourly(data, "ETHUSDT", output / "hourly_ethusdt.csv.gz", USDT_DATA_SHA)
    portable_fd = export_hourly(fd_data, "ETHFDUSD", output / "hourly_ethfdusd.csv.gz", fm["dataset_sha256"])
    spec = {"prepared_at": now(), "study_uuid": str(uuid.uuid4()), "plan": scientific,
        "plan_sha256": sha(output / "study_plan.json"), "source_sha256": frozen_sources, "vendor": upstream,
        "dataset": {"path": str(dataset), "dataset_sha256": USDT_DATA_SHA,
            "manifest_sha256": sha(dataset.parent / "manifest.json")},
        "fdusd_dataset": {"directory": str(fdusd_dataset), "dataset_sha256": fm["dataset_sha256"],
            "manifest_sha256": sha(fdusd_dataset / "manifest.json")},
        "original_sac": {"directory": str(original), "protocol_sha256": sha(original / "protocol.json"),
            "models": baseline, "retrained": False, "original_replay_available": False},
        "training_window_quality": quality, "eligible_dates_sha256": canonical_hash([str(x) for x in env._eligible_starts]),
        "portable_usdt": portable, "portable_fdusd": portable_fd}
    write(output / "protocol.json", spec, exclusive=True)
    write(output / "protocol_receipt.json", {"protocol_sha256": sha(output / "protocol.json")}, exclusive=True)
    for name in SOURCE_FILES:
        dest = output / "frozen_source" / name; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / name, dest)
    return spec


def verify(output):
    output = Path(output); p = read(output / "protocol.json")
    if sha(output / "protocol.json") != read(output / "protocol_receipt.json")["protocol_sha256"]: raise ValueError("Protocol changed")
    if p["plan"] != plan(p["plan"]["role"] == "diagnostic_smoke") or p["plan_sha256"] != sha(output / "study_plan.json"):
        raise ValueError("Scientific plan changed")
    for name, digest in p["source_sha256"].items():
        if sha(ROOT / name) != digest: raise ValueError("Frozen executable source changed: " + name)
    d = Path(p["dataset"]["path"])
    if sha(d) != p["dataset"]["dataset_sha256"] or sha(d.parent / "manifest.json") != p["dataset"]["manifest_sha256"]: raise ValueError("USDT data changed")
    fd = Path(p["fdusd_dataset"]["directory"])
    if (sha(fd / "dataset.pkl.gz") != p["fdusd_dataset"]["dataset_sha256"]
            or sha(fd / "manifest.json") != p["fdusd_dataset"]["manifest_sha256"]): raise ValueError("FDUSD data changed")
    native_module().verify_vendor(p["vendor"]["directory"])
    if sha(p["portable_usdt"]["path"]) != p["portable_usdt"]["sha256"]: raise ValueError("Portable source changed")
    if sha(p["portable_fdusd"]["path"]) != p["portable_fdusd"]["sha256"]: raise ValueError("Portable FDUSD source changed")
    return p


def device_evidence(requested):
    import torch
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    rows = [[x.strip() for x in row] for row in csv.reader(io.StringIO(result.stdout)) if len(row) == 2]
    actual = sorted({gpu for pid, gpu in rows if pid == str(os.getpid())})
    torch_uuid = str(torch.cuda.get_device_properties(0).uuid)
    if actual != [requested] or torch.cuda.device_count() != 1 or torch_uuid.removeprefix("GPU-") != requested.removeprefix("GPU-"):
        raise ValueError("Fresh worker actual GPU differs from requested UUID")
    return {"at": now(), "pid": os.getpid(), "requested_gpu_uuid": requested, "actual_gpu_uuid": actual[0],
        "torch_device_uuid": torch_uuid, "fresh_interpreter_per_job": True}


def _baseline_probes(env, record):
    eps = [e for e in record["training"]["training_episode_history"] if e["completed_steps"] == 32]
    idx = np.linspace(0, len(eps) - 1, 65, dtype=int)
    # Each episode reset actually begins in cash. These are original training
    # initial observations, not fabricated future or post-test feature samples.
    return np.stack([np.r_[env._features[pd.Timestamp(eps[i]["start"])], 0., 1., 0.] for i in idx]).astype(np.float32)


def run_worker(task):
    os.environ["CUDA_VISIBLE_DEVICES"] = task["gpu"]
    import torch
    from sac_runtime.modsac_inference_v2 import validate_parity
    from stable_baselines3 import SAC
    torch.set_num_threads(1)
    output = Path(task["output"]); p = verify(output); algorithm = task["algorithm"]; seed = task["seed"]
    folder = output / "models" / algorithm / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=False); started = now(); clock = time.perf_counter()
    try:
        data = load_usdt(p["dataset"]["path"]); env = make_train_env(data); mod = native_module()
        if algorithm == "modsac":
            model = mod.create_model(env, seed, vendor=p["vendor"]["directory"], device="cuda:0",
                parameters=PARAMETERS, trace_path=folder / "update_trace.jsonl.gz")
            model.experiment_identity = {"protocol_sha256": sha(output / "protocol.json"), "trained_symbol": "ETHUSDT",
                "capital": 10000., "dataset_sha256": USDT_DATA_SHA, "training": TRAIN, "seed": seed,
                "identity_adapter_source_sha256": sha(ROOT / "sac_runtime/modsac_usdt_experiment.py")}
            actual_device = device_evidence(task["gpu"])
            record = mod.train_model(model, env, p["plan"]["steps"], seed, folder / "progress.json")
            write(folder / "native_training_record.json", record, exclusive=True)
            mod.save_model(model, folder / "checkpoint.pt", include_replay=True)
            model_name = "checkpoint.pt"; probes = np.asarray(record["parity_observations"], dtype=np.float32)
            counters = mod.actual_counters(model); parameter_sha = mod.parameter_digest(model)
            cpu = mod.load_model(folder / model_name, vendor=p["vendor"]["directory"], device="cpu")
            if mod.parameter_digest(cpu) != parameter_sha: raise AssertionError("CPU reload changed model weights")
            history = record["training_episodes"]
            old_calendar = read(Path(p["original_sac"]["models"][str(seed)]["directory"]) / "record.json")["training"]["training_episode_history"]
            completed = lambda rows: [(e["start"], e["end_exclusive"]) for e in rows if e["completed_steps"] == 32]
            expected_calendar = completed(old_calendar)[:p["plan"]["steps"] // 32]
            if completed(history) != expected_calendar:
                raise AssertionError("ModSAC training episodes differ from same-seed original SAC sampling calendar")
        else:
            source = p["original_sac"]["models"][str(seed)]; src = Path(source["directory"])
            for f, key in [(src / "checkpoint/model.zip", "model_sha256"), (src / "record.json", "record_sha256"),
                           (src / "checkpoint/single_pair_model.json", "manifest_sha256")]:
                if sha(f) != source[key]: raise ValueError("Original baseline changed")
            shutil.copyfile(src / "checkpoint/model.zip", folder / "model.zip")
            shutil.copyfile(src / "record.json", folder / "original_record.json")
            shutil.copyfile(src / "checkpoint/single_pair_model.json", folder / "original_manifest.json")
            original = read(folder / "original_record.json"); model = SAC.load(folder / "model.zip", device="cuda:0")
            if model._single_pair_identity != {"symbol": "ETHUSDT", "observation_shape": [13], "action_shape": [1],
                    "independent_account": True, "multi_model_target_average": False, "algorithm": "sac", "seed": seed}:
                raise ValueError("Original trained identity changed")
            expected_recipe = {k: v for k, v in PARAMETERS.items() if k not in ("net_dims", "critic_tau")}
            if (any(getattr(model, k) != v for k, v in expected_recipe.items())
                    or model.policy_kwargs["net_arch"] != [128, 128] or model.target_entropy != -1
                    or model.gradient_steps != 1 or model.train_freq.frequency != 1 or model.train_freq.unit.value != "step"
                    or model.ent_coef != "auto" or model.target_update_interval != 1
                    or model.num_timesteps != 32768 or model._n_updates != 32256):
                raise ValueError("Original checkpoint actual learning parameters changed")
            actual_device = device_evidence(task["gpu"]); probes = _baseline_probes(env, original)
            counters = original["training"]["counters"]; history = original["training"]["training_episode_history"]
            parameter_sha = read(folder / "original_manifest.json")["parameter_sha256"]
            model_name = "model.zip"
        receipt, arrays = validate_parity(model, algorithm, probes, gpu="cuda:0", source_model_sha256=sha(folder / model_name))
        np.savez_compressed(folder / "action_parity.npz", **arrays)
        write(folder / "inference_registration.json", receipt, exclusive=True)
        if not receipt["passed"]: raise AssertionError("Unchanged native GPU32/CPU64 inference gate failed; evidence retained")
        manifest = {"algorithm": algorithm, "seed": seed, "trained_symbol": "ETHUSDT", "capital": 10000.,
            "new_training": algorithm == "modsac", "original_checkpoint_reused": algorithm == "sac",
            "model_file": model_name, "model_sha256": sha(folder / model_name), "parameter_sha256": parameter_sha,
            "training": TRAIN, "parameters": PARAMETERS if algorithm == "modsac" else read(folder / "original_manifest.json")["recipe"],
            "steps": p["plan"]["steps"] if algorithm == "modsac" else 32768,
            "protocol_sha256": sha(output / "protocol.json"), "private_requests": 0, "real_orders": 0}
        write(folder / "manifest.json", manifest, exclusive=True)
        write(folder / "record.json", {"started_at": started, "completed_at": now(), "elapsed_seconds": time.perf_counter() - clock,
            "scope": "new native ModSAC training" if algorithm == "modsac" else "Original SAC import and inference certification; not training",
            "pid": os.getpid(), "device": actual_device, "counters": counters, "training_episodes": history,
            "training_window_quality": env.training_window_metadata, "maximum_input_hour": str(env._frames["close"].index[-1]),
            "manifest_sha256": sha(folder / "manifest.json"), "model_sha256": sha(folder / model_name)}, exclusive=True)
        write(folder / "complete.json", {"passed": True, "model_sha256": sha(folder / model_name),
            "manifest_sha256": sha(folder / "manifest.json")}, exclusive=True)
    except Exception as exc:
        write(folder / "failed.json", {"at": now(), "error": str(exc)}, exclusive=True); raise


def fit(output, workers=30):
    output = Path(output); p = verify(output)
    if p["plan"]["role"] != "diagnostic_smoke" and not read(output / "independent_preflight_audit.json")["passed"]:
        raise ValueError("Independent original-calendar/data preflight must pass before formal training")
    query = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    gpus = [x.split(",")[0].strip() for x in query.stdout.splitlines()]
    if len(gpus) != 2: raise ValueError("Two research GPUs required")
    for algorithm in ("sac", "modsac"):
        tasks = [{"output": str(output), "algorithm": algorithm, "seed": seed, "gpu": gpus[i % 2]}
            for i, seed in enumerate(p["plan"]["seeds"])]
        taskdir = output / "tasks"; taskdir.mkdir(exist_ok=True)
        queue = list(tasks); running = {}; results = []; failures = []
        write(output / (algorithm + "_fit_start.json"), {"at": now(), "tasks": tasks, "workers": min(workers, len(tasks)),
            "fresh_interpreter_per_job": True}, exclusive=True)
        while queue or running:
            while queue and len(running) < min(workers, len(tasks)):
                task = queue.pop(0); path = taskdir / f"{algorithm}_seed{task['seed']}.json"; write(path, task, exclusive=True)
                log = (taskdir / f"{algorithm}_seed{task['seed']}.log").open("x")
                env = os.environ | {"CUDA_VISIBLE_DEVICES": task["gpu"]}
                child = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts/run_eth_usdt_modsac_comparison.py"),
                    "worker", "--task", str(path)], env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                running[child.pid] = (child, task, log)
            for pid, (child, task, log) in list(running.items()):
                if child.poll() is None: continue
                log.close(); del running[pid]
                (results if child.returncode == 0 else failures).append({"task": task, "exit_code": child.returncode})
                write(output / (algorithm + "_fit_status.json"), {"at": now(), "completed": len(results), "failures": failures, "total": len(tasks)})
            time.sleep(1)
        if failures: raise RuntimeError("Training/import failure preserved; no automatic retry")
        write(output / (algorithm + "_fit_complete.json"), {"passed": True, "models": len(results), "at": now()}, exclusive=True)
    write(output / "fit_complete.json", {"passed": True, "models": len(p["plan"]["seeds"]) * 2,
        "new_models": len(p["plan"]["seeds"]), "reused_sac_models": len(p["plan"]["seeds"]), "at": now()}, exclusive=True)


def evaluation_tasks(output):
    output = Path(output); p = read(output / "protocol.json"); smoke = p["plan"]["role"] == "diagnostic_smoke"
    windows = [("ethusdt10000", "primary", "validation", VALIDATION), ("ethusdt10000", "primary", "evaluation", YEAR),
        ("ethfdusd200_transfer", "secondary_transfer", "evaluation", YEAR)]
    if smoke: windows = [(m, r, "smoke_validation", [VALIDATION[0], "2025-01-04T00:00:00Z"])
        for m, r in [("ethusdt10000", "primary"), ("ethfdusd200_transfer", "secondary_transfer")]]
    return [{"output": str(output), "algorithm": a, "seed": s, "market": m, "role": role,
        "window_id": w, "window": bounds, "scenario": c, "run_id": f"{m}__{a}__seed{s}__{w}__{c}"}
        for a in ("sac", "modsac") for s in p["plan"]["seeds"] for m, role, w, bounds in windows for c in COSTS]


def evaluate_one(task):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from stable_baselines3 import SAC
    from sac_runtime.modsac_inference_v2 import create_inference
    torch.set_num_threads(1)
    output = Path(task["output"]); p = verify(output); algorithm = task["algorithm"]; seed = task["seed"]
    folder = output / "models" / algorithm / f"seed{seed}"; manifest = read(folder / "manifest.json")
    model_path = folder / manifest["model_file"]
    if sha(model_path) != manifest["model_sha256"]: raise ValueError("Trained model changed")
    raw = SAC.load(model_path, device="cpu") if algorithm == "sac" else native_module().load_model(model_path, vendor=p["vendor"]["directory"], device="cpu")
    model = create_inference(raw, algorithm, "cpu")
    primary = task["market"] == "ethusdt10000"; capital = 10000. if primary else 200.
    data = load_usdt(p["dataset"]["path"]) if primary else load_fdusd(p["fdusd_dataset"]["directory"])[0]
    bounds = task["window"]; selected = crop(data, bounds[1]); counters_before = (raw.num_timesteps, raw._n_updates) if algorithm == "sac" else native_module().actual_counters(raw)
    def replay():
        env = (SinglePairEnv(selected, "ETHUSDT", *bounds, costs=COSTS[task["scenario"]], capital=capital,
            training=False, episode_days=32) if primary else FdusdSACEnv(selected, *bounds, costs=COSTS[task["scenario"]],
            capital=200., protective_stop=False, filters_enabled=True))
        obs, _ = env.reset(seed=seed); actions = []
        while not env._done:
            action = model.predict(obs, deterministic=True)[0]
            actions.append({"date": env.current_date.isoformat(), "observation": obs.tolist(), "action": action.tolist(),
                "target_weights": env.action_to_weights(action).tolist()})
            obs, _, _, _, _ = env.step(action)
        return env.get_result(), actions
    result, actions = replay(); repeated, repeated_actions = replay(); finger = result_fingerprints(result)
    if finger != result_fingerprints(repeated) or actions != repeated_actions: raise AssertionError("Fresh repeated replay differs")
    counters_after = (raw.num_timesteps, raw._n_updates) if algorithm == "sac" else native_module().actual_counters(raw)
    if counters_after != counters_before or sha(model_path) != manifest["model_sha256"] or torch.cuda.is_initialized():
        raise AssertionError("Evaluation changed learning state/weights or initialized CUDA")
    case = output / "accounts" / task["run_id"]; case.mkdir(parents=True, exist_ok=False)
    result["metadata"].update(trained_symbol="ETHUSDT", evaluation_symbol="ETHUSDT" if primary else "ETHFDUSD",
        source_identity_changed=False, transfer=not primary, protective_stop=False, training_performed=False,
        model_sha256=manifest["model_sha256"], capital_quote=capital,
        native_usdt_checkpoint_reused=not primary, checkpoint_reused_from_original=algorithm == "sac")
    save_result(case, result)
    row, daily, monthly = summarize(result, run_id=task["run_id"], strategy=algorithm, seed=seed,
        scenario=task["scenario"], split=task["window_id"], start=pd.Timestamp(bounds[0]), end=pd.Timestamp(bounds[1]),
        capital=capital, **COSTS[task["scenario"]])
    row.update(algorithm=algorithm, candidate="original_sac_gamma0995" if algorithm == "sac" else "repaired_modsac_ema0995",
        market=task["market"], role=task["role"], window_id=task["window_id"], capital_quote=capital,
        trained_symbol="ETHUSDT", evaluation_symbol="ETHUSDT" if primary else "ETHFDUSD", quote="USDT" if primary else "FDUSD",
        model_sha256=manifest["model_sha256"], model_manifest_sha256=sha(folder / "manifest.json"), training_performed=False,
        filters_enabled=not primary, protective_stop=False, skipped_orders=len(result["metadata"].get("skipped_orders", [])))
    daily.to_csv(case / "daily_equity.csv", index=False); monthly.to_csv(case / "monthly_returns.csv", index=False)
    write(case / "summary.json", row, exclusive=True); write(case / "actions.json", actions, exclusive=True)
    write(case / "repeat_audit.json", {"passed": True, "passes": 2, "fingerprints": finger, "actions_equal": True}, exclusive=True)
    write(case / "execution.json", {"passed": True, "model_sha256": manifest["model_sha256"], "model_identity": manifest,
        "counters_before": counters_before, "counters_after": counters_after, "training_performed": False,
        "gpu_initialized": False, "uniform_inference": model.certificate, "private_requests": 0, "real_orders": 0}, exclusive=True)
    return row


def evaluate(output, workers=32):
    output = Path(output); p = verify(output)
    if not read(output / "fit_complete.json")["passed"]: raise ValueError("All model gates must pass before performance replay")
    if p["plan"]["role"] != "diagnostic_smoke" and not read(output / "independent_training_audit.json")["passed"]:
        raise ValueError("Independent training/replay audit must pass before annual performance replay")
    tasks = evaluation_tasks(output); rows = []; failures = []
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(evaluate_one, t): t for t in tasks}
        for future in as_completed(futures):
            try: rows.append(future.result())
            except Exception as exc: failures.append({"task": futures[future], "error": str(exc)})
            write(output / "evaluation_status.json", {"at": now(), "completed": len(rows), "total": len(tasks), "failures": failures})
    if failures: raise RuntimeError("Financial replay failure preserved")
    rows.sort(key=lambda r: r["run_id"]); write(output / "summary.json", rows, exclusive=True)
    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False, float_format="%.17g")
    write(output / "evaluation_complete.json", {"passed": True, "at": now(), "accounts": len(rows),
        "summary_sha256": sha(output / "summary.json"), "protocol_sha256": sha(output / "protocol.json")}, exclusive=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "worker", "fit", "evaluate"))
    parser.add_argument("--output", type=Path); parser.add_argument("--dataset", type=Path)
    parser.add_argument("--fdusd-dataset", type=Path); parser.add_argument("--original", type=Path)
    parser.add_argument("--vendor", type=Path); parser.add_argument("--task", type=Path)
    parser.add_argument("--workers", type=int, default=30); parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.phase == "prepare": prepare(args.output, args.dataset, args.fdusd_dataset, args.original, args.vendor, args.smoke)
    elif args.phase == "worker": run_worker(read(args.task))
    elif args.phase == "fit": fit(args.output, args.workers)
    else: evaluate(args.output, args.workers)


if __name__ == "__main__": main()
