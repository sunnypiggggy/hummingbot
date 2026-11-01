"""Fixed, auditable ETHFDUSD SAC experiment; no exchange-account operations."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd

from sac_runtime.data import load, now, prepare, sha, write_json
from sac_runtime.research import FdusdSACEnv, FEATURE_VERSION, FILTERS, SYMBOL

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2, 3, 4)
STEPS = 32768
RECIPE = dict(learning_rate=.0003, gamma=.995, buffer_size=100000, learning_starts=512,
              batch_size=128, tau=.005, train_freq=1, gradient_steps=1,
              ent_coef="auto", policy_kwargs=dict(net_arch=[128, 128]))
COSTS = {"base": {"fee": .001, "slippage": .0002}, "stress": {"fee": .002, "slippage": .0005}}
SPLITS = {
    "historical": {"train": ("2024-02-21T00:00:00Z", "2025-04-23T00:00:00Z"),
                   "validation": ("2025-04-23T00:00:00Z", "2025-10-23T00:00:00Z"),
                   "evaluation": ("2025-10-23T00:00:00Z", "2026-10-23T00:00:00Z")},
    "recent": {"train": ("2024-02-21T00:00:00Z", "2026-05-01T00:00:00Z"),
               "validation": ("2026-05-01T00:00:00Z", "2026-08-01T00:00:00Z"),
               "evaluation": ("2026-08-01T00:00:00Z", "2026-10-31T00:00:00Z")},
}
SOURCE_FILES = ("sac_runtime/data.py", "sac_runtime/research.py", "sac_runtime/training.py",
                "scripts/single_pair_rl_env.py", "scripts/btceth_rl_env.py", "scripts/crypto_rl_portfolio_env.py",
                "scripts/crypto_rl_data.py", "scripts/crypto_rl_reporting.py")


def frozen_protocol(output, dataset):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _, manifest = load(dataset)
    spec = {"schema": "eth-fdusd-sac-research-v1", "symbol": SYMBOL, "quote": "FDUSD",
            "capital_quote": 200., "seeds": list(SEEDS), "primary_seed": 0,
            "primary_seed_fixed_before_training": True, "splits": SPLITS, "costs": COSTS,
            "hyperparameters": RECIPE, "timesteps": STEPS, "episode_days": 32,
            "feature_version": FEATURE_VERSION, "dataset_sha256": manifest["dataset_sha256"],
            "dataset_manifest_sha256": sha(Path(dataset) / "manifest.json"),
            "sources": {name: sha(ROOT / name) for name in SOURCE_FILES},
            "filter_assumptions": FILTERS, "historical_filter_reconstruction": False,
            "live_authorization": False, "fresh_blind_market_sample": False,
            "maker_annual_return": None,
            "maker_limitation": "No historical queue evidence; no K-line touch-equals-fill maker performance claim"}
    path = output / "protocol.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != spec:
            raise RuntimeError("Frozen FDUSD protocol or source hashes differ; use a new study directory")
    else:
        write_json(path, spec)
        write_json(output / "protocol_receipt.json", {"frozen_at": now(), "sha256": sha(path)})
    return spec


def _crop(dataset, end):
    result = {"assets": dataset["assets"]}
    cutoff = pd.Timestamp(end)
    for name, value in dataset.items():
        if name.startswith("hourly_"):
            result[name] = value.loc[value.index < cutoff].copy()
    if result["hourly_close"].index[-1] >= cutoff:
        raise AssertionError("Training contains future market hours")
    return result


def _optimizer_steps(optimizer):
    values = {int(v["step"].item()) for v in optimizer.state.values() if "step" in v}
    return sorted(values)


def train_one(task):
    # Isolate each process to a real GPU UUID before importing torch.
    os.environ["CUDA_VISIBLE_DEVICES"] = task["gpu"]
    import random
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(1)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    seed, cohort = task["seed"], task["cohort"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    directory = Path(task["output"]) / "models" / cohort / f"seed{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    started = now()
    try:
        dataset, data_manifest = load(task["dataset"])
        split = SPLITS[cohort]
        cropped = _crop(dataset, split["train"][1])
        env = FdusdSACEnv(cropped, *split["train"], training=True, record_history=False)

        class Progress(BaseCallback):
            def _on_step(self):
                if self.num_timesteps % 1024 == 0:
                    write_json(directory / "progress.json", {"at": now(), "steps": self.num_timesteps,
                        "budget": STEPS, "pid": os.getpid(), "gpu": task["gpu"], "started_at": started})
                return True

        model = SAC("MlpPolicy", env, seed=seed, device="cuda:0", verbose=0, **RECIPE)
        identity = {"symbol": SYMBOL, "feature_version": FEATURE_VERSION,
                    "dataset_sha256": data_manifest["dataset_sha256"], "training_end": split["train"][1], "seed": seed}
        model.sac_runtime_identity = identity
        initial_observation, _ = env.reset(seed=seed)
        model.learn(total_timesteps=STEPS, callback=Progress(), progress_bar=False)
        if model.num_timesteps != STEPS or model._n_updates != STEPS - RECIPE["learning_starts"]:
            raise AssertionError("Actual SAC training budget differs from the declared recipe")
        replay = model.replay_buffer
        counters = {"environment_steps": model.num_timesteps, "gradient_update_rounds": model._n_updates,
                    "replay_size": replay.size(), "timeouts": int(replay.timeouts[:replay.size()].sum()),
                    "actor_optimizer_steps": _optimizer_steps(model.actor.optimizer),
                    "critic_optimizer_steps": _optimizer_steps(model.critic.optimizer),
                    "entropy_optimizer_steps": _optimizer_steps(model.ent_coef_optimizer)}
        if (counters["replay_size"] != STEPS or counters["timeouts"] != STEPS // 32 or
            any(counters[name] != [STEPS - 512] for name in
                ("actor_optimizer_steps", "critic_optimizer_steps", "entropy_optimizer_steps"))):
            raise AssertionError("Replay timeout/optimizer counters do not match full 32-day SAC episodes")
        model.save(directory / "model.zip")
        probes = np.vstack([initial_observation, replay.observations[np.linspace(0, replay.size()-1, 64, dtype=int), 0]])
        with torch.no_grad():
            cuda_actions = model.predict(probes, deterministic=True)[0]
        cpu = SAC.load(directory / "model.zip", device="cpu")
        cpu_actions = cpu.predict(probes, deterministic=True)[0]
        error = float(np.max(np.abs(cuda_actions - cpu_actions)))
        if error > 2e-6 or not np.isfinite(cpu_actions).all():
            raise AssertionError(f"CPU/GPU deterministic action parity failed: {error}")
        np.savez_compressed(directory / "action_parity.npz", observations=probes, cuda_actions=cuda_actions,
                            cpu_actions=cpu_actions)
        manifest = {"schema": "eth-fdusd-sac-model-v1", "algorithm": "sac", "symbol": SYMBOL,
            "quote": "FDUSD", "trained_symbol": SYMBOL, "source_dataset_symbol": SYMBOL,
            "feature_inputs": [SYMBOL], "independent_account": True, "feature_version": FEATURE_VERSION,
            "observation_dim": 13, "action_dim": 1, "model_file": "model.zip",
            "model_sha256": sha(directory / "model.zip"), "dataset_sha256": data_manifest["dataset_sha256"],
            "feature_source_sha256": sha(ROOT / "sac_runtime/research.py"), "seed": seed,
            "capital_quote": 200, "timesteps": STEPS, "hyperparameters": RECIPE,
            "training_costs": COSTS["base"], "training_start": split["train"][0], "training_end": split["train"][1],
            "validation_start": split["validation"][0], "validation_end": split["validation"][1],
            "evaluation_start": split["evaluation"][0], "evaluation_end": split["evaluation"][1],
            "deterministic": True, "primary_candidate": seed == 0 and cohort == "recent", "cohort": cohort,
            "created_at": now(), "cpu_action_max_abs_error": error, "live_authorization": False}
        write_json(directory / "manifest.json", manifest)
        record = {"started_at": started, "completed_at": now(), "pid": os.getpid(), "gpu": task["gpu"],
                  "cohort": cohort, "seed": seed, "symbol": SYMBOL, "counters": counters,
                  "maximum_input_hour": str(cropped["hourly_close"].index[-1]),
                  "training_window_quality": env.training_window_metadata,
                  "training_episodes": env.training_episode_history,
                  "torch": torch.__version__, "stable_baselines3": importlib.metadata.version("stable-baselines3"),
                  "python": sys.version, "manifest_sha256": sha(directory / "manifest.json"),
                  "model_sha256": sha(directory / "model.zip"), "action_parity_sha256": sha(directory / "action_parity.npz")}
        write_json(directory / "record.json", record)
        return {"cohort": cohort, "seed": seed, "model_sha256": manifest["model_sha256"]}
    except BaseException as exc:
        write_json(directory / "failed.json", {"at": now(), "error_type": type(exc).__name__, "error": str(exc)})
        raise


def fit(output, dataset, workers=10):
    spec = frozen_protocol(output, dataset)
    raw = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                         text=True, capture_output=True, check=True).stdout
    gpus = [{"uuid": row.split(",")[0].strip(), "memory_free_mib": int(row.split(",")[1]),
             "utilization_pct": int(row.split(",")[2])} for row in raw.strip().splitlines()]
    available = [gpu for gpu in gpus if gpu["memory_free_mib"] >= 3000]
    if len(available) < 2:
        raise RuntimeError("Both V100s need usable free memory; existing research must not be stopped")
    tasks = []
    for cohort in SPLITS:
        for seed in SEEDS:
            directory = Path(output) / "models" / cohort / f"seed{seed}"
            if (directory / "record.json").exists():
                record = json.loads((directory / "record.json").read_text())
                if record["model_sha256"] != sha(directory / "model.zip") or record["manifest_sha256"] != sha(directory / "manifest.json"):
                    raise ValueError("Completed model was changed")
                continue
            if directory.exists():
                raise RuntimeError("Prior incomplete attempt retained; use explicit new attempt directory, not silent restart")
            tasks.append({"cohort": cohort, "seed": seed, "output": str(output), "dataset": str(dataset),
                          "gpu": available[len(tasks) % len(available)]["uuid"]})
    max_workers = min(workers, len(tasks), max(1, os.cpu_count() - 2),
                      sum(g["memory_free_mib"] // 1800 for g in available)) if tasks else 0
    write_json(Path(output) / "resources.json", {"at": now(), "gpus": gpus, "workers": max_workers, "tasks": tasks})
    done, failures = [], []
    if tasks:
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp.get_context("spawn")) as pool:
            futures = {pool.submit(train_one, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    done.append(future.result())
                except Exception as exc:
                    failures.append({"cohort": task["cohort"], "seed": task["seed"], "error": str(exc)})
                write_json(Path(output) / "fit_status.json", {"at": now(), "completed_this_run": len(done),
                    "failures": failures, "requested_this_run": len(tasks), "total_models": 10})
    if failures:
        raise RuntimeError(f"{len(failures)} FDUSD model attempts failed; records preserved")
    write_json(Path(output) / "fit_complete.json", {"at": now(), "model_count": 10,
        "protocol_sha256": sha(Path(output) / "protocol.json")})


def evaluate_one(task):
    import torch
    from stable_baselines3 import SAC
    from scripts.crypto_rl_reporting import save_result, summarize, result_fingerprints
    torch.set_num_threads(1)
    dataset, _ = load(task["dataset"])
    cohort, seed, phase, scenario, variant = (task[k] for k in ("cohort", "seed", "phase", "scenario", "variant"))
    directory = Path(task["output"]) / "models" / cohort / f"seed{seed}"
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["model_sha256"] != sha(directory / "model.zip") or manifest["symbol"] != SYMBOL:
        raise ValueError("Frozen FDUSD checkpoint identity failed")
    model = SAC.load(directory / "model.zip", device="cpu")
    if model.sac_runtime_identity["symbol"] != SYMBOL:
        raise ValueError("USDT checkpoint cannot become FDUSD through a renamed manifest")
    start, end = SPLITS[cohort][phase]
    costs = COSTS[scenario]
    def run():
        env = FdusdSACEnv(dataset, start, end, costs=costs, filters_enabled=variant != "legacy_fractional",
                         protective_stop=variant == "filters_protection10")
        obs, _ = env.reset(seed=seed)
        while not env._done:
            obs, _, _, _, _ = env.step(model.predict(obs, deterministic=True)[0])
        return env.get_result()
    result = run()
    fingerprint = result_fingerprints(result)
    repeat = run()
    if result_fingerprints(repeat) != fingerprint:
        raise AssertionError("Repeated fixed-model fills/equity are not identical")
    run_id = f"{cohort}_{phase}_seed{seed}_{scenario}_{variant}"
    case = Path(task["output"]) / "accounts" / run_id
    save_result(case, result)
    row, daily, monthly = summarize(result, run_id=run_id, strategy="sac_eth_fdusd", seed=seed,
        scenario=scenario, split=f"{cohort}:{phase}", start=start, end=end, capital=200., **costs)
    row.update(cohort=cohort, phase=phase, variant=variant, symbol=SYMBOL, quote="FDUSD",
               skipped_orders=len(result["metadata"]["skipped_orders"]),
               risk_locked=result["metadata"]["risk_locked"], risk_triggers=len(result["metadata"]["risk_events"]))
    daily.to_csv(case / "daily_equity.csv", index=False)
    monthly.to_csv(case / "monthly_returns.csv", index=False)
    write_json(case / "summary.json", row)
    write_json(case / "repeat_audit.json", {"passed": True, "fingerprints": fingerprint})
    return row


def evaluate(output, dataset, workers=24):
    frozen_protocol(output, dataset)
    if not (Path(output) / "fit_complete.json").exists():
        raise RuntimeError("All 10 fresh models must complete before evaluation")
    tasks = [{"output": str(output), "dataset": str(dataset), "cohort": cohort, "seed": seed,
              "phase": phase, "scenario": scenario, "variant": variant}
             for cohort in SPLITS for seed in SEEDS for phase in ("validation", "evaluation")
             for scenario in COSTS for variant in ("legacy_fractional", "filters", "filters_protection10")]
    rows = []
    with ProcessPoolExecutor(max_workers=min(workers, max(1, os.cpu_count()-2)), mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(evaluate_one, task) for task in tasks]
        for future in as_completed(futures):
            rows.append(future.result())
            write_json(Path(output) / "evaluation_status.json", {"at": now(), "completed": len(rows), "total": len(tasks)})
    rows.sort(key=lambda r: r["run_id"])
    pd.DataFrame(rows).to_csv(Path(output) / "summary.csv", index=False, float_format="%.17g")
    write_json(Path(output) / "summary.json", rows)
    write_json(Path(output) / "evaluation_complete.json", {"at": now(), "accounts": len(rows),
        "repeat_audits": len(rows), "live_authorization": False, "maker_annual_return": None})
    from sac_runtime.report import build_report
    build_report(output)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "fit", "evaluate", "all", "report"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if args.phase in ("prepare", "all"):
        prepare(args.dataset, offline=args.offline)
    if args.phase in ("fit", "all"):
        fit(args.output, args.dataset, workers=args.workers or 10)
    if args.phase in ("evaluate", "all"):
        evaluate(args.output, args.dataset, workers=args.workers or 24)
    if args.phase == "report":
        from sac_runtime.report import build_report
        build_report(args.output)


if __name__ == "__main__":
    main()
