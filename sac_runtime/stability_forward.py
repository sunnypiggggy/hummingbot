"""Frozen-policy, post-freeze retrospective stability checks; public data only.

This adds a new research entry point. It neither changes prior frozen sources
nor fits models, accesses credentials, calls private endpoints, or sends orders.
The two-day window is deliberately never annualized or called a blind test.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import time
import urllib.request

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
START = pd.Timestamp("2026-11-03T00:00:00Z")
END = pd.Timestamp("2026-11-05T00:00:00Z")
WARMUP_START = START - pd.Timedelta(days=200)
GROUPS = ("sac", "modsac0", "modsac_p025", "modsac_p05", "modsac_p1")
COSTS = {"base": {"fee": .001, "slippage": .0002}, "stress": {"fee": .002, "slippage": .0005}}
SYMBOLS = ("ETHUSDT", "ETHFDUSD")
FIELDS = ("open", "high", "low", "close", "volume")
SOURCES = ("sac_runtime/stability_forward.py", "scripts/run_eth_stability_forward.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value, *, exclusive=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def validate_frame(frame, start=WARMUP_START, end=END):
    expected = pd.date_range(start, end, freq="h", inclusive="left", name="timestamp")
    if (not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None
            or frame.index.has_duplicates or not frame.index.is_monotonic_increasing
            or not frame.index.tz_convert("UTC").equals(expected)):
        raise ValueError("Complete, ordered, unique UTC hours required; no interpolation")
    if list(frame.columns) != list(FIELDS) or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Finite ordered OHLCV required")
    if ((frame[list(FIELDS[:4])] <= 0).any().any() or (frame.volume < 0).any()
            or (frame.high < frame[["open", "low", "close"]].max(axis=1)).any()
            or (frame.low > frame[["open", "high", "close"]].min(axis=1)).any()):
        raise ValueError("Invalid OHLCV economics")
    return frame


def closed_rest_rows(rows, *, start, end, server_time_ms):
    """Enforce left-closed/right-open bounds even if REST endTime is inclusive."""
    accepted = []
    for row in rows:
        opened, closed = int(row[0]), int(row[6])
        if start.value // 10**6 <= opened < end.value // 10**6:
            if closed >= server_time_ms or closed != opened + 3_600_000 - 1:
                raise ValueError("Unclosed or malformed hourly REST candle")
            accepted.append(row)
    times = pd.to_datetime([int(row[0]) for row in accepted], unit="ms", utc=True)
    return pd.DataFrame([row[1:6] for row in accepted], columns=FIELDS,
                        index=pd.DatetimeIndex(times, name="timestamp")).astype(float)


def rest_repair_file(cache, symbol, proof):
    """Resolve the frozen downloader's documented cache naming, not a guessed path field."""
    stamp = pd.Timestamp(proof["timestamp"])
    count = int(proof["requested_hours"])
    suffix = "" if count == 1 else f"_n{count}"
    path = Path(cache) / "patches" / f"{symbol}_{stamp:%Y%m%dT%H%M}{suffix}.json"
    if sha(path) != proof["sha256"]:
        raise ValueError("Public REST repair body differs from its source receipt")
    return path


def dataset(frame, symbol):
    return {"assets": {symbol: {"symbol": "ETH", "quote": "USDT" if symbol == "ETHUSDT" else "FDUSD",
                                  "binance_symbol": symbol}},
            **{"hourly_" + name: frame[[name]].rename(columns={name: symbol}) for name in FIELDS}}


def _reference_frame(path, symbol, expected_hash):
    if sha(path) != expected_hash:
        raise ValueError("Original frozen dataset identity changed")
    with gzip.open(path, "rb") as stream:
        source = pickle.load(stream)  # Only a locally reviewed, SHA-pinned research file.
    if symbol not in source["assets"]:
        raise ValueError("Original market identity cannot be relabelled")
    frame = pd.concat([source["hourly_" + name][symbol].rename(name) for name in FIELDS], axis=1)
    return frame.loc[(frame.index >= WARMUP_START) & (frame.index < END)].copy()


def _parent(path, expected_hash):
    if sha(path) != expected_hash:
        raise ValueError("Research preregistration hash mismatch")
    return {"path": str(Path(path).resolve()), "sha256": expected_hash}


def prepare(root, reference, fdusd_data, study_protocol, study_protocol_sha):
    """Freeze all sources/model identities before obtaining additional market data."""
    root, reference, fdusd_data = map(lambda p: Path(p).resolve(), (root, reference, fdusd_data))
    parent = _parent(study_protocol, study_protocol_sha)
    folder = root / "forward_replay"
    if folder.exists():
        raise FileExistsError("Use existing frozen replay only via run/parity/audit")
    if root == reference or root.is_relative_to(reference) or root == fdusd_data or root.is_relative_to(fdusd_data):
        raise ValueError("Preserve previous research and data")
    previous = read(reference / "protocol.json")
    audit = read(reference / "independent_final_audit.json")
    if not audit["passed"]:
        raise ValueError("Original study must have a closed independent audit")
    source_hashes = previous["source_sha256"] if "source_sha256" in previous else previous["sources_sha256"]
    for name, expected in source_hashes.items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen source changed: " + name)
    models = []
    for group in GROUPS:
        for seed in range(30):
            directory = reference / "models" / group / f"seed{seed}"
            manifest = read(directory / "comparison_manifest.json")
            path = directory / manifest["model_file"]
            if sha(path) != manifest["model_sha256"]:
                raise ValueError("Frozen model changed")
            models.append({"group": group, "seed": seed, "directory": str(directory),
                           "model_file": manifest["model_file"], "model_sha256": manifest["model_sha256"],
                           "comparison_manifest_sha256": sha(directory / "comparison_manifest.json")})
    fdusd_manifest = read(fdusd_data / "manifest.json")
    specification = {"schema": "eth-frozen-post-freeze-retrospective-v1", "prepared_at": now(),
        "parent_protocol": parent, "research_only": True, "training_performed": False,
        "real_orders": 0, "private_requests": 0, "window": [START.isoformat(), END.isoformat()],
        "warmup_start": WARMUP_START.isoformat(), "days": 2, "hourly_rows_per_case": 48,
        "annualized_metrics_allowed": False, "untouched_forward_test": False,
        "evidence_role": "Post-freeze retrospective replay; feasibility probes already observed daily prices",
        "capital": 10000., "symbol": "ETHUSDT", "groups": list(GROUPS), "seeds": list(range(30)),
        "costs": COSTS, "protective_stop": False, "filters_enabled": False,
        "repeats": 2, "expected_accounts": 300, "models": models,
        "reference_study": str(reference), "reference_protocol_sha256": sha(reference / "protocol.json"),
        "reference_final_audit_sha256": sha(reference / "independent_final_audit.json"),
        "sources_sha256": source_hashes | {name: sha(ROOT / name) for name in SOURCES},
        "vendor": previous["vendor"],
        "source_datasets": {"ETHUSDT": previous["dataset"],
            "ETHFDUSD": {"path": str(fdusd_data / "dataset.pkl.gz"),
                         "dataset_sha256": fdusd_manifest["dataset_sha256"],
                         "manifest_sha256": sha(fdusd_data / "manifest.json")}},
        "cpu_limit": 77, "parity_devices": [0, 1], "gpu64_math_tolerance": 2e-12,
        "action_target_tolerance": 1.9e-6,
        "new_market_sources": ["https://data.binance.vision/data/spot/daily/klines/",
                               "https://api.binance.com/api/v3/klines"],
        "commission_rates_are_research_assumptions": True}
    write(folder / "protocol.json", specification)
    write(folder / "protocol_receipt.json", {"at": now(), "sha256": sha(folder / "protocol.json")})
    for name in specification["sources_sha256"]:
        target = folder / "frozen_source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    return specification


def verify(root):
    folder = Path(root) / "forward_replay"
    protocol = read(folder / "protocol.json")
    if sha(folder / "protocol.json") != read(folder / "protocol_receipt.json")["sha256"]:
        raise ValueError("Replay specification changed")
    _parent(protocol["parent_protocol"]["path"], protocol["parent_protocol"]["sha256"])
    for name, expected in protocol["sources_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen runtime source changed: " + name)
    for name, expected in protocol["vendor"]["files_sha256"].items():
        if sha(Path(protocol["vendor"]["directory"]) / name) != expected:
            raise ValueError("Frozen upstream vendor changed")
    return protocol


def prepare_data(root):
    root = Path(root); protocol = verify(root); output = root / "forward_data"
    if (output / "manifest.json").exists():
        manifest = read(output / "manifest.json")
        for value in manifest["markets"].values():
            if sha(value["path"]) != value["sha256"]:
                raise ValueError("Prepared actual market file changed")
        return manifest
    from scripts.crypto_rl_data import _archive, _repair_gaps
    with urllib.request.urlopen("https://api.binance.com/api/v3/time", timeout=20) as response:
        raw = response.read()
    server = json.loads(raw)
    server_ms = int(server["serverTime"])
    if END.value // 10**6 > server_ms:
        raise ValueError("Requested window has not finished at the authoritative public server")
    write(output / "public_server_time.json", {"queried_at": now(), "serverTime": server_ms,
          "url": "https://api.binance.com/api/v3/time", "body_sha256": hashlib.sha256(raw).hexdigest()})
    manifest = {"created_at": now(), "interpolated": False, "market_substitution": False,
                "window": protocol["window"], "warmup_start": WARMUP_START.isoformat(), "markets": {}}
    for symbol in SYMBOLS:
        original = protocol["source_datasets"][symbol]
        if sha(Path(original["path"]).parent / "manifest.json") != original["manifest_sha256"]:
            raise ValueError("Original dataset manifest changed")
        frame = _reference_frame(original["path"], symbol, original["dataset_sha256"])
        if frame.index.has_duplicates:
            raise ValueError("Original data has duplicate hours")
        expected = pd.date_range(WARMUP_START, END, freq="h", inclusive="left", name="timestamp")
        missing = expected.difference(frame.index)
        dates = sorted(set(missing.normalize()))
        archive_results = []
        def download(day):
            suffix = f"{symbol}/1h/{symbol}-1h-{day:%Y-%m-%d}.zip"
            return _archive("https://data.binance.vision/data/spot/daily/klines/" + suffix,
                            output / "raw" / suffix, False)
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(dates)))) as pool:
            futures = [pool.submit(download, day) for day in dates]
            for future in as_completed(futures):
                archive_results.append(future.result())
        wanted = set(missing)
        pieces = [frame]
        for addition, proof in archive_results:
            if addition is not None:
                pieces.append(addition.loc[addition.index.isin(wanted)])
        frame = pd.concat(pieces).sort_index()
        frame, rest_repairs = _repair_gaps(frame, expected, {"binance_symbol": symbol}, output / "rest" / symbol, False)
        frame = validate_frame(frame)
        # Verify source close times as well as exact openings for any REST fallback.
        for proof in rest_repairs:
            repair_path = rest_repair_file(output / "rest" / symbol, symbol, proof)
            rows = read(repair_path)
            closed_rest_rows(rows, start=WARMUP_START, end=END, server_time_ms=server_ms)
            proof["path"] = str(repair_path.resolve())
        path = output / (symbol + "_hourly.csv.gz")
        encoded = frame.to_csv(index=True, index_label="timestamp", float_format="%.17g", lineterminator="\n").encode()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(gzip.compress(encoded, mtime=0))
        manifest["markets"][symbol] = {"path": str(path.resolve()), "sha256": sha(path),
            "rows": len(frame), "evaluation_rows": int(((frame.index >= START) & (frame.index < END)).sum()),
            "first_hour": frame.index[0].isoformat(), "last_hour": frame.index[-1].isoformat(),
            "original_dataset": original, "reused_hours": len(pieces[0]),
            "archive_evidence": sorted([proof for _, proof in archive_results], key=lambda x: x["url"]),
            "rest_repairs": rest_repairs, "data_role": "actual completed hourly OHLCV; no quote or queue evidence"}
    write(output / "manifest.json", manifest)
    return manifest


def load_data(root, symbol="ETHUSDT"):
    manifest = read(Path(root) / "forward_data/manifest.json")
    item = manifest["markets"][symbol]
    if sha(item["path"]) != item["sha256"]:
        raise ValueError("New market file changed")
    frame = pd.read_csv(item["path"], float_precision="round_trip")
    frame.index = pd.to_datetime(frame.pop("timestamp"), utc=True)
    frame.index.name = "timestamp"
    return dataset(validate_frame(frame), symbol)


def load_policy(protocol, item):
    from stable_baselines3 import SAC
    from sac_runtime import modsac_usdt_experiment as old
    from sac_runtime import modsac_entropy_positive_model as positive
    directory = Path(item["directory"]); path = directory / item["model_file"]
    if sha(path) != item["model_sha256"] or sha(directory / "comparison_manifest.json") != item["comparison_manifest_sha256"]:
        raise ValueError("Original model identity changed")
    if item["group"] == "sac":
        return SAC.load(path, device="cpu")
    if item["group"] == "modsac0":
        return old.native_module().load_model(path, vendor=protocol["vendor"]["directory"], device="cpu")
    return positive.load_model(path, vendor=protocol["vendor"]["directory"], device="cpu")


def _counters(raw, algorithm):
    if algorithm == "sac":
        return {"env_steps": raw.num_timesteps, "updates": raw._n_updates}
    from sac_runtime.modsac_usdt_experiment import native_module
    return native_module().actual_counters(raw)


def summarize_short(result, *, group, seed, scenario):
    """Finite-period financial facts; no CAGR, annualized Sharpe, or Calmar."""
    equity = result["equity"]
    if not equity.index.equals(pd.date_range(START, END, freq="h", inclusive="left")):
        raise ValueError("Every retrospective account must cover exactly48hours")
    values = equity[["equity", "cash", "base_value", "exposure"]].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (equity.equity <= 0).any()
            or (equity.cash < 0).any() or (equity.base_value < 0).any()
            or np.max(np.abs(equity.equity - equity.cash - equity.base_value)) > 1e-5):
        raise AssertionError("Cash/own inventory does not reconcile")
    fills = result["fills"]
    fees = float(fills.fee.sum()) if len(fills) else 0.
    notional = float((fills.qty * fills.price).sum()) if len(fills) else 0.
    if abs(fees - notional * COSTS[scenario]["fee"]) > 1e-7:
        raise AssertionError("Actual simulated fills do not reconcile to declared costs")
    peaks = equity.equity.cummax().clip(lower=10000.)
    final = float(equity.equity.iloc[-1])
    final_cash, final_base = float(equity.cash.iloc[-1]), float(equity.base_value.iloc[-1])
    daily = equity.equity.resample("D").last()
    daily_returns = daily.pct_change()
    daily_returns.iloc[0] = daily.iloc[0] / 10000. - 1
    return {"run_id": f"{group}__seed{seed}__post_freeze__{scenario}", "group": group, "seed": seed,
        "scenario": scenario, "symbol": "ETHUSDT", "quote": "USDT", "initial_capital": 10000.,
        "start": START.isoformat(), "end_exclusive": END.isoformat(), "days": 2, "observed_hours": 48,
        "final_equity": final, "net_pnl": final - 10000., "net_return": final / 10000. - 1,
        "max_drawdown": float((equity.equity / peaks - 1).min()), "drawdown_grain": "1h_close",
        "fees": fees, "total_notional": notional, "turnover": notional / 10000., "fills": len(fills),
        "buy_fills": int(fills.side.eq("BUY").sum()) if len(fills) else 0,
        "sell_fills": int(fills.side.eq("SELL").sum()) if len(fills) else 0,
        "average_exposure": float(equity.exposure.mean()), "cash_only": bool((equity.base_value == 0).all()),
        "final_cash": final_cash, "final_base_value": final_base,
        "net_liquidation_equity": final_cash + final_base * (1 - COSTS[scenario]["slippage"]) * (1 - COSTS[scenario]["fee"]),
        "daily_returns": [{"date": stamp.isoformat(), "return": float(value)} for stamp, value in daily_returns.items()],
        "cagr": None, "sharpe_daily": None, "calmar": None, "annualized": False,
        "untouched_forward_test": False, "evidence_role": "post-freeze retrospective short-window replay",
        "protective_stop": False, "training_performed": False, "filters_enabled": False}


def run_model(task):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    from sac_runtime.modsac_inference_v2 import create_inference
    from scripts.single_pair_rl_env import SinglePairEnv
    from scripts.crypto_rl_reporting import result_fingerprints, save_result
    root, item, protocol = Path(task["root"]), task["model"], task["protocol"]
    started = now(); raw = load_policy(protocol, item)
    algorithm = "sac" if item["group"] == "sac" else "modsac"
    counters = _counters(raw, algorithm)
    model = create_inference(raw, algorithm, "cpu")
    market = load_data(root)
    rows, observations = [], []
    for scenario in COSTS:
        def replay():
            env = SinglePairEnv(market, "ETHUSDT", START, END, costs=COSTS[scenario],
                                capital=10000., training=False, episode_days=32)
            observation, _ = env.reset(seed=item["seed"]); actions = []
            while not env._done:
                action = model.predict(observation, deterministic=True)[0]
                actions.append({"date": env.current_date.isoformat(), "observation": observation.tolist(),
                                "action": action.tolist(), "target_weights": env.action_to_weights(action).tolist()})
                observation, _, _, _, _ = env.step(action)
            return env.get_result(), actions
        result, actions = replay(); again, repeated_actions = replay()
        fingerprints = result_fingerprints(result)
        if fingerprints != result_fingerprints(again) or actions != repeated_actions or len(actions) != 2:
            raise AssertionError("Frozen short-window replay is not repeatable")
        row = summarize_short(result, group=item["group"], seed=item["seed"], scenario=scenario)
        row["model_sha256"] = item["model_sha256"]
        row["comparison_manifest_sha256"] = item["comparison_manifest_sha256"]
        result["metadata"].update(row)
        output = root / "forward_replay/accounts" / row["run_id"]
        output.mkdir(parents=True, exist_ok=False)
        save_result(output, result)
        write(output / "actions.json", actions)
        write(output / "summary.json", row)
        write(output / "repeat_audit.json", {"passed": True, "actions_equal": True, "fingerprints": fingerprints, "passes": 2})
        rows.append(row)
        observations.extend(a["observation"] for a in actions)
    if not model.source_unchanged() or _counters(raw, algorithm) != counters or sha(Path(item["directory"]) / item["model_file"]) != item["model_sha256"]:
        raise AssertionError("Inference modified the original learning state")
    if torch.cuda.is_initialized():
        raise AssertionError("CPU financial replay must not initialize a GPU")
    name = f"{item['group']}__seed{item['seed']}"
    write(root / "forward_replay/model_execution" / (name + ".json"), {"passed": True, "started_at": started,
        "completed_at": now(), "pid": os.getpid(), "affinity": sorted(os.sched_getaffinity(0)),
        "threads": torch.get_num_threads(), "model": item, "counters_before": counters,
        "counters_after": _counters(raw, algorithm), "uniform_inference": model.certificate,
        "observations": observations, "private_requests": 0, "real_orders": 0, "new_training": 0})
    return rows


def run(root, workers=77):
    root = Path(root); protocol = verify(root)
    if not 1 <= workers <= 77:
        raise ValueError("Research CPU pool must be between1and77")
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < workers:
        raise ValueError("Not enough actually available CPUs")
    os.sched_setaffinity(0, allowed[:77])
    load_data(root)
    rows, failures = [], []
    write(root / "forward_replay/execution_start.json", {"at": now(), "pid": os.getpid(),
          "workers": workers, "affinity": sorted(os.sched_getaffinity(0)), "training": False})
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(run_model, {"root": str(root), "model": item, "protocol": protocol}): item
                   for item in protocol["models"]}
        for future in as_completed(futures):
            try:
                rows.extend(future.result())
            except Exception as error:
                failures.append({"model": futures[future], "error": str(error), "type": type(error).__name__})
            write(root / "forward_replay/status.json", {"at": now(), "completed_cases": len(rows),
                  "total_cases": 300, "failures": failures}, exclusive=False)
    if failures:
        raise RuntimeError("Incomplete replay; preserve failed evidence and do not replace with zeros")
    rows.sort(key=lambda row: row["run_id"])
    if len(rows) != 300:
        raise AssertionError("All150models times2costs are mandatory")
    write(root / "forward_replay/summary.json", rows)
    pd.DataFrame(rows).to_csv(root / "forward_replay/summary.csv", index=False, float_format="%.17g")
    write(root / "forward_replay/execution_complete.json", {"passed": True, "at": now(), "models": 150,
        "accounts": 300, "repeated_accounts": 300, "summary_sha256": sha(root / "forward_replay/summary.json"),
        "protocol_sha256": sha(root / "forward_replay/protocol.json"), "private_requests": 0, "real_orders": 0})
    return rows


def parity_worker(task):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(task["gpu"])
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    from sac_runtime.modsac_inference_v2 import create_inference
    root = Path(task["root"]); protocol = task["protocol"]
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("The requested physical V100 must be visible")
    torch.cuda.set_device(0)
    properties = torch.cuda.get_device_properties(0)
    checks = []
    for item in task["models"]:
        raw = load_policy(protocol, item); algorithm = "sac" if item["group"] == "sac" else "modsac"
        before = _counters(raw, algorithm)
        cpu = create_inference(raw, algorithm, "cpu"); gpu = create_inference(raw, algorithm, "cuda:0")
        name = f"{item['group']}__seed{item['seed']}"
        record = read(root / "forward_replay/model_execution" / (name + ".json"))
        observations = np.asarray(record["observations"], dtype=np.float32)
        cpu_raw = np.asarray([cpu.raw_actions(o) for o in observations])
        gpu_raw = np.asarray([gpu.raw_actions(o) for o in observations])
        torch.cuda.synchronize()
        error = float(np.max(np.abs(cpu_raw - gpu_raw)))
        a, b = cpu_raw.astype(np.float32), gpu_raw.astype(np.float32)
        target_error = float(np.max(np.abs(.95 * np.maximum(a, 0) - .95 * np.maximum(b, 0))))
        if (error > protocol["gpu64_math_tolerance"] or target_error > protocol["action_target_tolerance"]
                or before != _counters(raw, algorithm) or not cpu.source_unchanged()):
            raise AssertionError("New observations failed unchanged CPU64/GPU64 inference checks")
        checks.append({"group": item["group"], "seed": item["seed"], "model_sha256": item["model_sha256"],
                       "observations": len(observations), "math_error": error, "target_error": target_error, "passed": True})
        del gpu, cpu, raw
        torch.cuda.empty_cache()
    receipt = {"passed": True, "at": now(), "requested_physical_gpu": task["gpu"], "actual_gpu_name": properties.name,
        "actual_gpu_uuid": str(properties.uuid), "pid": os.getpid(), "models": len(checks), "checks": checks,
        "purpose": "Useful fixed-weight cross-device parity, not training or artificial load", "training_performed": False}
    write(root / "forward_replay" / f"gpu_parity_{task['gpu']}.json", receipt)
    return receipt


def parity(root):
    root = Path(root); protocol = verify(root)
    if not read(root / "forward_replay/execution_complete.json")["passed"]:
        raise ValueError("Financial observations must exist before numerical device checks")
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(parity_worker, {"root": str(root), "protocol": protocol, "gpu": gpu,
                       "models": protocol["models"][gpu::2]}) for gpu in (0, 1)]
        receipts = [future.result() for future in futures]
    if (sum(r["models"] for r in receipts) != 150
            or len({r["actual_gpu_uuid"] for r in receipts}) != 2):
        raise AssertionError("Both physical V100s must actually check75models each")
    write(root / "forward_replay/gpu_parity_complete.json", {"passed": True, "at": now(), "models": 150,
        "actual_devices": [{k: row[k] for k in ("requested_physical_gpu", "actual_gpu_name", "actual_gpu_uuid", "models")}
                           for row in receipts],
        "max_math_error": max(c["math_error"] for r in receipts for c in r["checks"]),
        "max_target_error": max(c["target_error"] for r in receipts for c in r["checks"])})
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "data", "run", "parity"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--fdusd-data", type=Path)
    parser.add_argument("--study-protocol", type=Path)
    parser.add_argument("--study-protocol-sha")
    parser.add_argument("--workers", type=int, default=77)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.root, args.reference, args.fdusd_data, args.study_protocol, args.study_protocol_sha)
    elif args.phase == "data":
        prepare_data(args.root)
    elif args.phase == "run":
        run(args.root, args.workers)
    else:
        parity(args.root)


if __name__ == "__main__":
    main()
