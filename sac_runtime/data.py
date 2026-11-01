"""Verified public ETHFDUSD data; never joins or substitutes a USDT market."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from scripts.crypto_rl_data import BASE_DATA, OHLCV, _archive, _repair_gaps

SYMBOL = "ETHFDUSD"
START = pd.Timestamp("2023-08-05T00:00:00Z")
END = pd.Timestamp("2026-10-31T00:00:00Z")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                                    default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def archive_jobs(directory, start=START, end=END):
    directory = Path(directory)
    jobs = []
    month = start.replace(day=1)
    while month < end:
        following = month + pd.offsets.MonthBegin(1)
        if following <= end:
            suffix = f"monthly/klines/{SYMBOL}/1h/{SYMBOL}-1h-{month:%Y-%m}.zip"
            jobs.append((f"{BASE_DATA}/{suffix}", directory / "raw" / suffix))
        else:
            for day in pd.date_range(max(start, month), end, freq="D", inclusive="left"):
                suffix = f"daily/klines/{SYMBOL}/1h/{SYMBOL}-1h-{day:%Y-%m-%d}.zip"
                jobs.append((f"{BASE_DATA}/{suffix}", directory / "raw" / suffix))
        month = following
    return jobs


def validate_frame(frame, start=START, end=END):
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("Timezone-aware ETHFDUSD hourly candles required")
    frame = frame.loc[(frame.index >= start) & (frame.index < end)].copy()
    expected = pd.date_range(start, end, freq="h", inclusive="left", name="timestamp")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Duplicate or unordered real ETHFDUSD hours")
    if not frame.index.equals(expected):
        raise ValueError(f"Incomplete ETHFDUSD data: missing {len(expected.difference(frame.index))} hours")
    if list(frame.columns) != OHLCV or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Finite OHLCV in documented order required")
    if (frame[OHLCV[:4]] <= 0).any().any() or (frame.volume < 0).any():
        raise ValueError("Invalid nonpositive price or negative volume")
    if ((frame.high < frame[["open", "close", "low"]].max(axis=1)) |
            (frame.low > frame[["open", "close", "high"]].min(axis=1))).any():
        raise ValueError("Inconsistent OHLC candle")
    return frame


def prepare(directory, offline=False, workers=12):
    """Checksum each archive, repair only from public REST, then fail on gaps."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "dataset.pkl.gz"
    manifest_path = directory / "manifest.json"
    if target.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("symbol") != SYMBOL or sha(target) != manifest.get("dataset_sha256"):
            raise ValueError("Frozen ETHFDUSD dataset identity/hash mismatch")
        return manifest
    frames, evidence, missing = [], [], []
    jobs = archive_jobs(directory)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_archive, url, path, offline): (url, path) for url, path in jobs}
        for future in as_completed(futures):
            frame, proof = future.result()
            evidence.append(proof)
            if frame is not None:
                frames.append(frame)
            else:
                missing.append(proof)
            print(f"archives {len(evidence)}/{len(jobs)}", flush=True)
    frame = (pd.concat(frames).sort_index() if frames else
             pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([], tz="UTC", name="timestamp")))
    frame = frame.loc[(frame.index >= START) & (frame.index < END)]
    if frame.index.has_duplicates:
        raise ValueError("Official archives overlap; no silent duplicate drop")
    expected = pd.date_range(START, END, freq="h", inclusive="left", name="timestamp")
    frame, repairs = _repair_gaps(frame, expected, {"binance_symbol": SYMBOL}, directory, offline)
    frame = validate_frame(frame)
    dataset = {"assets": {SYMBOL: {"symbol": "ETH", "quote": "FDUSD", "binance_symbol": SYMBOL}},
               **{"hourly_" + field: frame[[field]].rename(columns={field: SYMBOL}) for field in OHLCV}}
    with target.open("xb") as handle:
        with gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as zipped:
            pickle.dump(dataset, zipped, protocol=5)
    manifest = {"schema": "eth-fdusd-hourly-dataset-v1", "symbol": SYMBOL, "quote": "FDUSD",
                "start": str(START), "end_exclusive": str(END), "hours": len(expected),
                "dataset_sha256": sha(target), "built_at": now(), "interpolated": False,
                "usdt_substitution": False, "archive_evidence": sorted(evidence, key=lambda e: e["url"]),
                "missing_archives_repaired_from_rest": missing, "rest_repairs": repairs,
                "warmup_days": 200, "first_feature_day": "2024-02-21T00:00:00Z"}
    write_json(manifest_path, manifest)
    return manifest


def load(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("symbol") != SYMBOL or sha(directory / "dataset.pkl.gz") != manifest["dataset_sha256"]:
        raise ValueError("ETHFDUSD dataset failed identity/hash verification")
    with gzip.open(directory / "dataset.pkl.gz", "rb") as stream:
        dataset = pickle.load(stream)  # Only our checksum-pinned local dataset; never remote pickle.
    if set(dataset["assets"]) != {SYMBOL}:
        raise ValueError("Dataset must contain ETHFDUSD exclusively")
    frame = pd.concat([dataset["hourly_" + f][SYMBOL].rename(f) for f in OHLCV], axis=1)
    validate_frame(frame)
    return dataset, manifest
