"""Extend the immutable annual V22 candles with public spot data for a fixed holdout."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import requests

from prepare_v22_365d_inputs import END, FIELDS, ROOT, get, sha, validate


ARCHIVE = ROOT / "results/backtests/v22_365d_20261017/inputs"
OUTPUT = ROOT / "results/backtests/v22_threshold_research/inputs"
HOLDOUT_END = int(pd.Timestamp("2026-11-14", tz="UTC").timestamp())
DATA_END = int(pd.Timestamp("2026-11-19", tz="UTC").timestamp())


def extend(source, destination, prior):
    pair = prior["pair"]
    filename = Path(prior["path"].replace("\\", "/")).name
    archived = source / filename
    if sha(archived) != prior["sha256"] or prior["end_exclusive"] != END:
        raise ValueError(f"{pair}: archive fingerprint or end date mismatch")
    old = pd.read_csv(archived, usecols=FIELDS, float_precision="round_trip")
    validate(old, prior["start"], END)
    batches = []
    cursor = END - 300  # Re-read the archive's final bar to verify the join.
    with requests.Session() as session:
        while cursor < DATA_END:
            rows = get(session, "/api/v3/klines", {
                "symbol": pair.replace("-", ""), "interval": "5m", "limit": 1000,
                "startTime": cursor * 1000, "endTime": DATA_END * 1000 - 1,
            })
            if not rows:
                raise ValueError(f"{pair}: missing public candles at {cursor}")
            frame = pd.DataFrame([[int(row[0]) // 1000, *map(float, row[1:6])]
                                  for row in rows], columns=FIELDS)
            next_cursor = int(frame.timestamp.iloc[-1]) + 300
            validate(frame, cursor, next_cursor)
            if next_cursor > DATA_END:
                raise ValueError(f"{pair}: unrequested future candle")
            batches.append(frame)
            cursor = next_cursor
    extra = pd.concat(batches, ignore_index=True)
    np.testing.assert_allclose(old.iloc[-1], extra.iloc[0], rtol=1e-13, atol=0)
    target = destination / filename
    shutil.copyfile(archived, target)
    with target.open("rb+") as stream:
        stream.seek(-1, 2)
        if stream.read(1) != b"\n":
            stream.write(b"\n")
    extra.iloc[1:].to_csv(target, mode="a", index=False, header=False, float_format="%.17g",
                          lineterminator="\n")
    merged = pd.read_csv(target, float_precision="round_trip")
    validate(merged, prior["start"], DATA_END)
    return {"pair": pair, "path": filename, "sha256": sha(target), "start": prior["start"],
            "end_exclusive": DATA_END, "rows": len(merged), "archive_sha256": prior["sha256"],
            "extension_rows": len(extra) - 1, "public_get_pages": len(batches)}


def prepare(source, output):
    if source.resolve() == output.resolve():
        raise ValueError("Choose an output separate from the immutable archive")
    prior = json.loads((source / "market_data_manifest.json").read_text(encoding="utf-8"))
    manifest = output / "market_data_manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if (saved.get("source_manifest_sha256") != sha(source / manifest.name)
                or saved.get("data_end_exclusive") != DATA_END
                or len(saved["evidence"]) != 4
                or any(sha(output / row["path"]) != row["sha256"] for row in saved["evidence"])):
            raise ValueError("Existing research inputs do not match the locked study")
        return
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output contains an unverified partial dataset")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "inputs"
        staged.mkdir()
        with ThreadPoolExecutor(max_workers=4) as pool:
            evidence = list(pool.map(lambda row: extend(source, staged, row), prior["evidence"]))
        data = {"source": "Binance Spot /api/v3/klines", "source_manifest_sha256": sha(source / manifest.name),
                "holdout_start": END, "holdout_end_exclusive": HOLDOUT_END, "data_end_exclusive": DATA_END,
                "filters": prior["filters"], "filters_as_of": prior["filters_as_of"], "evidence": evidence}
        (staged / manifest.name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            output.rmdir()
        staged.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.archive, args.output)
