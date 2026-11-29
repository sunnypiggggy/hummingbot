#!/usr/bin/env python3
"""Extend the signed weekly reference books to the full November trigger window."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

import numpy as np
import pandas as pd

import backtest_btc_price_protection as ledger
from backtest_v23_btc_persistence import BASELINE_SHA
from btc_v23_live import FrozenSignal
from v22_rolling_inputs import COLUMNS, HOUR, MARKETS, _release, _schema, _signals, _validate


WEEK_FIELDS = ("fold", "test_start", "test_end", "train_cutoff", "model_sha256", "entry_threshold")
GATES = ("BTC-FDUSD", "ETH-FDUSD")
BOOK_FILES = ("balances.npz", "fills.csv.gz", "events.csv.gz")
WINDOW_START = ledger.timestamp("2026-11-11 00:00")
WINDOW_END = ledger.timestamp("2026-11-25 00:00")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frame(path):
    return pd.read_csv(path, float_precision="round_trip")


def save_frame(data, path):
    data.to_csv(path, index=False, float_format="%.17g", lineterminator="\n",
                compression={"method": "gzip", "compresslevel": 1, "mtime": 0})


def verify_archive(source):
    manifest_path = source / "input_manifest.json"
    if digest(manifest_path) != BASELINE_SHA:
        raise ValueError("Expected the already signed native 360-day archive")
    manifest = json.loads(manifest_path.read_bytes())
    if (manifest["start"] != ledger.START or manifest["end_exclusive"] != ledger.END
            or manifest["execution_lag_seconds"] != ledger.BAR):
        raise ValueError("The archive uses a different accounting window or execution lag")
    for name, sha256 in manifest["sha256"].items():
        if Path(name).name != name or digest(source / name) != sha256:
            raise ValueError(f"Invalid archived input {name}")
    return manifest


def verify_bundles(root, identities, native, archive, end):
    proofs, first_bundle, reference = {}, None, None
    first = int(archive["signed_start"])
    for release, model in identities:
        production, bundle = _release({"release_sha256": release, "model_sha256": model}, root)
        if production["effective_start"] != first or production["effective_end"] < end:
            raise ValueError(f"Signed v22 package {release[:16]} does not cover the complete window")
        signatures = {}
        for pair in GATES:
            signatures[pair] = [tuple(week[field] for field in WEEK_FIELDS)
                                for week in bundle["pairs"][pair]["weeks"] if week["test_start"] < end]
            archived = native.loc[native.pair.eq(pair) & native.arm.eq("A")].sort_values("signal_ts")
            observed = np.arange(first, ledger.END, HOUR)
            if not np.array_equal(archived.signal_ts, observed):
                raise ValueError(f"Missing original native hours for {pair}")
            for fold, start, stop, _cutoff, model_hash, threshold in signatures[pair]:
                part = archived.loc[archived.signal_ts.between(start, stop, inclusive="left")]
                if not (part.fold.eq(fold).all() and part.week_model_sha256.eq(model_hash).all()
                        and part.threshold.eq(threshold).all()):
                    raise ValueError(f"Signed package changed historical {pair} forecast")
        current = (production["execution_policy_sha256"], signatures)
        if reference is None:
            first_bundle, reference = bundle, current
        elif current != reference:
            raise ValueError("v22 current and candidate releases differ within the replay window")
        proofs[release] = {"model_sha256": model, "execution_policy_sha256": current[0]}
    return first_bundle, reference[1], proofs


def load_candles(db, source, output, archive, end):
    collected = {}
    for pair in MARKETS:
        name = f"{pair.replace('-', '')}_5m.csv.gz"
        old = frame(source / name)
        warm = int(archive["warmup_from"]) if pair in GATES else ledger.START
        history = pd.DataFrame.from_records(db.execute(
            "SELECT ts,o,h,l,c,v FROM candles WHERE pair=? AND ts>=? AND ts<? ORDER BY ts",
            (pair, warm, end),
        ), columns=COLUMNS)
        _validate(history, warm, end, pair)
        cached_archive = history.loc[history.timestamp.between(ledger.START, ledger.END, inclusive="left")]
        np.testing.assert_array_equal(old, cached_archive, err_msg=f"{pair} cache disagrees with signed archive")
        stitched = pd.concat([old, history.loc[history.timestamp.ge(ledger.END)]], ignore_index=True)
        _validate(stitched, ledger.START, end, pair)
        save_frame(stitched, output / name)
        if pair in GATES:
            collected[pair] = history
    return collected


def extend_signals(db, candles, native, bundle, signatures, identities, archive, end):
    recomputed = _signals(db, candles, bundle, int(archive["signed_start"]), end)
    fields = ("fold", "threshold", "risk_off", "transition")
    inferred = {}
    for pair in GATES:
        first = int(archive["signed_start"])
        original = native.loc[native.pair.eq(pair) & native.arm.eq("A")].set_index("signal_ts").sort_index()
        current = recomputed.loc[recomputed.pair.eq(pair)].set_index("signal_ts").sort_index()
        np.testing.assert_array_equal(current.index, np.arange(first, end, HOUR))
        pd.testing.assert_frame_equal(original[list(fields)], current.loc[original.index, list(fields)],
                                      check_dtype=False, check_exact=True)
        np.testing.assert_allclose(original.probability, current.loc[original.index, "probability"],
                                   rtol=0, atol=4e-9, err_msg=f"{pair} causal replay changed archived scores")
        current["week_model_sha256"] = ""
        for _fold, start, stop, _cutoff, weight, _threshold in signatures[pair]:
            current.loc[(current.index >= start) & (current.index < stop), "week_model_sha256"] = weight
        suffix = current.loc[current.index >= ledger.END].reset_index()
        if not suffix.week_model_sha256.str.fullmatch(r"[a-f0-9]{64}").all():
            raise ValueError(f"Unsigned appended native observations for {pair}")
        release, model = identities[0]
        inferred[pair] = suffix.assign(
            release_sha256=release, model_sha256=model, price_protection=False,
            native_threshold=suffix.threshold, decision_ts=suffix.signal_ts + ledger.BAR,
        )
    return pd.concat([native, *inferred.values()], ignore_index=True)


def run_book_task(task):
    strategy, case, inputs, books, end = task
    old_end = ledger.END
    try:
        # Each isolated worker uses the established book builder with its extended close.
        ledger.END = end
        arm = "A" if case == "native" else "D"
        name = ledger.run_book((strategy, arm, 2, inputs, books, None))
        if case == "candidate":
            (books / name).rename(books / f"{strategy}_candidate_exit_2bps")
    finally:
        ledger.END = old_end


def verify_book_prefix(original, extended, end):
    old, old_fills, old_events = ledger.read_book(original)
    later, fills, events = ledger.read_book(extended)
    expected = np.arange(ledger.START, end + ledger.BAR, ledger.BAR)
    np.testing.assert_array_equal(later["ts"], expected)
    if old.keys() != later.keys():
        raise ValueError("Extended book lost archived balance series")
    for key in old:
        np.testing.assert_array_equal(old[key], later[key][:len(old[key])], err_msg=key)
    prefix_fills = fills.loc[fills.bar_open.lt(ledger.END)].reset_index(drop=True)
    prefix_events = events.loc[events.ts.lt(ledger.END)].reset_index(drop=True)
    pd.testing.assert_frame_equal(old_fills, prefix_fills, check_dtype=False, check_exact=True)
    pd.testing.assert_frame_equal(old_events, prefix_events, check_dtype=False, check_exact=True)
    return {"marks": len(old["ts"]), "fills": len(old_fills), "events": len(old_events)}


def run(args):
    source = args.archive / "inputs"
    archive = verify_archive(source)
    native = frame(source / "hourly.csv.gz")
    bundle, signatures, v22_releases = verify_bundles(args.v22, args.v22_identity, native, archive, WINDOW_END)
    candidate = FrozenSignal(args.original / "release", args.v23_release)
    seal = json.loads((args.original / "release" / "weekly_evidence.json").read_bytes())
    if seal["replay_input_manifest_sha256"] != BASELINE_SHA or seal["replay_end_exclusive"] != ledger.END:
        raise ValueError("The signed BTC candidate was audited against another original archive")
    output = args.output
    inputs, books = output / "inputs", output / "books"
    inputs.mkdir(parents=True)
    books.mkdir()
    shutil.copyfile(source / "filters.json", inputs / "filters.json")
    with closing(sqlite3.connect(args.cache)) as db:
        _schema(db)
        observed = load_candles(db, source, inputs, archive, WINDOW_END)
        hourly = extend_signals(db, observed, native, bundle, signatures, args.v22_identity, archive, WINDOW_END)
    save_frame(hourly, inputs / "hourly.csv.gz")
    original_hourly = hourly.loc[hourly.arm.eq("A")].copy()
    tasks = []
    for strategy in ledger.PAIRS:
        for case in ("native", "candidate"):
            folder = output / "execution" / strategy / case
            folder.mkdir(parents=True)
            for path in inputs.iterdir():
                if path.name != "hourly.csv.gz":
                    (folder / path.name).hardlink_to(path)
            decisions = original_hourly.assign(price_protection=False)
            if case == "candidate":
                btc = decisions.pair.eq("BTC-FDUSD")
                decisions.loc[btc, "price_protection"] = candidate.state.loc[decisions.loc[btc, "signal_ts"],
                                                                            strategy].to_numpy(bool)
            save_frame(decisions, folder / "hourly.csv.gz")
            tasks.append((strategy, case, folder, books, WINDOW_END))
    print("Verified signed market and state extension, starting four independent books", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_book_task, tasks))
    prefix_parity = {folder.name: verify_book_prefix(args.original / "books" / folder.name, folder, WINDOW_END)
                     for folder in sorted(books.iterdir())}
    manifest = {
        "schema": "btc-november-continuous-replay/1",
        "archived_input_sha256": BASELINE_SHA,
        "start": ledger.START,
        "archive_end_exclusive": ledger.END,
        "window_start": WINDOW_START,
        "end_exclusive": WINDOW_END,
        "slippage_bps": 2,
        "candidate_release_sha256": args.v23_release,
        "candidate_weekly_evidence_sha256": digest(args.original / "release" / "weekly_evidence.json"),
        "v22_releases": v22_releases,
        "inputs_sha256": {file.name: digest(file) for file in sorted(inputs.iterdir())},
        "books_sha256": {folder.name: {name: digest(folder / name) for name in BOOK_FILES}
                         for folder in sorted(books.iterdir())},
        "archive_books_sha256": {folder.name: {name: digest(args.original / "books" / folder.name / name)
                                              for name in BOOK_FILES} for folder in sorted(books.iterdir())},
        "prefix_parity": prefix_parity,
        "suffix_market_provenance": "Binance public spot closed 5m kline API, four original pairs; archived filters",
        "suffix_rows_per_pair": (WINDOW_END - ledger.END) // ledger.BAR,
        "suffix_signals": "signed native v22 weekly models and original causal weekly v23 inference",
    }
    path = output / "extended_manifest.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"Extended books and archived prefix independently verified: {digest(path)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--v22", type=Path, required=True)
    parser.add_argument("--v22-identity", action="append", nargs=2, required=True)
    parser.add_argument("--v23-release", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    run(parser.parse_args())
