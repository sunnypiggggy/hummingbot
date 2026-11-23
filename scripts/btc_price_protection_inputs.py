"""Build pinned, offline BTC price-protection experiment inputs without training a model."""

from __future__ import annotations

import argparse
from contextlib import closing
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from backtest_v22_365d import save_csv
import v22_rolling_inputs as rolling
from v22_rolling_identity import snapshot_sha256


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/backtests/btc_price_protection_20261122"
SOURCE = ROOT / "results/backtests/v22_threshold_research"
ACCEPTANCE = ROOT / "results/ops/v22_rolling_20261122/acceptance.json"
OBSERVED = ROOT / "results/ops/v22_month_diagnosis_20261122/observed_signals.csv"
EARLIER_REPLAY = ROOT / "results/backtests/grid_trend_retention_inputs"
OCI_PREFIX = STUDY / "source_evidence/oci_native_gate_1330.csv.gz"
END = int(pd.Timestamp("2026-11-22T17:00:00+08:00").timestamp())
START = END - 360 * rolling.DAY
BTC_MULTIPLIER = 0.95


def donchian(frame):
    """A close breaks the preceding 20 hourly lows or restores above highs and SMA200."""
    hours = rolling.features.hourly_bars({"BTC-FDUSD": frame})["BTC-FDUSD"]
    low = hours.low.shift(1).rolling(20).min()
    high = hours.high.shift(1).rolling(20).max()
    average = hours.close.rolling(200).mean()
    enter = hours.close.lt(low)
    recover = hours.close.gt(high) & hours.close.gt(average)
    changes = pd.Series(np.nan, index=hours.index)
    changes.loc[enter] = 1.0
    changes.loc[recover] = 0.0
    closed = hours.index.as_unit("ns").asi8 // 10**9 + rolling.HOUR
    return pd.Series(
        changes.ffill().fillna(0.0).astype(bool).to_numpy(), index=closed, name="price_protection"
    )


def load_signed(source, accepted):
    signed = source / "signed_reference"
    lock = rolling._json(signed / "shadow_lock.json")
    sha = rolling.sha256_file(signed / "models/xgboost_long_risk_gate_v22_weekly.joblib")
    if sha != accepted["model_sha256"] or lock["model_sha256"] != sha:
        raise ValueError("Original model does not match the accepted release")
    audit = rolling._json(source / "predictions/signed_extension_audit.json")
    archive = signed / "portable_models.tar.gz"
    if (
        audit["release_id"] != accepted["release_sha256"]
        or rolling.sha256_file(archive) != audit["portable_archive_sha256"]
    ):
        raise ValueError("Portable archive provenance mismatch")
    with tarfile.open(archive) as models:
        bundle = json.load(models.extractfile("portable_manifest.json"))
        if bundle["source_joblib_sha256"] != sha:
            raise ValueError("Portable models not bound to the original joblib")
        for pair, item in bundle["pairs"].items():
            for week in item["weeks"]:
                native = models.extractfile(week["ubj_file"]).read()
                if hashlib.sha256(native).hexdigest() != week["model_sha256"]:
                    raise ValueError(f"{pair}: signed weekly native model hash mismatch")
                model = XGBClassifier(n_jobs=1)
                model.load_model(bytearray(native))
                probe = np.zeros((1, len(item["features"])), dtype=np.float32)
                if (
                    abs(
                        float(model.predict_proba(probe, validate_features=False)[0, 1])
                        - week["zero_probe_probability"]
                    )
                    > 1e-7
                ):
                    raise ValueError(f"{pair}: native model probability differs from original runtime")
                week["model"] = model
    rolling.v22.validate_weekly_bundle(bundle)
    fields = ("fold", "test_start", "test_end", "train_cutoff", "model_sha256", "entry_threshold")
    schedule = {
        pair: [{k: w[k] for k in fields} for w in item["weeks"] if w["test_start"] < END]
        for pair, item in bundle["pairs"].items()
    }
    if snapshot_sha256(schedule) != accepted["input_provenance"]["signed_weeks_sha256"]:
        raise ValueError("Signed weekly thresholds, dates or model digests differ from the accepted release")
    return bundle, lock


def scaled_bundle(bundle):
    """Change only the BTC comparand. Recovery and rollover are the native shared-counter gate."""
    btc = bundle["pairs"]["BTC-FDUSD"]
    weeks = [
        dict(week, entry_threshold=float(week["entry_threshold"]) * BTC_MULTIPLIER) for week in btc["weeks"]
    ]
    return {**bundle, "pairs": {**bundle["pairs"], "BTC-FDUSD": {**btc, "weeks": weeks}}}


def input_frames(db, source, lock):
    rolling._seed(db, source / "inputs")
    seed = rolling._json(source / "inputs/market_data_manifest.json")
    earliest = {row["pair"]: row["start"] for row in seed["evidence"]}
    warm = lock["effective_start"] // rolling.DAY * rolling.DAY - 135 * rolling.DAY
    with requests.Session() as public:
        return {
            p: rolling._market(db, public, p, warm if p in rolling.v22.PAIRS else earliest[p], END)
            for p in rolling.MARKETS
        }


def verify_prices(frames, accepted):
    # Independently match the actual 13:30 UTC+8 worker snapshot, including
    # most of the publicly fetched extension, before using its extra 3h30 tail.
    left = int(pd.Timestamp(accepted["start"]).timestamp())
    right = int(pd.Timestamp(accepted["end"]).timestamp())
    for pair, frame in frames.items():
        selected = frame.loc[frame.timestamp.between(left, right, inclusive="left"), rolling.COLUMNS]
        digest = hashlib.sha256(np.ascontiguousarray(selected, dtype="<f8").tobytes()).hexdigest()
        if digest != accepted["input_provenance"]["candle_sha256"][pair]:
            raise ValueError(f"{pair}: price history differs from accepted replay")


def verify_earlier_replay(states, accepted):
    archive_path = EARLIER_REPLAY / "hourly_signals.csv.gz"
    archived_manifest = rolling._json(EARLIER_REPLAY / "manifest.json")
    if (
        rolling.sha256_file(archive_path) != archived_manifest["hourly_signals_sha256"]
        or archived_manifest["signed_model_sha256"] != accepted["model_sha256"]
    ):
        raise ValueError("Earlier signed replay archive failed integrity verification")
    archived = pd.read_csv(archive_path, float_precision="round_trip")
    fields = ["pair", "arm", "signal_ts", "fold", "threshold", "probability", "risk_off", "transition"]
    expected = archived[fields].sort_values(["pair", "signal_ts"]).reset_index(drop=True)
    compared = states[states.signal_ts <= archived.signal_ts.max()][fields]
    pd.testing.assert_frame_equal(
        expected, compared.sort_values(["pair", "signal_ts"]).reset_index(drop=True), check_exact=True
    )
    if archived.signal_ts.max() < END - 30 * rolling.DAY:
        raise ValueError("A gap remains between archive coverage and observed signals")


def accepted_probabilities(states, accepted):
    """Use the worker's exact numeric prefix, then extend with the signed model."""
    raw = gzip.decompress(OCI_PREFIX.read_bytes())
    sha = hashlib.sha256(raw).hexdigest()
    if sha != accepted["input_provenance"]["gate_signals_sha256"]:
        raise ValueError("Original OCI gate evidence differs from the accepted worker manifest")
    native = pd.read_csv(BytesIO(raw), float_precision="round_trip")
    cutoff = int(pd.Timestamp(accepted["end"]).timestamp())
    mask = states.signal_ts < cutoff
    local = states[mask].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        local.drop(columns="probability"), native.drop(columns="probability"), check_exact=True
    )
    delta = (local.probability - native.probability).abs()
    info = {
        "native_gate_prefix_sha256": sha,
        "native_gate_prefix_rows": len(native),
        "local_recomputed_probability_rounding_differences": int(delta.ne(0).sum()),
        "maximum_absolute_probability_difference": float(delta.max()),
        "source_gate_prefix_path": OCI_PREFIX.relative_to(ROOT).as_posix(),
    }
    states = states.copy()
    states.loc[mask, "probability"] = native.probability.to_numpy()
    return states, info


def replay_gate(scores, panel, bundle):
    columns = ["pair", "signal_ts", "last_complete_4h_ts", *rolling.STRUCTURE]
    joined = scores.merge(panel[columns], on=["pair", "signal_ts"], how="left", validate="one_to_one")
    output = []
    for pair, block in joined.groupby("pair", sort=False):
        state = rolling.recovery.CounterState()
        schedule = {w["fold"]: w for w in bundle["pairs"][pair]["weeks"]}
        for row in block.itertuples(index=False):
            week = schedule[row.fold]
            # Both experiments use the native A shared recovery counter.
            gate = rolling.recovery.step(
                state,
                arm="A",
                pair=pair,
                probability=row.probability,
                threshold=week["entry_threshold"],
                ts=row.signal_ts,
                structure_ts=row.last_complete_4h_ts,
                structure=tuple(getattr(row, k) for k in rolling.STRUCTURE),
                fold=row.fold,
                boundary=week["test_start"],
            )
            output.append({k: gate[k] for k in scores.columns})
    return pd.DataFrame(output, columns=scores.columns)


def make_hours(db, frames, bundle, lock, accepted):
    local = rolling._signals(db, frames, bundle, lock["effective_start"], END)
    verify_earlier_replay(local, accepted)
    states, native_info = accepted_probabilities(local, accepted)
    panel = rolling.v22.build_inference_panel({p: frames[p] for p in rolling.v22.PAIRS})
    pd.testing.assert_frame_equal(replay_gate(states, panel, bundle), states, check_exact=True)
    changed = replay_gate(states, panel, scaled_bundle(bundle))
    eth = states.pair.eq("ETH-FDUSD")
    pd.testing.assert_frame_equal(states[eth], changed[eth], check_exact=True)
    pd.testing.assert_frame_equal(
        states[["pair", "signal_ts", "probability", "fold"]],
        changed[["pair", "signal_ts", "probability", "fold"]],
        check_exact=True,
    )
    changed = changed.assign(arm="B")
    hourly = pd.concat([states, changed], ignore_index=True)
    weeks = {(p, w["fold"]): w for p, item in bundle["pairs"].items() for w in item["weeks"]}
    matched = [weeks[key] for key in zip(hourly.pair, hourly.fold)]
    hourly["native_threshold"] = [w["entry_threshold"] for w in matched]
    hourly["week_model_sha256"] = [w["model_sha256"] for w in matched]
    hourly["release_sha256"] = accepted["release_sha256"]
    hourly["model_sha256"] = accepted["model_sha256"]
    protection = donchian(frames["BTC-FDUSD"])
    hourly["price_protection"] = hourly.pair.eq("BTC-FDUSD") & protection.loc[hourly.signal_ts].to_numpy()
    hourly["decision_ts"] = hourly.signal_ts + rolling.BAR
    return hourly, native_info


def verify_observed(hourly, path):
    observed = pd.read_csv(path, float_precision="round_trip").query("window_role == 'primary'")
    check = observed.merge(
        hourly[hourly.arm.eq("A")],
        on=["pair", "signal_ts"],
        suffixes=("_live", "_replay"),
        how="left",
        validate="one_to_one",
    )
    for field in ("probability", "threshold", "risk_off"):
        if not np.array_equal(check[field + "_live"], check[field + "_replay"]):
            raise ValueError(f"Observed native gate mismatch for {field}")
    expected = np.arange(END - 30 * rolling.DAY, END, rolling.HOUR)
    if set(check.pair) != set(rolling.v22.PAIRS) or any(
        not np.array_equal(group.signal_ts.sort_values(), expected) for _, group in check.groupby("pair")
    ):
        raise ValueError("Observed final-month time coverage incomplete")
    timed = check[check.gate_event.notna() & check.available_at.notna()]
    producer_delay = timed.available_at - timed.signal_ts
    if not producer_delay.between(0, rolling.BAR).all():
        raise ValueError("A retained producer event was unavailable at the assumed five-minute decision time")
    return {
        "hours_per_pair": len(expected),
        "fields_exact": ["probability", "threshold", "risk_off"],
        "producer_event_counts": check.groupby("pair").gate_event.count().astype(int).to_dict(),
        "known_producer_delay_seconds": {
            p: (g.available_at - g.signal_ts).astype(int).tolist() for p, g in timed.groupby("pair")
        },
        "model_comparison": "Observed states at signal timestamp match. +300 s is the economic replay convention. Only event hours have producer timing evidence.",
    }


def build(destination, source=SOURCE):
    accepted = rolling._json(ACCEPTANCE)["runs"]["current"]
    with threadpool_limits(limits=1), closing(sqlite3.connect(":memory:")) as db:
        rolling._schema(db)
        bundle, lock = load_signed(source, accepted)
        frames = input_frames(db, source, lock)
        verify_prices(frames, accepted)
        hourly, prefix = make_hours(db, frames, bundle, lock, accepted)
    observed = verify_observed(hourly, OBSERVED)
    filters = rolling._json(source / "inputs/market_data_manifest.json")["filters"]
    if snapshot_sha256(filters) != accepted["input_provenance"]["market_filters_sha256"]:
        raise ValueError("Filters differ from the verified 2026-11-22 exchange snapshot")
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        staging = Path(temp)
        for p, frame in frames.items():
            window = frame.loc[frame.timestamp.between(START, END, inclusive="left"), rolling.COLUMNS]
            rolling._validate(window, START, END, p)
            save_csv(staging / f"{p.replace('-','')}_5m.csv.gz", window)
        save_csv(staging / "hourly.csv.gz", hourly)
        (staging / "filters.json").write_text(json.dumps(filters, indent=2) + "\n", encoding="utf8")
        manifest = {
            "start": START,
            "end_exclusive": END,
            "market_rows_per_pair": (END - START) // rolling.BAR,
            "release_sha256": accepted["release_sha256"],
            "model_sha256": accepted["model_sha256"],
            "signed_weeks_sha256": accepted["input_provenance"]["signed_weeks_sha256"],
            "signed_start": lock["effective_start"],
            "signed_end": lock["effective_end"],
            "source_market": "Binance public spot 5m klines with pinned archive seed; no synthetic bars",
            "market_seed_manifest_sha256": rolling.sha256_file(source / "inputs/market_data_manifest.json"),
            "filters_observed_at": accepted["input_provenance"]["filters_as_of"],
            "filters_sha256": snapshot_sha256(filters),
            **prefix,
            "earlier_gate_source_sha256": rolling.sha256_file(EARLIER_REPLAY / "hourly_signals.csv.gz"),
            "earlier_gate_comparison": "Independent local recomputation matches every field of the earlier research archive. OCI numeric probabilities run through native gates; last 30 days also checked against Report.",
            "price_sha256_at_earlier_window_verified": accepted["input_provenance"]["candle_sha256"],
            "accepted_manifest_sha256": accepted["manifest_sha256"],
            "warmup_from": int(frames["BTC-FDUSD"].timestamp.min()),
            "gate_initialization": "Separate native state for each arm and pair, from first signed week",
            "price_initialization": "False at prehistory start; enter after 20 prior closed hours, recover after SMA200 is available",
            "arm_B_btc_threshold_scale": BTC_MULTIPLIER,
            "execution_lag_seconds": rolling.BAR,
            "observed_parity": observed,
            "observed_source_sha256": rolling.sha256_file(OBSERVED),
            "sha256": {p.name: rolling.sha256_file(p) for p in staging.iterdir()},
        }
        (staging / "input_manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        for p in sorted(staging.iterdir(), key=lambda p: p.name == "input_manifest.json"):
            p.replace(destination / p.name)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY / "inputs")
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2))
