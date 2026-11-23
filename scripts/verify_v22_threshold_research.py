"""Score persistent declines and independently reconstruct each simulated spot ledger."""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_DOWN
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_v22_365d import save_csv, write_json
from prepare_v22_365d_inputs import sha
from prepare_v22_threshold_inputs import OUTPUT


MODELS = ("archived_reference", "corrected_native14d", "corrected_14d", "corrected_28d")
HOUR = 3600
EVENT_COLUMNS = ["pair", "rule", "onset", "onset_utc", "score_hit", "risk_off_in_force_at_onset",
                 "first_score_lead_hours", "first_score_tied", "first_candidate_lead_hours",
                 "price_72h_return_pct", "price_72h_worst_low_pct"]


def score_events(signals, onsets, candles, start, end):
    rows = []
    for (pair, rule), group in signals.groupby(["pair", "rule"]):
        hourly = group.set_index("signal_ts").sort_index()
        bars = candles[pair]
        for onset in onsets.loc[onsets.pair.eq(pair) & onsets.signal_ts.between(
                start, end, inclusive="left"), "signal_ts"]:
            warning = hourly.loc[onset - 24 * HOUR:onset]
            if not np.array_equal(warning.index, np.arange(onset - 24 * HOUR, onset + 1, HOUR)):
                raise ValueError(f"{pair}: incomplete warning interval")
            at = warning.loc[warning.qualifies]
            ready = warning.loc[warning.candidate_refreshed]
            # A score at onset may predict the event, but a gate produced then
            # can first affect the simulated account five minutes later.
            active = bool(warning.iloc[-2].risk_off)
            future = bars.loc[onset:onset + 72 * HOUR - 300]
            if len(future) != 72 * 12:
                raise ValueError(f"{pair}: incomplete price outcome")
            initial = bars.at[onset - 300, "close"]
            rows.append({
                "pair": pair, "rule": rule, "onset": onset,
                "onset_utc": pd.Timestamp(onset, unit="s", tz="UTC").isoformat(),
                "score_hit": not at.empty, "risk_off_in_force_at_onset": active,
                "first_score_lead_hours": (onset - at.index[0]) / HOUR if len(at) else None,
                "first_score_tied": bool(at.iloc[0].tie) if len(at) else None,
                "first_candidate_lead_hours": (onset - ready.index[0]) / HOUR if len(ready) else None,
                "price_72h_return_pct": 100 * (future.close.iloc[-1] / initial - 1),
                "price_72h_worst_low_pct": 100 * (future.low.min() / initial - 1),
            })
    return pd.DataFrame(rows, columns=EVENT_COLUMNS).astype({
        "first_score_tied": "boolean", "first_score_lead_hours": "float64", "first_candidate_lead_hours": "float64"})


def reconstructed_equity(bars, fills, initial, step):
    opening = bars.open.iloc[0]
    lot = Decimal(str(step))
    base = float((Decimal(str(initial / 2 / opening)) / lot).to_integral_value(rounding=ROUND_DOWN) * lot)
    cash = initial - base * opening
    if not fills.side.isin(["BUY", "SELL"]).all() or not fills.kind.isin(["TAKER", "MAKER"]).all():
        raise ValueError("unknown fill direction or execution type")
    np.testing.assert_allclose(fills.notional, fills.quantity * fills.price, rtol=0, atol=1e-9)
    buys = np.where(fills.side == "BUY", 1, -1)
    # Maker fills are timestamped at the completed bar's close. Market trades
    # are stamped at the next executable open; record both in the correct bar.
    activity = pd.DataFrame({
        "bar": fills.ts - 300 * fills.kind.eq("MAKER"),
        "base": buys * fills.quantity,
        "quote": -buys * fills.notional - fills.fee,
    }).groupby("bar").sum()
    if not activity.index.isin(bars.index).all():
        raise ValueError("fill outside the scoring period")
    ledger = activity.reindex(bars.index, fill_value=0).cumsum()
    base_at_close = base + ledger.base
    cash_at_close = cash + ledger.quote
    if base_at_close.min() < -1e-9 or cash_at_close.min() < -1e-8:
        raise ValueError("negative reconstructed spot balance")
    return base_at_close * bars.close + cash_at_close


def check_curve(equity, initial, reported):
    values = np.r_[initial, equity.to_numpy()]
    dd = (1 - values / np.maximum.accumulate(values)).max() * 100
    np.testing.assert_allclose([values[-1] - initial, dd],
                               [reported.net_pnl_quote, reported.max_drawdown_pct], rtol=0, atol=1e-8)


def verify(root):
    inputs = root / "inputs"
    manifest = json.loads((inputs / "market_data_manifest.json").read_text(encoding="utf-8"))
    candles = {}
    for row in manifest["evidence"]:
        path = inputs / row["path"]
        if sha(path) != row["sha256"]:
            raise ValueError(f"market input fingerprint mismatch: {path}")
        candles[row["pair"]] = pd.read_csv(path).set_index("timestamp")
    predictions = root / "predictions"
    for audit in ("training_audit.json", "native14_training_audit.json"):
        training = json.loads((predictions / audit).read_text(encoding="utf-8"))
        for name, expected in training["outputs_sha256"].items():
            if sha(predictions / name) != expected:
                raise ValueError(f"prediction artifact fingerprint mismatch: {name}")
    onsets = pd.read_csv(predictions / "ground_truth_onsets.csv").sort_values(["pair", "signal_ts"])
    if onsets.groupby("pair").signal_ts.diff().dropna().min() < 48 * HOUR:
        raise ValueError("overlapping event onsets")
    records, metrics, checked = [], [], []
    for window in ("annual", "holdout"):
        models = (*MODELS, "matched_native14d") if window == "holdout" else MODELS
        for model in models:
            folder = root / "replay" / window / model
            run = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            start, end = run["start"], run["end_exclusive"]
            for name, digest in run["artifacts"].items():
                if sha(folder / name) != digest:
                    raise ValueError(f"replay artifact fingerprint mismatch: {folder / name}")
            if end + 107 * HOUR > manifest["data_end_exclusive"]:
                raise ValueError("evaluation window reaches immature labels")
            for item in run["score_files"]:
                if sha(predictions / Path(item["path"].replace("\\", "/")).name) != item["sha256"]:
                    raise ValueError("replay used different scores")
            scores = pd.read_csv(folder / "signals.csv.gz", float_precision="round_trip")
            events = score_events(scores, onsets, candles, start, end)
            records.append(events.assign(window=window, model=model))
            summary = pd.read_csv(folder / "summary.csv")
            fills = pd.read_csv(folder / "fills.csv.gz")
            metrics.append(summary.assign(window=window, model=model))
            for (strategy, rule), totals in summary.groupby(["strategy", "rule"]):
                selected = fills.loc[fills.strategy.eq(strategy) & fills.rule.eq(rule)]
                curves = []
                for row in totals.loc[totals.pair.ne("PORTFOLIO")].itertuples(index=False):
                    bars = candles[row.pair].loc[start:end - 300]
                    trades = selected.loc[selected.pair.eq(row.pair)]
                    curve = reconstructed_equity(bars, trades, row.initial_equity, manifest["filters"][row.pair]["step_size"])
                    check_curve(curve, row.initial_equity, row)
                    np.testing.assert_allclose([len(trades), trades.fee.sum(), trades.slippage_cost.sum()],
                                               [row.fills, row.fees_quote, row.slippage_quote], rtol=0, atol=1e-8)
                    curves.append(curve)
                pooled = totals.loc[totals.pair.eq("PORTFOLIO")].iloc[0]
                reserve = 20 if strategy == "Grid" else 0
                check_curve(sum(curves) + reserve, pooled.initial_equity, pooled)
                checked.append({"window": window, "model": model, "strategy": strategy,
                                "rule": rule, "ledgers": len(curves) + 1, "bars_per_ledger": len(curves[0])})
    events = pd.concat(records, ignore_index=True)
    save_csv(root / "event_scores.csv", events)
    grouped = events.groupby(["window", "model", "rule", "pair"])
    save_csv(root / "event_summary.csv", grouped.agg(
        events=("onset", "size"), score_hits=("score_hit", "sum"),
        already_protected=("risk_off_in_force_at_onset", "sum"),
        median_lead_hours_among_hits=("first_score_lead_hours", "median")).reset_index())
    save_csv(root / "economic_summary.csv", pd.concat(metrics, ignore_index=True))
    write_json(root / "ledger_validation.json", {"passed": True, "absolute_tolerance": 1e-8,
               "method": "Rebuild every five-minute equity and portfolio drawdown from fills and public closes.",
               "checks": checked, "source_script_sha256": sha(Path(__file__))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT.parent)
    verify(parser.parse_args().root)
