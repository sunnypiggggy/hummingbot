"""Compare stricter BTC v23 Grid pause entries against the frozen v22 books."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import backtest_v23_btc_persistence as prior
from btc_v23_policy import grid_admission_evidence, grid_entry_allowed
import evaluate_v23_channel as econ
import train_v23_btc_persistence as train
from v23_interactive_report_data import metric_rows, recover_book


PROFILES = {
    f"score{hours}": dict(score_hours=hours)
    for hours in (10, 12, 16)
} | {
    f"score{hours}_channel{high:g}_vol{vol:g}": dict(score_hours=hours, lower_high_pct=high, max_vol_pct=vol)
    for hours, high, vol in product((12, 16), (1.5, 2.0), (2.0, 2.5))
}
PROTOCOL = {
    "version": "btc-v23-grid-pause-confirmation-v1",
    "model": "Existing BTC-only 120-hour weakness model and monthly frozen October/November probabilities.",
    "scope": "Grid BTC-FDUSD opening and renewing of a buy pause. Retain the prior DCA replay and v22 mechanics.",
    "admission": "A valid prior v23 break can open a new Grid pause if the score met its calibrated entry "
                 "threshold in enough of the trailing 24 closed hours. Optional channel path also admits a "
                 "valid break when the last 72 hourly highs form a lower maximum than the preceding 72-hour "
                 "block, with sufficiently low realized 24-hour volatility.",
    "renewal": "An already active pause renews on any valid prior v23 break. Standard recovery and the "
               "120-hour expiry after the last qualifying break are retained.",
    "execution": "Add a BTC buy pause only. The original independent BTC v23 break detector remains a "
                 "buy-pause backstop. Native v22, per-strategy, inventory and portfolio exits stay enabled.",
    "acceptance": "At both 2 and 4 bps, Grid net PnL through 2026-10-23 17:00 Taipei >= v22 and Grid MDD "
                  "<= v22. Cover the three October gaps in full and all 72 hours of each November leg.",
    "rank": "Among passing cases rank by worst drawdown improvement across costs, then worst net PnL "
            "improvement, then shorter total added protection. The known October, November, and early history "
            "were inspected for this retrospective study.",
    "profiles": PROFILES,
}


def prepare_profiles(archived, market, settings):
    """Each admission and renewal decision uses the BTC hour that just closed."""
    evidence = grid_admission_evidence(archived.score, archived.entry_threshold, market)
    frames = []
    for name, profile in PROFILES.items():
        qualified = grid_entry_allowed(evidence, profile)
        pause = prior.bounded_state(
            archived.weak_now, archived.recovered_now, settings["recovery_hours"],
            settings["max_hours_since_confirmed_break"], eligible=qualified,
        )
        frames.append(archived.assign(gate_id=name, entry_allowed=qualified, persistence_pause=pause,
                                      v23_active=archived.previous_pause | pause).reset_index())
    return pd.concat(frames, ignore_index=True)


def signed_states(frame, native):
    seen = frame.loc[frame.signal_ts.isin(native.index)].copy()
    seen["native_risk_off"] = native.loc[seen.signal_ts, "risk_off"].to_numpy(bool)
    seen["applied_v23"] = seen.v23_active
    seen["combined_risk_off"] = seen.native_risk_off | seen.applied_v23
    return seen


def screen_profiles(frame, signed, legacy):
    states = {name: econ.bar_gates(block) for name, block in frame.groupby("gate_id", sort=False)}
    for state in states.values():
        np.testing.assert_array_equal(state.native_risk_off, signed)
    gaps = prior.review_gaps(legacy, states)
    if len(gaps.gap.unique()) != 3 or not gaps.groupby("gate_id").prior_clear_hours.sum().eq(105).all():
        raise ValueError("The archived October gaps differ from the accepted 28 + 29 + 48 hours")
    screen = gaps.groupby("gate_id", sort=False).covered_hours.sum().rename("october_hours").to_frame()
    for leg in econ.LEGS:
        since, until = econ.WINDOWS[leg]
        screen[leg + "_hours"] = [
            path.loc[(path.index >= since) & (path.index < until), "applied_v23"].sum() / 12
            for path in states.values()
        ]
    screen["coverage_passed"] = (screen.october_hours.eq(105)
                                 & screen[[key + "_hours" for key in econ.LEGS]].eq(72).all(axis=1))
    return states, gaps, screen


def market_inputs(source):
    filters = json.loads((source / "inputs/filters.json").read_text(encoding="utf-8"))
    markets = {pair: econ.read_frame(source / "inputs" / (pair.replace("-", "") + "_5m.csv.gz"))
               for pair in econ.base.PAIRS["grid"]}
    prices = {name[:3].lower(): np.r_[market.open.iat[0], market.close] for name, market in markets.items()}
    return filters, markets, prices


def grid_evidence(source, output, candidates, states, base_states):
    filters, markets, prices = market_inputs(source)
    periods = {key: dict(start=lo, end=hi) for key, (lo, hi) in econ.WINDOWS.items()}
    metrics, coverage, execution = [], [], []
    audit_count = 0
    for gate, bps in product(["native", *candidates], prior.COSTS):
        how = "none" if gate == "native" else "pause"
        if gate == "native":
            path = source / "books" / f"grid_A_{bps}bps"
            state = base_states
        else:
            path = output / "books" / f"grid_{gate}_pause_{bps}bps"
            state = states[gate]
        book = econ.base.read_book(path)
        data, fills, _ = book
        curve, _ = recover_book("grid", bps, "v22" if gate == "native" else "v23",
                                data, fills, markets, filters, data["ts"])
        btc = fills.loc[fills.pair.eq("BTC-FDUSD")]
        buys = btc.loc[btc.side.eq("BUY"), "bar_open"]
        sales = btc.loc[btc.side.eq("SELL")]
        if state.loc[buys, "combined_risk_off"].any() or sales.reason.eq("BTC_PRICE_PROTECTION").any():
            raise ValueError("Grid buy-pause replay authorized a blocked fill or a new liquidation")
        rows = econ.book_metrics("grid", gate, how, bps, book, state, econ.WINDOWS)
        audit_count += len(metric_rows(pd.DataFrame(rows), curve, prices, fills, "grid", bps, gate,
                                       periods, data["ts"], gate, how))
        metrics.extend(rows)
        coverage.extend(econ.coverage_rows("grid", gate, how, bps, book, state))
        for pair, group in fills.loc[fills.side.eq("SELL") & fills.kind.eq("TAKER")].groupby("pair"):
            for reason, receipts in group.groupby("reason"):
                execution.append(dict(gate_id=gate, slippage_bps=bps, pair=pair, reason=reason,
                                      count=len(receipts), quantity=receipts.quantity.sum()))
    return econ.comparison(pd.DataFrame(metrics)), coverage, pd.DataFrame(execution), audit_count


def rank_candidates(grid, screen):
    historical = grid.loc[grid.period.eq("pre_incident") & ~grid.gate_id.eq("native")].copy()
    historical["passes_history"] = (historical.pnl_gain.ge(-econ.TOL)
                                    & historical.drawdown_improvement_pp.ge(-econ.TOL))
    stats = historical.groupby("gate_id").agg(
        cost_scenarios=("slippage_bps", "size"), history_passed=("passes_history", "all"),
        min_drawdown_improvement_pp=("drawdown_improvement_pp", "min"), min_net_gain=("pnl_gain", "min"),
    )
    stats["history_passed"] &= stats.cost_scenarios.eq(len(prior.COSTS))
    rank = screen.join(stats)
    rank["history_passed"] = rank.history_passed.eq(True)
    full = grid.loc[grid.period.eq("full")].groupby("gate_id").incremental_hours.first()
    rank = rank.join(full.rename("additional_pause_hours"))
    return historical, rank.sort_values(
        ["coverage_passed", "history_passed", "min_drawdown_improvement_pp", "min_net_gain", "additional_pause_hours"],
        ascending=[False, False, False, False, True], kind="stable",
    )


def run(source, trend, legacy, market_path, output, workers):
    frozen = json.loads((trend / "decision.json").read_text(encoding="utf-8"))
    expected = trend / "btc_only_signals.csv.gz"
    if frozen["primary_gate"] != "trend_w0_r4" or train.clock.sha(expected) != frozen["files"][expected.name]:
        raise ValueError("The BTC v23 source is not the accepted trend replay")
    input_path = source / "inputs/input_manifest.json"
    if train.clock.sha(input_path) != prior.BASELINE_SHA or frozen["source_inputs_sha256"] != prior.BASELINE_SHA:
        raise ValueError("Different v22 baseline")
    source_manifest = json.loads(input_path.read_text(encoding="utf-8"))
    for name, identity in source_manifest["sha256"].items():
        if train.clock.sha(source / "inputs" / name) != identity:
            raise ValueError(f"Baseline input changed: {name}")
    for name in ("signals.csv.gz", "metrics.csv", "coverage.csv", "october_gaps.csv"):
        if train.clock.sha(trend / name) != frozen["files"][name]:
            raise ValueError(f"Prior candidate file changed: {name}")
    archived = econ.read_frame(expected).loc[lambda f: f.gate_id.eq(frozen["primary_gate"])]
    archive = archived.set_index("signal_ts", verify_integrity=True)
    if set(archive.pair) != {train.btc.PAIR} or not np.array_equal(
            archive.index, np.arange(train.clock.FIRST, train.clock.END, train.clock.HOUR)):
        raise ValueError("The archived forecasts are not a continuous BTC-FDUSD timeline")
    legacy_path = legacy / "btc_only_signals.csv.gz"
    if train.clock.sha(legacy_path) != prior.PARENT_SIGNALS_SHA:
        raise ValueError("The pre-extension BTC reference changed")
    old = econ.read_frame(legacy_path).loc[lambda f: f.gate_id.eq(prior.PREVIOUS_GATE)]
    np.testing.assert_array_equal(old.v23_active, archive.previous_pause)
    np.testing.assert_array_equal(old.signal_ts, archive.index)
    book = output / "books"
    book.mkdir(parents=True)
    train.clock.write_json(output / "protocol.json", PROTOCOL)
    signed = econ.read_frame(source / "inputs/hourly.csv.gz")
    native = signed.loc[signed.arm.eq("A") & signed.pair.eq(train.btc.PAIR)].set_index("signal_ts", verify_integrity=True)
    historical = signed_states(old, native)
    historical_bars = econ.bar_gates(historical)
    original = prepare_profiles(archive, train.btc.verified_source(market_path), frozen)
    applied = signed_states(original, native)
    states, gaps, screen = screen_profiles(applied, historical_bars.native_risk_off, historical_bars)
    econ.write_frame(screen.reset_index(), output / "coverage_screen.csv")
    econ.write_frame(gaps, output / "october_gaps.csv")
    candidates = screen.loc[screen.coverage_passed].index.tolist()
    if not candidates:
        raise ValueError("No Grid profile preserved all 105 + 144 protection hours")
    with TemporaryDirectory(dir=output) as temp:
        inputs = Path(temp)
        econ.prepare_inputs(source / "inputs", inputs, signed, applied, candidates)
        jobs = [("grid", name, "pause", bps, inputs / name, book) for name, bps in product(candidates, prior.COSTS)]
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            list(pool.map(econ.economic_book, jobs))
    baseline = historical_bars.copy()
    baseline["applied_v23"] = baseline["incremental"] = False
    baseline["combined_risk_off"] = baseline.native_risk_off
    grid, cover, liquidations, audit_count = grid_evidence(source, output, candidates, states, baseline)
    history, ranking = rank_candidates(grid, screen)
    gate = ranking.index[0]
    for name, frame in (("historical_validation", history), ("ranking", ranking.reset_index()),
                        ("grid_liquidations", liquidations)):
        econ.write_frame(frame, output / f"{name}.csv")
    signed_dca = econ.read_frame(trend / "signals.csv.gz").loc[lambda f: f.gate_id.eq(frozen["primary_gate"])]
    econ.write_frame(pd.concat([applied, signed_dca], ignore_index=True), output / "signals.csv.gz")
    econ.write_frame(pd.concat([original, archived], ignore_index=True), output / "btc_only_signals.csv.gz")
    old_metrics = econ.read_frame(trend / "metrics.csv")
    prior_cases = old_metrics.loc[old_metrics.gate_id.isin(["native", frozen["primary_gate"]])]
    dca = prior_cases.loc[prior_cases.strategy.eq("dca")]
    for bps in prior.COSTS:
        name = f"dca_{frozen['primary_gate']}_pause_{bps}bps"
        prior.previous.archive_copy(trend / "books" / name, book / name)
    econ.write_frame(pd.concat([grid, dca], ignore_index=True), output / "metrics.csv")
    econ.write_frame(prior_cases, output / "previous_metrics.csv")
    dca_cover = econ.read_frame(trend / "coverage.csv").loc[lambda f: f.strategy.eq("dca") &
                                                              f.gate_id.isin(["native", frozen["primary_gate"]])]
    econ.write_frame(pd.concat([pd.DataFrame(cover), dca_cover], ignore_index=True), output / "coverage.csv")
    train.clock.write_json(output / "decision.json", dict(
        primary_gate=gate, dca_gate=frozen["primary_gate"], grid_history=True,
        grid_profile=PROFILES[gate], actions={"grid": "pause", "dca": "pause"},
        history_passed=bool(ranking.at[gate, "history_passed"]), november_captured=True,
        source_inputs_sha256=prior.BASELINE_SHA, old_signals_sha256=prior.PARENT_SIGNALS_SHA,
        previous_decision_sha256=train.clock.sha(trend / "decision.json"),
        independently_reconciled_periods=audit_count, family=frozen["family"], entry=frozen["entry"],
        entry_hours=frozen["entry_hours"], recovery_hours=frozen["recovery_hours"],
        max_hours_since_confirmed_break=frozen["max_hours_since_confirmed_break"],
        peak_drawdown_pct=frozen["peak_drawdown_pct"], focused=True,
        max_weekly_return_pct=frozen["max_weekly_return_pct"], max_rebound_pct=frozen["max_rebound_pct"],
        confirmation_hours=frozen["confirmation_hours"], october_review=frozen["october_review"],
        prior_october_gap_hours=105., covered_october_gap_hours=105.,
        training_manifest_sha256=frozen["training_manifest_sha256"], protocols_sha256=frozen["protocols_sha256"],
        files={p.name: train.clock.sha(p) for p in sorted(output.iterdir()) if p.is_file()},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=econ.base.DEFAULT)
    parser.add_argument("--trend", type=Path, default=train.OUT / "trend")
    parser.add_argument("--legacy", type=Path, default=prior.previous.OUT)
    parser.add_argument("--market", type=Path, default=train.btc.SOURCE)
    parser.add_argument("--output", type=Path, default=train.OUT / "grid_optimization")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.source, args.trend, args.legacy, args.market, args.output, args.workers)
