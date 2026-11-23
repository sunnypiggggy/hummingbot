"""Replay new BTC-only pause protection with the original sell confirmation."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import backtest_v23_exit_confirmation as previous
from btc_v23_policy import bounded_state, focused_price_conditions
import evaluate_v23_channel as econ
import train_v23_btc_persistence as train
from v23_interactive_report_data import metric_rows, recover_book


BASELINE_SHA = "d210d5bbc0f566d83e8a53b14721b97c05ac38adc169349e9033baa277c3c892"
PARENT_SIGNALS_SHA = "381c7c5e81a02a6fbfbb544ca289b300e2f7d39e1258aa1ff2f171380538114b"
PREVIOUS_GATE = "confirm4"
REVIEW = tuple(map(econ.base.timestamp, ("2026-10-06 00:00", "2026-10-25 00:00")))
COSTS = (2, 4)
BOOK_ACTIONS = {"grid": "exit", "dca": "pause"}
FOCUSED_PROFILES = {
    f"focus_{entry}_dd{depth}_r{recovery}": dict(entry=entry, peak_drawdown_pct=depth, recovery_hours=recovery)
    for entry, depth, recovery in product(("q90", "q95"), (5, 6), (36, 48))
}
FOCUSED_PROTOCOL = {
    "version": "v23-btc-persistence-confirmed-break",
    "family": "weak120",
    "profiles": FOCUSED_PROFILES,
    "entry": "A closed BTC candle below the preceding 20 closed hourly lows and EMA168, "
             "at the configured drawdown from the preceding 14-day high, with score at or above its calibrated threshold.",
    "recovery": train.PROTOCOL["recovery"],
    "max_hours_since_confirmed_break": 120,
    "renewal": "Start or renew on a newly confirmed qualifying candle. Release on confirmed recovery or 120 hours after "
               "the last qualifying candle. The separate original BTC v23 pause and exit can remain active.",
    "selection": "Spring ranking and a separate October full-coverage comparison. This follow-up was designed "
                 "after inspecting the first backtest and the known October and November events.",
}
TREND_PROFILES = {
    f"trend_w{weekly}_r{rebound}": dict(entry="q95", peak_drawdown_pct=5, recovery_hours=48,
                                       max_weekly_return_pct=weekly, max_rebound_pct=rebound)
    for weekly, rebound in product((0, -1), (4, 8))
}
TREND_PROTOCOL = {
    **FOCUSED_PROTOCOL,
    "version": "v23-btc-persistence-weekly-trend-check",
    "profiles": TREND_PROFILES,
    "additional_entry": "Seven-day return at or below the configured limit. Close no more than the configured rebound "
                        "above the lowest price in the prior 72 completed hours.",
    "selection": "Focus on recovery from short corrections and deep rebounds observed in the January–February replay. "
                 "Compare October full coverage and historical net return and drawdown at both costs. "
                 "This follow-up uses known backtest outcomes.",
}
REBOUND_PROFILES = {
    f"rebound_{pct}_h{hours}": dict(**TREND_PROFILES["trend_w0_r4"], fast_rebound_pct=pct, fast_recovery_hours=hours)
    for pct, hours in product((12, 15), (4, 8))
}
REBOUND_PROTOCOL = {
    **TREND_PROTOCOL,
    "version": "v23-btc-persistence-strong-rebound-release",
    "profiles": REBOUND_PROFILES,
    "early_recovery": "After the last qualifying break, the specified consecutive closes must be above EMA48, "
                      "at or above the recovery rebound percentage from the previous 72 closed hourly lows, "
                      "and with score <= q70. Normal recovery and freshness conditions remain active.",
    "selection": "Compare whether a fast-rebound recovery preserves the earlier crash/rebound trading path and October "
                 "full coverage. Parameters were refined with knowledge of the backtested events.",
}


def persistence_state(qualifies, recovered, entry_hours, recovery_hours):
    if entry_hours < 1 or recovery_hours < 1 or len(qualifies) != len(recovered):
        raise ValueError("Invalid weak-market confirmation inputs")
    active, entered, cleared = False, 0, 0
    history = np.empty(len(qualifies), dtype=bool)
    for i, (weak, rebound) in enumerate(zip(qualifies, recovered, strict=True)):
        if active:
            cleared = cleared + 1 if rebound else 0
            if cleared >= recovery_hours:
                active, entered, cleared = False, 0, 0
        else:
            entered = entered + 1 if weak else 0
            if entered >= entry_hours:
                active = True
        history[i] = active
    return history


def signals(training, market_path, old, native, profile_protocol=None):
    manifest = json.loads((training / "manifest.json").read_text(encoding="utf-8"))
    if any(train.clock.sha(training / name) != h for name, h in manifest["files"].items()):
        raise ValueError("Training evidence differs from reloaded forecasts")
    if json.loads((training / "protocol.json").read_text(encoding="utf-8")) != train.PROTOCOL:
        raise ValueError("Replay protocol differs from training")
    archive = old / "btc_only_signals.csv.gz"
    if train.clock.sha(archive) != PARENT_SIGNALS_SHA:
        raise ValueError("Previous BTC-only guard identity changed")
    legacy = econ.read_frame(archive)
    legacy = legacy.loc[legacy.gate_id.eq(PREVIOUS_GATE)].set_index("signal_ts", verify_integrity=True)
    prediction = econ.read_frame(training / "predictions.csv.gz")
    market = train.btc.verified_source(market_path)
    price = market.close
    ema = train.averages(price)
    down = price.lt(ema[168]) & (ema[48].diff(24).lt(0) | price.pct_change(24).le(-.02))
    support_break, peak_drawdown, weekly, rebound, recovering = focused_price_conditions(market)
    families = [(profile_protocol["family"], profile_protocol["profiles"])] if profile_protocol else [
        (family, {f"{family}_{key}": settings for key, settings in train.PROFILES.items()})
        for family in train.HORIZONS
    ]
    result = []
    for family, profiles in families:
        scores = prediction.loc[prediction.family.eq(family)]
        if set(scores.pair) != {train.btc.PAIR} or not np.array_equal(scores.signal_ts, legacy.index):
            raise ValueError("BTC-only archive and new forecasts differ in timing or market")
        for gate, settings in profiles.items():
            frame = scores.assign(gate_id=gate, entry_threshold=scores[settings["entry"]],
                                  recovery_threshold=scores.q70)
            above = frame.score.ge(frame.entry_threshold)
            frame["recovered_now"] = frame.score.le(frame.recovery_threshold) & recovering.loc[frame.signal_ts].to_numpy()
            if profile_protocol:
                deep = peak_drawdown.ge(settings["peak_drawdown_pct"])
                entry = support_break & deep
                if "max_weekly_return_pct" in settings:
                    entry &= weekly.le(settings["max_weekly_return_pct"]) & rebound.le(settings["max_rebound_pct"])
                frame["weak_now"] = above & entry.loc[frame.signal_ts].to_numpy()
                fast = None
                if "fast_rebound_pct" in settings:
                    sharp = price.gt(ema[48]) & rebound.ge(settings["fast_rebound_pct"])
                    fast = frame.score.le(frame.recovery_threshold) & sharp.loc[frame.signal_ts].to_numpy()
                frame["persistence_pause"] = bounded_state(
                    frame.weak_now, frame.recovered_now, settings["recovery_hours"],
                    profile_protocol["max_hours_since_confirmed_break"], fast, settings.get("fast_recovery_hours", 0),
                )
            else:
                frame["weak_now"] = above & down.loc[frame.signal_ts].to_numpy()
                frame["persistence_pause"] = persistence_state(
                    frame.weak_now, frame.recovered_now, train.PROTOCOL["entry_hours"], settings["recovery_hours"],
                )
            for source, target in (("v23_active", "previous_pause"), ("exit_confirmed", "exit_confirmed"),
                                   ("confirmation_hours", "confirmation_hours"), ("support", "support"),
                                   ("episode_start", "episode_start")):
                frame[target] = legacy[source].to_numpy()
            frame["first_eligible_ts"] = frame.signal_ts + econ.BAR
            frame["v23_active"] = frame.previous_pause | frame.persistence_pause
            result.append(frame)
    original = pd.concat(result, ignore_index=True)
    applied = original.loc[original.signal_ts.isin(native.index)].copy()
    applied["native_risk_off"] = native.loc[applied.signal_ts, "risk_off"].to_numpy(bool)
    applied["applied_v23"] = applied.v23_active
    applied["combined_risk_off"] = applied.native_risk_off | applied.applied_v23
    if (applied.exit_confirmed & ~applied.previous_pause).any():
        raise ValueError("Previous exit mask escaped the original BTC-only episode")
    return original, applied


def review_gaps(archive, states):
    before = archive.loc[archive.index.to_series().between(*REVIEW, inclusive="left")]
    off = ~before.combined_risk_off.to_numpy(bool)
    bounds = np.flatnonzero(np.diff(np.r_[False, off, False]))
    result = []
    for gate, state in states.items():
        for i, (left, right) in enumerate(bounds.reshape(-1, 2), 1):
            gap = before.index[left:right]
            covered = state.loc[gap, "combined_risk_off"]
            remaining = np.flatnonzero(np.diff(np.r_[False, ~covered.to_numpy(), False]))
            result.append(dict(gate_id=gate, gap=i, start=int(gap[0]), end=int(gap[-1])+econ.BAR,
                               prior_clear_hours=len(gap)/12, covered_hours=covered.sum()/12,
                               uncovered_hours=(~covered).sum()/12,
                               longest_clear_hours=max((b-a for a, b in remaining.reshape(-1, 2)), default=0)/12))
    return pd.DataFrame(result)


def replay_book(job):
    strategy, gate, bps, inputs, books = job
    if strategy == "grid":
        return previous.grid_book((gate, bps, inputs, books))
    return econ.economic_book((strategy, gate, BOOK_ACTIONS[strategy], bps, inputs, books))


def qualify(frame):
    return frame.pnl_gain.ge(-econ.TOL) & frame.drawdown_improvement_pp.gt(econ.TOL)


def rank_spring(metrics):
    rows = []
    spring = metrics.loc[metrics.period.eq("spring") & ~metrics.gate_id.eq("native")]
    for gate, group in spring.groupby("gate_id", sort=True):
        weak = min(group.return_gain_pct.min(), group.drawdown_improvement_pp.min())
        rows.append(dict(gate_id=gate, passed=bool(qualify(group).all()), worst_delta_pp=float(weak),
                         worst_drawdown_delta_pp=float(group.drawdown_improvement_pp.min()),
                         average_return_gain_pct=float(group.return_gain_pct.mean())))
    return pd.DataFrame(rows).sort_values(
        ["passed", "worst_delta_pp", "worst_drawdown_delta_pp", "average_return_gain_pct", "gate_id"],
        ascending=[False, False, False, False, True],
    )


def run(source, old, training, market, output, workers, audit_existing=False, profile_protocol=None):
    input_manifest = source / "inputs/input_manifest.json"
    if train.clock.sha(input_manifest) != BASELINE_SHA:
        raise ValueError("Wrong v22 or market baseline")
    for name, identity in json.loads(input_manifest.read_text(encoding="utf-8"))["sha256"].items():
        if train.clock.sha(source / "inputs" / name) != identity:
            raise ValueError(f"Replay input changed: {name}")
    signed = econ.read_frame(source / "inputs/hourly.csv.gz")
    native = signed.loc[signed.arm.eq("A") & signed.pair.eq("BTC-FDUSD")].set_index("signal_ts", verify_integrity=True)
    original, applied = signals(training, market, old, native, profile_protocol)
    latest = {gate: econ.bar_gates(rows) for gate, rows in applied.groupby("gate_id", sort=False)}
    prior = econ.read_frame(old / "signals.csv.gz")
    prior = prior.loc[prior.gate_id.eq(PREVIOUS_GATE)]
    original_bars = econ.bar_gates(prior)
    for states in latest.values():
        np.testing.assert_array_equal(states.native_risk_off, original_bars.native_risk_off)
    gaps = review_gaps(original_bars, latest)
    books = output / "books"
    report_frames = {"btc_only_signals.csv.gz": original, "signals.csv.gz": applied, "october_gaps.csv": gaps}
    if audit_existing:
        if (output / "decision.json").exists():
            raise ValueError("Replay already published a decision")
        for name, frame in report_frames.items():
            pd.testing.assert_frame_equal(econ.read_frame(output / name), frame.reset_index(drop=True),
                                          check_dtype=False, check_exact=True)
    else:
        books.mkdir(parents=True)
        if profile_protocol:
            train.clock.write_json(output / "focused_protocol.json", profile_protocol)
        for name, frame in report_frames.items():
            econ.write_frame(frame, output / name)
        with TemporaryDirectory(dir=output) as work:
            inputs = Path(work)
            econ.prepare_inputs(source / "inputs", inputs, signed, applied, latest)
            for gate, subset in applied.groupby("gate_id"):
                path = inputs / gate / "hourly.csv.gz"
                rows = econ.read_frame(path)
                exit_map = subset.set_index("signal_ts").exit_confirmed
                own = rows.pair.eq("BTC-FDUSD")
                rows[previous.CONFIRMATION_FIELD] = False
                rows.loc[own, previous.CONFIRMATION_FIELD] = exit_map.loc[rows.loc[own, "signal_ts"]].to_numpy(bool)
                econ.write_frame(rows, path)
            tasks = [(strategy, gate, bps, inputs / gate, books)
                     for strategy, gate, bps in product(BOOK_ACTIONS, latest, COSTS)]
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                list(pool.map(replay_book, tasks))
    metrics, cover, comparison_october = [], [], []
    audit_count = 0
    native_bars = original_bars.copy()
    native_bars["incremental"] = native_bars["applied_v23"] = False
    native_bars["combined_risk_off"] = native_bars.native_risk_off
    periods = {name: dict(start=lo, end=hi) for name, (lo, hi) in econ.WINDOWS.items()}
    filters = json.loads((source / "inputs/filters.json").read_text(encoding="utf-8"))
    for strategy, bps in product(BOOK_ACTIONS, COSTS):
        action = BOOK_ACTIONS[strategy]
        pair, peer = econ.base.PAIRS[strategy]
        markets = {name: econ.read_frame(source / "inputs" / (name.replace("-", "") + "_5m.csv.gz"))
                   for name in (pair, peer)}
        prices = {name.split("-")[0].lower(): np.r_[m.open.iat[0], m.close] for name, m in markets.items()}
        baseline = econ.base.read_book(source / "books" / f"{strategy}_A_{bps}bps")
        old_book = econ.base.read_book(old / "books" / f"{strategy}_{PREVIOUS_GATE}_{action}_{bps}bps")
        for gate, states in {"native": native_bars, PREVIOUS_GATE: original_bars, **latest}.items():
            how = "none" if gate == "native" else action
            if gate == "native":
                book = baseline
            elif gate == PREVIOUS_GATE:
                book = old_book
            else:
                book = econ.base.read_book(books / f"{strategy}_{gate}_{action}_{bps}bps")
            fills = book[1]
            exits = fills.loc[fills.reason.eq("BTC_PRICE_PROTECTION")]
            if gate in latest:
                allowed = applied.loc[applied.gate_id.eq(gate)].set_index("signal_ts")
                exit_at = ((exits.bar_open-econ.BAR) // train.clock.HOUR) * train.clock.HOUR
                if (not allowed.loc[exit_at, "exit_confirmed"].all()
                        or allowed.loc[exit_at, "native_risk_off"].any()
                        or (strategy == "dca" and len(exits))):
                    raise ValueError("A pause-only signal authorized a sale")
            calc = econ.book_metrics(strategy, gate, how, bps, book, states, econ.WINDOWS)
            metrics.extend(calc)
            variant = "v22" if gate == "native" else "v23"
            marked, _ = recover_book(strategy, bps, variant, book[0], fills, markets, filters, book[0]["ts"])
            audit_count += len(metric_rows(pd.DataFrame(calc), marked, prices, fills, strategy, bps, gate,
                                           periods, book[0]["ts"], gate, how))
            cover.extend(econ.coverage_rows(strategy, gate, how, bps, book, states))
            october = previous.audit.marks(book[0], 20. if strategy == "grid" else 0., *REVIEW)
            sold = exits.loc[exits.bar_open.between(*REVIEW, inclusive="left")]
            comparison_october.append(dict(strategy=strategy, slippage_bps=bps, gate_id=gate, **october,
                                           direct_exits=len(sold), direct_qty=float(sold.quantity.sum())))
    result = econ.comparison(pd.DataFrame(metrics))
    # Lock parameters without considering the October gap or November case results.
    ranking = rank_spring(result.loc[result.gate_id.isin(latest)])
    coverage_hours = gaps.groupby("gate_id", sort=False).agg(
        covered=("covered_hours", "sum"), uncovered=("uncovered_hours", "sum"),
    )
    ranking = ranking.join(coverage_hours, on="gate_id")
    locked_candidate = ranking.gate_id.iat[0]
    validation = result.loc[result.gate_id.isin(latest) & result.period.isin(econ.HISTORICAL)].copy()
    validation["passes_history"] = qualify(validation)
    ranking = ranking.join(validation.groupby("gate_id").passes_history.agg(["sum", "all"])
                           .rename(columns={"sum": "history_pass_count", "all": "history_passed"}), on="gate_id")
    full_coverage = ranking.loc[ranking.uncovered.eq(0)]
    if profile_protocol in (TREND_PROTOCOL, REBOUND_PROTOCOL):
        full_coverage = full_coverage.sort_values(["history_passed", "history_pass_count"], ascending=False, kind="stable")
    candidate = full_coverage.gate_id.iat[0] if profile_protocol and len(full_coverage) else locked_candidate
    coverage = pd.DataFrame(cover)
    leg_checks = coverage.loc[coverage.gate_id.eq(candidate) & coverage.state.eq("applied_v23")]
    captured = bool(len(leg_checks) == 8 and leg_checks.captured.all())
    checked = validation.loc[validation.gate_id.eq(candidate)]
    strict = bool(len(checked) == 12 and checked.passes_history.all())
    for name, frame in dict(metrics=result, coverage=coverage, october_replay=pd.DataFrame(comparison_october),
                            spring_ranking=ranking, historical_validation=validation).items():
        econ.write_frame(frame, output / f"{name}.csv")
    if profile_protocol:
        family, profile = profile_protocol["family"], candidate
        settings = profile_protocol["profiles"][profile]
    else:
        family, profile = candidate.split("_")
        settings = train.PROFILES[profile]
    gap_hours = gaps.loc[gaps.gate_id.eq(candidate), "covered_hours"]
    hashes = {name: train.clock.sha(output / name) for name in ("signals.csv.gz", "btc_only_signals.csv.gz",
              "metrics.csv", "october_gaps.csv", "coverage.csv", "spring_ranking.csv", "historical_validation.csv")}
    if profile_protocol:
        hashes["focused_protocol.json"] = train.clock.sha(output / "focused_protocol.json")
    train.clock.write_json(output / "decision.json", dict(
        primary_gate=candidate, spring_locked_gate=locked_candidate, family=family, profile=profile, **settings,
        focused=bool(profile_protocol),
        max_hours_since_confirmed_break=profile_protocol["max_hours_since_confirmed_break"] if profile_protocol else None,
        entry_hours=1 if profile_protocol else train.PROTOCOL["entry_hours"], confirmation_hours=4,
        source_inputs_sha256=BASELINE_SHA, old_signals_sha256=PARENT_SIGNALS_SHA,
        training_manifest_sha256=train.clock.sha(training / "manifest.json"),
        protocols_sha256=train.clock.sha(training / "protocol.json"), files=hashes,
        october_review=dict(start=REVIEW[0], end=REVIEW[1]),
        prior_october_gap_hours=float(gaps.loc[gaps.gate_id.eq(candidate), "prior_clear_hours"].sum()),
        covered_october_gap_hours=float(gap_hours.sum()), november_captured=captured, history_passed=strict,
        independently_reconciled_periods=audit_count,
        engine_sha256={name: train.clock.sha(Path(engine.__file__)) for name, engine in (
            ("grid", econ.base.grid), ("execution", econ.base), ("stage", previous))},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=econ.base.DEFAULT)
    parser.add_argument("--old", type=Path, default=previous.OUT)
    parser.add_argument("--training", type=Path, default=train.OUT / "training")
    parser.add_argument("--market", type=Path, default=train.btc.SOURCE)
    parser.add_argument("--output", type=Path, default=train.OUT / "economics")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--audit-existing", action="store_true", help="Verify existing replay books and resume the summary")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--focused", action="store_const", dest="protocol", const=FOCUSED_PROTOCOL)
    mode.add_argument("--trend-filter", action="store_const", dest="protocol", const=TREND_PROTOCOL)
    mode.add_argument("--fast-recovery", action="store_const", dest="protocol", const=REBOUND_PROTOCOL)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.source, args.old, args.training, args.market, args.output, args.workers, args.audit_existing, args.protocol)
