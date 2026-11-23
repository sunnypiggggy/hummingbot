"""Offline, paired comparison of the protected FDUSD Grid and two inventory-retention rules."""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import backtest_grid_v22_recovery_counters_2026 as grid


STRATEGIES = {"grid": 0., "half": .5, "full": 1.}


def trend_signals(frame: pd.DataFrame) -> pd.DataFrame:
    """Use complete UTC hours. A decision is available at the next 5m bar's open."""
    ts = frame.timestamp
    if not ts.diff().dropna().eq(300).all() or not ts.mod(300).eq(0).all():
        raise ValueError("trend signal requires contiguous, aligned 5m bars")
    hourly = frame.groupby(ts // 3600 * 3600).agg(
        high=("high", "max"), low=("low", "min"), close=("close", "last"), bars=("timestamp", "size"))
    hourly = hourly.loc[hourly.bars.eq(12)].copy()
    hourly["decision_ts"] = hourly.index + 3600
    hourly["prior_24h_high"] = hourly.high.shift(1).rolling(24).max()
    hourly["confirmed_level"] = hourly.prior_24h_high.shift(1)
    hourly["prior_12h_low"] = hourly.low.shift(1).rolling(12).min()
    hourly["sma20"] = hourly.close.rolling(20).mean()
    hourly["sma20_rising"] = hourly.sma20 > hourly.sma20.shift(1)
    breakout = ((hourly.close.shift(1) > hourly.confirmed_level) &
                (hourly.close > hourly.confirmed_level) & hourly.sma20_rising)
    breakdown = hourly.close < hourly.prior_12h_low
    # Emit one entry per trend episode, even when the risk gate vetoes its entry.
    active = False
    states, entries, exits = [], [], []
    for can_enter, can_exit in zip(breakout, breakdown):
        entering = bool(can_enter and not active)
        exiting = bool(can_exit and active)
        active = entering or (active and not exiting)
        states.append(active)
        entries.append(entering)
        exits.append(exiting)
    hourly["market_trend"] = states
    hourly["enter"] = entries
    hourly["exit"] = exits
    return hourly.reset_index(drop=True)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def timestamp(value: str) -> int:
    if value.isdecimal():
        return int(value)
    return int(pd.to_datetime(value, utc=True).timestamp())


def read_inputs(args):
    start, end = timestamp(args.start), timestamp(args.end)
    if start >= end or start % 300 or end % 300:
        raise ValueError("start/end must be ordered, aligned 5m UTC boundaries")
    filter_path = args.filters or args.inputs / "market_data_manifest.json"
    raw = json.loads(filter_path.read_text(encoding="utf-8"))
    filters_raw = raw["filters"] if "filters" in raw else raw["pairs"]
    prices, trends, sources, filters = {}, {}, {}, {}
    for pair in grid.v22.PAIRS:
        price_path = args.inputs / f"binance_{pair}_5m.csv"
        frame = pd.read_csv(price_path)
        grid.validate_frame(frame, pair)
        if frame.timestamp.iloc[0] > start - 26 * 3600 or frame.timestamp.iloc[-1] < end - 300:
            raise ValueError(f"{pair}: insufficient 5m data or hourly trend warmup")
        prices[pair] = frame[frame.timestamp < end]
        trends[pair] = trend_signals(prices[pair])
        sources[pair] = {"path": str(price_path.resolve()), "sha256": digest(price_path)}
        filters[pair] = {key: float(filters_raw[pair][key]) for key in
                         ("tick_size", "step_size", "minimum_notional")}
    source = pd.read_csv(args.signals)
    signal_arm = args.signal_arm
    if "arm" not in source:
        source["arm"] = signal_arm
    source = source[source.arm.eq(signal_arm)].copy()
    if source.empty or source.duplicated(["pair", "signal_ts"]).any():
        raise ValueError("missing arm or duplicate gate observations")
    flags = source.risk_off.astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if flags.isna().any():
        raise ValueError("invalid risk_off value")
    source["risk_off"] = flags
    earliest = (start - 300) // 3600 * 3600
    latest = (end - 600) // 3600 * 3600
    expected = np.arange(earliest, latest + 1, 3600)
    for pair in grid.v22.PAIRS:
        part = source.loc[source.pair.eq(pair) & source.signal_ts.between(earliest, latest), "signal_ts"]
        if not np.array_equal(np.sort(part.to_numpy()), expected):
            raise ValueError(f"{pair}: hourly risk gate coverage incomplete for requested window")
    for key, path in (("hourly_risk", args.signals), ("filters", filter_path)):
        sources[key] = {"path": str(path.resolve()), "sha256": digest(path)}
    return start, end, prices, trends, source, filters, sources


def replay(strategy, prices, trends, source, filters, signal_arm, start, end):
    curves, fills, events, _ = grid.replay_grid(
        prices, source, filters, signal_arm, start, end,
        trend_signals=trends, retain_fraction=STRATEGIES[strategy])
    for part in (curves, fills, events):
        part.insert(0, "strategy", strategy)
    return curves, fills, events


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    compression = {"method": "gzip", "compresslevel": 1, "mtime": 0} if path.suffix == ".gz" else None
    frame.to_csv(path, index=False, float_format="%.17g", compression=compression, lineterminator="\n")


def run(args):
    start, end, prices, trends, source, filters, sources = read_inputs(args)
    args.output.mkdir(parents=True, exist_ok=True)
    args_by_strategy = [(s, prices, trends, source, filters, args.signal_arm, start, end) for s in STRATEGIES]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=min(len(STRATEGIES), args.workers)) as pool:
            jobs = [pool.submit(replay, *values) for values in args_by_strategy]
            data = [job.result() for job in jobs]
    else:
        data = [replay(*values) for values in args_by_strategy]
    for index, name in enumerate(("equity_5m", "trade_fills", "execution_events")):
        write_csv(args.output / f"{name}.csv.gz", pd.concat([row[index] for row in data], ignore_index=True))
    write_csv(args.output / "trend_signals.csv.gz", pd.concat([
        frame.assign(pair=p) for p, frame in trends.items()], ignore_index=True))
    metrics = []
    for strategy, (curve, fills, events) in zip(STRATEGIES, data):
        for pair in (*grid.v22.PAIRS, "PORTFOLIO"):
            if pair == "PORTFOLIO":
                initial = 420.
                equity = curve.groupby("ts").equity.sum() + 20.
                trades, transitions = fills, events
            else:
                initial = 200.
                equity = curve.loc[curve.pair.eq(pair), "equity"]
                trades = fills[fills.pair.eq(pair)] if len(fills) else fills
                transitions = events[events.pair.eq(pair)] if len(events) else events
            kinds = transitions.get("kind", pd.Series(dtype=str))
            metrics.append(dict(strategy=strategy, pair=pair, initial_equity=initial,
                                final_equity=equity.iloc[-1], net_pnl=equity.iloc[-1]-initial,
                                return_pct=100*(equity.iloc[-1]/initial-1), max_drawdown_pct=grid.max_dd(equity, initial),
                                fills=len(trades), fees=trades.get("fee", pd.Series(dtype=float)).sum(),
                                slippage=trades.get("slippage_cost", pd.Series(dtype=float)).sum(),
                                trend_entries=kinds.eq("TREND_ENTER").sum(), trend_exits=kinds.eq("TREND_EXIT").sum(),
                                trend_risk_exits=kinds.eq("TREND_RISK_EXIT").sum(), skipped=kinds.eq("TREND_SKIPPED").sum()))
    summary = pd.DataFrame(metrics)
    write_csv(args.output / "summary.csv", summary)
    grid.write_json(args.output / "run_manifest.json", {
        "schema": "offline-grid-trend-retention-v1", "start": start, "end_exclusive": end,
        "sources": sources, "signal_arm": args.signal_arm, "grid_params": grid.PARAMS,
        "source_sha256": {path.name: digest(path) for path in (Path(__file__), Path(grid.__file__))},
        "reserve_fdusd": 20., "pair_capital_fdusd": 200., "retain_fractions": STRATEGIES,
        "trend_rules": {"signal": "closed UTC 1h; two closes above first bar's previous 24h highest high; SMA20 rising on confirmation",
                        "exit": "hourly close below previous 12h low; sell remaining legal retained amount at next 5m open",
                        "signal_execution": "next 5m open after hourly close; same boundary timestamp; v22 gate delayed 5m as archived",
                        "on_entry": "no purchase; fixed owned units quantized down; skip if below ordinary 10 FDUSD floor",
                        "switch": "cancel old ordinary orders at open; first new grid generation at following 5m close",
                        "half": "usual Grid buys, sells limited to unreserved base; no active market buy upon signal",
                        "full": "no ordinary Grid buys or sells while trend position active",
                        "risk": "pair/portfolio and v22 exits precede trend, no new entry until next distinct trend episode",
                        "expiry": "48h excess sale supersedes trend reservation, reducing it if needed"},
        "execution": {"maker_fee": 0., "taker_fee": .001, "taker_slippage_bps": 2,
                      "historical_queue_or_partial_fills": False, "fomc_event_replay": False,
                      "grid_refresh_seconds": 7200, "guard_healthy_cycles_approx": "three 5m bars"},
    })
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--signals", required=True, type=Path)
    parser.add_argument("--signal-arm", default="A")
    parser.add_argument("--filters", type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", default=3, type=int)
    run(parser.parse_args())
