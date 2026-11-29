#!/usr/bin/env python3
"""Build side-by-side BTC v22/v23 charts from the verified continuous November books."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import evaluate_v23_channel as replay
from btc_v23_live import FrozenSignal, _project_history
from render_btc_november_full_png import BOOK_SUFFIX, WINDOW_END, _lifecycle, _protecting_branch, _verify_replay
from render_btc_v23_november_png import SLIPPAGE, TAIPEI, risk_intervals
from render_v22_backtest_png_windows import sha256_file
from v23_interactive_report_data import lifecycle_marks, recover_book


WINDOW_START = int(datetime(2026, 11, 3, tzinfo=TAIPEI).timestamp())
MARK_COUNT = (WINDOW_END - WINDOW_START) // replay.BAR + 1


def _chart_events(state, marks, *, variant, strategy, branch=None, scores=None, challenger=None):
    _, events = _lifecycle(
        state, marks, variant=variant, strategy=strategy, branch=branch, protective_scores=scores,
        challenger=challenger, window_start=WINDOW_START, window_end=WINDOW_END,
    )
    first_trigger = True
    in_window = []
    for event in events:
        event["version"] = variant
        stamp = event["timestamp"]
        if event["kind"] == "signal_on":
            if stamp < WINDOW_START:
                when = datetime.fromtimestamp(stamp, TAIPEI).strftime("%m/%d %H:%M")
                event["kind"] = "carry_in"
                event["source_timestamp"] = stamp
                event["timestamp"] = WINDOW_START
                event["text"] = f"沿用 {when} 启动的保护"
            elif first_trigger:
                first_trigger = False
                event["text"] = "窗口首次触发｜" + event["text"]
        elif stamp < WINDOW_START:
            continue
        elif event["kind"] == "backstop_on":
            event["text"] = event["text"].replace("后备通道触发", "后备接续保护", 1)
        in_window.append(event)
    return in_window


def _book_curves(root, strategy, version, pair, markets, filters, axis):
    path = root / "books" / f"{strategy}_{BOOK_SUFFIX[version]}"
    raw, fills, book_events = replay.base.read_book(path)
    curves, _ = recover_book(strategy, SLIPPAGE, version, raw, fills, markets, filters, axis)
    marks = [mark for mark in lifecycle_marks(strategy, SLIPPAGE, version, book_events, fills, markets, axis)
             if mark["pair"] == pair]
    if not np.isfinite(curves["btcEquity"]).all() or (curves["btcEquity"] <= 0).any():
        raise ValueError(f"Invalid marked equity for {version} {strategy}")
    return raw["BTC_price"], curves["btcEquity"], marks


def build_report(root: Path, manifest_sha: str, release: Path, release_sha256: str, output: Path):
    from render_btc_november_overlay_png import render_comparison

    metadata = _verify_replay(root, manifest_sha, release_sha256)
    if (metadata["slippage_bps"] != SLIPPAGE or metadata["start"] > WINDOW_START
            or len(metadata["prefix_parity"]) != 4
            or sha256_file(release / "weekly_evidence.json") != metadata["candidate_weekly_evidence_sha256"]):
        raise ValueError("Invalid comparison scope or signed weekly evidence")
    if any(book["marks"] != 103681 for book in metadata["prefix_parity"].values()):
        raise ValueError("Archived replay parity is incomplete")
    model = FrozenSignal(release, release_sha256)
    anchor = model.anchor
    scores = (_project_history(model.seed, anchor.history, anchor.manifest, anchor._score)
              if anchor is not None else model.history)
    branch = _protecting_branch(model)
    source = root / "inputs"
    filters = json.loads((source / "filters.json").read_bytes())
    native = replay.read_frame(source / "hourly.csv.gz")
    v22_state = native.loc[native.arm.eq("A") & native.pair.eq("BTC-FDUSD")].set_index(
        "signal_ts", verify_integrity=True,
    ).risk_off
    axis = np.arange(metadata["start"], WINDOW_END + replay.BAR, replay.BAR)
    plot_window = (axis >= WINDOW_START) & (axis <= WINDOW_END)
    times = axis[plot_window]
    if len(times) != MARK_COUNT:
        raise ValueError("Comparison chart is missing five-minute marks")
    signal_times = (times[:-1] - replay.BAR) // 3600 * 3600
    images = []
    output.mkdir(parents=True, exist_ok=True)

    for strategy, pairs in replay.base.PAIRS.items():
        pair = pairs[0]
        markets = {key: replay.read_frame(source / f"{key.replace('-', '')}_5m.csv.gz") for key in pairs}
        states = {"v22": v22_state, "v23": model.state[strategy]}
        equity, drawdown, protection, metrics, timeline = {}, {}, {}, {}, []
        market_prices = np.r_[markets[pair].open.iat[0], markets[pair].close.to_numpy()]
        for version, state in states.items():
            prices, book_equity, marks = _book_curves(root, strategy, version, pair, markets, filters, axis)
            np.testing.assert_array_equal(prices, market_prices)
            if version == "v23":
                for mark in marks:
                    if mark["qty"] > 0 and mark["reason"] == "BTC_PRICE_PROTECTION":
                        signal = (mark["ts"] - replay.BAR) // 3600 * 3600
                        if not state.at[signal] or v22_state.at[signal]:
                            raise ValueError("v23-specific exit conflicts with the signed gates")
            equity[version] = book_equity[plot_window]
            drawdown[version] = 100 * (equity[version] / np.maximum.accumulate(equity[version]) - 1)
            sampled = state.loc[signal_times].to_numpy()
            if sampled.dtype.kind != "b":
                raise ValueError("Expected independent boolean model states")
            protection[version] = risk_intervals(times[:-1], sampled)
            metrics[version] = {
                "pnl": float(equity[version][-1] - equity[version][0]),
                "max_drawdown_pct": float(-drawdown[version].min()),
                "risk_off_hours": sum(end - start for start, end in protection[version]) / 3600,
            }
            details = {}
            if version == "v23":
                details = dict(branch=branch, scores=scores, challenger=model.state.get(f"challenger_{strategy}"))
            timeline.extend(_chart_events(state, marks, variant=version, strategy=strategy, **details))
        timeline.sort(key=lambda row: row["timestamp"])
        target = output / f"comparison_{strategy}_btc.png"
        stats = render_comparison(
            strategy=strategy, quote=pair.split("-")[1], timestamps=times, prices=market_prices[plot_window],
            equity=equity, drawdown=drawdown, protection=protection, events=timeline, target=target,
        )
        images.append({
            **stats, "strategy": strategy, "pair": pair, "path": str(target), "sha256": sha256_file(target),
            "window_start": WINDOW_START, "window_end": WINDOW_END, "points": len(times),
            "timeline": timeline, "protection_intervals": protection, "metrics": metrics,
        })
    return {
        "schema": "btc-november-comparison-png/1",
        "window_start": WINDOW_START, "window_end_exclusive": WINDOW_END, "equity_marks": MARK_COUNT,
        "slippage_bps": SLIPPAGE, "replay_manifest_sha256": manifest_sha,
        "v22_releases": metadata["v22_releases"], "v23_release_sha256": release_sha256,
        "v23_weekly_evidence_sha256": metadata["candidate_weekly_evidence_sha256"], "images": images,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--replay-sha256", required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.replay, args.replay_sha256, args.release, args.release_sha256, args.output_dir)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
