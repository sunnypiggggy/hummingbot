#!/usr/bin/env python3
"""Render verified November BTC v23 replay books with the v22 evidence cards."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import evaluate_v23_channel as replay
from backtest_v23_btc_persistence import BASELINE_SHA
from btc_v23_live import FrozenSignal, sha
from render_v22_backtest_png_windows import render_card
from v23_interactive_report_data import lifecycle_marks, recover_book


TAIPEI = timezone(timedelta(hours=8), name="台北时间")
SLIPPAGE = 2
WINDOWS = {
    "nov12_drop": ("nov12", "11 月 12 日主跌"),
    "nov18_drop": ("nov18", "11 月 18 日主跌"),
}


def verified_source(root: Path) -> Path:
    source = root / "inputs"
    manifest = source / "input_manifest.json"
    if sha(manifest) != BASELINE_SHA:
        raise ValueError("November report needs the signed 360-day replay inputs")
    for name, digest in json.loads(manifest.read_bytes())["sha256"].items():
        if Path(name).name != name or sha(source / name) != digest:
            raise ValueError(f"Replay input hash changed: {name}")
    return source


def risk_intervals(times, active):
    edges = np.diff(np.r_[False, active, False].astype("int8"))
    start = times[np.flatnonzero(edges == 1)]
    stop = np.r_[times, times[-1] + replay.BAR][np.flatnonzero(edges == -1)]
    return [(int(a), int(b)) for a, b in zip(start, stop, strict=True)]


def robot_rows(axis, equity, prices, scores):
    """Build aligned card rows, with drawdown measured from this window's peak."""
    if (not len(axis) or not np.all(np.diff(axis) == replay.BAR)
            or not np.isfinite(equity).all() or not np.isfinite(prices).all()
            or (equity <= 0).any() or (prices <= 0).any()):
        raise ValueError("Incomplete or invalid November market or equity")
    drawdown = 100 * (equity / np.maximum.accumulate(equity) - 1)
    cols = dict(timestamp=axis, equity=equity, drawdown_pct=drawdown, price=prices, **scores)
    return [dict(zip(cols, values, strict=True)) for values in zip(*cols.values(), strict=True)]


def verified_card_metrics(evidence, *, strategy, period, equity, intervals, start, end, events, pair):
    metric, = (r for r in evidence["metrics"] if
               (r["gate_id"], r["strategy"], r["period"], r["slippage_bps"])
               == ("candidate", strategy, period, SLIPPAGE))
    state, = (r for r in evidence["protection"] if
              (r["gate_id"], r["strategy"], r["leg"], r["slippage_bps"], r["state"])
              == ("candidate", strategy, period, SLIPPAGE, "applied_v23"))
    hours = sum(b - a for a, b in intervals) / 3600
    sales = sum(mark["qty"] for mark in events if mark["pair"] == pair
                and start <= mark["ts"] < end and mark["reason"] == "BTC_PRICE_PROTECTION")
    computed = [equity[-1] - equity[0], (100 * (1 - equity / np.maximum.accumulate(equity))).max(),
                hours, sales]
    signed = [metric["btc_leg_pnl"], metric["btc_max_drawdown_pct"], state["hours"], state["direct_ml_sold"]]
    np.testing.assert_allclose(computed, signed, rtol=0, atol=1e-9)
    return state


def build_report(run: Path, replay_source: Path, output: Path, release_sha256: str) -> dict:
    release = run / "release"
    model = FrozenSignal(release, release_sha256)
    evidence = json.loads((release / "weekly_evidence.json").read_bytes())
    decision = json.loads((run / "decision.json").read_bytes())
    if (decision["release_sha256"] != release_sha256
            or sha(release / "weekly_evidence.json") != decision["evidence_sha256"]
            or evidence["replay_input_manifest_sha256"] != BASELINE_SHA):
        raise ValueError("November report is not bound to the verified weekly replay")
    source = verified_source(replay_source)
    filters = json.loads((source / "filters.json").read_bytes())
    output.mkdir(parents=True, exist_ok=True)
    result = {"release_sha256": release_sha256, "slippage_bps": SLIPPAGE,
              "generated_at": datetime.now(timezone.utc).isoformat(), "images": []}
    protecting_models = model.anchor.history if model.anchor else model.history
    signal_name = "固定保护" if model.anchor else "候选"
    subtitle = f"BTC v23 周候选 {release_sha256[:12]}｜2 bps 滑点"
    signal_label = f"{signal_name}弱势分数／阈值（蓝／红）　后备分数／阈值（青／紫）"
    for strategy, pairs in replay.base.PAIRS.items():
        pair = pairs[0]
        book = replay.base.read_book(run / "books" / f"{strategy}_candidate_exit_{SLIPPAGE}bps")
        raw, fills, events = book
        axis = raw["ts"]
        markets = {name: replay.read_frame(source / f"{name.replace('-', '')}_5m.csv.gz")
                   for name in pairs}
        curves, _ = recover_book(strategy, SLIPPAGE, "v23", raw, fills, markets, filters, axis)
        lifecycle = lifecycle_marks(strategy, SLIPPAGE, "v23", events, fills, markets, axis)
        markers = {
            "退出": [mark["ts"] for mark in lifecycle if mark["pair"] == pair
                     and mark["action"] == "exit" and mark["qty"] > 0],
            "恢复": [mark["ts"] for mark in lifecycle if mark["pair"] == pair
                     and mark["action"] == "recovery" and mark["qty"] > 0],
        }
        for period, (short, label) in WINDOWS.items():
            start, end = replay.WINDOWS[period]
            positions = (axis >= start) & (axis <= end)
            times = axis[positions]
            np.testing.assert_array_equal(times, np.arange(start, end + replay.BAR, replay.BAR))
            signal_times = (times - replay.BAR) // 3600 * 3600
            weak, backstop = (protecting_models[family].loc[signal_times] for family in ("weak", "backstop"))
            scores = dict(probability=weak.score.to_numpy(), entry_threshold=weak.q95.to_numpy(),
                          secondary_probability=backstop.score.to_numpy(), secondary_threshold=backstop.q99.to_numpy())
            if not all(np.isfinite(values).all() and np.all((0 <= values) & (values <= 1))
                       for values in scores.values()):
                raise ValueError("November report has an invalid BTC v23 score or threshold")
            active = model.state.loc[signal_times[:-1], strategy].to_numpy()
            intervals = risk_intervals(times[:-1], active)
            equity = curves["btcEquity"][positions]
            protection = verified_card_metrics(evidence, strategy=strategy, period=period, equity=equity,
                                               intervals=intervals, start=start, end=end, events=lifecycle, pair=pair)
            rows = robot_rows(times, equity, raw["BTC_price"][positions], scores)
            png = output / f"{short}_{strategy}_btc.png"
            footer = "台北时间｜历史回放｜阴影为 v23 模型保护"
            if protection["carried_into_leg"]:
                since = datetime.fromtimestamp(protection["effective_episode_start"], TAIPEI)
                footer += f"｜本轮保护始于 {since:%m-%d %H:%M}"
            stats = render_card(
                strategy=strategy, pair=pair, quote=pair.split("-")[1], rows=rows, intervals=intervals,
                label=label, start=start, end=end, signed_start=int(model.state.index[0]), target=png,
                production_model_sha256=release_sha256, model_label=subtitle, signal_label=signal_label,
                chart_timezone=TAIPEI, include_window_close=True, secondary_signal=True, markers=markers,
                footer=footer,
            )
            result["images"].append({**stats, "strategy": strategy, "pair": pair, "window": period})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--replay-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--release-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(build_report(args.run, args.replay_source, args.output_dir, args.release_sha256),
                     ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
