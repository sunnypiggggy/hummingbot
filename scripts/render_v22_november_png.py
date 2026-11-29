"""Render the signed native v22 BTC replay using the existing mobile evidence cards."""

from __future__ import annotations

import argparse
import json
from datetime import timedelta, timezone
from pathlib import Path

import numpy as np

import evaluate_v23_channel as replay
from render_v22_backtest_png_windows import render_card, sha256_file
from v23_interactive_report_data import lifecycle_marks, recover_book

TAIPEI = timezone(timedelta(hours=8))


def _intervals(indices, states):
    changes = np.flatnonzero(np.diff(np.r_[False, states, False]))
    bar = replay.BAR
    return [(int(indices[begin]), int(indices[end - 1]) + bar)
            for begin, end in zip(changes[::2], changes[1::2], strict=True)]


def render(source, books, signed_candidate, release_id, destination, history_proof):
    dataset_id = sha256_file(source / "input_manifest.json")
    identity = json.loads(history_proof.read_text())
    if identity["source_dataset_sha256"] != dataset_id:
        raise ValueError("native history verification does not match the render input")
    source_files = json.loads((source / "input_manifest.json").read_text())
    for name, checksum in source_files["sha256"].items():
        if Path(name).name != name or sha256_file(source / name) != checksum:
            raise ValueError(f"changed data file: {name}")
    manifest = signed_candidate / "manifest.json"
    if sha256_file(manifest) != release_id:
        raise ValueError("incorrect weekly release for native ledger cross-check")
    evidence_path = signed_candidate / "weekly_evidence.json"
    if sha256_file(evidence_path) != json.loads(manifest.read_text())["files"][evidence_path.name]:
        raise ValueError("changed signed weekly evidence")
    evidence = json.loads(evidence_path.read_text())
    if evidence["replay_input_manifest_sha256"] != dataset_id:
        raise ValueError("native books and signed weekly evidence were built from different datasets")
    filters = json.loads((source / "filters.json").read_text())
    signals = replay.read_frame(source / "hourly.csv.gz")
    btc = signals.loc[signals.arm.eq("A") & signals.pair.eq("BTC-FDUSD")].set_index("signal_ts", verify_integrity=True)
    cards = {}
    for strategy, pairs in replay.base.PAIRS.items():
        pair = pairs[0]
        quote = pair.split("-")[1]
        markets = {item: replay.read_frame(source / (item.replace("-", "") + "_5m.csv.gz")) for item in pairs}
        book = books / f"{strategy}_A_2bps"
        raw, fills, events = replay.base.read_book(book)
        axis = raw["ts"]
        curves, _ = recover_book(strategy, 2, "v22", raw, fills, markets, filters, axis)
        marks = lifecycle_marks(strategy, 2, "v22", events, fills, markets, axis)
        own = [mark for mark in marks if mark["pair"] == pair and mark["qty"]]
        chart_markers = {
            "退出": [mark["ts"] for mark in own if mark["action"] == "exit"],
            "恢复": [mark["ts"] for mark in own if mark["action"] == "recovery"],
        }
        for leg, dates in (("nov12_drop", "11月12日主跌"), ("nov18_drop", "11月18日主跌")):
            start, end = replay.WINDOWS[leg]
            left, end_index = np.searchsorted(axis, (start, end))
            selected = slice(left, end_index + 1)
            times, prices = axis[selected], raw["BTC_price"][selected]
            if not np.array_equal(times, np.arange(start, end + replay.BAR, replay.BAR)):
                raise ValueError("incomplete November market/replay grid")
            available = btc.loc[(times - replay.BAR)//3600*3600]
            equity = curves["btcEquity"][selected]
            drawdown = 100 * (equity / np.maximum.accumulate(equity) - 1)
            actual = next(row for row in evidence["metrics"] if row["gate_id"] == "native"
                          and row["strategy"] == strategy and row["slippage_bps"] == 2 and row["period"] == leg)
            np.testing.assert_allclose([equity[-1] - equity[0], -drawdown.min()],
                                       [actual["btc_leg_pnl"], actual["btc_max_drawdown_pct"]], rtol=0, atol=1e-8)
            state = available.risk_off.to_numpy()
            if state.dtype.kind != "b":
                raise ValueError("invalid archived v22 protection state")
            intervals = _intervals(times[:-1], state[:-1])
            np.testing.assert_allclose(state[:-1].sum()/12, actual["native_hours"], rtol=0, atol=1e-8)
            rows = [dict(timestamp=stamp, price=price, equity=value, drawdown_pct=dd,
                         probability=prob, entry_threshold=threshold)
                    for stamp, price, value, dd, prob, threshold in zip(
                        times, prices, equity, drawdown, available.probability, available.threshold, strict=True)]
            name = f"{leg.split('_')[0]}_{strategy}_btc.png"
            card = render_card(
                strategy=strategy, pair=pair, quote=quote, label=dates, rows=rows, intervals=intervals,
                start=start, end=end, signed_start=source_files["signed_start"], target=destination / name,
                production_model_sha256=source_files["model_sha256"], model_label="v22 历史签名周模型 · 2 bps 滑点",
                chart_timezone=TAIPEI, include_window_close=True, markers=chart_markers,
                footer="台北时间｜连续历史账本｜退出与恢复标记对应模拟成交",
            )
            cards[name] = card
    return cards


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--books", type=Path, required=True)
    parser.add_argument("--signed-candidate", type=Path, required=True)
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--history-proof", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.source, args.books, args.signed_candidate, args.release_id,
                            args.destination, args.history_proof), ensure_ascii=False, indent=2))
