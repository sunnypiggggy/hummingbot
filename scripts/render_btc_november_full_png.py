#!/usr/bin/env python3
"""Render the full BTC drawdown window from a verified continuous replay."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import evaluate_v23_channel as replay
from backtest_v23_btc_persistence import BASELINE_SHA
from btc_v23_live import FrozenSignal, _project_history
from render_btc_v23_november_png import SLIPPAGE, TAIPEI, risk_intervals, robot_rows
from render_v22_backtest_png_windows import render_card, sha256_file
from v23_interactive_report_data import lifecycle_marks, recover_book


WINDOW_START = int(datetime(2026, 11, 11, tzinfo=TAIPEI).timestamp())
WINDOW_END = int(datetime(2026, 11, 25, tzinfo=TAIPEI).timestamp())
BOOK_SUFFIX = {"v22": "A_2bps", "v23": "candidate_exit_2bps"}
REASONS = {
    "BTC_PRICE_PROTECTION": "v23 BTC 保护",
    "V22_RISK_OFF": "v22 模型风控",
    "STRATEGY_LOSS": "单机器人亏损",
    "STRATEGY_DRAWDOWN": "单机器人回撤",
    "PORTFOLIO_LOSS": "组合亏损",
    "PORTFOLIO_DRAWDOWN": "组合回撤",
}


def _verified_files(folder, identity, required):
    if not required <= identity.keys():
        raise ValueError(f"Replay digest list is incomplete in {folder.name}")
    for name in required:
        if sha256_file(folder / name) != identity[name]:
            raise ValueError(f"Replay file changed: {folder.name}/{name}")


def _verify_replay(root, manifest_sha, release_sha256):
    path = root / "extended_manifest.json"
    if sha256_file(path) != manifest_sha:
        raise ValueError("Extended replay manifest hash changed")
    payload = json.loads(path.read_bytes())
    if (payload["schema"] != "btc-november-continuous-replay/1"
            or payload["archived_input_sha256"] != BASELINE_SHA
            or payload["candidate_release_sha256"] != release_sha256
            or payload["end_exclusive"] != WINDOW_END
            or not payload["start"] < WINDOW_START < payload["archive_end_exclusive"] < WINDOW_END
            or not payload["v22_releases"]):
        raise ValueError("Extended replay identity does not match this chart")
    book_names = {f"{strategy}_{suffix}" for strategy in replay.base.PAIRS for suffix in BOOK_SUFFIX.values()}
    if not book_names <= payload["prefix_parity"].keys():
        raise ValueError("Historical parity proof is incomplete")
    inputs = {"filters.json", "hourly.csv.gz"} | {
        f"{pair.replace('-', '')}_5m.csv.gz" for pairs in replay.base.PAIRS.values() for pair in pairs
    }
    _verified_files(root / "inputs", payload["inputs_sha256"], inputs)
    for name in book_names:
        _verified_files(root / "books" / name, payload["books_sha256"][name],
                        {"balances.npz", "fills.csv.gz", "events.csv.gz"})
    return payload


def _state_edges(state):
    values = state.to_numpy()
    if values.dtype.kind != "b" or not np.all(np.diff(state.index.to_numpy()) == 3600):
        raise ValueError("Expected continuous hourly boolean signal states")
    previous = np.r_[False, values[:-1]]
    return [(int(stamp) + replay.BAR, bool(active)) for stamp, active, changed
            in zip(state.index, values, previous != values, strict=True) if changed]


def _score_label(history, minute, threshold):
    row = history.loc[minute - replay.BAR]
    close = datetime.fromtimestamp(minute - replay.BAR, TAIPEI).strftime("%H:%M")
    return f"{close} 收盘分数 {row.score:.3f}／阈值 {row[threshold]:.3f}"


def _event_time(timestamp):
    return datetime.fromtimestamp(timestamp, TAIPEI).strftime("%m-%d %H:%M")


def _lifecycle(state, lifecycle, *, variant, strategy, branch, protective_scores, challenger,
               window_start=WINDOW_START, window_end=WINDOW_END):
    edges = [(stamp, active) for stamp, active in _state_edges(state) if stamp < window_end]
    context = [(stamp, active) for stamp, active in edges if stamp < window_start]
    carry = context[-1][0] if context and context[-1][1] else None
    changes = [edge for edge in edges if edge[0] >= window_start or edge[0] == carry]
    begin = carry if carry is not None else window_start
    events = []
    for stamp, active in changes:
        detail = ""
        if active and branch is not None:
            at_signal = branch.loc[stamp - replay.BAR]
            if at_signal[strategy + "_persistence"]:
                detail = "｜弱势通道确认，" + _score_label(protective_scores["weak"], stamp, "q95")
            elif at_signal["previous_pause"]:
                detail = "｜后备通道确认，" + _score_label(protective_scores["backstop"], stamp, "q99")
        status = f"{variant} 保护开启" if active else f"{variant} 保护解除"
        events.append({"kind": "signal_on" if active else "signal_off", "timestamp": stamp,
                       "text": status + detail})
    if branch is not None:
        v23_changes = {stamp for stamp, _ in changes}
        for column, name, signal_name, threshold in (
            ("previous_pause", "后备通道", "backstop", "q99"),
            (strategy + "_persistence", "弱势通道", "weak", "q95"),
        ):
            for stamp, active in _state_edges(branch[column]):
                if stamp in v23_changes or not begin < stamp < window_end:
                    continue
                context = _score_label(protective_scores[signal_name], stamp, threshold) if active else "另一通道仍保护"
                events.append({"kind": f"{signal_name}_{'on' if active else 'off'}", "timestamp": stamp,
                               "text": f"{name}{'触发' if active else '解除'}｜{context}"})
        if challenger is not None:
            for stamp, active in _state_edges(challenger):
                if active and window_start <= stamp < window_end and bool(state.loc[stamp - replay.BAR]):
                    events.append({"kind": "challenger_on", "timestamp": stamp,
                                   "text": "新周模型也识别到风险｜沿用已生效保护"})
    for mark in lifecycle:
        stamp = mark["ts"]
        if not begin <= stamp < window_end or not mark["qty"]:
            continue
        sell = mark["action"] == "exit"
        reason = REASONS.get(mark["reason"], "其他风控")
        action = f"模拟清仓卖出 {mark['qty']:.5f} BTC｜{reason}" if sell else f"模拟恢复买入 {mark['qty']:.5f} BTC"
        events.append({"kind": "sell" if sell else "buy", "timestamp": stamp, "text": action,
                       "quantity_btc": mark["qty"], "price": mark["price"], "reason": mark["reason"]})
    events.sort(key=lambda item: item["timestamp"])
    cutoff_signal = (window_end - replay.BAR) // 3600 * 3600
    active_at_end = bool(state.loc[cutoff_signal])
    last_book_action = next((mark for mark in reversed(lifecycle) if mark["ts"] < window_end), None)
    status = f"回放截止｜{variant} 模型{'仍在保护' if active_at_end else '未处于保护'}"
    if last_book_action and last_book_action["action"] == "exit":
        status += "；退出后尚未模拟重入"
    if not changes and not active_at_end:
        status += "；全段无模型保护信号"
    events.append({"kind": "cutoff", "timestamp": window_end, "text": status})
    return changes, events


def _timeline_text(events):
    if len(events) > 13:
        omitted = len(events) - 12
        events = [*events[:8], {"timestamp": 0, "text": f"中间另有 {omitted} 项变化；以图中虚线与成交标记为准"},
                  *events[-4:]]
    return [(f"{_event_time(item['timestamp'])}　" if item["timestamp"] else "") + item["text"] for item in events]


def _protecting_branch(model):
    policy = model.manifest["policy"]
    if (model.anchor is None or policy["max_hours_since_confirmed_break"] is None
            or "weak_release_mode" in policy):
        return model.state
    return model.anchor.state_for_market(model.seed)


def build_report(root, manifest_sha, release, release_sha256, output):
    metadata = _verify_replay(root, manifest_sha, release_sha256)
    model = FrozenSignal(release, release_sha256)
    anchor = model.anchor
    forecast = (_project_history(model.seed, anchor.history, anchor.manifest, anchor._score)
                if anchor else model.history)
    branch = _protecting_branch(model)
    source = root / "inputs"
    filters = json.loads((source / "filters.json").read_bytes())
    native = replay.read_frame(source / "hourly.csv.gz")
    btc = native.loc[native.arm.eq("A") & native.pair.eq("BTC-FDUSD")].set_index("signal_ts", verify_integrity=True)
    reports = []
    for strategy, pairs in replay.base.PAIRS.items():
        pair = pairs[0]
        markets = {key: replay.read_frame(source / f"{key.replace('-', '')}_5m.csv.gz") for key in pairs}
        for version, suffix in BOOK_SUFFIX.items():
            raw, fills, book_events = replay.base.read_book(root / "books" / f"{strategy}_{suffix}")
            axis = raw["ts"]
            np.testing.assert_array_equal(axis, np.arange(metadata["start"], WINDOW_END + replay.BAR, replay.BAR))
            curves, _ = recover_book(strategy, SLIPPAGE, version, raw, fills, markets, filters, axis)
            marks = [mark for mark in lifecycle_marks(strategy, SLIPPAGE, version, book_events, fills, markets, axis)
                     if mark["pair"] == pair]
            positions = (axis >= WINDOW_START) & (axis <= WINDOW_END)
            times = axis[positions]
            signal_times = (times - replay.BAR) // 3600 * 3600
            if version == "v22":
                matched = btc.loc[signal_times]
                scores = dict(probability=matched.probability.to_numpy(), entry_threshold=matched.threshold.to_numpy())
                state = btc.risk_off
                title = "v22 历史签名周模型｜2 bps 滑点"
                signal_label = "v22 概率（蓝）与逐周阈值（红）"
                active_branch = challenger = None
                identity = metadata["archived_input_sha256"]
            else:
                weak, backstop = (forecast[name].loc[signal_times] for name in ("weak", "backstop"))
                scores = dict(probability=weak.score.to_numpy(), entry_threshold=weak.q95.to_numpy(),
                              secondary_probability=backstop.score.to_numpy(), secondary_threshold=backstop.q99.to_numpy())
                state = model.state[strategy]
                title = f"BTC v23 周候选 {release_sha256[:12]}｜2 bps 滑点"
                signal_label = "固定保护弱势分数／阈值（蓝／红）　后备分数／阈值（青／紫）"
                active_branch = branch
                challenger_key = "challenger_" + strategy
                challenger = model.state[challenger_key] if challenger_key in model.state else None
                identity = release_sha256
            if not all(np.isfinite(values).all() and np.all((0 <= values) & (values <= 1))
                       for values in scores.values()):
                raise ValueError("Invalid candidate signal score or threshold")
            intervals = risk_intervals(times[:-1], state.loc[signal_times[:-1]].to_numpy())
            window_fills = [mark for mark in marks if WINDOW_START <= mark["ts"] < WINDOW_END]
            if version == "v23":
                for mark in window_fills:
                    timestamp = (mark["ts"] - replay.BAR) // 3600 * 3600
                    if mark["qty"] and mark["reason"] == "BTC_PRICE_PROTECTION":
                        if not state.loc[timestamp] or btc.risk_off.loc[timestamp]:
                            raise ValueError("BTC v23 sale does not match the executable model state")
            changes, timeline = _lifecycle(state, marks, variant=version, strategy=strategy,
                                          branch=active_branch, protective_scores=forecast, challenger=challenger)
            png = output / version / f"full_{strategy}_btc.png"
            stats = render_card(
                strategy=strategy, pair=pair, quote=pair.split("-")[1], label="11 月 11–24 日完整回放",
                rows=robot_rows(times, curves["btcEquity"][positions], raw["BTC_price"][positions], scores),
                intervals=intervals, start=WINDOW_START, end=WINDOW_END, signed_start=int(state.index[0] + replay.BAR),
                target=png, production_model_sha256=identity, model_label=title, signal_label=signal_label,
                chart_timezone=TAIPEI, include_window_close=True, secondary_signal=version == "v23",
                markers={"退出": [mark["ts"] for mark in window_fills if mark["qty"] and mark["action"] == "exit"],
                         "恢复": [mark["ts"] for mark in window_fills if mark["qty"] and mark["action"] == "recovery"]},
                footer="台北时间｜11 月 24 日全天已覆盖｜连续账本，图中清仓与恢复均为模拟成交",
                timeline=_timeline_text(timeline),
                state_markers={"保护开启": [stamp for stamp, active in changes if active],
                               "保护解除": [stamp for stamp, active in changes if not active]},
            )
            reports.append({**stats, "version": version, "strategy": strategy, "pair": pair, "timeline": timeline,
                            "protection_intervals": intervals})
    return {"v23_release_sha256": release_sha256, "v22_releases": metadata["v22_releases"],
            "replay_manifest_sha256": manifest_sha, "slippage_bps": SLIPPAGE, "images": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--replay-sha256", required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reports = build_report(args.replay, args.replay_sha256, args.release, args.release_sha256, args.output_dir)
    print(json.dumps(reports, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
