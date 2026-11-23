"""Four spot-ledger counterfactuals over a complete rolling 360-day window."""
from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import backtest_grid_v22_recovery_counters_2026 as grid
from replay_v22_365d import dca_replay
from render_v22_backtest_png_windows import report_font, sha256_file


BAR = 300
DAYS = 360
ROWS = DAYS * 86400 // BAR
TAIPEI = timezone(timedelta(hours=8))
PAIRS = {"grid": ("BTC-FDUSD", "ETH-FDUSD"), "dca": ("BTC-USDT", "ETH-USDT")}
INITIAL = {"grid": 200., "dca": 190.}
FONT = lru_cache(maxsize=24)(report_font)


def check_params(snapshot):
    """Refuse to attribute a fixed execution model to different order parameters."""
    def matches(actual, expected, name):
        if isinstance(expected, bool):
            valid = actual is expected
        elif isinstance(expected, (tuple, list)):
            valid = (isinstance(actual, (tuple, list)) and len(actual) == len(expected)
                     and all(math.isclose(float(a), b, rel_tol=1e-12, abs_tol=1e-14)
                             for a, b in zip(actual, expected)))
        else:
            valid = actual is not None and math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-14)
        if not valid:
            raise ValueError(f"unsupported execution parameter {name}")

    def check(row, expected, prefix):
        for key, value in expected.items():
            matches(row.get(key), value, f"{prefix}.{key}")

    selected = snapshot["grid"]
    if selected.get("application_state") != "APPLIED":
        raise ValueError("Grid applied parameters unavailable")
    check(selected["configured"], {"capital_limit_quote": 420, "strategy_budget_quote": 400,
          "side_budget_quote": 100, "pair_budget_quote": 200, "reserve_quote": 20, "fee_rate": 0}, "grid")
    for pair in PAIRS["grid"]:
        row = selected["pairs"][pair]
        if row.get("runtime_available") is not True:
            raise ValueError(f"{pair} applied parameters unavailable")
        preset = grid.PARAMS[pair]
        check(row["effective"], {"grid_levels": preset["levels"], "grid_range": preset["range"],
              "take_profit": preset["tp"], "order_refresh_seconds": 7200, "minimum_order_quote": 10,
              "move_threshold": .015, "min_grid_move_seconds": 1800}, pair)
    for pair in PAIRS["dca"]:
        row = snapshot["dca"][pair]
        if row.get("application_state") != "APPLIED" or row["effective"].get("trading_pair") != pair:
            raise ValueError(f"{pair} applied parameters unavailable")
        if str(row["effective"].get("take_profit_order_type", "")).upper() != "LIMIT":
            raise ValueError(f"unsupported execution parameter {pair}.take_profit_order_type")
        check(row["effective"], {"long_only_enabled": True, "total_amount_quote": 190,
              "dca_spreads": [.01, .02, .04, .08], "dca_amounts": [.1, .2, .3, .4],
              "buy_spreads": [0.], "buy_amounts_pct": [1.], "cooldown_time": 15,
              "stop_loss": .05, "take_profit": .02, "time_limit": 18000,
              "time_limit_from_first_fill": True, "executor_refresh_time": 18000,
              "stop_loss_on_partial_fills": True}, pair)
    for strategy, loss, dd, portfolio_loss, portfolio_dd in (
        ("grid", 6, .03, 24, .06), ("dca", 16, .08, 32, .08)
    ):
        risk = snapshot["risks"][strategy]
        checks = {"strategy_loss_breaker": {"loss_limit_quote": loss, "cooldown_seconds": 21600},
                  "strategy_drawdown_breaker": {"drawdown_limit_pct": dd, "cooldown_seconds": 21600},
                  "portfolio_loss_breaker": {"loss_limit_quote": portfolio_loss, "cooldown_seconds": 43200},
                  "portfolio_drawdown_breaker": {"drawdown_limit_pct": portfolio_dd, "cooldown_seconds": 43200},
                  "position_protection": {"healthy_cycles_before_reentry": 3}}
        if strategy == "grid":
            checks["position_protection"]["maximum_extra_inventory_hold_seconds"] = 172800
        else:
            checks["position_protection"].update(cooldown_seconds=1800, stop_loss_pct=.05)
        for name in (*checks, "v22_weekly_buy_gate"):
            matches(risk["enabled"].get(name), True, f"{strategy}.{name}")
        for name, expected in checks.items():
            check(risk["parameters"][name], expected, f"{strategy}.{name}")


def window_data(frames, signals, filters, start, end):
    if start % BAR or end - start != ROWS * BAR:
        raise ValueError("rolling window must cover 360 complete days on a 5m boundary")
    times = np.arange(start, end, BAR, dtype=np.int64)
    market, rules, gates = {}, {}, []
    for pair in (*PAIRS["grid"], *PAIRS["dca"]):
        frame = frames[pair]
        market[pair] = frame.loc[frame.timestamp.between(start, end, inclusive="left")].reset_index(drop=True)
        if not np.array_equal(market[pair].timestamp, times):
            raise ValueError(f"{pair}: incomplete or duplicate market bars")
        grid.validate_frame(market[pair], pair)
        rules[pair] = {field: float(filters[pair][field])
                       for field in ("tick_size", "step_size", "market_step_size", "minimum_notional")}
        if not all(math.isfinite(v) and v > 0 for v in rules[pair].values()):
            raise ValueError(f"{pair}: invalid exchange filters")
        if pair in PAIRS["grid"] and (rules[pair]["minimum_notional"] > 10 or
                                     rules[pair]["step_size"] != rules[pair]["market_step_size"]):
            raise ValueError(f"{pair}: exchange filter not supported by Grid replay")
    expected = np.unique((times - BAR) // 3600 * 3600)
    for pair in PAIRS["grid"]:
        h = signals.loc[signals.pair.eq(pair) & signals.signal_ts.between(expected[0], expected[-1])].copy()
        h = h.sort_values("signal_ts")
        if not np.array_equal(h.signal_ts, expected):
            raise ValueError(f"{pair}: incomplete or duplicated causal hourly signals")
        if "threshold" not in h:
            h["threshold"] = h["entry_threshold"]
        for col in ("probability", "threshold"):
            h[col] = pd.to_numeric(h[col], errors="raise")
            if not h[col].between(0., 1.).all():
                raise ValueError(f"{pair}: invalid {col}")
        flags = h.risk_off.astype(str).str.lower().map({"true": True, "false": False, "0": False, "1": True})
        if flags.isna().any():
            raise ValueError(f"{pair}: invalid risk_off state")
        h["risk_off"] = flags
        gates.append(h.assign(arm="rolling"))
    return market, pd.concat(gates, ignore_index=True), rules


def audit_path(curve, trades, candles, hourly, pair, opening_capital, step):
    """Independently recover each close's balances from the chronological simulated fills."""
    closes = candles.timestamp.to_numpy(np.int64) + BAR
    if not np.array_equal(curve.ts, closes) or not np.array_equal(curve.price, candles.close):
        raise ValueError(f"{pair}: incomplete equity path or mark-price mismatch")
    first_open = float(candles.open.iloc[0])
    initial_base = grid.quantize((opening_capital / 2) / first_open, step)
    base_changes = np.zeros(len(curve))
    cash_changes = np.zeros(len(curve))
    source = (closes - 2 * BAR) // 3600 * 3600
    visible = hourly.set_index("signal_ts").loc[source]
    if not np.array_equal(visible.risk_off, curve.risk_off):
        raise ValueError(f"{pair}: execution used an unavailable gate")
    if not trades.empty:
        side = trades.side.map({"BUY": 1., "SELL": -1.})
        if (side.isna().any() or not trades.kind.isin(["MAKER", "TAKER"]).all()
                or not np.isfinite(trades[["price", "quantity", "notional", "fee", "slippage_cost"]]).all().all()
                or (trades[["quantity", "price"]] <= 0).any().any()
                or (trades[["fee", "slippage_cost"]] < 0).any().any()):
            raise ValueError(f"{pair}: invalid economic fill")
        np.testing.assert_allclose(trades.notional, trades.quantity * trades.price, rtol=1e-12, atol=1e-10)
        # Maker fills are stamped at bar close. Taker fills are stamped at the following open.
        marked_at = trades.ts.to_numpy(np.int64) + np.where(trades.kind.eq("TAKER"), BAR, 0)
        index = np.searchsorted(closes, marked_at)
        if (index >= len(closes)).any() or not np.array_equal(closes[index], marked_at):
            raise ValueError(f"{pair}: fill outside observed bars")
        if np.any(visible.risk_off.to_numpy()[index] & side.eq(1).to_numpy()):
            raise ValueError(f"{pair}: BUY during Risk-Off")
        base_delta = (side * trades.quantity).to_numpy()
        quote_delta = (-side * trades.notional - trades.fee).to_numpy()
        if (np.any(np.diff(index) < 0) or np.min(initial_base + np.cumsum(base_delta)) < -1e-10
                or np.min(opening_capital-initial_base*first_open + np.cumsum(quote_delta)) < -1e-7):
            raise ValueError(f"{pair}: invalid fill order or temporary overdraft")
        np.add.at(base_changes, index, base_delta)
        np.add.at(cash_changes, index, quote_delta)
    base = initial_base + np.cumsum(base_changes)
    quote = opening_capital - initial_base * first_open + np.cumsum(cash_changes)
    mark = quote + base * curve.price.to_numpy()
    np.testing.assert_allclose(curve.base, base, rtol=0, atol=1e-10)
    np.testing.assert_allclose(curve.quote, quote, rtol=0, atol=1e-7)
    np.testing.assert_allclose(curve.equity, mark, rtol=0, atol=1e-7)
    if np.min(base) < -1e-10 or np.min(quote) < -1e-7:
        raise ValueError(f"{pair}: negative spot balance")
    peak = np.maximum.accumulate(np.r_[opening_capital, mark])[1:]
    path = curve[["ts", "price", "base", "quote", "equity", "active", "phase", "risk_off"]].copy()
    path["drawdown_pct"] = (1 - mark / peak) * 100
    path["model_signal_ts"] = source
    path["probability"] = visible.probability.to_numpy()
    path["entry_threshold"] = visible.threshold.to_numpy()
    return path


def save_raw(path, table):
    table.to_csv(path, index=False, lineterminator="\n", float_format="%.17g",
                 compression={"method": "gzip", "compresslevel": 1, "mtime": 0})
    return {"path": path.name, "rows": len(table), "sha256": sha256_file(path)}


def envelope(xs, ys):
    """Keep the two ordered extrema from every occupied output pixel."""
    firsts = np.flatnonzero(np.r_[True, np.diff(xs) != 0])
    stops = np.r_[firsts[1:], len(xs)]
    indices = [0]
    for first, stop in zip(firsts, stops):
        bucket = ys[first:stop]
        indices.extend(sorted((first + int(bucket.argmin()), first + int(bucket.argmax()))))
    indices.append(len(ys)-1)
    return [(int(xs[i]), int(ys[i])) for i in indices]


def local_time(ts):
    return datetime.fromtimestamp(ts, TAIPEI).strftime("%Y-%m-%d %H:%M")


def render_png(target, strategy, pair, path, stats, start, end, first_open):
    quote = pair.split("-")[1]
    image = Image.new("RGB", (1440, 2400), "#F3F6F8")
    draw = ImageDraw.Draw(image)
    def label(x, y, value, size=29, color="#163047", bold=False, anchor="la"):
        draw.text((x, y), value, font=FONT(size, bold=bold), fill=color, anchor=anchor)

    label(65, 45, f"{strategy.upper()}   {pair}", 65, bold=True)
    label(67, 140, "v22 周模型 · 滚动 360 天现货回测", 38)
    label(67, 208, f"{local_time(start)} 至 {local_time(end)}  台北时间", 34)
    label(67, 273, f"期初 {stats['initial_equity']:.2f} {quote}  ·  {len(path):,} 根已收盘 5 分钟 K 线  ·  收益已计费用", 27, "#516677")
    for x, title, value in ((65, "期末权益", f"{stats['final_equity']:,.2f} {quote}"),
                            (568, "净收益率", f"{stats['return_pct']:+.2f}%"),
                            (1002, "最大回撤", f"{stats['max_drawdown_pct']:.2f}%")):
        label(x, 366, title, 27, "#516677")
        label(x, 416, value, 42, bold=True)
    label(67, 497, f"净收益 {stats['net_pnl']:+.2f} {quote}　·　v22 Risk-Off 共 {stats['risk_off_hours']:,.1f} 小时（浅黄色）",
          27, "#705322")
    initial = stats["initial_equity"]
    specs = [
        (f"现货价格  ·  {quote}", [("price", "#2873A3", first_open)]),
        (f"持仓按市价估值的总权益  ·  {quote}", [("equity", "#157864", initial)]),
        ("自权益高点回撤  ·  %", [("drawdown_pct", "#9E4738", 0.)]),
        ("模型概率（蓝）与当周阈值（红）", [("probability", "#2873A3", path.probability.iat[0]),
                                    ("entry_threshold", "#B34C3C", path.entry_threshold.iat[0])])]
    left, right = 213, 1364
    width = right-left
    xs = np.rint((np.r_[start, path.ts.to_numpy()] - start)/(end-start)*width).astype(int) + left
    gate = path.risk_off.to_numpy(bool)
    boundaries = np.flatnonzero(np.diff(np.r_[False, gate, False].astype(int))).reshape(-1, 2)
    for panel, (title, series) in enumerate(specs):
        top = 570 + panel * 404
        y1, y2 = top+85, top+306
        draw.rounded_rectangle((55, top, 1390, top+378), radius=18, fill="white")
        label(82, top+19, title, 33, bold=True)
        if panel == 3:
            # Signal is already visible at bar open, including at the shaded boundary.
            raw = [np.r_[path[col].to_numpy(), path[col].iat[-1]] for col, _, _ in series]
        else:
            raw = [np.r_[initial_value, path[col].to_numpy()] for col, _, initial_value in series]
        low, high = min(float(v.min()) for v in raw), max(float(v.max()) for v in raw)
        if panel == 3:
            low, high = 0., min(1., max(.05, math.ceil(high * 20) / 20))
        else:
            pad = max((high-low)*.06, abs(high)*.0002, 1e-6)
            low, high = max(0., low-pad), high+pad
        for a, b in boundaries:
            draw.rectangle((xs[a], y1, xs[b], y2), fill="#FFF0C7")
        for value in np.linspace(low, high, 4):
            y = round(y2-(value-low)/(high-low)*(y2-y1))
            draw.line((left,y,right,y), fill="#D4DFE5", width=1)
            label(left-15,y,f"{value:,.0f}" if high > 1500 else f"{value:.2f}",23,"#536877",anchor="rm")
        for (_, color, _), values in zip(series, raw):
            ys = np.rint(y2-(values-low)/(high-low)*(y2-y1)).astype(int)
            draw.line(envelope(xs, ys), fill=color, width=3)
        for ratio in (0., .25, .5, .75, 1.):
            text = datetime.fromtimestamp(start + (end-start)*ratio, TAIPEI).strftime("%m-%d")
            label(left+width*ratio, y2+17,text,23,"#536877",anchor="ma")
    method = "DCA 止盈按下一开盘价加滑点模拟。" if strategy == "dca" else "网格按五分钟触价模拟成交。"
    label(70, 2212, "订单参数固定。" + method + "宏观事件与实盘累计风控未重建。", 27, "#516677")
    image.save(target, "PNG", compress_level=4)


def render_replay(request, frames, signals, filters, output_dir, *, params=None, keep_raw=False):
    """Write to a private job staging directory. The worker publishes only after verification."""
    snapshot = request["parameter_snapshot"] if params is None else params
    if snapshot != request["parameter_snapshot"]:
        raise ValueError("execution parameters differ from the requested snapshot")
    check_params(snapshot)
    start, end = int(request["window_start"]), int(request["window_end"])
    market, hourly, rules = window_data(frames, signals, filters, start, end)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    images, metrics, artifacts = [], [], []
    for strategy, pairs in PAIRS.items():
        markets = {p: market[p] for p in pairs}
        if strategy == "grid":
            curve, fills, events, _ = grid.replay_grid(markets, hourly, rules, "rolling", start, end)
        else:
            curve, fills, events, _ = dca_replay(markets, hourly, rules, "with_v22")
        if fills.empty:
            fills = pd.DataFrame(columns=["pair", "ts", "side", "quantity", "price", "kind", "fee", "reason", "notional", "slippage_cost"])
        if events.empty:
            events = pd.DataFrame(columns=["pair", "ts", "kind", "reason"])
        if keep_raw:
            for name, rows in (("fills", fills), ("events", events)):
                artifacts.append(save_raw(output/f"{strategy}_{name}.csv.gz", rows))
        for pair in pairs:
            signal_pair = pair.replace("USDT", "FDUSD")
            own = curve[curve.pair.eq(pair)].reset_index(drop=True)
            trades = fills[fills.pair.eq(pair)]
            path = audit_path(own, trades, markets[pair], hourly[hourly.pair.eq(signal_pair)], pair,
                              INITIAL[strategy], rules[pair]["step_size"])
            stem = f"{strategy}_{pair.replace('-', '').lower()}"
            if keep_raw:
                artifacts.append(save_raw(output/f"{stem}_5m.csv.gz", path))
            final = float(path.equity.iat[-1])
            digest = hashlib.sha256()
            for col in ("ts", "base", "quote", "price", "equity", "drawdown_pct",
                        "model_signal_ts", "probability", "entry_threshold", "risk_off"):
                digest.update(path[col].to_numpy(dtype="<f8").tobytes())
            stats = dict(strategy=strategy, pair=pair, quote_currency=pair.split("-")[1],
                         initial_equity=INITIAL[strategy], final_equity=final,
                         net_pnl=final-INITIAL[strategy], return_pct=(final/INITIAL[strategy]-1)*100,
                         max_drawdown_pct=float(path.drawdown_pct.max()), fills=len(trades),
                         fees=float(trades.fee.sum()), slippage=float(trades.slippage_cost.sum()),
                         risk_off_hours=float(path.risk_off.sum()) / 12,
                         ledger_curve_sha256=digest.hexdigest())
            metrics.append(stats)
            target = output/f"{stem}_360d.png"
            render_png(target, strategy, pair, path, stats, start, end, float(markets[pair].open.iat[0]))
            images.append(dict(**stats, path=target.name, sha256=sha256_file(target), width=1440, height=2400,
                               window="360d", window_start=start, window_end=end, points=len(path),
                               evidence=True, evidence_start=start, evidence_end=end, model_signal_pair=signal_pair,
                               point_unit="complete_5m_bars", first_bar_open=start, last_bar_close=end))
        del curve, fills, events
    return {"images": images, "metrics": metrics, "artifacts": artifacts,
            "execution_policy": "v22-protected-grid-dca-frozen-replay-v1",
            "economic_validation": "all five-minute marks independently reconciled from fills including fees",
            "scope_note": "Fixed order parameters; archived risk breakers, 5m touch fills, 2bps taker slippage; "
                          "DCA limit take-profit approximated by next-open taker sale; "
                          "no live order book, FOMC, transfers, or continuous live risk budget. "
                          "Signal visible on its FDUSD pair at signal_ts+300; Grid reserve excluded from pair MTM."}
