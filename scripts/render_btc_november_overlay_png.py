"""Draw the two model ledgers on a common November replay time axis."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render_v22_backtest_png_windows import report_font, sha256_file


WIDTH, HEIGHT = 1600, 2400
TAIPEI = timezone(timedelta(hours=8))
WINDOW_START = int(datetime(2026, 11, 3, tzinfo=TAIPEI).timestamp())
WINDOW_END = int(datetime(2026, 11, 25, tzinfo=TAIPEI).timestamp())
BAR = 300
DAY = 86400
VERSIONS = ("v22", "v23")
COLOR = {"v22": "#195493", "v23": "#a64a18"}
SHADE = {"v22": "#dbeafc", "v23": "#ffead9"}
TEXT, MUTED, BORDER = "#14243a", "#526477", "#d9e2ed"
X0, X1 = 152, 1504
EVENT_MARKS = {"signal_on": "diamond", "signal_off": "square", "backstop_on": "diamond",
               "sell": "down", "buy": "up"}
MARK_OFFSETS = {"diamond": -23, "square": -9, "down": 14, "up": 32}


def _civil(stamp, fmt):
    return datetime.fromtimestamp(stamp, TAIPEI).strftime(fmt)


def _x(stamp):
    return X0 + round((stamp - WINDOW_START) * (X1 - X0) / (WINDOW_END - WINDOW_START))


def _time_ticks(draw, y, top):
    font = report_font(25)
    ticks = list(range(WINDOW_START, WINDOW_END, 3 * DAY)) + [WINDOW_END]
    # Keep the closing label clear of the neighboring November 24 midnight mark.
    ticks = [stamp for stamp in ticks if stamp == WINDOW_END or WINDOW_END - stamp >= 2 * DAY]
    for stamp in ticks:
        x = _x(stamp)
        draw.line((x, top, x, y - 12), fill="#e3eaf2", width=1)
        text = "11/24 收盘" if stamp == WINDOW_END else _civil(stamp, "%m/%d")
        width = draw.textlength(text, font=font)
        left = max(X0, min(x - width / 2, X1 - width))
        draw.text((left, y), text, fill=MUTED, font=font, anchor="lt")


def _card(draw, top, bottom, title):
    draw.rounded_rectangle((56, top, 1544, bottom), radius=18, fill="white", outline=BORDER, width=2)
    draw.text((82, top + 18), title, fill=TEXT, font=report_font(34, bold=True), anchor="lt")


def _dashed(draw, points, color):
    # Dashes are keyed to horizontal pixels, leaving the blue path visible when the two values coincide.
    run = []
    for point in points:
        if (point[0] - X0) % 22 < 14:
            run.append(point)
        else:
            if len(run) > 1:
                draw.line(run, fill=color, width=4, joint="curve")
            run.clear()
    if len(run) > 1:
        draw.line(run, fill=color, width=4, joint="curve")


def _curve_panel(draw, top, bottom, title, times, curves, *, digits, zero_top=False):
    _card(draw, top, bottom, title)
    y0, y1 = top + 82, bottom - 60
    high = max(float(series.max()) for series in curves.values())
    low = min(float(series.min()) for series in curves.values())
    padding = max((high - low) * .06, .02 if zero_top else abs(high) * .001)
    high = 0. if zero_top else high + padding
    low -= padding
    _time_ticks(draw, y1 + 17, y0)
    font = report_font(24)
    for i in range(5):
        step = i / 4
        y = round(y0 + (y1 - y0) * step)
        draw.line((X0, y, X1, y), fill="#dfe7ef", width=1)
        label = f"{high - (high - low) * step:,.{digits}f}"
        draw.text((X0 - 12, y - 1), label, fill=MUTED, font=font, anchor="rm")
    x = [_x(stamp) for stamp in times]
    for name, values in curves.items():
        points = [(px, y0 + round((high - value) * (y1 - y0) / (high - low))) for px, value in zip(x, values, strict=True)]
        if name == "v23":
            _dashed(draw, points, COLOR[name])
        else:
            draw.line(points, fill=COLOR.get(name, "#2a3b50"), width=5, joint="curve")


def _event_mark(draw, x, y, marker, color):
    if marker == "diamond":
        points = [(x, y - 10), (x + 10, y), (x, y + 10), (x - 10, y)]
    elif marker == "square":
        points = [(x - 7, y - 7), (x + 7, y - 7), (x + 7, y + 7), (x - 7, y + 7)]
    elif marker == "down":
        points = [(x - 11, y - 8), (x + 11, y - 8), (x, y + 10)]
    else:
        points = [(x - 11, y + 8), (x + 11, y + 8), (x, y - 10)]
    draw.polygon(points, fill=color, outline="white", width=2)


def _protection_panel(draw, protection, events):
    top, bottom = 1356, 1640
    _card(draw, top, bottom, "模型保护期与成交标记")
    font = report_font(24)
    legend = (("diamond", "触发／接续"), ("square", "放行"), ("down", "清仓成交"), ("up", "恢复买入"))
    for i, (shape, label) in enumerate(legend):
        x = 706 + 190 * i
        _event_mark(draw, x, top + 39, shape, "#3b4d63")
        draw.text((x + 18, top + 28), label, font=font, fill=MUTED, anchor="lt")
    _time_ticks(draw, bottom - 38, top + 88)
    for i, name in enumerate(VERSIONS):
        mid = top + 116 + i * 75
        draw.text((X0 - 18, mid - 2), name, font=report_font(29, bold=True), fill=COLOR[name], anchor="rm")
        draw.rectangle((X0, mid - 15, X1, mid + 15), fill="#f2f5f8")
        for start, end in protection[name]:
            left, right = _x(start), _x(end)
            draw.rectangle((left, mid - 15, right, mid + 15), fill=SHADE[name])
            draw.line((left, mid + 14, right, mid + 14), fill=COLOR[name], width=4)
        if not protection[name]:
            draw.text((X0 + 18, mid - 1), "这段未触发模型保护", font=font, fill=MUTED, anchor="lm")
        for event in events:
            marker = EVENT_MARKS.get(event["kind"])
            if event["version"] != name or marker is None:
                continue
            _event_mark(draw, _x(event["timestamp"]), mid + MARK_OFFSETS[marker], marker, COLOR[name])


def _wrap(draw, text, max_width, font):
    lines, current = [], ""
    for char in text:
        if current and draw.textlength(current + char, font=font) > max_width:
            lines.append(current)
            current = char
        else:
            current += char
    return [*lines, current]


def _timeline(draw, events):
    top, bottom = 1662, 2334
    _card(draw, top, bottom, "触发、清仓与恢复时间线")
    draw.line((800, top + 75, 800, bottom - 22), fill=BORDER, width=2)
    for i, name in enumerate(VERSIONS):
        left = 84 + i * 744
        draw.text((left, top + 74), name, font=report_font(31, bold=True), fill=COLOR[name], anchor="lt")
        own = [event for event in events if event["version"] == name]
        for size in (26, 24, 22, 20):
            font = report_font(size)
            time_width = round(draw.textlength("11/24 23:55", font=font)) + 18
            lines = [_wrap(draw, event["text"], 708 - time_width, font) for event in own]
            if sum(len(parts) * (size + 5) + 9 for parts in lines) <= bottom - top - 152:
                break
        else:
            raise ValueError(f"{name} event timeline does not fit the replay image")
        y = top + 125
        for event, body in zip(own, lines, strict=True):
            stamp = _civil(event["timestamp"], "%m/%d %H:%M")
            draw.text((left, y), stamp, fill=COLOR[name], font=font, anchor="lt")
            for j, line in enumerate(body):
                draw.text((left + time_width, y + j * (size + 5)), line, fill=TEXT, font=font, anchor="lt")
            y += len(body) * (size + 5) + 9
        if not own:
            draw.text((left, y), "无已核验的状态变化或模拟成交", fill=MUTED, font=font, anchor="lt")


def _verify_series(timestamps, prices, equity, drawdown, protection, events):
    expected = np.arange(WINDOW_START, WINDOW_END + BAR, BAR)
    if not np.array_equal(timestamps, expected):
        raise ValueError("expected the complete 5-minute chart axis including November 24 close")
    if any(set(series) != set(VERSIONS) for series in (equity, drawdown, protection)):
        raise ValueError("expected independent v22 and v23 data series")
    for series in (prices, *equity.values(), *drawdown.values()):
        if series.shape != expected.shape or not np.isfinite(series).all():
            raise ValueError("invalid chart series or inconsistent marking grid")
    if (prices <= 0).any() or any((series > 1e-9).any() for series in drawdown.values()):
        raise ValueError("invalid price or signed drawdown")
    for model, intervals in protection.items():
        previous = WINDOW_START
        for start, end in intervals:
            if not previous <= start < end <= WINDOW_END or start % BAR or end % BAR:
                raise ValueError(f"invalid or overlapping {model} protection period")
            previous = end
    for event in events:
        if (event["version"] not in VERSIONS or not WINDOW_START <= event["timestamp"] <= WINDOW_END
                or not isinstance(event["text"], str) or not event["text"].strip()):
            raise ValueError("invalid or out-of-window event")


def render_comparison(*, strategy, quote, timestamps, prices, equity, drawdown, protection, events, target):
    """Render the verified same-window books. Timestamps are Unix epoch seconds."""
    if {"grid": "FDUSD", "dca": "USDT"}.get(strategy) != quote:
        raise ValueError("economic replay quote does not match the selected robot")
    timestamps = np.asarray(timestamps)
    prices = np.asarray(prices)
    equity = {name: np.asarray(values) for name, values in equity.items()}
    drawdown = {name: np.asarray(values) for name, values in drawdown.items()}
    events = sorted(events, key=lambda item: item["timestamp"])
    _verify_series(timestamps, prices, equity, drawdown, protection, events)

    image = Image.new("RGB", (WIDTH, HEIGHT), "#f3f6fa")
    draw = ImageDraw.Draw(image)
    draw.text((56, 42), f"{strategy.upper()} BTC-{quote}｜11 月下跌完整回放", fill=TEXT,
              font=report_font(55, bold=True), anchor="lt")
    draw.text((56, 123), "2026/11/03 00:00 至 11/24 收盘 · 台北时间 · 2 bps 滑点", fill=MUTED,
              font=report_font(29), anchor="lt")
    stats = {}
    for i, name in enumerate(VERSIONS):
        stats[name] = {
            "net_pnl": float(equity[name][-1] - equity[name][0]),
            "max_drawdown_pct": abs(float(drawdown[name].min())),
            "protection_hours": sum(end - start for start, end in protection[name]) / 3600,
        }
        values = stats[name]
        x = 56 + i * 754
        draw.rounded_rectangle((x, 170, x + 734, 245), radius=12, fill=SHADE[name])
        draw.text((x + 20, 195), name, font=report_font(30, bold=True), fill=COLOR[name], anchor="lt")
        label = (f"净盈亏 {values['net_pnl']:+.2f} {quote}　"
                 f"最大回撤 {values['max_drawdown_pct']:.2f}%　保护 {values['protection_hours']:.1f}h")
        draw.text((x + 126, 198), label, font=report_font(25), fill=COLOR[name], anchor="lt")
        if name == "v22":
            draw.line((x + 20, 232, x + 90, 232), fill=COLOR[name], width=4)
        else:
            for dx in range(20, 90, 18):
                draw.line((x + dx, 232, x + dx + 11, 232), fill=COLOR[name], width=4)

    _curve_panel(draw, 272, 597, f"市场价格（{quote}）", timestamps, {"price": prices}, digits=0)
    _curve_panel(draw, 617, 982, f"单机器人权益（{quote}）", timestamps,
                 {name: equity[name] for name in VERSIONS}, digits=1)
    _curve_panel(draw, 1002, 1336, "窗口内回撤（%）", timestamps,
                 {name: drawdown[name] for name in VERSIONS}, digits=2, zero_top=True)
    _protection_panel(draw, protection, events)
    _timeline(draw, events)
    draw.text((56, 2354), "五分钟连续账本｜窗口起点沿用原持仓｜清仓及恢复为模拟成交", fill=MUTED,
              font=report_font(26), anchor="lt")

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, "PNG", optimize=True)
    return {"strategy": strategy, "pair": f"BTC-{quote}", "path": str(target), "sha256": sha256_file(target),
            "width": WIDTH, "height": HEIGHT, "window_start": WINDOW_START, "window_end": WINDOW_END,
            "points": len(timestamps), "versions": stats}
