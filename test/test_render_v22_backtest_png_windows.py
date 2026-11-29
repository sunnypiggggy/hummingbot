from datetime import timedelta, timezone
from pathlib import Path

from PIL import Image

from scripts.render_v22_backtest_png_windows import requested_windows, render_card


def test_requested_windows_include_exact_focus_periods() -> None:
    windows = {item[0]: item for item in requested_windows(1785117300)}
    assert windows["2026_jan_feb"][2:] == (1767225600, 1772323200)
    assert windows["2026_may_june"][2:] == (1777593600, 1782864000)
    assert windows["360d"][3] - windows["360d"][2] == 360 * 86400


def test_render_card_is_mobile_and_pair_specific(tmp_path: Path) -> None:
    start = 1767225600
    rows = [
        {"timestamp": float(start + hour * 3600), "equity": 190 + hour / 100,
         "drawdown_pct": -hour / 1000, "price": 100 + hour,
         "probability": 0.1 + hour / 1000, "entry_threshold": 0.2}
        for hour in range(72)
    ]
    target = tmp_path / "dca_btc.png"
    result = render_card(
        strategy="dca", pair="BTC-USDT", quote="USDT", rows=rows,
        intervals=[(start + 10 * 3600, start + 20 * 3600)],
        label="测试窗口", start=start, end=start + 72 * 3600,
        signed_start=start, target=target, production_model_sha256="a" * 64,
    )
    with Image.open(target) as image:
        assert image.size == (1440, 2400)
    assert result["pnl"] > 0
    assert result["risk_off_hours"] == 10


def test_november_card_includes_final_equity_but_not_protection_after_end(tmp_path: Path) -> None:
    start = 1794448800
    end = start + 72 * 3600
    rows = [
        dict(timestamp=stamp, equity=equity, drawdown_pct=drawdown, price=price,
             probability=.3, entry_threshold=.5, secondary_probability=.1, secondary_threshold=.2)
        for stamp, equity, drawdown, price in (
            (start, 200, 0, 74_000), (end - 300, 199, -.5, 69_000), (end, 198, -1., 68_000),
            (end + 300, 10, -95., 65_000),
        )
    ]
    result = render_card(
        strategy="grid", pair="BTC-FDUSD", quote="FDUSD", rows=rows, intervals=[(start, end + 3600)],
        label="11月12日主跌", start=start, end=end, signed_start=start,
        target=tmp_path / "nov12_grid_btc.png", production_model_sha256="a" * 64,
        model_label="BTC v23", chart_timezone=timezone(timedelta(hours=8)),
        include_window_close=True, secondary_signal=True, markers={"退出": [start + 300]},
    )
    assert result["evidence_end"] == end
    assert result["end_equity"] == 198
    assert result["pnl"] == -2
    assert result["max_drawdown_pct"] == -1
    assert result["risk_off_hours"] == 72
