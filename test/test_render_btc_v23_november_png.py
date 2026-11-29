from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from render_btc_v23_november_png import risk_intervals, robot_rows
from render_v22_backtest_png_windows import render_card


def test_november_card_uses_window_close_and_preserves_drawdown_and_protection(tmp_path):
    times = np.arange(1_794_448_800, 1_794_450_000, 300)
    rows = robot_rows(
        times, np.array([100., 120., 90., 96.]), np.array([80., 75., 73., 72.]),
        {"probability": [0.1] * 4, "entry_threshold": [0.5] * 4},
    )
    # The final mark closes the preceding candle and cannot add protection time.
    intervals = risk_intervals(times[:-1], [True, False, True])
    assert intervals == [(times[0], times[1]), (times[2], times[3])]
    result = render_card(
        strategy="grid", pair="BTC-FDUSD", quote="FDUSD", rows=rows,
        intervals=intervals, label="11 月重点时段", start=int(times[0]), end=int(times[-1]),
        signed_start=int(times[0]), target=tmp_path / "btc.png",
        production_model_sha256="a" * 64, model_label="BTC v23", include_window_close=True,
    )
    assert result["points"] == 4
    assert result["max_drawdown_pct"] == -25.
    assert result["pnl"] == -4.
    assert result["risk_off_hours"] == 1/6
