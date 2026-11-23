from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_v23_regime as model


def candles(n=1200):
    x = np.arange(n)
    close = 100 + np.sin(x / 70) * 3
    return pd.DataFrame(
        dict(close=close, high=close + 1, volume=2.0 + x % 7), index=pd.Index(x * 3600, name="signal_ts")
    )


def test_occupation_equality_tail_and_current_drawdown_are_all_required():
    m = candles()
    m["close"] = 90.0
    m["high"] = 100.0
    i = 800
    outcome = lambda: model.labels(m).iloc[i]
    m.iloc[i + 1 : i + 169, m.columns.get_loc("close")] = 96.0
    m.iloc[i + 1 : i + 49, m.columns.get_loc("close")] = 97.0
    assert outcome() == 1
    m.iloc[i + 49, m.columns.get_loc("close")] = 97.0
    assert outcome() == 0
    m.iloc[i + 1 : i + 169, m.columns.get_loc("close")] = 96.0
    m.iloc[i + 145 : i + 169, m.columns.get_loc("close")] = 97.0
    assert outcome() == 0
    m.iloc[i + 145 : i + 169, m.columns.get_loc("close")] = 96.0
    m.iloc[i, m.columns.get_loc("close")] = 99.0
    assert outcome() == 0
    m.iloc[i, m.columns.get_loc("close")] = 90.0
    m.iloc[i + 35, m.columns.get_loc("close")] = np.nan
    assert np.isnan(outcome())
    assert model.labels(m).iloc[-168:].isna().all()


def test_known_high_is_fixed_when_future_high_changes():
    m = candles()
    m["close"] = 90.0
    m["high"] = 100.0
    m.iloc[750:900, m.columns.get_loc("high")] = 115.0
    original = model.labels(m)
    m.iloc[901:1100, m.columns.get_loc("high")] = 1000.0
    pd.testing.assert_series_equal(original.iloc[:901], model.labels(m).iloc[:901], check_exact=True)


def test_trailing_market_features_see_only_closed_hours_and_tie_break_peak_age():
    m = candles(3400)
    m.iloc[3010:3012, m.columns.get_loc("high")] = 120.0
    old = pd.DataFrame({k: 0.0 for k in model.base.FEATURES}, index=m.index)
    all_x = model.regime_features(m, old)
    np.testing.assert_array_equal(all_x.loc[m.index[3010] : m.index[3013], model.EXTRA[0]], [0, 0, 1, 2])
    part = model.regime_features(m.iloc[:3100], old.iloc[:3100])
    pd.testing.assert_frame_equal(part, all_x.loc[part.index], check_exact=True)
    assert all_x.index.min() == m.index[719 + 90 * 24 - 1]
