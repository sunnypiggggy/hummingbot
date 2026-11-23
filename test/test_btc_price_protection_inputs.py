from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import btc_price_protection_inputs as inputs


def candles(hours):
    rows = [
        (i * 3600 + offset, close, high, low, close, 1.0)
        for i, (low, high, close) in enumerate(hours)
        for offset in range(0, 3600, 300)
    ]
    return pd.DataFrame(rows, columns=inputs.rolling.COLUMNS)


def test_closed_hour_breakout_excludes_current_wick_and_uses_strict_inequalities():
    hours = [(99, 101, 100)] * 200 + [
        (99, 101, 99),
        (97, 101, 98),
        (99, 101, 100),
        (99, 101, 101),
        (99, 104, 102),
    ]
    frame = candles(hours)
    flags = inputs.donchian(frame)
    assert list(flags.iloc[200:]) == [False, True, True, True, False]
    assert flags.index[201] == 202 * 3600
    partial = inputs.donchian(frame.iloc[:-1])
    pd.testing.assert_series_equal(partial, flags.iloc[:-1])


def test_channel_recovery_requires_price_above_sma200():
    hours = [(199, 201, 200)] * 175 + [(99, 101, 100)] * 35 + [(95, 101, 98), (99, 104, 103), (101, 205, 203)]
    flags = inputs.donchian(candles(hours))
    assert list(flags.iloc[-3:]) == [True, True, False]


def test_entry_can_warm_before_sma200_and_missing_average_cannot_release_it():
    hours = [(99, 101, 100)] * 20 + [(95, 99, 98), (100, 105, 104)]
    flags = inputs.donchian(candles(hours))
    assert list(flags.iloc[-3:]) == [False, True, True]


def test_btc_multiplier_changes_only_weekly_btc_thresholds_without_mutating_reference():
    btc = {
        "features": ["a"],
        "weeks": [{"fold": i, "entry_threshold": t, "model": object()} for i, t in enumerate((0.5, 0.25))],
    }
    eth = {"features": ["b"], "weeks": [{"fold": 7, "entry_threshold": 0.75}]}
    original = {"pairs": {"BTC-FDUSD": btc, "ETH-FDUSD": eth}}
    adjusted = inputs.scaled_bundle(original)
    assert adjusted["pairs"]["ETH-FDUSD"] is eth
    assert adjusted["pairs"]["BTC-FDUSD"]["features"] is btc["features"]
    for old, new in zip(btc["weeks"], adjusted["pairs"]["BTC-FDUSD"]["weeks"]):
        assert new == {**old, "entry_threshold": old["entry_threshold"] * 0.95}
    assert [week["entry_threshold"] for week in btc["weeks"]] == [0.5, 0.25]


def test_native_gate_includes_btc_threshold_equality_and_carries_active_latch_to_next_week():
    hours = list(range(10))
    scores = pd.DataFrame(
        {
            "pair": ["BTC-FDUSD"] * len(hours),
            "arm": ["A"] * len(hours),
            "signal_ts": [h * 3600 for h in hours],
            "threshold": [0.5] * len(hours),
            "probability": [0.475 if h == 4 else 0.0 for h in hours],
            "fold": [1 if h < 8 else 2 for h in hours],
            "risk_off": [False] * len(hours),
            "transition": ["clear"] * len(hours),
        }
    )
    panel = scores[["pair", "signal_ts"]].assign(last_complete_4h_ts=[h // 4 * 14400 for h in hours])
    for col, value in zip(inputs.rolling.STRUCTURE, (-1.0, -1.0, -1.0, -1.0, 0.8)):
        panel[col] = value
    weeks = [
        {"fold": 1, "test_start": 0, "entry_threshold": 0.5},
        {"fold": 2, "test_start": 8 * 3600, "entry_threshold": 0.5},
    ]
    model = {"pairs": {"BTC-FDUSD": {"weeks": weeks}}}
    original = inputs.replay_gate(scores, panel, model)
    changed = inputs.replay_gate(scores, panel, inputs.scaled_bundle(model))
    assert not original.risk_off.any()
    assert changed.transition.to_list() == ["clear"] * 4 + ["enter"] + ["hold"] * 5
