from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from backtest_v23_btc_persistence import bounded_state, persistence_state
from train_v23_btc_persistence import HORIZONS, NOVEMBER, OCTOBER, clock, features, folds, outcomes, windows
from v23_interactive_report_data import lifecycle_marks


def test_recovery_needs_consecutive_hours_and_price_break_renews_deadline():
    breaks = [False, True, False, False, True, False, False, False, False]
    rebound = [False, False, True, True, False, True, False, True, True]
    assert bounded_state(breaks, rebound, 3, 4).tolist() == [
        False, True, True, True, True, True, True, True, False,
    ]
    assert bounded_state(breaks, [True] * len(breaks), 2, 6).tolist() == [
        False, True, True, False, True, True, False, False, False,
    ]
    assert bounded_state(breaks, [False] * len(breaks), 6, 12, [True] * len(breaks), 2).tolist() == [
        False, True, True, False, True, True, False, False, False,
    ]
    weak = [True, True, False, True, True, True, False, False, False]
    assert persistence_state(weak, rebound, 3, 2).tolist() == [False] * 5 + [True] * 3 + [False]


def test_unconfirmed_break_can_renew_a_pause_but_cannot_start_one():
    breaks = [True, False, True, True, False, False, True, True, False]
    entry_confirmed = [False, True, True, False, False, False, False, True, False]
    recovered = [False] * len(breaks)
    assert bounded_state(breaks, recovered, 4, 3, eligible=entry_confirmed).tolist() == [
        False, False, True, True, True, True, False, True, True,
    ]


def test_features_and_mature_outcomes_survive_truncation():
    steps = np.arange(3600)
    price = 60_000 * np.exp(.025 * np.sin(steps / 42) + .09 * np.cos(steps / 362))
    market = pd.DataFrame(dict(open=price, close=price, high=price * 1.002, low=price * .998,
                               volume=100. + steps % 23), index=steps * clock.HOUR)
    cutoff = market.index[-193]
    prefix = market.loc[:cutoff]
    pd.testing.assert_frame_equal(features(market).loc[:cutoff], features(prefix))
    for horizon in HORIZONS.values():
        mature = cutoff - horizon * clock.HOUR
        pd.testing.assert_series_equal(outcomes(market, horizon).loc[:mature], outcomes(prefix, horizon).loc[:mature])
        assert outcomes(prefix, horizon).tail(horizon).isna().all()


def test_monthly_forecasts_keep_fit_and_calibration_labels_outside_next_partition():
    calendar = list(folds())
    assert calendar[-2:] == [
        ("october_asof", OCTOBER, NOVEMBER), ("november_asof", NOVEMBER, clock.END),
    ]
    assert calendar[0][1] == clock.FIRST
    assert all(left[2] == right[1] for left, right in zip(calendar, calendar[1:]))
    for family, horizon in HORIZONS.items():
        t = np.arange(OCTOBER - 422 * clock.DAY, NOVEMBER + clock.HOUR, clock.HOUR)
        fit, calibration, forecast = windows(t, np.arange(len(t)) % 2, family, OCTOBER, NOVEMBER)
        assert t[fit][-1] + horizon * clock.HOUR < t[calibration][0]
        assert t[calibration][-1] + horizon * clock.HOUR < t[forecast][0]


def test_liquidation_chart_uses_fills_and_book_recovery_instead_of_risk_signal_boundaries():
    pair = "BTC-USDT"
    axis = np.arange(0, 2400, 300)
    markets = {pair: pd.DataFrame({"timestamp": axis[:-1], "open": 80000.})}
    events = pd.DataFrame([
        (pair, 300, "EXIT_COMPLETE", "BTC_PRICE_PROTECTION", .40),
        (pair, 900, "EXIT_COMPLETE", "PORTFOLIO_DRAWDOWN", .40),
        (pair, 1200, "REENTRY", None, np.nan),
        (pair, 1800, "EXIT_COMPLETE", "V22_RISK_OFF", .40),
    ], columns=["pair", "ts", "kind", "reason", "dust_value"])
    fills = pd.DataFrame([
        (pair, 300, "TAKER", "SELL", "BTC_PRICE_PROTECTION", .001, 79.98),
        (pair, 1200, "TAKER", "BUY", "REENTRY", .001, 80.02),
        (pair, 1500, "TAKER", "SELL", "TAKE_PROFIT", .0001, 8.00),
    ], columns=["pair", "ts", "kind", "side", "reason", "quantity", "notional"])
    sold, dust, recovered, still_protected = lifecycle_marks("dca", 2, "v23", events, fills, markets, axis)
    assert (sold["qty"], sold["price"], sold["relatedTs"]) == (.001, 79980., 1200)
    assert (dust["qty"], dust["price"], dust["relatedTs"]) == (0., None, 1200)
    assert (recovered["qty"], recovered["relatedTs"]) == (.001, 300)
    assert still_protected["relatedTs"] is None
