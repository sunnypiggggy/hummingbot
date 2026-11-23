"""Closed-bar decisions, cash reconciliation and protective exits in the offline grid comparison."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from backtest_grid_v22_recovery_counters_2026 import max_dd, replay_grid


PAIRS = ("BTC-FDUSD", "ETH-FDUSD")
BTC, ETH = PAIRS
START = 86400


def bars(hourly):
    prices = np.repeat(np.array(hourly, dtype=float), 12)
    return pd.DataFrame({
        "timestamp": START + np.arange(len(prices)) * 300, "open": prices,
        "high": prices, "low": prices, "close": prices, "volume": 1.,
    })


def scenario():
    candles = {p: bars([100.] * 6) for p in PAIRS}
    hours = START + np.arange(-1, 6) * 3600
    gates = pd.DataFrame([
        {"signal_ts": t, "arm": "A", "pair": p, "risk_off": False}
        for p in PAIRS for t in hours
    ])
    filters = {p: {"tick_size": .01, "step_size": .0001, "minimum_notional": 5.} for p in PAIRS}
    signals = {
        p: pd.DataFrame({"decision_ts": hours, "enter": False, "exit": False}) for p in PAIRS
    }
    signals[BTC].loc[signals[BTC].decision_ts == START + 3600, "enter"] = True
    return candles, gates, filters, signals


def test_hourly_breakout_and_reversal_require_closed_candles():
    from backtest_grid_trend_retention import trend_signals

    # The second close beats the original range high, but not the first breakout bar's high.
    source = bars([100.] * 48 + [104., 103., 95.] + [103.] * 3)
    source.loc[source.timestamp == START + 48 * 3600, "high"] = 106.
    first, second, third = [START + h * 3600 for h in (49, 50, 51)]
    complete = trend_signals(source).set_index("decision_ts")
    assert not complete.loc[first, "enter"]
    assert complete.loc[second, "enter"]
    assert complete.loc[third, "exit"]
    for boundary in (second, third):
        # This prefix has also seen part of the next hour. Its high/low/close
        # must have zero effect on decisions that can already be executed.
        prefix = source.loc[source.timestamp < boundary + 1800].copy()
        prefix.loc[prefix.timestamp >= boundary, ["open", "high", "low", "close"]] = 40.
        partial = trend_signals(prefix).set_index("decision_ts")
        assert partial.index.max() <= boundary
        pd.testing.assert_frame_equal(complete.loc[:boundary, ["enter", "exit"]], partial[["enter", "exit"]])


@pytest.mark.parametrize("fraction", [.5, 1.])
def test_risk_off_liquidates_pair_owned_trend_inventory_once(fraction):
    candles, gates, filters, signals = scenario()
    # The model's hour-close gate becomes executable five minutes later.
    off_ts = START + 2 * 3600
    gates.loc[gates.pair.eq(BTC) & (gates.signal_ts >= off_ts), "risk_off"] = True
    eq, trades, events, books = replay_grid(
        candles, gates, filters, "A", START, START + 6 * 3600,
        trend_signals=signals, retain_fraction=fraction,
    )
    during = eq[eq.pair.eq(BTC) & eq.trend_active]
    assert not during.empty and np.allclose(during.trend_base, fraction)
    assert ((eq.trend_base >= 0) & (eq.trend_base <= eq.base + 1e-10)).all()
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert (trade.pair, trade.side, trade.reason, trade.ts) == (BTC, "SELL", "V22_RISK_OFF", off_ts + 300)
    assert trade.quantity == pytest.approx(1.)
    assert trade.price == pytest.approx(100 * .9998)
    assert trade.fee == pytest.approx(trade.price * .001)
    assert events.kind.eq("TREND_ENTER").sum() == 1
    assert events.kind.eq("TREND_RISK_EXIT").sum() == 1
    assert not eq.loc[(eq.ts > trade.ts) & eq.pair.eq(BTC), "trend_active"].any()
    assert books[BTC].base == pytest.approx(0.) and books[ETH].base == pytest.approx(1.)
    assert books[BTC].quote == pytest.approx(100 + trade.notional - trade.fee)
    assert books[ETH].quote == pytest.approx(100.)
    np.testing.assert_allclose(eq.equity, eq.quote + eq.base * eq.price)
    path = eq.groupby("ts").equity.sum() + 20
    lost = trade.fee + trade.slippage_cost
    assert path.iloc[-1] - 420 == pytest.approx(-lost)
    assert max_dd(path, 420) == pytest.approx(100 * lost / 420)


@pytest.mark.parametrize("fraction", [.5, 1.])
def test_normal_exit_only_sells_reserved_base_and_charges_taker(fraction):
    candles, gates, filters, signals = scenario()
    exit_ts = START + 2 * 3600
    signals[BTC].loc[signals[BTC].decision_ts == exit_ts, "exit"] = True
    _, trades, events, books = replay_grid(
        candles, gates, filters, "A", START, START + 6 * 3600,
        trend_signals=signals, retain_fraction=fraction,
    )
    assert events.kind.eq("TREND_EXIT").sum() == 1
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert (trade.pair, trade.ts, trade.side, trade.reason, trade.kind) == (BTC, exit_ts, "SELL", "TREND_EXIT", "TAKER")
    assert trade.quantity == pytest.approx(fraction)
    assert books[BTC].base == pytest.approx(1. - fraction)
    assert books[ETH].base == pytest.approx(1.)
    assert trade.fee > 0 and trade.slippage_cost > 0


def test_grid_baseline_identical_with_zero_retention():
    candles, gates, filters, signals = scenario()
    candles[BTC].loc[candles[BTC].timestamp == START + 1800, "high"] = 110.
    args = candles, gates, filters, "A", START, START + 6 * 3600
    baseline = replay_grid(*args)
    zero = replay_grid(*args, trend_signals=signals, retain_fraction=0.)
    for expected, actual in zip(baseline[:3], zero[:3]):
        pd.testing.assert_frame_equal(expected, actual[expected.columns])


def test_existing_protective_exit_precedes_simultaneous_trend_exit():
    candles, gates, filters, signals = scenario()
    decision = START + 2 * 3600
    btc = candles[BTC]
    btc.loc[btc.timestamp == decision - 300, ["low", "close"]] = 90.
    btc.loc[btc.timestamp >= decision, ["open", "high", "low", "close"]] = 90.
    signals[BTC].loc[signals[BTC].decision_ts == decision, "exit"] = True
    _, trades, events, books = replay_grid(
        candles, gates, filters, "A", START, START + 6 * 3600,
        trend_signals=signals, retain_fraction=1.,
    )
    assert len(trades) == 1
    sale = trades.iloc[0]
    assert (sale.ts, sale.reason, sale.pair) == (decision, "STRATEGY_LOSS", BTC)
    assert sale.quantity == pytest.approx(1.)
    assert (events.kind == "TREND_RISK_EXIT").sum() == 1
    assert not events.kind.eq("TREND_EXIT").any()
    assert books[ETH].base == pytest.approx(1.)


@pytest.mark.parametrize("fraction", [.5, 1.])
def test_grid_cannot_fill_reserved_inventory_during_price_spike(fraction):
    candles, gates, filters, signals = scenario()
    btc = candles[BTC]
    # The first spike is in the breakout's execution bar, the second follows
    # the remaining grid's rebuild. Check both old and new orders.
    btc.loc[btc.timestamp.isin([START + 3600, START + 3900]), "high"] = 140.
    eq, trades, _, _ = replay_grid(
        candles, gates, filters, "A", START, START + 6 * 3600,
        trend_signals=signals, retain_fraction=fraction,
    )
    retained = eq[eq.trend_active & eq.pair.eq(BTC)]
    assert not retained.empty and np.allclose(retained.trend_base, fraction)
    assert (retained.base >= retained.trend_base - 1e-10).all()
    if fraction == 1.:
        assert trades.empty
        assert retained.orders.eq(0).all()
    else:
        assert trades.side.eq("SELL").all() and trades.reason.eq("GRID").all()
        assert trades.ts.min() > START + 3900
        assert 0 < trades.quantity.sum() <= 1 - fraction + 1e-10
