"""Economic execution of the BTC-only hourly overlay in both offline replay engines."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from backtest_grid_v22_recovery_counters_2026 import replay_grid
from replay_v22_365d import dca_replay


START = 86400
HOUR = 3600
BTC_SIGNAL = "BTC-FDUSD"


def inputs(engine, hours=6):
    quote = "FDUSD" if engine == "grid" else "USDT"
    times = START + np.arange(hours * 12) * 300
    frames = {
        f"{asset}-{quote}": pd.DataFrame(dict(timestamp=times, open=100., high=100., low=100., close=100.))
        for asset in ("BTC", "ETH")
    }
    signals = pd.DataFrame([
        dict(pair=f"{asset}-FDUSD", signal_ts=START + h * HOUR, arm="A", risk_off=False,
             price_protection=(asset == "ETH" or h == 1))
        for asset in ("BTC", "ETH") for h in range(-1, hours)
    ])
    filters = {p: dict(step_size=.0001, market_step_size=.0001, tick_size=.01, minimum_notional=5.)
               for p in frames}
    return frames, signals, filters


def run(engine, frames, signals, filters, **kwargs):
    if engine == "grid":
        end = int(frames[BTC_SIGNAL].timestamp.iloc[-1]) + 300
        return replay_grid(frames, signals, filters, "A", START, end, **kwargs)
    return dca_replay(frames, signals, filters, "with_v22", **kwargs)


@pytest.mark.parametrize("engine", ["grid", "dca"])
def test_exit_uses_owned_btc_once_at_next_causal_open_and_charges_slippage(engine):
    frames, signals, filters = inputs(engine)
    btc, eth = frames
    qty = 1. if engine == "grid" else .95
    start = START + HOUR + 300
    frames[btc].loc[frames[btc].timestamp.eq(start), ["open", "high"]] = 101.
    eq, trades, events, books = run(engine, frames, signals, filters, price_action="exit", slippage_bps=15.)
    assert not eq.risk_off.any() and not eq.loc[eq.pair.eq(eth), "price_protection"].any()
    affected = eq.loc[eq.price_protection]
    assert affected.ts.min() == start + 300 and affected.ts.max() == start + HOUR
    assert affected.base.eq(0.).all() and not affected.active.any()
    sales = trades.loc[trades.side.eq("SELL")]
    assert len(sales) == 1
    sale = sales.iloc[0]
    assert (sale.ts, sale.reason, sale.pair, sale.kind) == (start, "BTC_PRICE_PROTECTION", btc, "TAKER")
    assert sale.quantity == pytest.approx(qty)
    assert sale.price == pytest.approx(101. * (1 - .0015))
    assert sale.fee == pytest.approx(.001 * sale.price * qty)
    assert sale.slippage_cost == pytest.approx(101. * .0015 * qty)
    assert events.loc[events.kind.eq("EXIT_COMPLETE"), "pair"].tolist() == [btc]
    rebuy = trades.loc[trades.side.eq("BUY")].iloc[0]
    assert rebuy.reason == "REENTRY" and rebuy.ts == start + HOUR + 3 * 300
    assert rebuy.price == pytest.approx(100 * 1.0015)
    assert books[eth].base == pytest.approx(qty)
    np.testing.assert_allclose(eq.equity, eq.base * eq.price + eq.quote)


@pytest.mark.parametrize("engine", ["grid", "dca"])
@pytest.mark.parametrize("action", ["pause", "exit"])
def test_v22_exit_precedes_overlay_and_clearing_v22_cannot_bypass_price_gate(engine, action):
    frames, signals, filters = inputs(engine)
    only_btc = signals.pair.eq(BTC_SIGNAL)
    signals.loc[only_btc, "price_protection"] = signals.signal_ts.between(START, START + HOUR)
    signals.loc[only_btc, "risk_off"] = signals.signal_ts.eq(START)
    eq, trades, _, _ = run(engine, frames, signals, filters, price_action=action)
    btc = next(iter(frames))
    assert list(trades.reason) == ["V22_RISK_OFF", "REENTRY"]
    assert list(trades.ts) == [START + 300, START + 2 * HOUR + 4 * 300]
    price_only = eq.loc[eq.pair.eq(btc) & eq.price_protection & ~eq.risk_off]
    assert len(price_only) == 12 and not price_only.active.any()


@pytest.mark.parametrize("engine", ["grid", "dca"])
def test_pause_cancels_open_bids_prevents_refills_and_keeps_ordinary_sales(engine):
    frames, signals, filters = inputs(engine)
    btc = next(iter(frames))
    bars = frames[btc]
    start = START + HOUR + 300
    # Create a Grid inventory deficit or a partly filled DCA executor before activation.
    if engine == "grid":
        bars.loc[bars.timestamp.eq(START + 1200), "high"] = 102.3
    else:
        bars.loc[bars.timestamp.eq(START + 1200), "low"] = 98.9
    bars.loc[bars.timestamp.eq(start), ["high", "low", "close"]] = [103.5, 93., 101.5]
    bars.loc[bars.timestamp.eq(start + 300), "low"] = 93.
    base = run(engine, frames, signals, filters)[1]
    eq, trades, _, books = run(engine, frames, signals, filters, price_action="pause")
    low_touches = base.loc[base.pair.eq(btc) & base.ts.between(start + 300, start + 600)]
    assert low_touches.side.eq("BUY").any()
    during = trades.loc[trades.pair.eq(btc) & trades.ts.between(start + 300, start + HOUR - 1)]
    assert not during.empty and during.side.eq("SELL").all()
    assert during.reason.eq("GRID" if engine == "grid" else "TAKE_PROFIT").all()
    assert eq.loc[eq.price_protection, "active"].all() and books[btc].active


@pytest.mark.parametrize("engine", ["grid", "dca"])
def test_portfolio_recovery_waits_for_btc_permission_and_existing_cooldown(engine):
    frames, signals, filters = inputs(engine, hours=17)
    for frame in frames.values():
        frame.loc[frame.timestamp >= START + 900, ["open", "high", "low", "close"]] = 75.
    signals.loc[signals.pair.eq(BTC_SIGNAL), "price_protection"] = signals.signal_ts.between(
        START + 11 * HOUR, START + 13 * HOUR)
    _, trades, _, _ = run(engine, frames, signals, filters, price_action="pause")
    assert set(trades.loc[trades.reason.eq("PORTFOLIO_LOSS"), "pair"]) == set(frames)
    recovery = trades.loc[trades.reason.eq("REENTRY")]
    assert set(recovery.pair) == set(frames)
    assert recovery.ts.nunique() == 1 and recovery.ts.min() >= START + 14 * HOUR + 300


@pytest.mark.parametrize("engine", ["grid", "dca"])
def test_no_action_ignores_overlay_and_inactive_overlay_is_economically_identical(engine):
    frames, signals, filters = inputs(engine)
    signals.loc[signals.signal_ts.eq(START + 2 * HOUR), "risk_off"] = True
    legacy = run(engine, frames, signals.drop(columns="price_protection"), filters)
    disabled = run(engine, frames, signals, filters, price_action="none", slippage_bps=2.)
    inactive = run(engine, frames, signals.assign(price_protection=False), filters, price_action="exit")
    for index in range(3):
        pd.testing.assert_frame_equal(legacy[index], disabled[index], check_exact=True)
        pd.testing.assert_frame_equal(legacy[index], inactive[index][legacy[index].columns], check_exact=True)
    assert legacy[3] == disabled[3] == inactive[3]


@pytest.mark.parametrize("engine", ["grid", "dca"])
def test_active_overlay_requires_unambiguous_flags_and_valid_execution_cost(engine):
    frames, signals, filters = inputs(engine)
    with pytest.raises(ValueError, match="BTC-FDUSD"):
        run(engine, frames, signals.drop(columns="price_protection"), filters, price_action="pause")
    flags_as_strings = signals.assign(price_protection=signals.price_protection.astype(str))
    with pytest.raises(ValueError, match="explicit boolean flags"):
        run(engine, frames, flags_as_strings, filters, price_action="exit")
    with pytest.raises(ValueError, match="basis points"):
        run(engine, frames, signals, filters, slippage_bps=-1)


def test_grid_pauses_first_and_sells_only_after_separate_confirmation():
    frames, signals, filters = inputs("grid")
    hour = signals.signal_ts
    btc = signals.pair.eq(BTC_SIGNAL)
    signals["price_protection"] = btc & hour.between(START + HOUR, START + 4*HOUR)
    signals["confirmed"] = btc & hour.between(START + 3*HOUR, START + 4*HOUR)
    eq, trades, _, _ = run("grid", frames, signals, filters, price_action="exit", price_exit_field="confirmed")
    pause, exit_at = START + HOUR + 300, START + 3*HOUR + 300
    held = eq.loc[eq.pair.eq(BTC_SIGNAL) & eq.ts.between(pause+300,exit_at)]
    assert held.price_protection.all() and held.base.eq(1.).all()
    direct = trades.loc[trades.reason.eq("BTC_PRICE_PROTECTION")]
    assert direct.ts.tolist() == [exit_at]
    assert direct.signal_ts.tolist() == [exit_at-300]
    assert direct.quantity.tolist() == [1.]
    assert not trades.loc[trades.pair.eq(BTC_SIGNAL) & trades.ts.between(pause,exit_at),"side"].eq("BUY").any()

    signals["risk_off"] = btc & hour.eq(START + 2*HOUR)
    _, trades, _, _ = run("grid",frames,signals,filters,price_action="exit",price_exit_field="confirmed")
    assert trades.loc[trades.side.eq("SELL"),"reason"].tolist() == ["V22_RISK_OFF"]

    signals.loc[btc,"confirmed"] = True
    with pytest.raises(ValueError, match="outlasts"):
        run("grid",frames,signals,filters,price_action="exit",price_exit_field="confirmed")
