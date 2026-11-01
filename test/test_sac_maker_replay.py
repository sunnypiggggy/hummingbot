from decimal import Decimal

import pytest

from sac_runtime.replay import MakerScenario, replay_scenario


def trade(trade_id=1, *, stamp=1001, price="100", quantity="10", maker=True):
    return {"a": trade_id, "T": stamp, "p": price, "q": quantity, "m": maker}


def test_touch_earlier_and_wrong_aggressor_never_prove_a_fill():
    order = MakerScenario("BUY", Decimal("100"), Decimal("1"), 1000, 2000)
    for row in (trade(), trade(stamp=999, price="99"), trade(price="99", maker=False)):
        assert order.consume(row) == 0
    assert order.filled == 0


def test_trade_through_proxy_is_volume_capped_and_cannot_overfill():
    order = MakerScenario("BUY", Decimal("100"), Decimal("0.15"), 1000, 2000)
    assert order.consume(trade(price="99")) == Decimal("0.1")
    assert order.consume(trade(2, price="99")) == Decimal("0.05")
    assert order.consume(trade(3, price="99")) == 0


def test_replay_deduplicates_and_reports_unproven_queue_separately():
    events = [{"kind": "book", "observed_at_ms": 1000,
               "data": {"bidPrice": "100", "askPrice": "101"}},
              {"kind": "trade", "data": trade(price="99")},
              {"kind": "trade", "data": trade(price="99")}]
    result = replay_scenario(events, side="BUY", quantity="1")
    assert result["simulated_proxy_filled_quantity"] == "0.10"
    assert result["real_exchange_fills"] == 0 and not result["queue_position_known"]
    assert result["maker_annual_return"] is None
    events.append({"kind": "trade", "data": trade(price="98")})
    with pytest.raises(ValueError, match="Conflicting"):
        replay_scenario(events, side="BUY")
