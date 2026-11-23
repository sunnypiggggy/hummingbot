from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from stocks_runtime.trade_desk import summarize_position, ticket


@pytest.mark.asyncio
async def test_buy_presets_use_wallet_and_exposure_and_sell_presets_use_own_inventory():
    ledger = SimpleNamespace(
        capital_usage=AsyncMock(return_value={
            "quote_total": Decimal("640"), "pending_buy_principal": Decimal("13.21"), "fee_reserve": Decimal(".35"),
            "by_symbol": {"AAPL": Decimal("410")}, "principal_and_mtm": Decimal("429"),
        }),
        whitelist_entry=AsyncMock(return_value={"enabled": True, "max_position_notional": "500"}),
        active_limits=AsyncMock(return_value=SimpleNamespace(
            max_symbol_exposure=Decimal("1000"), max_managed_exposure=Decimal("2000"), max_order_notional=Decimal("500"),
        )),
        managed_available=AsyncMock(return_value=Decimal("3.257")),
    )
    policy = SimpleNamespace(prices={}, symbols={"AAPL"}, new_risk_ready=lambda: True,
                             history=SimpleNamespace(ready=True, external_latched=False))
    account = SimpleNamespace(current={"usdc_available": Decimal("576.44"),
                                       "items": [{"symbol": "AAPL", "available": Decimal("3.211")}]})
    books = SimpleNamespace(snapshot=AsyncMock(return_value={
        "eligible": True, "phase": "MARKET_OPEN", "overnight_supported": True,
        "bid": Decimal("99"), "ask": Decimal("100"), "tick_size": Decimal(".01"),
        "step_size": Decimal(".01"), "fractional": True, "min_qty": Decimal(".01"),
        "min_notional": Decimal("5"),
    }))
    state = SimpleNamespace(stocks_ledger=ledger, stocks_policy=policy, stocks_live_account=account,
                            stocks_session_orders=books)
    result = await ticket(state, "AAPL", "RTH", "MARKET", "BUY", 0)
    options = {value["key"]: value for value in result["options"]}
    assert result["cash_available"] == Decimal("562.88")
    assert options["MAX"]["amount"] == Decimal("90.35")
    assert options["MAX"]["market_principal"] == Decimal("90.00")
    assert options["50"]["market_principal"] == Decimal("49.65")
    assert not options["25%"]["enabled"]
    sells = await ticket(state, "AAPL", "24H", "LIMIT", "SELL", 1)
    assert sells["indicative_price"] == Decimal("99.99")
    assert sells["sellable"] == Decimal("3.211")
    assert {option["key"]: option["amount"] for option in sells["options"]} == {
        "25%": Decimal(".80"), "50%": Decimal("1.60"), "75%": Decimal("2.40"), "MAX": Decimal("3.21"),
    }
    account.current = None
    stale = await ticket(state, "AAPL", "RTH", "LIMIT", "BUY", 0)
    assert stale["cash_available"] is None and not any(option["enabled"] for option in stale["options"])


def test_wallet_cost_and_strategy_stock_are_distinct_from_manually_sellable_shares():
    wallet = dict(symbol="AAPL", asset="EQ_AAPL", total=Decimal("5"), available=Decimal("4"))
    lots = [
        dict(symbol="AAPL", owner_id="unassigned", total_base=Decimal("2"), available_base=Decimal("1.5"),
             cost_quote=Decimal("200")),
        dict(symbol="AAPL", owner_id=":round:session001", total_base=Decimal("2"), available_base=Decimal("2"),
             cost_quote=Decimal("240")),
    ]
    result = summarize_position(wallet, lots, True)
    assert result["manual_sellable"] == Decimal("1.5")
    assert result["strategy_held"] == Decimal("2")
    assert result["average_cost"] is None
    wallet["total"] = Decimal("4")
    assert summarize_position(wallet, lots, True)["average_cost"] == Decimal("110")
    assert summarize_position(wallet, lots, False)["manual_sellable"] is None
