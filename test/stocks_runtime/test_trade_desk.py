from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest

from stocks_runtime.position_cost import PositionCost
from stocks_runtime.trade_desk import portfolio, summarize_position, ticket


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
        wallet_sell_capacity=AsyncMock(return_value=Decimal("3.211")),
    )
    policy = SimpleNamespace(prices={}, symbols={"AAPL"}, mode="LIVE", live_authorized=True, new_risk_ready=lambda: True,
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
    assert sells["wallet_sell"] is True
    assert {option["key"]: option["amount"] for option in sells["options"]} == {
        "25%": Decimal(".80"), "50%": Decimal("1.60"), "75%": Decimal("2.40"), "MAX": Decimal("3.21"),
    }
    account.current = None
    stale = await ticket(state, "AAPL", "RTH", "LIMIT", "BUY", 0)
    assert stale["cash_available"] is None and not any(option["enabled"] for option in stale["options"])
    ledger.wallet_sell_capacity.return_value = None
    stale = await ticket(state, "AAPL", "RTH", "LIMIT", "SELL", 0)
    assert stale["sellable"] is None and not any(option["enabled"] for option in stale["options"])


def test_wallet_cost_and_strategy_stock_are_distinct_from_manually_sellable_shares():
    wallet = dict(symbol="AAPL", asset="EQ_AAPL", total=Decimal("5"), available=Decimal("4"))
    lots = [
        dict(symbol="AAPL", owner_id="unassigned", total_base=Decimal("2"), available_base=Decimal("1.5"),
             cost_quote=Decimal("200")),
        dict(symbol="AAPL", owner_id=":round:session001", total_base=Decimal("2"), available_base=Decimal("2"),
             cost_quote=Decimal("240")),
    ]
    result = summarize_position(wallet, lots, True, Decimal("1.5"), mark=(Decimal("115"), 1780000000000))
    assert result["manual_sellable"] == Decimal("1.5")
    assert result["strategy_held"] == Decimal("2")
    assert result["average_cost"] is None
    assert (result["mark_price"], result["mark_at_ms"], result["mark_kind"]) == (
        Decimal("115"), 1780000000000, "BID"
    )
    assert result["market_value"] == Decimal("575")
    assert result["unrealized_pnl"] is None and result["unrealized_pnl_pct"] is None
    wallet["total"] = Decimal("4")
    basis = PositionCost("AAPL", Decimal("4"), Decimal("440"), Decimal(".7"), 1780000000000, 2, 2)
    based = summarize_position(wallet, lots, True, mark=(Decimal("99"), 1780000000000), basis=basis)
    assert based["average_cost"] == Decimal("110")
    assert based["market_value"] == Decimal("396")
    assert based["unrealized_pnl"] == Decimal("-44")
    assert based["unrealized_pnl_pct"] == Decimal("-10")
    assert based["cost_source"] == "BINANCE_FILLS" and based["cost_buy_fees"] == Decimal(".7")
    unmarked = summarize_position(wallet, lots, True)
    assert unmarked["mark_price"] is None and unmarked["market_value"] is None
    assert unmarked["unrealized_pnl"] is None and unmarked["unrealized_pnl_pct"] is None
    assert summarize_position(wallet, lots, False)["manual_sellable"] is None


def test_wallet_valuation_excludes_unverified_residual_from_cost_and_unrealized_return():
    quantity, residual, mark = Decimal("1.12893141"), Decimal(".000000001"), Decimal("89.50")
    total_cost = Decimal("99.56")
    wallet = dict(symbol="ANT", asset="EQ_ANT", total=quantity + residual, available=quantity + residual)
    basis = PositionCost("ANT", quantity, total_cost, Decimal(".34"), 1780000000000, 2, 2, residual)
    result = summarize_position(wallet, [], True, mark=(mark, 1780000000000), basis=basis)
    pnl = mark * quantity - total_cost
    assert result["average_cost"] == total_cost / quantity
    assert result["market_value"] == mark * (quantity + residual)
    assert result["cost_basis_shares"] == quantity and result["cost_unverified_shares"] == residual
    assert result["unrealized_pnl"] == pnl and result["unrealized_pnl_pct"] == 100 * pnl / total_cost
    wallet["total"] += residual
    assert summarize_position(wallet, [], True, mark=(mark, 1780000000000), basis=basis)["average_cost"] is None


@pytest.mark.asyncio
async def test_portfolio_covers_unassigned_wallet_and_uses_the_exact_symbols_fresh_quote():
    ledger = SimpleNamespace(
        capital_usage=AsyncMock(return_value=dict(pending_buy_principal=0, fee_reserve=0)),
        managed_position_rows=AsyncMock(return_value=[
            {"symbol": "SKHY", "owner_id": ":round:r01", "total_base": Decimal("1")},
        ]),
        whitelist_rows=AsyncMock(return_value=[]),
        wallet_sell_capacity=AsyncMock(return_value=Decimal("2")),
    )
    account = SimpleNamespace(
        current=dict(
            observed_at_ms=1780000000000, usdc_available=Decimal("10"), usdc_total=Decimal("12"),
            items=[
                dict(symbol="MU", asset="EQ_MU", total=Decimal("2"), available=Decimal("2")),
                dict(symbol="SKHYV", asset="EQ_SKHYV", total=Decimal("3"), available=Decimal("3")),
            ],
        ),
        performance=AsyncMock(return_value={}),
        equity_marks=lambda snapshot: None,
    )
    policy = SimpleNamespace(mode="LIVE", live_authorized=True, prices={}, symbols={"MU", "SKHY"},
                             new_risk_ready=lambda: True, history=SimpleNamespace(ready=True, external_latched=False))
    connector = SimpleNamespace(
        market_phase="MARKET_OPEN",
        latest_quote=lambda symbol: {
            "MU": (Decimal("25"), Decimal("26")), "SKHY": (Decimal("20"), Decimal("21")),
            "SKHYV": (Decimal("100"), Decimal("101")),
        }.get(symbol),
        _last_quote_timestamp={"MU": 1780000000.5, "SKHY": 1780000000, "SKHYV": 1780000000},
    )
    state = SimpleNamespace(stocks_ledger=ledger, stocks_policy=policy, stocks_live_account=account,
                            stocks_market_info=[], stocks_connector=connector)
    result = await portfolio(state, 60)
    mu, skhyv = result["positions"]
    assert mu["manual_sellable"] == Decimal("2")
    assert mu["mark_at_ms"] == 1780000000500
    assert mu["market_value"] == Decimal("50")
    assert mu["unrealized_pnl"] is None
    assert (skhyv["symbol"], skhyv["wallet_symbol"], skhyv["trade_symbol"]) == ("SKHYV", "EQ_SKHYV", "SKHY")
    assert skhyv["manual_sellable"] == Decimal("2")
    assert skhyv["strategy_held"] == Decimal("1")
    assert "sell_block_reason" not in skhyv
    assert next(item for item in result["catalog"] if item["symbol"] == "SKHY")["buyable"] is False
    assert skhyv["mark_price"] == Decimal("20") and skhyv["mark_symbol"] == "SKHY"
    assert skhyv["market_value"] == Decimal("60")
    assert ledger.wallet_sell_capacity.await_args_list == [call("MU"), call("SKHY")]

    account.equity_marks = lambda snapshot: {
        "MU": (Decimal("24"), 1780000000500),
        "SKHY": (Decimal("21"), 1780000000000),
    }
    account.performance.return_value = dict(
        equity="123", positions_market_value="111", status="fresh", observed_at_ms=1780000000000
    )
    result = await portfolio(state, 60)
    assert result["cash_wallet_total"] == Decimal("12")
    assert sum(position["market_value"] for position in result["positions"]) == Decimal(result["positions_market_value"])
    assert Decimal(result["equity"]) == result["cash_wallet_total"] + Decimal(result["positions_market_value"])
    assert result["equity_at_ms"] == 1780000000000

    account.current["items"].append(dict(symbol="SKHY", asset="EQ_SKHY", total=Decimal(0), available=Decimal(0)))
    result = await portfolio(state, 60)
    assert [p["symbol"] for p in result["positions"]] == ["MU", "SKHYV"]
    assert result["positions"][1]["manual_sellable"] == Decimal("2")

    account.current["items"][-1].update(total=Decimal("4"), available=Decimal("4"))
    ledger.wallet_sell_capacity.reset_mock()
    result = await portfolio(state, 60)
    legacy, current = result["positions"][1:]
    assert legacy["manual_sellable"] is None and current["manual_sellable"] is None
    assert legacy["sell_block_reason"] == current["sell_block_reason"]
    ledger.wallet_sell_capacity.assert_awaited_once_with("MU")

    policy.mode = "SHADOW"
    result = await portfolio(state, 60)
    assert result["positions"][1]["trade_symbol"] is None
    assert result["positions"][1]["manual_sellable"] is None
