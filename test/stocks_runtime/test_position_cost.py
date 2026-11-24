from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from stocks_runtime.position_cost import ConfirmedBuy, PositionCost, verify_position_cost


def fill(order_id, execution_id, at, quantity, price, side="BUY"):
    return dict(symbol="SNDK", orderId=order_id, executionId=execution_id, executionAt=at,
                qty=quantity, price=price, side=side)


def venue(executions, receipts):
    details = {}
    for oid, quantity, principal, fee, side in receipts:
        rows = [row for row in executions if row["orderId"] == oid]
        details[oid] = dict(orderId=oid, symbol="SNDK", side=side, quote="USDC", filledQty=quantity,
                            filledTotal=principal, fee=fee, trades=rows, status="FILLED")
    orders = [{key: value for key, value in detail.items() if key != "trades"} for detail in details.values()]

    async def history(kind, start_ms, end_ms, symbol):
        assert (start_ms, end_ms, symbol) == (0, 900, "SNDK")
        return executions if kind == "trade" else orders

    return (AsyncMock(history_window=AsyncMock(side_effect=history),
                      order_detail=AsyncMock(side_effect=lambda order_id: details[order_id])),
            details, orders)


@pytest.mark.asyncio
async def test_rebuilds_split_with_rounded_receipt_and_counts_the_order_fee_once():
    rows = [fill("b1", "e3", 300, ".35", "5.05"), fill("b1", "e1", 100, ".75", "5.05")]
    client, _, _ = venue(rows, [("b1", "1.10", "5.56", ".40", "BUY")])
    result = await verify_position_cost(client, "SNDK", "8.8", 0, 900, splits=((400, 8),))
    assert result == PositionCost("SNDK", Decimal("8.8"), Decimal("5.96"), Decimal(".40"), 900, 2, 1)
    client.order_detail.assert_awaited_once_with(order_id="b1")


@pytest.mark.asyncio
async def test_partial_sells_keep_weighted_buy_cost_after_split_and_skip_sell_fee():
    rows = [
        fill("b1", "e1", 100, "2", "20"),
        fill("sell", "e2", 502, "8", "3.5", "SELL"),
        fill("b2", "e3", 510, "2", "4"),
    ]
    client, _, _ = venue(rows, [
        ("b1", "2", "40", "2", "BUY"),
        ("sell", "8", "28", "3", "SELL"),
        ("b2", "2", "8", ".25", "BUY"),
    ])
    result = await verify_position_cost(client, "SNDK", 10, 0, 900, splits=((500, 8),))
    assert result.total_cost == Decimal("29.25")
    assert result.purchase_fees == Decimal("1.25")


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatch", ["wallet", "missing_trade", "wrong_asset", "receipt_fee", "principal", "fee_unknown"])
async def test_incomplete_or_mismatched_evidence_never_produces_a_display_cost(mismatch):
    rows = [fill("b1", "e1", 100, "2", "20")]
    client, details, orders = venue(rows, [("b1", "2", "40", ".35", "BUY")])
    shares = "2"
    if mismatch == "wallet":
        shares = "3"
    elif mismatch == "missing_trade":
        rows.clear()
    elif mismatch == "wrong_asset":
        details["b1"]["quote"] = "USD"
    elif mismatch == "receipt_fee":
        orders[0]["fee"] = ".50"
    elif mismatch == "principal":
        details["b1"]["filledTotal"] = "52"
    elif mismatch == "fee_unknown":
        details["b1"].pop("fee")
    assert await verify_position_cost(client, "SNDK", shares, 0, 900) is None


@pytest.mark.asyncio
async def test_tied_opposing_executions_cannot_bootstrap_a_moving_average():
    rows = [fill("b1", "e1", 100, "4", "5"), fill("s1", "e2", 100, "2", "8", "SELL")]
    client, _, _ = venue(rows, [("b1", "4", "20", ".35", "BUY"), ("s1", "2", "16", ".35", "SELL")])
    assert await verify_position_cost(client, "SNDK", 2, 0, 900) is None


@pytest.mark.asyncio
async def test_signed_legacy_residual_stays_unpriced_after_later_verified_buy():
    rows = [fill("b1", "e1", 100, "0.55580432", "89.1785"), fill("b2", "e2", 200, "0.57312709", "86.628")]
    client, details, orders = venue(rows, [
        ("b1", "0.55580432", "49.57", ".17", "BUY"), ("b2", "0.57312709", "49.65", ".17", "BUY"),
    ])
    details["b1"]["qty"] = orders[0]["qty"] = "0.55580432"
    details["b1"]["clientOrderId"] = orders[0]["clientOrderId"] = "confirmed-limit-buy"
    shares = Decimal("1.128931411")
    reported = Decimal("0.55580432")
    requested = Decimal("0.555804321")
    confirmed = ConfirmedBuy("confirmed-limit-buy", requested, reported, "e1")

    assert await verify_position_cost(client, "SNDK", shares, 0, 900) is None
    assert await verify_position_cost(
        client, "SNDK", shares, 0, 900, confirmed_buys={"different-order": confirmed},
    ) is None
    assert await verify_position_cost(
        client, "SNDK", shares, 0, 900, confirmed_buys={"b1": ConfirmedBuy("different-client-id", requested, reported, "e1")},
    ) is None
    assert await verify_position_cost(
        client, "SNDK", shares, 0, 900, confirmed_buys={"b1": ConfirmedBuy(confirmed.client_order_id, requested, reported, "wrong-id")},
    ) is None
    result = await verify_position_cost(client, "SNDK", shares, 0, 900, confirmed_buys={"b1": confirmed})
    assert result == PositionCost("SNDK", Decimal("1.128931410"), Decimal("99.56"), Decimal(".34"),
                                  900, 2, 2, Decimal(".000000001"))

    assert await verify_position_cost(
        client, "SNDK", shares + Decimal(".000000001"), 0, 900, confirmed_buys={"b1": confirmed},
    ) is None
    details["b1"]["status"] = "CANCELED"
    assert await verify_position_cost(
        client, "SNDK", shares, 0, 900, confirmed_buys={"b1": confirmed},
    ) is None
