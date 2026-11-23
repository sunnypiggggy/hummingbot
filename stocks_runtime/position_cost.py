"""Rebuild a wallet position's fee-inclusive display cost from Binance receipts."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP


_ZERO = Decimal(0)
_CENT = Decimal(".01")


@dataclass(frozen=True)
class PositionCost:
    symbol: str
    shares: Decimal
    total_cost: Decimal
    purchase_fees: Decimal
    observed_through_ms: int
    executions: int
    orders: int


@dataclass(frozen=True)
class ConfirmedBuy:
    client_order_id: str
    quantity: Decimal


@dataclass(frozen=True)
class _Fill:
    identifier: str
    time_ms: int
    quantity: Decimal
    price: Decimal

    @property
    def principal(self) -> Decimal:
        return self.quantity * self.price


def _amount(value, *, positive=False) -> Decimal:
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0 or (positive and amount == 0):
        raise ValueError("Invalid equity amount")
    return amount


def _fill(row) -> _Fill:
    identifier, time_ms = row["executionId"], row["executionAt"]
    if not isinstance(identifier, str) or not identifier or type(time_ms) is not int:
        raise ValueError("Invalid equity execution")
    return _Fill(identifier, time_ms, _amount(row["qty"], positive=True), _amount(row["price"], positive=True))


async def verify_position_cost(
    client, symbol, shares, start_ms, end_ms, *, splits=(), confirmed_buys=None,
) -> PositionCost | None:
    """Check receipt and execution history, using moving-average cost and verified splits.

    A receipt-level fee is assigned proportionally to its buy executions. Selling
    reduces the remaining cost by the same fraction as the shares sold.
    """
    try:
        shares = _amount(shares, positive=True)
        events = [(timestamp, _amount(multiplier, positive=True))
                  for timestamp, multiplier in sorted(splits) if start_ms <= timestamp <= end_ms]
        if any(type(timestamp) is not int for timestamp, _ in events) or len({i[0] for i in events}) != len(events):
            return None
        trade_rows, order_rows = await asyncio.gather(
            client.history_window("trade", start_ms, end_ms, symbol),
            client.history_window("order", start_ms, end_ms, symbol),
        )
        return await _verified_total(
            client, symbol, shares, start_ms, end_ms, trade_rows, order_rows, events,
            confirmed_buys or {},
        )
    except (ArithmeticError, KeyError, TypeError, ValueError):
        return None


def _matches_single_confirmed_buy(order, detail, reported, wallet_shares, confirmed):
    """Reconcile a final wallet digit only when the registered buy agrees exactly."""
    display_step = Decimal("0.00000001")
    wallet_step = Decimal("0.000000001")
    return (
        detail["side"] == "BUY" and detail["status"] == order.get("status") == "FILLED"
        and confirmed.client_order_id == detail.get("clientOrderId") == order.get("clientOrderId")
        and confirmed.quantity == wallet_shares and wallet_shares % wallet_step == 0
        and reported.as_tuple().exponent == -8 and reported < wallet_shares
        and wallet_shares.quantize(display_step, rounding=ROUND_DOWN) == reported
        and _amount(order.get("qty")) == _amount(detail.get("qty")) == reported
    )


async def _verified_total(client, symbol, shares, start_ms, end_ms, trade_rows, order_rows, splits, confirmed_buys):
    fills_by_order = defaultdict(list)
    seen = set()
    for row in trade_rows:
        fill, side = _fill(row), row["side"]
        if (row["symbol"] != symbol or side not in {"BUY", "SELL"} or fill.identifier in seen
                or not start_ms <= fill.time_ms <= end_ms):
            return None
        seen.add(fill.identifier)
        fills_by_order[row["orderId"]].append((side, fill))

    orders = {}
    seen_orders = set()
    for row in order_rows:
        order_id = row["orderId"]
        if not isinstance(order_id, str) or not order_id or order_id in seen_orders or row["symbol"] != symbol:
            return None
        seen_orders.add(order_id)
        if row.get("filledQty") is not None and _amount(row["filledQty"]) > 0:
            orders[order_id] = row
        elif order_id in fills_by_order or row.get("status") == "FILLED":
            return None
    if not orders or fills_by_order.keys() != orders.keys():
        return None

    timeline = []
    wallet_quantity_verified = False
    for order_id, order in orders.items():
        booked = fills_by_order[order_id]
        detail = await client.order_detail(order_id=order_id)
        side = order["side"]
        if (detail["orderId"] != order_id or detail["symbol"] != symbol or detail["side"] != side
                or detail["quote"] != "USDC" or any(fill_side != side for fill_side, _ in booked)):
            return None
        fills = [fill for _, fill in booked]
        if detail.get("trades") is not None:
            detail_fills = [_fill(row) for row in detail["trades"]]
            if len(detail_fills) != len(fills) or set(detail_fills) != set(fills):
                return None
        fill_quantity = sum((fill.quantity for fill in fills), _ZERO)
        execution_principal = sum((fill.principal for fill in fills), _ZERO)
        principal, fee = _amount(detail["filledTotal"], positive=True), _amount(detail["fee"])
        if (fill_quantity != _amount(detail["filledQty"]) or fill_quantity != _amount(order["filledQty"])
                or principal not in {execution_principal, execution_principal.quantize(_CENT, rounding=ROUND_HALF_UP)}
                or (order.get("filledTotal") is not None and _amount(order["filledTotal"]) != principal)
                or (order.get("fee") is not None and _amount(order["fee"]) != fee)
                or (order.get("quote") is not None and order["quote"] != "USDC")):
            return None
        # Display only. Use the wallet quantity for a sole completed BUY when
        # the exchange's reported precision and the registered intent corroborate it.
        if len(orders) == 1 and len(fills) == 1 and not splits and order_id in confirmed_buys:
            wallet_quantity_verified = _matches_single_confirmed_buy(
                order, detail, fill_quantity, shares, confirmed_buys[order_id],
            )
        total_principal, total_fee = principal, fee
        ordered_fills = sorted(fills, key=lambda fill: (fill.time_ms, fill.identifier))
        for fill in ordered_fills[:-1]:
            fraction = fill.principal / execution_principal
            fill_principal, fill_fee = total_principal * fraction, total_fee * fraction
            timeline.append((fill.time_ms, side, fill.quantity, fill_principal, fill_fee))
            principal -= fill_principal
            fee -= fill_fee
        last = ordered_fills[-1]
        timeline.append((last.time_ms, side, last.quantity, principal, fee))

    # If sides coincide to the millisecond, Binance's timestamps cannot establish
    # the moving-average sequence. Same-side fills commute.
    sides_at_time = defaultdict(set)
    for time_ms, side, *_ in timeline:
        sides_at_time[time_ms].add(side)
    if any(len(sides) > 1 for sides in sides_at_time.values()):
        return None
    timeline.extend((time_ms, "SPLIT", multiplier, _ZERO, _ZERO) for time_ms, multiplier in splits)

    remaining = purchase_principal = purchase_fees = _ZERO
    for _, side, quantity, principal, fee in sorted(timeline, key=lambda event: (event[0], event[1] != "SPLIT")):
        if side == "SPLIT":
            remaining *= quantity
        elif side == "BUY":
            remaining += quantity
            purchase_principal += principal
            purchase_fees += fee
        else:
            if quantity > remaining:
                return None
            balance = (remaining - quantity) / remaining
            purchase_principal *= balance
            purchase_fees *= balance
            remaining -= quantity
    if remaining != shares and not wallet_quantity_verified:
        return None
    return PositionCost(symbol, shares, purchase_principal + purchase_fees, purchase_fees,
                        end_ms, len(seen), len(orders))
