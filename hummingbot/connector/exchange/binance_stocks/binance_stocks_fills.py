from decimal import Decimal


def _amount(value):
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        raise ValueError("invalid equity order quantity or amount")
    return amount


def cumulative_fill(detail: dict) -> tuple[Decimal, Decimal, Decimal]:
    """Read the broker's order-level totals. Historical adapters used different field names."""
    base = next((detail[k] for k in ("filledQty", "filledQuantity", "executedQty", "cumQuantity")
                 if detail.get(k) is not None), None)
    if base is None:
        raise ValueError("missing cumulative equity fill quantity")
    base = _amount(base)
    quote = next((detail[k] for k in ("filledTotal", "filledAmount", "cummulativeQuoteQty", "cumulativeQuoteQty")
                  if detail.get(k) is not None), None)
    quote = _amount(quote) if quote is not None else Decimal(0)
    if base and not quote:
        trades = detail.get("trades") or []
        if trades and sum((_amount(t["qty"]) for t in trades), Decimal(0)) == base:
            quote = sum((_amount(t["qty"]) * _amount(t["price"]) for t in trades), Decimal(0))
        else:
            quote = base * _amount(detail.get("avgFilledPrice", detail.get("averagePrice")))
        if quote <= 0:
            raise ValueError("missing consideration for a filled equity order")
    fee = detail.get("fee", detail.get("totalFee"))
    if fee is None and base:
        raise ValueError("missing cumulative equity fee")
    return base, quote, _amount(fee if fee is not None else 0)
