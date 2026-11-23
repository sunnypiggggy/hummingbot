"""Code-managed additions to the live stock buy catalog."""
from collections import Counter


LIVE_BUY_ADDITIONS = frozenset({
    "NVDA", "MU", "AMD", "MSFT", "GOOGL", "AVGO", "META", "SNDK", "ANT",
})


def eligible_live_buy_additions(rows, *, now_ms):
    """Admit each named direct equity only with unambiguous exchange evidence."""
    counts = Counter(row.get("symbol") for row in rows if isinstance(row.get("symbol"), str))
    eligible = set()
    for row in rows:
        symbol = row.get("symbol")
        if (not isinstance(symbol, str) or symbol not in LIVE_BUY_ADDITIONS
                or counts[symbol] != 1 or row.get("tokenized") is True):
            continue
        status = str(row.get("tradingStatus", row.get("status", "TRADING"))).upper()
        if status not in {"ACTIVE", "NORMAL", "TRADING", "TRADING_RESUMED"}:
            continue
        if row.get("tradability") not in {"BUY", "BUY_SELL"}:
            continue
        listing, delisting = row.get("listingTime"), row.get("delistingTime")
        if listing is not None and (type(listing) is not int or not 0 < listing <= now_ms):
            continue
        if delisting is not None and (type(delisting) is not int or delisting <= now_ms):
            continue
        eligible.add(symbol)
    return eligible
