from __future__ import annotations

import math
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Iterable, Mapping, Optional

from hummingbot.connector.exchange.binance_stocks.binance_stocks_constants import QUOTE_STALE_SECONDS


@dataclass(frozen=True)
class WhitelistQuoteRefresh:
    symbols: tuple[str, ...]
    prices: Dict[str, Decimal]
    errors: Dict[str, str]
    observed_at: Dict[str, float]


def enabled_whitelist_symbols(
    rows: Iterable[Mapping[str, Any]], available_symbols: Iterable[str]
) -> tuple[str, ...]:
    """Return only enabled, directly tradable whitelist symbols."""
    available = {str(symbol).upper() for symbol in available_symbols}
    return tuple(sorted({
        str(row.get("symbol", "")).upper()
        for row in rows
        if bool(row.get("enabled")) and str(row.get("symbol", "")).upper() in available
    }))


def executable_mid(quote: Mapping[str, Any]) -> Decimal:
    try:
        bid = Decimal(str(quote.get("bidPrice", quote.get("bid", "0"))))
        ask = Decimal(str(quote.get("askPrice", quote.get("ask", "0"))))
    except (InvalidOperation, TypeError, ValueError):
        return Decimal("0")
    if not bid.is_finite() or not ask.is_finite() or 0 < ask < bid:
        return Decimal("0")
    if bid > 0 and ask > 0:
        return (bid + ask) / Decimal("2")
    return ask if ask > 0 else bid


def fresh_quote_mark(quote: Mapping[str, Any], request_started: float) -> tuple[Decimal, float]:
    price = executable_mid(quote)
    if price <= 0:
        raise ValueError("quote has no valid mark")
    raw_time = quote.get("T") or quote.get("E") or quote.get("eventTime") or quote.get("timestamp")
    timestamp = float(raw_time or quote.get("requestStartedAt") or request_started)
    if timestamp > 1e12:
        timestamp /= 1000
    if not raw_time:
        # Binance's timestamp-less REST quote can be five seconds old at request start.
        timestamp -= 5
    now = time.time()
    if not math.isfinite(timestamp) or not -1 <= now - timestamp <= QUOTE_STALE_SECONDS:
        raise ValueError("quote mark is stale or has an invalid timestamp")
    return price, min(timestamp, now)


async def refresh_whitelist_quotes(
    *,
    client: Any,
    ledger: Any,
    available_symbols: Iterable[str],
    connector: Optional[Any] = None,
    market_data_service: Optional[Any] = None,
    held_symbols: Iterable[str] = (),
) -> WhitelistQuoteRefresh:
    """Fetch quotes for enabled symbols and existing holdings."""
    rows = await ledger.whitelist_rows()
    symbols = tuple(sorted(set(held_symbols) | set(enabled_whitelist_symbols(rows, available_symbols))))
    prices: Dict[str, Decimal] = {}
    errors: Dict[str, str] = {}
    observed_at: Dict[str, float] = {}
    for symbol in symbols:
        try:
            request_started = time.time()
            quote = await client.quote(symbol)
            price, timestamp = fresh_quote_mark(quote, request_started)
            if connector is not None:
                connector.process_quote_event(quote)
            if market_data_service is not None:
                market_data_service.set_price(f"{symbol}-USDC", price)
            prices[symbol] = price
            observed_at[symbol] = timestamp
        except Exception as exc:  # one bad ticker must not hide the remaining whitelist
            errors[symbol] = f"{type(exc).__name__}: {exc}"
    return WhitelistQuoteRefresh(symbols=symbols, prices=prices, errors=errors, observed_at=observed_at)
