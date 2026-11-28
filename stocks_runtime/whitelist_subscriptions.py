"""Synchronize enabled stock symbols with the public Binance streams."""

import asyncio
import logging

from stocks_runtime.whitelist_market_data import enabled_whitelist_symbols


logger = logging.getLogger(__name__)


async def initial_stream_pairs(ledger, default_symbols, direct_symbols):
    await ledger.ensure_whitelist(default_symbols)
    symbols = enabled_whitelist_symbols(await ledger.whitelist_rows(), direct_symbols)
    return [f"{symbol}-USDC" for symbol in symbols]


def stream_status(connector, symbol):
    source = getattr(getattr(connector, "order_book_tracker", None), "data_source", None)
    subscribed = getattr(source, "is_trading_pair_subscribed", None)
    if not callable(getattr(source, "subscribe_to_trading_pair", None)):
        return "UNAVAILABLE"
    if callable(subscribed) and subscribed(f"{symbol}-USDC"):
        return "CONNECTED"
    return "PENDING"


async def request_stream_subscription(connector, symbol):
    status = stream_status(connector, symbol)
    if status != "PENDING":
        return status
    source = connector.order_book_tracker.data_source
    try:
        subscribed = await asyncio.wait_for(source.subscribe_to_trading_pair(f"{symbol}-USDC"), timeout=5)
    except Exception as exc:
        logger.warning("Failed to subscribe dynamic whitelist symbol %s (%s)", symbol, type(exc).__name__)
        return "RETRY_PENDING"
    return stream_status(connector, symbol) if subscribed else "RETRY_PENDING"
