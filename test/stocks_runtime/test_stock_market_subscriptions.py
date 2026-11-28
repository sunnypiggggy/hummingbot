import asyncio
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hummingbot.connector.exchange.binance_stocks import binance_stocks_constants as constants
from hummingbot.connector.exchange.binance_stocks.binance_stocks_api_order_book_data_source import (
    BinanceStocksAPIOrderBookDataSource,
)
from hummingbot.connector.exchange.binance_stocks.binance_stocks_api_user_stream_data_source import (
    BinanceStocksAPIUserStreamDataSource,
)
from stocks_runtime.router import WhitelistUpdate, put_whitelist, whitelist
from stocks_runtime.whitelist_subscriptions import initial_stream_pairs, request_stream_subscription


class FakeUserSocket:
    def __init__(self, tag):
        self.tag = tag
        self.closed = asyncio.Event()
        self.connect = AsyncMock()
        self.ping = AsyncMock()

    async def disconnect(self):
        self.closed.set()

    async def iter_messages(self):
        yield SimpleNamespace(data={"e": "orderReport", "tag": self.tag})
        await self.closed.wait()


def user_source(*sockets):
    return BinanceStocksAPIUserStreamDataSource(
        auth=None, trading_pairs=[], connector=None,
        api_factory=SimpleNamespace(get_ws_assistant=AsyncMock(side_effect=sockets)),
    )


@pytest.mark.asyncio
async def test_private_stream_retries_failed_initial_key_and_failed_renewal():
    previous, replacement = FakeUserSocket("previous"), FakeUserSocket("replacement")
    source = user_source(previous, replacement)
    source._get_listen_key = AsyncMock(side_effect=[
        IOError("initial request failed"), "previous-key", IOError("renewal failed"), "replacement-key",
    ])
    source._sleep = lambda _: asyncio.sleep(0)
    messages = asyncio.Queue()
    listener = asyncio.create_task(source.listen_for_user_stream(messages))
    try:
        assert (await asyncio.wait_for(messages.get(), 1))["tag"] == "previous"
        source._last_listen_key_refresh -= constants.LISTEN_KEY_KEEP_ALIVE_SECONDS + 1
        assert (await asyncio.wait_for(messages.get(), 1))["tag"] == "replacement"
        assert previous.closed.is_set()
        assert "/ws/replacement-key@orderReport" in replacement.connect.await_args.kwargs["ws_url"]
        assert [call.args for call in source._get_listen_key.await_args_list] == [(), (), ("previous-key",), ()]
    finally:
        listener.cancel()
        await asyncio.gather(listener, return_exceptions=True)
        await source.stop()


@pytest.mark.asyncio
async def test_private_stream_closes_socket_if_key_expires_during_connection():
    websocket = FakeUserSocket("expired")
    source = user_source(websocket)
    source._current_listen_key = "expired-key"
    source._ensure_listen_key_task = AsyncMock()

    async def invalidate(**_):
        source._current_listen_key = None

    websocket.connect.side_effect = invalidate
    with pytest.raises(ConnectionError, match="expired while connecting"):
        await source._connected_websocket_assistant()
    assert websocket.closed.is_set()


@pytest.mark.asyncio
async def test_whitelist_startup_retains_persisted_enabled_direct_symbols():
    rows = {"DISABLED": False, "DYNAMIC": True, "DELISTED": True}

    async def seed(defaults):
        for symbol in defaults:
            rows.setdefault(symbol, True)

    async def read():
        return [{"symbol": symbol, "enabled": enabled} for symbol, enabled in rows.items()]

    ledger = SimpleNamespace(ensure_whitelist=seed, whitelist_rows=read)
    pairs = await initial_stream_pairs(ledger, {"DEFAULT", "DISABLED"}, {"DEFAULT", "DYNAMIC", "DISABLED"})
    assert pairs == ["DEFAULT-USDC", "DYNAMIC-USDC"]


@pytest.mark.asyncio
async def test_dynamic_whitelist_waits_for_confirmed_websocket_after_failed_disconnect():
    previous = SimpleNamespace(
        connect=AsyncMock(), disconnect=AsyncMock(side_effect=[IOError("temporarily unavailable"), None]),
    )
    replacement = SimpleNamespace(connect=AsyncMock(), disconnect=AsyncMock())

    async def symbol_for_pair(trading_pair):
        return trading_pair.removesuffix("-USDC")

    source = BinanceStocksAPIOrderBookDataSource(
        trading_pairs=["AAPL-USDC"],
        connector=SimpleNamespace(exchange_symbol_associated_to_pair=symbol_for_pair),
        api_factory=SimpleNamespace(get_ws_assistant=AsyncMock(side_effect=[previous, replacement])),
    )
    source._ws_assistant = await source._connected_websocket_assistant()
    connector = SimpleNamespace(order_book_tracker=SimpleNamespace(data_source=source))
    row = {"symbol": "NVDA", "enabled": True}
    ledger = SimpleNamespace(upsert_whitelist=AsyncMock(return_value=row), whitelist_rows=AsyncMock(return_value=[row]))
    state = SimpleNamespace(stocks_connector=connector, stocks_ledger=ledger, stocks_policy=SimpleNamespace(symbols={"NVDA"}))
    request = SimpleNamespace(app=SimpleNamespace(state=state))
    updated = await put_whitelist("NVDA", WhitelistUpdate(
        symbol="NVDA", enabled=True, max_position_notional=Decimal("100"),
    ), request)
    assert updated["item"]["market_stream_status"] == "RETRY_PENDING"
    assert await request_stream_subscription(connector, "NVDA") == "PENDING"
    assert previous.disconnect.await_count == 2
    assert (await whitelist(request))["items"][0]["market_stream_status"] == "PENDING"

    source._ws_assistant = await source._connected_websocket_assistant()
    new_url = replacement.connect.await_args.kwargs["ws_url"]
    assert "AAPL@quote" in new_url
    assert all(f"NVDA@{channel}" in new_url for channel in ("quote", "tradingStatus", "tradability"))
    assert (await whitelist(request))["items"][0]["market_stream_status"] == "CONNECTED"
    assert await request_stream_subscription(connector, "NVDA") == "CONNECTED"
    replacement.disconnect.assert_not_awaited()
