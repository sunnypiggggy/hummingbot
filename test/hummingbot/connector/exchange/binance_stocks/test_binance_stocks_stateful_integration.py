from decimal import Decimal
from datetime import datetime, timezone
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from bidict import bidict

from hummingbot.connector.exchange.binance_stocks import binance_stocks_constants as CONSTANTS
from hummingbot.connector.exchange.binance_stocks.binance_stocks_exchange import BinanceStocksExchange
from hummingbot.connector.exchange.binance_stocks.binance_stocks_order_context import SessionPreDispatchBlocked
from hummingbot.connector.exchange.binance_stocks.binance_stocks_position_provider import (
    EquityAccountSnapshot,
    EquityPosition,
    EquityPositionProvider,
    ManagedLedgerEquityPositionProvider,
)
from hummingbot.core.data_type.common import OrderType, TradeType
from hummingbot.core.data_type.in_flight_order import InFlightOrder
from hummingbot.core.web_assistant.connections.connections_factory import ConnectionsFactory

from .binance_stocks_stateful_simulator import BinanceStocksStatefulSimulator


class SimulatorPositionProvider(EquityPositionProvider):
    def __init__(self, timestamp: float):
        self.timestamp = timestamp

    @property
    def available(self) -> bool:
        return True

    async def get_snapshot(self):
        return EquityAccountSnapshot(
            positions={"AAPL": EquityPosition(Decimal("2"), Decimal("2"))},
            quote_total=Decimal("1000"),
            quote_available=Decimal("1000"),
            source="stateful-simulator",
            timestamp=self.timestamp,
        )


class BinanceStocksStatefulIntegrationTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await ConnectionsFactory().close()
        self.simulator = BinanceStocksStatefulSimulator()
        await self.simulator.start()
        self.original_rest_url = CONSTANTS.REST_URL
        self.original_ws_url = CONSTANTS.WS_URL
        CONSTANTS.REST_URL = self.simulator.base_url
        CONSTANTS.WS_URL = self.simulator.ws_url
        self.now = 1_700_000_000
        self.exchange = BinanceStocksExchange(
            "key",
            "secret",
            trading_pairs=["AAPL-USDC"],
            disclaimer_confirmed=True,
            position_provider=SimulatorPositionProvider(self.now),
        )
        self.exchange._set_current_timestamp(self.now)
        self.exchange._set_trading_pair_symbol_map(bidict({"AAPL": "AAPL-USDC"}))
        self.exchange.set_account_authorized(True)
        self.exchange.set_economic_authorized(True)
        self.exchange.process_market_state_event({"e": "calendar", "phase": "MARKET_OPEN"})
        self.exchange.process_market_state_event({"e": "tradingStatus", "s": "AAPL", "status": "TRADING"})
        self.exchange.process_market_state_event({"e": "tradability", "s": "AAPL", "tradability": "BOTH"})
        self.exchange.process_quote_event(
            {
                "e": "quote",
                "s": "AAPL",
                "bp": "199.90",
                "ap": "200.00",
                "T": self.now * 1000,
            }
        )
        self.exchange._fractional_supported["AAPL"] = True
        await self.exchange._update_balances()

    async def asyncTearDown(self):
        await ConnectionsFactory().close()
        CONSTANTS.REST_URL = self.original_rest_url
        CONSTANTS.WS_URL = self.original_ws_url
        await self.simulator.stop()

    async def test_real_rest_assistant_signs_places_queries_and_cancels_stateful_order(self):
        exchange_order_id, _ = await self.exchange._place_order(
            "deterministic-client-id",
            "AAPL-USDC",
            Decimal("0.5"),
            TradeType.BUY,
            OrderType.LIMIT,
            Decimal("200"),
        )
        self.assertEqual("1", exchange_order_id)
        self.assertEqual(1, self.simulator.place_requests)
        self.assertEqual("EXTENDED", self.simulator.orders["deterministic-client-id"]["tradingSession"])

        tracked = InFlightOrder(
            client_order_id="deterministic-client-id",
            exchange_order_id=exchange_order_id,
            trading_pair="AAPL-USDC",
            order_type=OrderType.LIMIT,
            trade_type=TradeType.BUY,
            amount=Decimal("0.5"),
            price=Decimal("200"),
            creation_timestamp=self.now,
        )
        status = await self.exchange._request_order_status(tracked)
        self.assertEqual("OPEN", status.new_state.name)
        accepted = await self.exchange._place_cancel("deterministic-client-id", tracked)
        self.assertTrue(accepted)
        canceled = await self.exchange._request_order_status(tracked)
        self.assertEqual("CANCELED", canceled.new_state.name)

    def configure_overnight(self):
        from stocks_runtime.market_calendar import xnys_market_state
        # Sunday 20:05 in New York is Monday's overnight session.
        now = datetime(2026, 11, 23, 1, 5, tzinfo=timezone.utc)
        self.now = int(now.timestamp())
        self.exchange._set_current_timestamp(self.now)
        self.exchange._session_now_ms = lambda: self.now * 1000
        window = xnys_market_state(now)
        self.exchange.restore_market_state(
            "OVERNIGHT", source="BINANCE", event_timestamp=window.session_open.timestamp() + 1,
            valid_until=window.valid_until.timestamp(), trading_date=window.trading_date,
        )
        store = AsyncMock()
        store.order_prefix = "x-HBSTK"
        provider = ManagedLedgerEquityPositionProvider(store)
        provider.get_snapshot = AsyncMock(return_value=EquityAccountSnapshot(
            positions={"AAPL": EquityPosition(Decimal("2"), Decimal("2"))},
            quote_total=Decimal("500"), quote_available=Decimal("500"), timestamp=self.now,
        ))
        self.exchange._position_provider = provider
        self.evidence = dict(trading_date=window.trading_date, confirmed_at_ms=(self.now - 30) * 1000,
                             quote_at_ms=(self.now - 10) * 1000)
        self.exchange.set_session_limit_guard(AsyncMock(return_value=self.evidence))
        self.simulator.symbol_rule_overrides.update(
            overnightSupported=True, extendedSession=True, fractionable=True, fractionableEh=True,
            tradability="BUY_SELL", stepSize="0.000000001", minQty=None, minNotional="5",
            multiplierDown="0.90", multiplierUp="1.10",
        )
        self.simulator.quote_overrides["T"] = None  # Official REST example has no origin timestamp.
        self.order = dict(executor_id="night-intent-01", client_order_id="x-HBSTK" + "1" * 25,
                          symbol="AAPL", side="BUY", quantity=Decimal("0.5"), price=Decimal("200"), session="24H")
        return store

    async def test_overnight_limit_crosses_real_local_http_once_with_original_id_and_session(self):
        store = self.configure_overnight()
        snapshot = await self.exchange.session_market("AAPL", "24H")
        self.assertTrue(snapshot["eligible"], snapshot["reason"])
        self.assertEqual((self.now - 5) * 1000, snapshot["quote_at_ms"])
        self.assertEqual(Decimal("180.00"), snapshot["min_price"])
        self.assertEqual(Decimal("219.890"), snapshot["max_price"])
        self.assertEqual("2026-11-23", snapshot["trading_date"])
        eid, _ = await self.exchange.place_session_limit(**self.order)
        cid = self.order["client_order_id"]
        posted = self.simulator.orders[cid]
        self.assertEqual(("24H", "DAY", "CARD", "false", "0.5", "200", cid),
                         tuple(posted[field] for field in ("tradingSession", "timeInForce", "walletType",
                                                          "tokenize", "quantity", "price", "clientOrderId")))
        self.assertEqual("night-intent-01", store.register_order.await_args.kwargs["executor_id"])
        store.bind_exchange_order.assert_awaited_once_with(cid, eid)
        store.register_order.side_effect = PermissionError("already registered")
        with self.assertRaisesRegex(PermissionError, "already registered"):
            await self.exchange.place_session_limit(**self.order)
        self.assertEqual(1, self.simulator.place_requests)
        store.is_managed_order.return_value = True
        with self.assertRaisesRegex(PermissionError, "identity"):
            await self.exchange.cancel_session_limit(client_order_id=cid, exchange_order_id="wrong", symbol="AAPL")
        self.assertTrue(await self.exchange.cancel_session_limit(client_order_id=cid, exchange_order_id=eid, symbol="AAPL"))
        self.assertEqual("CANCELED", posted["orderStatus"])
        for venue_status in ("FILLED", "CANCELED", "EXPIRED", "REJECTED", "UNKNOWN"):
            posted["orderStatus"] = venue_status
            self.assertFalse(await self.exchange.cancel_session_limit(
                client_order_id=cid, exchange_order_id=eid, symbol="AAPL"))
        self.assertEqual(1, self.simulator.cancel_requests)

    async def test_overnight_checks_public_rules_wallet_and_calendar_before_register_or_post(self):
        store = self.configure_overnight()
        for rule in ({"overnightSupported": False}, {"fractionableEh": False}, {"multiplierUp": None},
                     {"minNotional": "120"}, {"tradability": "SELL"}):
            with self.subTest(rule=rule):
                old = self.simulator.symbol_rule_overrides.copy()
                self.simulator.symbol_rule_overrides.update(rule)
                with self.assertRaises((PermissionError, ValueError)):
                    await self.exchange.place_session_limit(**self.order)
                self.simulator.symbol_rule_overrides = old
        for bad_order in ({"price": Decimal("220")}, {"price": Decimal("199.999")}, {"quantity": Decimal("4")}):
            with self.assertRaises((PermissionError, ValueError)):
                await self.exchange.place_session_limit(**(self.order | bad_order))
        self.simulator.quote_overrides.update(bp="221", ap="220")
        with self.assertRaisesRegex(PermissionError, "Crossed"):
            await self.exchange.place_session_limit(**self.order)
        self.simulator.quote_overrides.clear()
        self.simulator.quote_overrides["T"] = None
        self.exchange._market_phase_source = "XNYS"
        self.assertFalse((await self.exchange.session_market("AAPL", "24H"))["eligible"])
        self.exchange._market_phase_source = "BINANCE"
        self.evidence["trading_date"] = "2026-11-24"
        with self.assertRaisesRegex(PermissionError, "trading date"):
            await self.exchange.place_session_limit(**self.order)
        self.now -= 299  # One second past open; cached BBO could predate it.
        result = await self.exchange.session_market("AAPL", "24H")
        self.assertFalse(result["eligible"])
        self.assertIn("predate", result["reason"])
        store.register_order.assert_not_awaited()
        self.assertEqual(0, self.simulator.place_requests)

    async def test_overnight_post_lost_ack_reconciles_by_original_id_without_retry(self):
        self.configure_overnight()
        real_post = self.exchange._api_post
        async def dropped_response(**kwargs):
            await real_post(**kwargs)
            raise TimeoutError("lost response")
        self.exchange._api_post = dropped_response
        eid, _ = await self.exchange.place_session_limit(**self.order)
        self.assertEqual("1", eid)
        self.assertEqual(1, self.simulator.place_requests)

    async def test_24h_rechecks_price_age_after_throttling_before_signing(self):
        store = self.configure_overnight()
        real_post = self.exchange._api_post

        async def delayed_send(**kwargs):
            self.now += 15
            return await real_post(**kwargs)

        self.exchange._api_post = delayed_send
        with self.assertRaisesRegex(SessionPreDispatchBlocked, "stale") as caught:
            await self.exchange.place_session_limit(**self.order)
        self.assertEqual(self.order["client_order_id"], caught.exception.client_order_id)
        store.register_order.assert_awaited_once()
        self.assertEqual(0, self.simulator.place_requests)

    async def test_24h_sell_requires_ledger_allocation_and_rechecks_restrictions(self):
        store = self.configure_overnight()
        order = self.order | {"side": "SELL"}
        store.register_order.side_effect = PermissionError("Stock lot already reserved")
        with self.assertRaisesRegex(PermissionError, "already reserved"):
            await self.exchange.place_session_limit(**order)
        self.assertEqual(0, self.simulator.place_requests)
        store.register_order.side_effect = None
        await self.exchange.place_session_limit(**order)
        sent = self.simulator.orders[order["client_order_id"]]
        self.assertEqual("SELL", sent["side"])
        self.assertNotIn("walletType", sent)
        self.assertNotIn("tokenize", sent)

    async def test_weekend_reports_next_day_and_checks_known_overnight_support(self):
        self.configure_overnight()
        self.now = int(datetime(2026, 11, 21, 15, tzinfo=timezone.utc).timestamp())
        self.simulator.symbol_rule_overrides["overnightSupported"] = False
        result = await self.exchange.session_market("AAPL", "24H")
        self.assertFalse(result["eligible"])
        self.assertIs(False, result["overnight_supported"])
        self.assertEqual("2026-11-23", result["trading_date"])
        self.assertIsNone(result["bid"])

    async def test_regular_limit_waits_outside_rth_and_can_trade_without_overnight_permission(self):
        from dataclasses import replace
        from stocks_runtime.market_calendar import xnys_market_state
        self.configure_overnight()
        order = {**self.order, "session":"RTH"}
        self.simulator.symbol_rule_overrides.update(overnightSupported=False, extendedSession=False)
        with self.assertRaises(PermissionError):
            await self.exchange.place_session_limit(**order)
        self.assertEqual(0, self.simulator.place_requests)
        instant = datetime(2026, 11, 23, 15, 5, tzinfo=timezone.utc)
        self.now = int(instant.timestamp())
        snapshot = self.exchange._position_provider.get_snapshot
        snapshot.return_value = replace(snapshot.return_value, timestamp=self.now)
        self.exchange._set_current_timestamp(self.now)
        cal = xnys_market_state(instant, session="RTH")
        self.exchange.restore_market_state("MARKET_OPEN", source="BINANCE", trading_date=cal.trading_date,
                                           event_timestamp=cal.session_open.timestamp(), valid_until=cal.day_close.timestamp())
        eid, _ = await self.exchange.place_session_limit(**order)
        wire = self.simulator.orders[order["client_order_id"]]
        self.assertEqual(("RTH", "DAY"), (wire["tradingSession"], wire["timeInForce"]))
        self.assertEqual(1, self.simulator.place_requests)
        with self.assertRaises(PermissionError):
            await self.exchange.cancel_session_limit(client_order_id=order["client_order_id"],
                                                     exchange_order_id=eid,symbol="AAPL",session="24H")
        self.assertTrue(await self.exchange.cancel_session_limit(client_order_id=order["client_order_id"],
                                                                 exchange_order_id=eid,symbol="AAPL",session="RTH"))

    async def test_public_quote_uses_real_http_and_builds_only_one_bbo_level(self):
        message = await self.exchange._orderbook_ds._order_book_snapshot("AAPL-USDC")
        self.assertEqual(1, len(message.bids))
        self.assertEqual(1, len(message.asks))
        self.assertEqual(199.90, message.bids[0].price)
        self.assertEqual(200.00, message.asks[0].price)

    async def test_real_websocket_and_listen_key_path_deliver_order_report(self):
        data_source = self.exchange._create_user_stream_data_source()
        key = await data_source._get_listen_key()
        self.assertEqual("test-listen-key", key)
        data_source._current_listen_key = key
        data_source._listen_key_initialized_event.set()
        websocket = await data_source._connected_websocket_assistant()
        response = await websocket.receive()
        self.assertEqual("orderReport", response.data["e"])
        await websocket.disconnect()
        await data_source.stop()
