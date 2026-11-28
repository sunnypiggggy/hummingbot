from decimal import Decimal
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

from bidict import bidict

from hummingbot.client.settings import AllConnectorSettings
from hummingbot.connector.exchange.binance_stocks import binance_stocks_constants as CONSTANTS
from hummingbot.connector.exchange.binance_stocks.binance_stocks_exchange import BinanceStocksExchange
from hummingbot.connector.exchange.binance_stocks.binance_stocks_position_provider import (
    EquityAccountSnapshot,
    EquityPosition,
    EquityPositionProvider,
    ManagedLedgerEquityPositionProvider,
)
from hummingbot.core.data_type.common import OrderType, TradeType
from hummingbot.core.data_type.in_flight_order import InFlightOrder
from hummingbot.core.data_type.trade_fee import AddedToCostTradeFee, DeductedFromReturnsTradeFee


class StaticPositionProvider(EquityPositionProvider):
    def __init__(self, snapshot: EquityAccountSnapshot):
        self.snapshot = snapshot

    @property
    def available(self) -> bool:
        return True

    async def get_snapshot(self):
        return self.snapshot


def configured_exchange(
    trading_required: bool = True,
    provider: EquityPositionProvider = None,
) -> BinanceStocksExchange:
    exchange = BinanceStocksExchange(
        binance_stocks_api_key="key",
        binance_stocks_api_secret="secret",
        trading_pairs=["AAPL-USDC"],
        trading_required=trading_required,
        disclaimer_confirmed=True,
        position_provider=provider,
    )
    exchange._set_current_timestamp(1_700_000_000)
    exchange._set_trading_pair_symbol_map(bidict({"AAPL": "AAPL-USDC"}))
    exchange.process_market_state_event({"e": "calendar", "phase": "MARKET_OPEN"})
    exchange.process_market_state_event({"e": "tradingStatus", "s": "AAPL", "status": "TRADING"})
    exchange.process_market_state_event({"e": "tradability", "s": "AAPL", "tradability": "BOTH"})
    exchange.process_quote_event({"e": "quote", "s": "AAPL", "bp": "199.90", "ap": "200.00", "T": 1_700_000_000_000})
    exchange._fractional_supported["AAPL"] = True
    exchange.set_account_authorized(True)
    exchange.set_economic_authorized(True)
    return exchange


class BinanceStocksDiscoveryTests(IsolatedAsyncioTestCase):
    async def test_connector_is_auto_discovered(self):
        setting = AllConnectorSettings.get_connector_settings()["binance_stocks"]
        self.assertEqual("AAPL-USDC", setting.example_pair)
        self.assertEqual("binance_stocks", setting.name)
        read_only = setting.non_trading_connector_instance_with_default_configuration(["AAPL-USDC"])
        self.assertFalse(read_only.is_trading_required)

        try:
            AllConnectorSettings.initialize_paper_trade_settings(["binance", "binance_stocks"])
            self.assertIn("binance_paper_trade", AllConnectorSettings.get_connector_settings())
            self.assertNotIn("binance_stocks_paper_trade", AllConnectorSettings.get_connector_settings())
            self.assertEqual(["binance"], AllConnectorSettings.paper_trade_connectors_names)
        finally:
            AllConnectorSettings.get_connector_settings().pop("binance_paper_trade", None)
            AllConnectorSettings.paper_trade_connectors_names = []


class BinanceStocksExchangeTests(IsolatedAsyncioTestCase):
    async def test_official_calendar_to_field_updates_market_phase(self):
        exchange = configured_exchange(trading_required=False)
        exchange.restore_market_state(
            "PRE_MARKET", source="BINANCE", event_timestamp=1_699_999_999,
            valid_until=1_700_100_000, trading_date="2026-08-24",
        )
        exchange.process_market_state_event({
            "e": "calendar", "from": "PRE_MARKET", "to": "MARKET_OPEN", "ts": 1_700_000_001_000,
        })
        self.assertEqual("MARKET_OPEN", exchange.market_phase)
        self.assertEqual("BINANCE", exchange.market_state_metadata["source"])
        self.assertIsNone(exchange.market_state_metadata["trading_date"])

    async def test_default_position_provider_blocks_order_before_network(self):
        exchange = configured_exchange()
        exchange._api_post = AsyncMock()

        for side in (TradeType.BUY, TradeType.SELL):
            with self.assertRaisesRegex(PermissionError, "position snapshot is unavailable"):
                await exchange._place_order(
                    f"client-{side.name}",
                    "AAPL-USDC",
                    Decimal("0.5"),
                    side,
                    OrderType.LIMIT,
                    Decimal("200"),
                )

        exchange._api_post.assert_not_awaited()
        self.assertFalse(exchange.status_dict["position_reconciliation_ready"])

    async def test_managed_sell_accepts_its_own_pre_reserved_inventory(self):
        exchange = configured_exchange(trading_required=False)
        ledger = AsyncMock()
        exchange._position_provider = ManagedLedgerEquityPositionProvider(ledger)
        exchange._position_reconciliation_ready = True
        exchange._last_position_snapshot = EquityAccountSnapshot(
            positions={"AAPL": EquityPosition(total=Decimal("1"), available=Decimal("0"))},
            quote_total=Decimal("1000"), quote_available=Decimal("1000"),
            source="managed", timestamp=exchange.current_timestamp,
        )
        with self.assertRaisesRegex(PermissionError, "available AAPL position is insufficient"):
            exchange._assert_order_can_be_placed(
                "AAPL", Decimal("0.5"), TradeType.SELL, OrderType.LIMIT, Decimal("200"),
                managed_executor_id="position-exit-1",
            )
        exchange._runtime_executor_id = lambda: "position-exit-1"
        exchange._api_post = AsyncMock(return_value={"orderId": "stock-sell-1"})
        ledger.register_order.side_effect = PermissionError("Stock lot already reserved")
        args = ("owned-sell-1", "AAPL-USDC", Decimal("0.5"), TradeType.SELL, OrderType.LIMIT, Decimal("200"))
        with self.assertRaisesRegex(PermissionError, "already reserved"):
            await exchange._place_order(*args)
        exchange._api_post.assert_not_awaited()
        ledger.register_order.side_effect = None
        await exchange._place_order(*args)
        exchange._api_post.assert_awaited_once()

    async def test_limit_order_uses_extended_day_card_and_bare_ticker(self):
        provider = StaticPositionProvider(
            EquityAccountSnapshot(
                positions={"AAPL": EquityPosition(total=Decimal("2"), available=Decimal("2"))},
                quote_total=Decimal("1000"),
                quote_available=Decimal("1000"),
                source="test-authoritative",
                timestamp=1_700_000_000,
            )
        )
        exchange = configured_exchange(provider=provider)
        await exchange._update_balances()
        exchange._api_post = AsyncMock(
            return_value={
                "status": "S",
                "data": {"orderId": "123", "transactTime": 1_700_000_001_000},
            }
        )

        order_id, timestamp = await exchange._place_order(
            "client-1",
            "AAPL-USDC",
            Decimal("0.5"),
            TradeType.BUY,
            OrderType.LIMIT,
            Decimal("200"),
        )

        self.assertEqual("123", order_id)
        self.assertEqual(1_700_000_001, timestamp)
        payload = exchange._api_post.await_args.kwargs["data"]
        self.assertEqual("AAPL", payload["symbol"])
        self.assertEqual("EXTENDED", payload["tradingSession"])
        self.assertEqual("DAY", payload["timeInForce"])
        self.assertEqual("CARD", payload["walletType"])
        self.assertEqual("LIMIT", payload["orderType"])
        self.assertNotIn("type", payload)
        self.assertNotIn("tokenize", payload)

    async def test_market_order_is_rth_only_and_omits_session_and_tif(self):
        provider = StaticPositionProvider(
            EquityAccountSnapshot(
                quote_total=Decimal("1000"),
                quote_available=Decimal("1000"),
                source="test",
                timestamp=1_700_000_000,
            )
        )
        exchange = configured_exchange(provider=provider)
        await exchange._update_balances()
        exchange._api_post = AsyncMock(return_value={"status": "S", "data": {"orderId": "1"}})

        await exchange._place_order(
            "market-1",
            "AAPL-USDC",
            Decimal("0.5"),
            TradeType.BUY,
            OrderType.MARKET,
            Decimal("NaN"),
        )
        payload = exchange._api_post.await_args.kwargs["data"]
        self.assertNotIn("tradingSession", payload)
        self.assertNotIn("timeInForce", payload)
        self.assertNotIn("price", payload)
        self.assertEqual("100.00", payload["notional"])
        self.assertNotIn("quantity", payload)

        exchange.process_market_state_event({"e": "calendar", "phase": "PRE_MARKET"})
        with self.assertRaisesRegex(PermissionError, "MARKET orders are allowed only"):
            await exchange._place_order(
                "market-2",
                "AAPL-USDC",
                Decimal("0.5"),
                TradeType.BUY,
                OrderType.MARKET,
                Decimal("NaN"),
            )

    async def test_sell_omits_buy_only_wallet_type(self):
        provider = StaticPositionProvider(
            EquityAccountSnapshot(
                positions={"AAPL": EquityPosition(total=Decimal("2"), available=Decimal("2"))},
                quote_total=Decimal("10"),
                quote_available=Decimal("10"),
                source="test",
                timestamp=1_700_000_000,
            )
        )
        exchange = configured_exchange(provider=provider)
        await exchange._update_balances()
        exchange._api_post = AsyncMock(return_value={"status": "S", "orderId": "2"})

        await exchange._place_order(
            "sell-1",
            "AAPL-USDC",
            Decimal("0.5"),
            TradeType.SELL,
            OrderType.LIMIT,
            Decimal("200"),
        )
        payload = exchange._api_post.await_args.kwargs["data"]
        self.assertNotIn("walletType", payload)

    async def test_stale_quote_blocks_while_market_closed_is_not_an_infrastructure_error(self):
        exchange = configured_exchange()
        exchange._set_current_timestamp(1_700_000_011)
        self.assertFalse(exchange._quotes_are_ready())
        exchange.process_market_state_event({"e": "calendar", "phase": "MARKET_CLOSED"})
        self.assertTrue(exchange._quotes_are_ready())

    async def test_direction_and_fractional_rules_are_enforced_before_network(self):
        provider = StaticPositionProvider(
            EquityAccountSnapshot(
                positions={"AAPL": EquityPosition(total=Decimal("2"), available=Decimal("2"))},
                quote_total=Decimal("1000"),
                quote_available=Decimal("1000"),
                source="test",
                timestamp=1_700_000_000,
            )
        )
        exchange = configured_exchange(provider=provider)
        await exchange._update_balances()
        exchange._tradability["AAPL"] = "BUY"
        with self.assertRaisesRegex(PermissionError, "does not currently allow SELL"):
            exchange._assert_order_can_be_placed("AAPL", Decimal("1"), TradeType.SELL, OrderType.LIMIT, Decimal("200"))
        exchange._tradability["AAPL"] = "BUY_SELL"
        exchange._fractional_supported["AAPL"] = False
        with self.assertRaisesRegex(ValueError, "does not support fractional"):
            exchange._assert_order_can_be_placed("AAPL", Decimal("0.5"), TradeType.BUY, OrderType.LIMIT, Decimal("200"))

    async def test_limit_maker_and_non_usdc_are_rejected_locally(self):
        with self.assertRaisesRegex(ValueError, "quote asset"):
            BinanceStocksExchange("k", "s", trading_pairs=["AAPL-USDT"], trading_required=False)
        exchange = configured_exchange()
        with self.assertRaisesRegex(ValueError, "LIMIT_MAKER"):
            exchange._assert_order_can_be_placed(
                "AAPL", Decimal("1"), TradeType.SELL, OrderType.LIMIT_MAKER, Decimal("200")
            )

    async def test_cumulative_detail_generates_only_incremental_fill_and_fee(self):
        exchange = configured_exchange(trading_required=False)
        order = InFlightOrder(
            client_order_id="client-1",
            exchange_order_id="123",
            trading_pair="AAPL-USDC",
            order_type=OrderType.LIMIT,
            trade_type=TradeType.BUY,
            amount=Decimal("1"),
            price=Decimal("200"),
            creation_timestamp=1_700_000_000,
        )
        exchange._request_order_detail = AsyncMock(
            return_value={
                "orderId": "123",
                "filledQuantity": "0.5",
                "filledAmount": "100",
                "avgFilledPrice": "200",
                "fee": "0.35",
                "updateTime": 1_700_000_001_000,
            }
        )
        first = (await exchange._all_trade_updates_for_order(order))[0]
        self.assertEqual(Decimal("0.5"), first.fill_base_amount)
        self.assertEqual(Decimal("0.35"), first.fee.flat_fees[0].amount)
        order.executed_amount_base = Decimal("0.5")
        order.executed_amount_quote = Decimal("100")
        order.order_fills[first.trade_id] = first
        exchange._request_order_detail.return_value = {
            "orderId": "123",
            "filledQuantity": "0.75",
            "filledAmount": "150",
            "avgFilledPrice": "200",
            "fee": "0.35",
            "updateTime": 1_700_000_002_000,
        }
        second = (await exchange._all_trade_updates_for_order(order))[0]
        self.assertEqual(Decimal("0.25"), second.fill_base_amount)
        self.assertEqual([], second.fee.flat_fees)

    async def test_private_lookup_cannot_enable_economic_requests(self):
        exchange = configured_exchange(trading_required=False)
        exchange.set_account_authorized(False)
        exchange.set_economic_authorized(False)
        exchange._api_get = AsyncMock(return_value={"orderId": "12", "clientOrderId": "local"})
        exchange._api_post = AsyncMock()
        await exchange._request_order_detail(client_order_id="local")
        self.assertFalse(exchange._account_authorized)
        with self.assertRaises(PermissionError):
            await exchange._place_order("new", "AAPL-USDC", Decimal(1), TradeType.BUY,
                                        OrderType.LIMIT, Decimal(10))
        with self.assertRaises(PermissionError):
            await exchange._place_cancel("local", None)
        exchange._api_post.assert_not_awaited()

    async def test_official_websocket_report_resolves_exchange_uuid(self):
        exchange = configured_exchange(trading_required=False)
        order = InFlightOrder(client_order_id="owned", exchange_order_id="order-uuid", trading_pair="AAPL-USDC",
                              order_type=OrderType.LIMIT, trade_type=TradeType.BUY, amount=Decimal("1"),
                              price=Decimal("100"), creation_timestamp=1_700_000_000)
        exchange._order_tracker.start_tracking_order(order)
        exchange._order_tracker.process_order_update = Mock()
        exchange._request_order_detail = AsyncMock(return_value={
            "orderId": "order-uuid", "clientOrderId": "owned", "filledQty": "0",
            "updatedAt": 1_700_000_000_100, "status": "CANCELED",
        })

        async def events():
            yield {"e": "orderReport", "x": "ORDER_TERMINAL", "i": "order-uuid", "s": "canceled"}

        exchange._iter_user_event_queue = events
        await exchange._user_stream_event_listener()
        exchange._request_order_detail.assert_awaited_once_with(tracked_order=order)
        update = exchange._order_tracker.process_order_update.call_args.args[0]
        self.assertEqual(("owned", "order-uuid", "CANCELED"),
                         (update.client_order_id, update.exchange_order_id, update.new_state.name))

    async def test_lost_place_response_queries_client_id_without_second_post(self):
        provider = StaticPositionProvider(
            EquityAccountSnapshot(
                quote_total=Decimal("1000"),
                quote_available=Decimal("1000"),
                source="test",
                timestamp=1_700_000_000,
            )
        )
        exchange = configured_exchange(provider=provider)
        await exchange._update_balances()
        exchange._api_post = AsyncMock(side_effect=IOError("response lost after broker accepted order"))
        exchange._request_order_detail = AsyncMock(
            return_value={"orderId": "recovered-1", "clientOrderId": "stable-id", "status": "NEW"}
        )

        order_id, _ = await exchange._place_order(
            "stable-id",
            "AAPL-USDC",
            Decimal("0.5"),
            TradeType.BUY,
            OrderType.LIMIT,
            Decimal("200"),
        )

        self.assertEqual("recovered-1", order_id)
        exchange._api_post.assert_awaited_once()
        exchange._request_order_detail.assert_awaited_once_with(client_order_id="stable-id")
        self.assertFalse(exchange.is_cancel_request_in_exchange_synchronous)

    def test_fee_model_is_usdc_only_and_side_aware(self):
        exchange = configured_exchange(trading_required=False)
        small_buy = exchange._get_fee("AAPL", "USDC", OrderType.LIMIT, TradeType.BUY, Decimal("1"), Decimal("200"))
        large_sell = exchange._get_fee("AAPL", "USDC", OrderType.LIMIT, TradeType.SELL, Decimal("2"), Decimal("200"))
        self.assertIsInstance(small_buy, AddedToCostTradeFee)
        self.assertEqual("USDC", small_buy.flat_fees[0].token)
        self.assertIsInstance(large_sell, DeductedFromReturnsTradeFee)
        self.assertEqual(Decimal("0.001"), large_sell.percent)

    def test_normalized_open_and_cancelled_states_are_supported(self):
        self.assertEqual("OPEN", CONSTANTS.ORDER_STATE["OPEN"].name)
        self.assertEqual("CANCELED", CONSTANTS.ORDER_STATE["CANCELLED"].name)

    async def test_exchange_info_parses_direct_fractional_equity_and_skips_tokenized(self):
        exchange = configured_exchange(trading_required=False)
        response = {
            "data": {
                "symbols": [
                    {
                        "symbol": "AAPL",
                        "status": "TRADING",
                        "tradability": "BUY_SELL",
                        "fractionalTrading": True,
                        "priceIncrement": "0.01",
                        "quantityIncrement": "0.0001",
                        "minQuantity": "0.0001",
                        "minOrderValue": "5",
                    },
                    {"symbol": "AAPLB", "status": "TRADING", "tokenized": True},
                ]
            }
        }
        exchange._initialize_trading_pair_symbols_from_exchange_info(response)
        rules = await exchange._format_trading_rules(response)
        self.assertEqual(1, len(rules))
        self.assertEqual("AAPL-USDC", rules[0].trading_pair)
        self.assertEqual(Decimal("0.0001"), rules[0].min_base_amount_increment)
        self.assertEqual(Decimal("5"), rules[0].min_notional_size)
        self.assertEqual("BUY_SELL", exchange._tradability["AAPL"])

    async def test_exchange_info_parses_current_fractionable_and_top_level_min_notional(self):
        exchange = configured_exchange(trading_required=False)
        response = {
            "data": {
                "symbols": [{
                    "symbol": "AAPL",
                    "tradability": "BUY_SELL",
                    "fractionable": True,
                    "fractionableEh": False,
                    "extendedSession": True,
                    "stepSize": "0.000000001",
                    "minQty": "0.001",
                    "maxQty": "150",
                    "minNotional": "5.00000000",
                    "maxNotional": "6000",
                }]
            }
        }
        rules = await exchange._format_trading_rules(response)
        self.assertEqual(1, len(rules))
        self.assertTrue(exchange._fractional_supported["AAPL"])
        self.assertEqual(Decimal("0.000000001"), rules[0].min_base_amount_increment)
        self.assertEqual(Decimal("5.00000000"), rules[0].min_notional_size)
        self.assertEqual(Decimal("0.001"), rules[0].min_order_size)
        self.assertEqual(Decimal("150"), rules[0].max_order_size)
        self.assertFalse(exchange._extended_fractional_supported["AAPL"])
        self.assertEqual(Decimal("6000"), exchange._max_notional["AAPL"])

    def test_new_invalid_bbo_does_not_extend_previous_quote_freshness(self):
        exchange = configured_exchange(trading_required=False)
        exchange.process_quote_event({"e": "quote", "s": "AAPL", "bp": "100", "ap": "90",
                                      "T": None, "E": 1_700_000_000_000})
        self.assertIsNone(exchange.latest_quote("AAPL"))
        exchange.process_quote_event({"symbol": "AAPL", "bidPrice": "90", "askPrice": "91",
                                      "requestStartedAt": 1_700_000_000_000})
        self.assertEqual((Decimal(90), Decimal(91)), exchange.latest_quote("AAPL"))
        exchange._set_current_timestamp(1_700_000_006)
        self.assertIsNone(exchange.latest_quote("AAPL"))
