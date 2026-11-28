import asyncio
import math
import re
from decimal import ROUND_UP, Decimal
from typing import Any, Dict, List, Optional, Tuple

from bidict import bidict

from hummingbot.connector.constants import s_decimal_NaN
from hummingbot.connector.exchange_py_base import ExchangePyBase
from hummingbot.connector.trading_rule import TradingRule
from hummingbot.connector.utils import combine_to_hb_trading_pair, split_hb_trading_pair
from hummingbot.core.data_type.common import OrderType, TradeType
from hummingbot.core.data_type.in_flight_order import InFlightOrder, OrderUpdate, TradeUpdate
from hummingbot.core.data_type.order_book_tracker_data_source import OrderBookTrackerDataSource
from hummingbot.core.data_type.trade_fee import (
    AddedToCostTradeFee,
    DeductedFromReturnsTradeFee,
    TokenAmount,
    TradeFeeBase,
)
from hummingbot.core.data_type.user_stream_tracker_data_source import UserStreamTrackerDataSource
from hummingbot.core.web_assistant.web_assistants_factory import WebAssistantsFactory
from .binance_stocks_fills import cumulative_fill
from .binance_stocks_order_context import SessionLimitDispatch, SessionPreDispatchBlocked, session_limit_context
from . import binance_stocks_session_limit as session_limits

from . import (
    binance_stocks_constants as CONSTANTS,
    binance_stocks_utils as utils,
    binance_stocks_web_utils as web_utils,
)
from .binance_stocks_api_order_book_data_source import BinanceStocksAPIOrderBookDataSource
from .binance_stocks_api_user_stream_data_source import BinanceStocksAPIUserStreamDataSource
from .binance_stocks_auth import BinanceStocksAuth
from .binance_stocks_position_provider import (
    EquityAccountSnapshot,
    EquityPositionProvider,
    ManagedLedgerEquityPositionProvider,
    UnavailableEquityPositionProvider,
)


class BinanceStocksExchange(ExchangePyBase):
    """Direct US equity connector for Binance Stocks Trading.

    Live order placement is deliberately unavailable with the default position
    provider.  Binance currently exposes order history but no authoritative
    equity-position snapshot, and order history must not be used to infer a
    sellable position.
    """

    web_utils = web_utils

    def __init__(
        self,
        binance_stocks_api_key: str,
        binance_stocks_api_secret: str,
        quote_asset: str = CONSTANTS.DEFAULT_QUOTE_ASSET,
        wallet_type: str = CONSTANTS.DEFAULT_WALLET_TYPE,
        trading_session: str = CONSTANTS.DEFAULT_TRADING_SESSION,
        time_in_force: str = CONSTANTS.DEFAULT_TIME_IN_FORCE,
        disclaimer_confirmed: bool = False,
        balance_asset_limit: Optional[Dict[str, Dict[str, Decimal]]] = None,
        rate_limits_share_pct: Decimal = Decimal("100"),
        trading_pairs: Optional[List[str]] = None,
        trading_required: bool = True,
        domain: str = CONSTANTS.DEFAULT_DOMAIN,
        position_provider: Optional[EquityPositionProvider] = None,
    ):
        self.api_key = binance_stocks_api_key
        self.secret_key = binance_stocks_api_secret
        self._domain = domain
        self._trading_pairs = trading_pairs or []
        self._trading_required = trading_required
        self._quote_asset = quote_asset.upper()
        self._wallet_type = wallet_type.upper()
        self._trading_session = trading_session.upper()
        self._time_in_force = time_in_force.upper()
        self._disclaimer_confirmed = bool(disclaimer_confirmed)
        self._validate_static_configuration()

        self._position_provider = position_provider or UnavailableEquityPositionProvider()
        self._position_reconciliation_ready = False
        self._last_position_snapshot: Optional[EquityAccountSnapshot] = None
        self._account_authorized = False
        self._economic_authorized = False
        self._new_risk_gate = None
        self._session_limit_guard = None
        self._market_phase = "UNKNOWN"
        self._market_phase_source = "UNKNOWN"
        self._market_event_timestamp = 0.0
        self._market_trading_date: Optional[str] = None
        self._market_valid_until = 0.0
        self._market_state_conflict = False
        self._last_quote_timestamp: Dict[str, float] = {}
        self._last_quote: Dict[str, Tuple[Decimal, Decimal]] = {}
        self._trading_status: Dict[str, str] = {}
        self._tradability: Dict[str, str] = {}
        self._fractional_supported: Dict[str, bool] = {}
        self._extended_supported: Dict[str, bool] = {}
        self._extended_fractional_supported: Dict[str, bool] = {}
        self._max_notional: Dict[str, Decimal] = {}
        super().__init__(balance_asset_limit, rate_limits_share_pct)

    def _validate_static_configuration(self):
        if self._quote_asset != CONSTANTS.DEFAULT_QUOTE_ASSET:
            raise ValueError("binance_stocks v1 only supports USDC quote pairs")
        if self._wallet_type != CONSTANTS.DEFAULT_WALLET_TYPE:
            raise ValueError("binance_stocks v1 requires CARD Funding Wallet")
        if self._trading_session not in CONSTANTS.SUPPORTED_TRADING_SESSIONS:
            raise ValueError("binance_stocks v1 only supports EXTENDED limit orders")
        if self._time_in_force not in CONSTANTS.SUPPORTED_TIME_IN_FORCE:
            raise ValueError("binance_stocks v1 only supports DAY limit orders")
        for trading_pair in self._trading_pairs:
            _, quote = split_hb_trading_pair(trading_pair)
            if quote != self._quote_asset:
                raise ValueError(f"Unsupported Binance Stocks quote asset in {trading_pair}")

    @property
    def authenticator(self) -> BinanceStocksAuth:
        return BinanceStocksAuth(self.api_key, self.secret_key, self._time_synchronizer, self._check_session_dispatch)

    @property
    def name(self) -> str:
        return CONSTANTS.EXCHANGE_NAME

    @property
    def rate_limits_rules(self):
        return CONSTANTS.RATE_LIMITS

    @property
    def domain(self):
        return self._domain

    @property
    def client_order_id_max_length(self):
        return CONSTANTS.MAX_ORDER_ID_LEN

    @property
    def client_order_id_prefix(self):
        return CONSTANTS.HBOT_ORDER_ID_PREFIX

    @property
    def trading_rules_request_path(self):
        return CONSTANTS.EXCHANGE_INFO_PATH_URL

    @property
    def trading_pairs_request_path(self):
        return CONSTANTS.EXCHANGE_INFO_PATH_URL

    @property
    def check_network_request_path(self):
        return CONSTANTS.EXCHANGE_INFO_PATH_URL

    @property
    def trading_pairs(self):
        return self._trading_pairs

    @property
    def is_cancel_request_in_exchange_synchronous(self) -> bool:
        # S/F is only an API request acknowledgement. orderReport/detail owns state.
        return False

    @property
    def is_trading_required(self) -> bool:
        return self._trading_required

    @property
    def status_dict(self) -> Dict[str, bool]:
        status = super().status_dict
        if self.is_trading_required:
            status.update(
                {
                    "account_eligible": self._account_authorized,
                    "disclaimer_confirmed": self._disclaimer_confirmed,
                    "market_state_initialized": self._market_phase != "UNKNOWN",
                    "quotes_fresh_or_market_closed": self._quotes_are_ready(),
                    "position_reconciliation_ready": self._position_reconciliation_ready,
                }
            )
        return status

    @property
    def market_data_headers(self) -> Dict[str, str]:
        return {"X-MBX-APIKEY": self.api_key} if self.api_key else {}

    @property
    def market_phase(self) -> str:
        return self._market_phase

    @property
    def market_state_metadata(self) -> Dict[str, Any]:
        return {
            "phase": self._market_phase,
            "source": self._market_phase_source,
            "event_timestamp": self._market_event_timestamp,
            "valid_until": self._market_valid_until,
            "trading_date": self._market_trading_date,
            "conflict": self._market_state_conflict,
        }

    def restore_market_state(
        self, phase: str, *, source: str, event_timestamp: float,
        valid_until: float, trading_date: Optional[str], conflict: bool = False,
    ) -> None:
        phase = str(phase).upper()
        if phase in CONSTANTS.MARKET_PHASES:
            self._market_phase = phase
            self._market_phase_source = str(source).upper()
            self._market_event_timestamp = float(event_timestamp)
            self._market_valid_until = float(valid_until)
            self._market_trading_date = trading_date
            self._market_state_conflict = bool(conflict)

    def latest_quote(self, symbol: str) -> Optional[Tuple[Decimal, Decimal]]:
        """Return the current one-level quote only when it is still executable."""
        symbol = symbol.upper()
        if not self._quote_is_fresh(symbol):
            return None
        return self._last_quote.get(symbol)

    def supported_order_types(self):
        return [OrderType.LIMIT, OrderType.MARKET]

    def set_account_authorized(self, authorized: bool):
        self._account_authorized = authorized

    def set_economic_authorized(self, authorized: bool):
        self._economic_authorized = authorized is True

    def set_new_risk_gate(self, callback):
        self._new_risk_gate = callback

    def set_session_limit_guard(self, callback):
        self._session_limit_guard = callback

    def _session_now_ms(self):
        # Hummingbot's last strategy tick may be unchanged across HTTP awaits.
        return int(self._time_synchronizer.time() * 1000)

    async def session_market(self, symbol: str, session: str) -> Dict[str, Any]:
        return await session_limits.session_market(self, symbol, session)

    async def preview_session_market(self, symbol: str, session: str) -> Dict[str, Any]:
        return await session_limits.session_market(self, symbol, session, for_preview=True)

    def _require_managed_session(self, client_order_id):
        if (not self._economic_authorized or not self._account_authorized or not self._disclaimer_confirmed
                or not self.is_trading_required or self._session_limit_guard is None
                or not isinstance(self._position_provider, ManagedLedgerEquityPositionProvider)):
            raise PermissionError("Managed live session submission is not authorized")
        prefix = self._position_provider.order_prefix
        if (not isinstance(client_order_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,36}", client_order_id)
                or not isinstance(prefix, str) or not prefix or not client_order_id.startswith(prefix)):
            raise ValueError("Expected a stable managed stock clientOrderId")

    async def place_session_limit(self, *, executor_id, client_order_id, symbol, side, quantity, price, session):
        self._require_managed_session(client_order_id)
        if not executor_id or side not in {"BUY", "SELL"} or session not in {"24H", "RTH"}:
            raise ValueError("Invalid managed session order identity, side or session")
        symbol = symbol.upper()
        quantity = session_limits.number(quantity, "quantity")
        price = session_limits.number(price, "price")
        context = dict(executor_id=executor_id, client_order_id=client_order_id, symbol=symbol,
                       side=side, quantity=quantity, price=price, session=session)
        evidence = await self._session_limit_guard(**context)
        if not isinstance(evidence, dict) or not evidence.get("trading_date"):
            raise PermissionError("Missing reserved session intent evidence")
        await self._update_balances()
        market = await self.session_market(symbol, session)
        if not market["eligible"]:
            raise PermissionError(market["reason"])
        if (evidence["trading_date"] != market["trading_date"]
                or not 0 < int(evidence.get("confirmed_at_ms") or 0) <= market["quote_at_ms"]
                or not 0 < int(evidence.get("quote_at_ms") or 0) <= market["quote_at_ms"]):
            raise PermissionError("REST evidence does not match the reserved intent time and trading date")
        session_limits.require_limit(market, side, quantity, price)
        token = session_limit_context.set(SessionLimitDispatch(executor_id, client_order_id, market, side, quantity, price))
        try:
            return await self._place_order(
                client_order_id, combine_to_hb_trading_pair(symbol, self._quote_asset), quantity,
                TradeType[side], OrderType.LIMIT, price,
            )
        finally:
            session_limit_context.reset(token)

    async def cancel_session_limit(self, *, client_order_id, exchange_order_id, symbol, session="24H"):
        self._require_managed_session(client_order_id)
        if not exchange_order_id or not await self._position_provider.is_managed_order(client_order_id):
            raise PermissionError("Cannot cancel an unregistered stock order")
        detail = await self._request_order_detail(client_order_id=client_order_id)
        if (str(detail.get("orderId")) != str(exchange_order_id) or detail.get("symbol") != symbol
                or session not in {"24H", "RTH"} or detail.get("session", detail.get("tradingSession")) != session):
            raise PermissionError("Managed 24H cancellation identity does not match order detail")
        if str(detail.get("orderStatus", detail.get("status", ""))).upper() not in {
            "NEW", "ACCEPTED", "PARTIALLY_FILLED",
        }:
            return False  # Reconcile final or unknown status by the original ID.
        return await self._cancel_exchange_order(exchange_order_id)

    def _check_session_dispatch(self, payload, *, signing=False):
        origin = session_limit_context.get()
        if (not origin or origin.client_order_id != payload.get("clientOrderId")
                or origin.market["symbol"] != payload.get("symbol") or origin.signing_passed
                or payload.get("tradingSession") != origin.market["session"] or payload.get("timeInForce") != "DAY"):
            # No proof of non-delivery for an unrelated or already signed attempt.
            raise RuntimeError("Managed 24H signing context is missing, conflicting, or already used")
        market = origin.market
        try:
            if (payload.get("orderType") != "LIMIT" or payload.get("side") != origin.side
                    or session_limits.number(payload.get("price"), "price") != origin.price
                    or session_limits.number(payload.get("quantity"), "quantity") != origin.quantity):
                raise PermissionError("Order parameters differ from the confirmed DAY limit")
            self._require_managed_session(origin.client_order_id)
            now_ms = self._session_now_ms()
            session_limits.require_session(self, market, now_ms)
            session_limits.require_quote(market, now_ms)
            self._assert_order_can_be_placed(
                market["symbol"], Decimal(payload["quantity"]), TradeType[payload["side"]], OrderType.LIMIT,
                Decimal(payload["price"]), managed_executor_id=origin.executor_id, verify_sell_allocation=True,
                session_market=market,
            )
        except (PermissionError, ValueError) as exc:
            raise SessionPreDispatchBlocked(origin.client_order_id, str(exc)) from exc
        if signing:
            # Once authentication can return a signed request, any subsequent
            # failure is ambiguous. It must never release this registration.
            origin.signing_passed = True

    def process_quote_event(self, event: Dict[str, Any]):
        symbol = str(event.get("s", event.get("symbol", ""))).upper()
        if not symbol:
            return
        bid = self._decimal(event.get("bp", event.get("bidPrice")))
        ask = self._decimal(event.get("ap", event.get("askPrice")))
        raw_time = event.get("T") or event.get("E") or event.get("eventTime") or event.get("timestamp")
        # REST's time-less latest BBO can already be five seconds old when requested.
        now = self._clock_time()
        observed = self._seconds(event.get("requestStartedAt")) or now
        event_time = self._seconds(raw_time) if raw_time else observed - 5
        if not math.isfinite(event_time) or event_time > now + 1:
            return
        event_time = min(now, event_time)
        if event_time < self._last_quote_timestamp.get(symbol, 0):
            return
        if bid.is_finite() and ask.is_finite() and 0 < bid <= ask:
            self._last_quote_timestamp[symbol] = event_time
            self._last_quote[symbol] = (bid, ask)
            # Hummingbot asks for fees in both base and quote terms when it
            # builds Executor metrics. Stocks fees are always USDC, so expose
            # the executable conversion rate and avoid falling back to an
            # unrelated crypto rate source.
            from hummingbot.core.rate_oracle.rate_oracle import RateOracle
            RateOracle.get_instance().set_price(
                combine_to_hb_trading_pair(symbol, self._quote_asset), (bid + ask) / Decimal("2")
            )
        else:
            self._last_quote_timestamp.pop(symbol, None)
            self._last_quote.pop(symbol, None)

    def process_market_state_event(self, event: Dict[str, Any]):
        event_type = str(event.get("e", event.get("eventType", "")))
        symbol = str(event.get("s", event.get("symbol", ""))).upper()
        if event_type == "calendar":
            # The official transition-only Calendar stream names the new phase
            # `to`.  Keep legacy aliases for scenario fixtures and old captures.
            phase = str(event.get(
                "to", event.get("phase", event.get("marketPhase", event.get("status", "UNKNOWN")))
            )).upper()
            if phase in CONSTANTS.MARKET_PHASES:
                self._market_phase = phase
                exchange_time = self._seconds(event.get("ts", event.get("T", event.get("E"))))
                self._market_phase_source = "BINANCE" if exchange_time or phase != "OVERNIGHT" else "UNKNOWN"
                self._market_event_timestamp = exchange_time or self._clock_time()
                # A transition must be reconciled against XNYS before an
                # asynchronous order is activated.
                self._market_valid_until = 0.0
                value = event.get("tradingDate", event.get("trading_date"))
                # Calendar is transition-only and may omit tradingDate.  Do
                # not retain a previous session's date; the runtime reconciler
                # binds this fresh transition to the current XNYS date.
                self._market_trading_date = str(value) if value else None
                self._market_state_conflict = False
        elif event_type == "tradingStatus" and symbol:
            self._trading_status[symbol] = str(event.get("status", event.get("tradingStatus", "UNKNOWN"))).upper()
        elif event_type == "tradability" and symbol:
            value = event.get("tradability", event.get("direction", event.get("status", "NONE")))
            self._tradability[symbol] = str(value).upper()

    def _quotes_are_ready(self) -> bool:
        if self._market_phase == "MARKET_CLOSED":
            return True
        return all(self._quote_is_fresh(pair.split("-")[0]) for pair in self._trading_pairs)

    def _quote_is_fresh(self, symbol: str) -> bool:
        timestamp = self._last_quote_timestamp.get(symbol.upper(), 0)
        return timestamp > 0 and 0 <= self._clock_time() - timestamp <= CONSTANTS.QUOTE_STALE_SECONDS

    def _create_web_assistants_factory(self) -> WebAssistantsFactory:
        return web_utils.build_api_factory(
            throttler=self._throttler,
            time_synchronizer=self._time_synchronizer,
            domain=self._domain,
            auth=self._auth,
        )

    async def _api_request(self, path_url, headers: Optional[Dict[str, Any]] = None, **kwargs):
        if path_url in CONSTANTS.MARKET_DATA_PATHS:
            headers = dict(headers or {})
            headers.update(self.market_data_headers)
        return await super()._api_request(path_url=path_url, headers=headers, **kwargs)

    def _create_order_book_data_source(self) -> OrderBookTrackerDataSource:
        return BinanceStocksAPIOrderBookDataSource(
            trading_pairs=self._trading_pairs,
            connector=self,
            api_factory=self._web_assistants_factory,
            domain=self._domain,
        )

    def _create_user_stream_data_source(self) -> UserStreamTrackerDataSource:
        return BinanceStocksAPIUserStreamDataSource(
            auth=self._auth,
            trading_pairs=self._trading_pairs,
            connector=self,
            api_factory=self._web_assistants_factory,
            domain=self._domain,
        )

    def _is_request_exception_related_to_time_synchronizer(self, request_exception: Exception):
        if session_limit_context.get() is not None:
            return False  # Never retry a session order POST, including time-sync errors.
        text = str(request_exception)
        return "-1021" in text or "timestamp" in text.lower() and "recvwindow" in text.lower()

    def _is_order_not_found_during_status_update_error(self, status_update_exception: Exception) -> bool:
        text = str(status_update_exception).lower()
        return "order" in text and ("not found" in text or "does not exist" in text)

    def _is_order_not_found_during_cancelation_error(self, cancelation_exception: Exception) -> bool:
        return self._is_order_not_found_during_status_update_error(cancelation_exception)

    def _get_fee(
        self,
        base_currency: str,
        quote_currency: str,
        order_type: OrderType,
        order_side: TradeType,
        amount: Decimal,
        price: Decimal = s_decimal_NaN,
        is_maker: Optional[bool] = None,
    ) -> TradeFeeBase:
        notional = amount * price if not price.is_nan() else Decimal("0")
        fee_class = AddedToCostTradeFee if order_side is TradeType.BUY else DeductedFromReturnsTradeFee
        if notional > Decimal("350"):
            return fee_class(percent=Decimal("0.001"))
        return fee_class(flat_fees=[TokenAmount(token=self._quote_asset, amount=Decimal("0.35"))])

    async def _place_order(
        self,
        order_id: str,
        trading_pair: str,
        amount: Decimal,
        trade_type: TradeType,
        order_type: OrderType,
        price: Decimal,
        **kwargs,
    ) -> Tuple[str, float]:
        if not self._economic_authorized:
            raise PermissionError("Binance Stocks live submission is not authorized")
        symbol = await self.exchange_symbol_associated_to_pair(trading_pair=trading_pair)
        session_market = None
        origin = session_limit_context.get()
        executor_id = self._runtime_executor_id()
        if origin is not None:
            executor_id, session_market = origin.executor_id, origin.market
            if origin.client_order_id != order_id or session_market["symbol"] != symbol or order_type is not OrderType.LIMIT:
                raise PermissionError("Managed session order context mismatch")
        if session_market is not None:
            self._require_managed_session(order_id)
            session_limits.require_session(self, session_market, self._session_now_ms())
            session_limits.require_quote(session_market, self._session_now_ms())
        self._assert_order_can_be_placed(
            symbol, amount, trade_type, order_type, price, managed_executor_id=executor_id,
            verify_sell_allocation=isinstance(self._position_provider, ManagedLedgerEquityPositionProvider),
            session_market=session_market,
        )
        payload: Dict[str, Any] = {
            "symbol": symbol,
            "side": trade_type.name,
            "orderType": order_type.name,
            "clientOrderId": order_id,
            "quoteAsset": self._quote_asset,
        }
        # Binance Stocks MARKET BUY is not quantity based.  The exchange API
        # requires quote notional, while Hummingbot executors express their
        # target in base units.  Convert with the same fresh ask used by the
        # pre-trade budget check and round up to cents so the requested base
        # quantity is not silently under-funded.
        registration = {}
        if trade_type is TradeType.BUY and order_type is OrderType.MARKET:
            cap_reader = getattr(self._position_provider, "market_buy_principal_cap", None)
            cap = await cap_reader(executor_id) if cap_reader and executor_id else None
            if cap is not None:
                self._assert_order_can_be_placed(
                    symbol, amount, trade_type, order_type, price, managed_executor_id=executor_id
                )
            _bid, ask = self._last_quote[symbol]
            notional = (amount * ask).quantize(Decimal("0.01"), rounding=ROUND_UP)
            if cap is not None:
                notional = min(notional, cap)
                rule = self._trading_rules.get(trading_pair)
                if rule is not None and notional < rule.min_notional_size:
                    raise ValueError("市价本金低于交易所最低金额")
                registration["quote_notional"] = notional
            payload["notional"] = f"{notional:f}"
        else:
            payload["quantity"] = f"{amount:f}"
        if hasattr(self._position_provider, "register_order"):
            await self._position_provider.register_order(
                client_order_id=order_id, executor_id=executor_id, symbol=symbol,
                side=trade_type.name, requested_base=amount, order_type=order_type.name,
                **registration,
            )
        if trade_type is TradeType.BUY:
            payload["walletType"] = self._wallet_type
            if session_market is not None:
                payload["tokenize"] = "false"
        if order_type is OrderType.LIMIT:
            payload.update(
                {
                    "price": f"{price:f}",
                    "tradingSession": session_market["session"] if session_market is not None else self._trading_session,
                    "timeInForce": "DAY" if session_market is not None else self._time_in_force,
                }
            )
        if session_market is not None:
            self._check_session_dispatch(payload)
        if isinstance(self._position_provider, ManagedLedgerEquityPositionProvider):
            await self._position_provider.mark_order_dispatch_started(order_id)
        try:
            response = await self._api_post(
                path_url=CONSTANTS.ORDER_PLACE_PATH_URL,
                data=payload,
                is_auth_required=True,
            )
            result = self._successful_ack_payload(response, "place")
        except (IOError, asyncio.TimeoutError) as original_error:
            # Request outcome is unknown. Query the deterministic client ID; do not repost.
            try:
                result = await self._request_order_detail(client_order_id=order_id)
            except Exception:
                raise original_error
        exchange_order_id = result.get("orderId", result.get("id"))
        if exchange_order_id is None:
            raise IOError(f"Binance Stocks place acknowledgement lacks orderId: {result}")
        if session_market is not None and any(
            result.get(key) is not None and str(result[key]) != expected
            for key, expected in (("clientOrderId", order_id), ("symbol", symbol), ("side", trade_type.name),
                                  ("session", session_market["session"]), ("tradingSession", session_market["session"]),
                                  ("timeInForce", "DAY"), ("orderType", "LIMIT"))
        ):
            raise IOError("Binance Stocks acknowledgement has conflicting session order identity")
        if hasattr(self._position_provider, "bind_exchange_order"):
            await self._position_provider.bind_exchange_order(order_id, str(exchange_order_id))
        event_time = self._seconds(result.get("transactTime", result.get("time"))) or self._clock_time()
        return str(exchange_order_id), event_time

    async def _place_cancel(self, order_id: str, tracked_order: InFlightOrder):
        if not self._economic_authorized:
            raise PermissionError("Binance Stocks live cancellation is not authorized")
        exchange_order_id = await tracked_order.get_exchange_order_id()
        return await self._cancel_exchange_order(exchange_order_id)

    async def _cancel_exchange_order(self, exchange_order_id):
        if not self._economic_authorized:
            raise PermissionError("Binance Stocks live cancellation is not authorized")
        response = await self._api_post(
            path_url=CONSTANTS.ORDER_CANCEL_PATH_URL,
            data={"orderId": exchange_order_id},
            is_auth_required=True,
        )
        self._successful_ack_payload(response, "cancel")
        return True

    def _assert_order_can_be_placed(
        self,
        symbol: str,
        amount: Decimal,
        side: TradeType,
        order_type: OrderType,
        price: Decimal,
        managed_executor_id: Optional[str] = None,
        verify_sell_allocation: bool = False,
        session_market: Optional[Dict[str, Any]] = None,
    ):
        if order_type not in self.supported_order_types():
            raise ValueError("Binance Stocks v1 supports LIMIT and MARKET only; LIMIT_MAKER is forbidden")
        if side is TradeType.BUY and self._new_risk_gate is not None and not self._new_risk_gate():
            raise PermissionError("Binance Stocks new entries are blocked by account reconciliation")
        if not self._disclaimer_confirmed:
            raise PermissionError("Binance Stocks disclaimer is not confirmed")
        if not self._account_authorized:
            raise PermissionError("Binance Stocks API/account eligibility is not verified")
        if not self._position_reconciliation_ready or self._last_position_snapshot is None:
            raise PermissionError("Authoritative Binance Stocks position snapshot is unavailable; order blocked")
        if session_market is None and not self._quote_is_fresh(symbol):
            raise PermissionError(f"Binance Stocks quote for {symbol} is stale")
        if order_type is OrderType.MARKET and self._market_phase not in CONSTANTS.RTH_OPEN_PHASES:
            raise PermissionError("Binance Stocks MARKET orders are allowed only during MARKET_OPEN")
        if (session_market is None and order_type is OrderType.LIMIT
                and self._market_phase not in CONSTANTS.EXTENDED_OPEN_PHASES):
            raise PermissionError("Binance Stocks EXTENDED limit order requested outside an eligible session")
        status = self._trading_status.get(symbol, "UNKNOWN")
        if status not in CONSTANTS.ACTIVE_TRADING_STATUSES:
            raise PermissionError(f"Binance Stocks {symbol} trading status is {status}")
        tradability = self._tradability.get(symbol, "NONE")
        allowed = {"BOTH", "BUY_SELL", "ALL", side.name}
        if tradability not in allowed:
            raise PermissionError(f"Binance Stocks {symbol} does not currently allow {side.name}")
        fractional = (amount != amount.to_integral_value()
                      or (order_type is OrderType.MARKET and side is TradeType.BUY))
        if session_market is not None:
            session_limits.require_limit(session_market, side.name, amount, price)
        if session_market is None and not self._fractional_supported.get(symbol, False) and fractional:
            raise ValueError(f"Binance Stocks {symbol} does not support fractional quantity")
        if session_market is None and order_type is OrderType.LIMIT and self._extended_supported.get(symbol) is False:
            raise ValueError(f"Binance Stocks {symbol} does not support EXTENDED limit orders")
        if session_market is None and self._market_phase in {"PRE_MARKET", "POST_MARKET", "AFTER_HOURS"} and fractional:
            if self._extended_fractional_supported.get(symbol) is False:
                raise ValueError(f"Binance Stocks {symbol} does not support extended-hours fractional quantity")
        rule = self._trading_rules.get(combine_to_hb_trading_pair(symbol, self._quote_asset))
        if rule is not None and session_market is None:
            if not rule.min_order_size <= amount <= rule.max_order_size or amount % rule.min_base_amount_increment:
                raise ValueError("Binance Stocks quantity violates exchange limits")
            bid, ask = self._last_quote[symbol]
            if order_type is OrderType.LIMIT:
                if not price.is_finite() or price <= 0 or price % rule.min_price_increment:
                    raise ValueError("Binance Stocks price violates exchange tick size")
                notional = amount * price
            else:
                notional = amount * (ask if side is TradeType.BUY else bid)
                if side is TradeType.BUY:
                    notional = notional.quantize(Decimal("0.01"), rounding=ROUND_UP)
            if notional < rule.min_notional_size or notional > self._max_notional.get(symbol, Decimal("Infinity")):
                raise ValueError("Binance Stocks notional violates exchange limits")
        snapshot = self._last_position_snapshot
        if side is TradeType.SELL:
            available = snapshot.positions.get(symbol)
            if available is None or available.available < amount:
                # A direct SELL may have already removed its shares from the
                # available lot. register_order checks that exact allocation and
                # current wallet availability in one transaction before HTTP.
                if not (managed_executor_id and verify_sell_allocation):
                    raise PermissionError(f"Authoritative available {symbol} position is insufficient")
        else:
            effective_price = price
            if effective_price.is_nan() or effective_price <= 0:
                bid, ask = self._last_quote[symbol]
                effective_price = ask
            estimated_fee = (
                Decimal("0.35") if amount * effective_price <= 350 else amount * effective_price * Decimal("0.001")
            )
            if session_market is not None:
                estimated_fee = estimated_fee.quantize(Decimal("0.01"), rounding=ROUND_UP)
            if snapshot.quote_available < amount * effective_price + estimated_fee:
                raise PermissionError(f"Authoritative available {self._quote_asset} balance is insufficient")

    @staticmethod
    def _successful_ack_payload(response: Any, operation: str) -> Dict[str, Any]:
        if isinstance(response, dict) and str(response.get("status", "S")).upper() == "F":
            raise IOError(f"Binance Stocks {operation} request failed: {response}")
        result = utils.extract_payload(response)
        if not isinstance(result, dict):
            raise IOError(f"Unexpected Binance Stocks {operation} response: {response}")
        return result

    async def _request_order_detail(
        self,
        tracked_order: Optional[InFlightOrder] = None,
        client_order_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        if tracked_order is not None and tracked_order.exchange_order_id is not None:
            params["orderId"] = tracked_order.exchange_order_id
        elif client_order_id or tracked_order is not None:
            params["clientOrderId"] = client_order_id or tracked_order.client_order_id
        else:
            raise ValueError("orderId or clientOrderId is required")
        response = await self._api_get(
            path_url=CONSTANTS.ORDER_DETAIL_PATH_URL,
            params=params,
            is_auth_required=True,
        )
        result = utils.extract_payload(response)
        if not isinstance(result, dict) or any(str(result.get(k, "")) != str(v) for k, v in params.items()):
            raise IOError("Binance Stocks returned a mismatched order detail")
        if (tracked_order and result.get("clientOrderId")
                and result["clientOrderId"] != tracked_order.client_order_id):
            raise IOError("Binance Stocks order detail has a conflicting client identity")
        return result

    async def _request_order_status(self, tracked_order: InFlightOrder) -> OrderUpdate:
        detail = await self._request_order_detail(tracked_order=tracked_order)
        status = str(detail.get("orderStatus", detail.get("status", ""))).upper()
        if status not in CONSTANTS.ORDER_STATE:
            raise IOError(f"Unknown Binance Stocks order state: {status}")
        await self._record_detail_if_managed(tracked_order, detail)
        return OrderUpdate(
            trading_pair=tracked_order.trading_pair,
            update_timestamp=self._seconds(detail.get("updatedAt", detail.get("updateTime", detail.get("time")))) or self._clock_time(),
            new_state=CONSTANTS.ORDER_STATE[status],
            client_order_id=tracked_order.client_order_id,
            exchange_order_id=str(detail.get("orderId", tracked_order.exchange_order_id)),
        )

    async def _all_trade_updates_for_order(self, order: InFlightOrder) -> List[TradeUpdate]:
        detail = await self._request_order_detail(tracked_order=order)
        return await self._trade_updates_from_detail(order, detail)

    async def _record_detail_if_managed(self, order, detail, totals=None):
        if hasattr(self._position_provider, "record_cumulative_fill"):
            base, quote, fee = totals if totals is not None else cumulative_fill(detail)
            await self._position_provider.record_cumulative_fill(
                client_order_id=order.client_order_id,
                exchange_order_id=str(detail.get("orderId", order.exchange_order_id)),
                cumulative_base=base,
                cumulative_quote=quote,
                cumulative_fee=fee,
                status=str(detail.get("orderStatus", detail.get("status", "UNKNOWN"))).upper(),
            )

    async def _trade_updates_from_detail(self, order, detail):
        cumulative_base, cumulative_quote, cumulative_fee = totals = cumulative_fill(detail)
        await self._record_detail_if_managed(order, detail, totals)
        delta_base = cumulative_base - order.executed_amount_base
        delta_quote = cumulative_quote - order.executed_amount_quote
        if delta_base <= 0:
            return []
        fill_price = delta_quote / delta_base if delta_quote > 0 else self._decimal(detail.get("avgFilledPrice"))
        already_paid = order.cumulative_fee_paid(self._quote_asset)
        delta_fee = max(Decimal("0"), cumulative_fee - already_paid)
        fee_class = AddedToCostTradeFee if order.trade_type is TradeType.BUY else DeductedFromReturnsTradeFee
        fee = fee_class(flat_fees=[TokenAmount(self._quote_asset, delta_fee)] if delta_fee else [])
        exchange_order_id = str(detail.get("orderId", order.exchange_order_id))
        trade_id = f"{exchange_order_id}:{cumulative_base:f}"
        return [
            TradeUpdate(
                trade_id=trade_id,
                client_order_id=order.client_order_id,
                exchange_order_id=exchange_order_id,
                trading_pair=order.trading_pair,
                fill_timestamp=self._seconds(detail.get("updatedAt", detail.get("updateTime", detail.get("time")))) or self._clock_time(),
                fill_price=fill_price,
                fill_base_amount=delta_base,
                fill_quote_amount=delta_quote,
                fee=fee,
                is_taker=order.order_type is OrderType.MARKET,
            )
        ]

    @staticmethod
    def _runtime_executor_id() -> Optional[str]:
        """Return the API ExecutorService context without coupling the connector to it."""
        try:
            from utils.executor_log_capture import current_executor_id
            return current_executor_id.get()
        except (ImportError, LookupError):
            return None

    async def _user_stream_event_listener(self):
        async for event in self._iter_user_event_queue():
            try:
                # Official orderReport events use i (exchange UUID), without a client order ID.
                exchange_id = str(event.get("i", event.get("orderId", "")))
                tracked_order = self._order_tracker.all_updatable_orders_by_exchange_order_id.get(exchange_id)
                if tracked_order is None and event.get("clientOrderId", event.get("c")):
                    client_id = str(event.get("clientOrderId", event.get("c")))
                    tracked_order = self._order_tracker.all_updatable_orders.get(client_id)
                if tracked_order is None:
                    continue
                if exchange_id and tracked_order.exchange_order_id and exchange_id != tracked_order.exchange_order_id:
                    continue
                detail = await self._request_order_detail(tracked_order=tracked_order)
                for trade_update in await self._trade_updates_from_detail(tracked_order, detail):
                    self._order_tracker.process_trade_update(trade_update)
                raw_status = str(detail.get("status", detail.get("orderStatus", ""))).upper()
                if raw_status in CONSTANTS.ORDER_STATE:
                    self._order_tracker.process_order_update(
                        OrderUpdate(
                            trading_pair=tracked_order.trading_pair,
                            update_timestamp=self._seconds(detail.get("updatedAt", detail.get("updateTime")))
                            or self._clock_time(),
                            new_state=CONSTANTS.ORDER_STATE[raw_status],
                            client_order_id=tracked_order.client_order_id,
                            exchange_order_id=str(detail["orderId"]),
                        )
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                self.logger().exception("Unexpected Binance Stocks orderReport processing error")

    async def _update_balances(self):
        self._position_reconciliation_ready = False
        self._last_position_snapshot = None
        self._account_balances.clear()
        self._account_available_balances.clear()
        if not self._position_provider.available:
            return
        snapshot = await self._position_provider.get_snapshot()
        if snapshot is None or self._clock_time() - snapshot.timestamp > CONSTANTS.POSITION_SNAPSHOT_STALE_SECONDS:
            return
        self._last_position_snapshot = snapshot
        self._position_reconciliation_ready = True
        self._account_balances[self._quote_asset] = snapshot.quote_total
        self._account_available_balances[self._quote_asset] = snapshot.quote_available
        for symbol, position in snapshot.positions.items():
            self._account_balances[symbol] = position.total
            self._account_available_balances[symbol] = position.available

    async def _update_trading_fees(self):
        return

    async def _format_trading_rules(self, exchange_info_dict: Dict[str, Any]) -> List[TradingRule]:
        symbols = self._symbols_from_exchange_info(exchange_info_dict)
        rules: List[TradingRule] = []
        for entry in filter(utils.is_exchange_information_valid, symbols):
            try:
                symbol = str(entry.get("symbol", entry.get("ticker"))).upper()
                trading_pair = combine_to_hb_trading_pair(symbol, self._quote_asset)
                filters = {item.get("filterType"): item for item in entry.get("filters", [])}
                price_filter = filters.get("PRICE_FILTER", {})
                lot_filter = filters.get("LOT_SIZE", filters.get("MARKET_LOT_SIZE", {}))
                notional_filter = filters.get("NOTIONAL", filters.get("MIN_NOTIONAL", {}))
                tick_size = self._decimal(
                    entry.get("priceIncrement", entry.get("tickSize", price_filter.get("tickSize", "0.01")))
                )
                # Current Stocks exchangeInfo calls this field `fractionable`.
                # Keep the earlier catalog aliases for captured fixtures and
                # backwards-compatible deployments.
                fractional = bool(entry.get(
                    "fractionable", entry.get("fractional", entry.get("fractionalTrading", False))
                ))
                raw_step = entry.get("quantityIncrement", entry.get("stepSize", lot_filter.get("stepSize")))
                if raw_step is None and fractional:
                    raise ValueError("fractional ticker is missing quantity increment")
                step_size = self._decimal(raw_step if raw_step is not None else "1")
                minimum_quantity = self._decimal(entry.get("minQty", entry.get("minQuantity", lot_filter.get("minQty", step_size))))
                maximum_quantity = self._decimal(entry.get("maxQty", lot_filter.get("maxQty", "Infinity")))
                minimum_notional = self._decimal(entry.get(
                    "minNotional", entry.get("minOrderValue", notional_filter.get("minNotional", "0"))
                ))
                self._fractional_supported[symbol] = fractional
                self._extended_supported[symbol] = entry.get("extendedSession", True) is True
                self._extended_fractional_supported[symbol] = entry.get("fractionableEh", fractional) is True
                self._max_notional[symbol] = self._decimal(entry.get("maxNotional", notional_filter.get("maxNotional", "Infinity")))
                if tick_size <= 0 or step_size <= 0 or minimum_quantity < 0 or maximum_quantity < minimum_quantity:
                    raise ValueError("invalid equity trading limits")
                rules.append(
                    TradingRule(
                        trading_pair=trading_pair,
                        min_order_size=minimum_quantity,
                        max_order_size=maximum_quantity,
                        min_price_increment=tick_size,
                        min_base_amount_increment=step_size,
                        min_notional_size=minimum_notional,
                        supports_limit_orders=True,
                        supports_market_orders=True,
                    )
                )
            except Exception:
                self.logger().exception(f"Error parsing Binance Stocks rule {entry}. Skipping.")
        return rules

    def _initialize_trading_pair_symbols_from_exchange_info(self, exchange_info: Dict[str, Any]):
        mapping = bidict()
        for entry in filter(utils.is_exchange_information_valid, self._symbols_from_exchange_info(exchange_info)):
            symbol = str(entry.get("symbol", entry.get("ticker", ""))).upper()
            if symbol:
                mapping[symbol] = combine_to_hb_trading_pair(symbol, self._quote_asset)
                self._trading_status[symbol] = str(entry.get("status", entry.get("tradingStatus", "TRADING"))).upper()
                self._tradability[symbol] = str(entry.get("tradability", "NONE")).upper()
        self._set_trading_pair_symbol_map(mapping)

    @staticmethod
    def _symbols_from_exchange_info(exchange_info: Any) -> List[Dict[str, Any]]:
        payload = utils.extract_payload(exchange_info)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            symbols = payload.get("symbols", payload.get("rows", []))
            return symbols if isinstance(symbols, list) else []
        return []

    async def _get_last_traded_price(self, trading_pair: str) -> float:
        prices = await self._orderbook_ds.get_last_traded_prices([trading_pair])
        return prices[trading_pair]

    @staticmethod
    def _decimal(value: Any) -> Decimal:
        if value in (None, ""):
            return Decimal("0")
        return Decimal(str(value))

    @staticmethod
    def _seconds(value: Any) -> float:
        if value in (None, ""):
            return 0.0
        numeric = float(value)
        return numeric / 1000 if numeric > 10_000_000_000 else numeric

    def _clock_time(self) -> float:
        value = self.current_timestamp
        return value if value > 0 and math.isfinite(value) else self._time_synchronizer.time()
