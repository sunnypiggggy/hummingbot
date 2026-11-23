"""Per-order 24H eligibility and executable REST quote evidence."""

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

from . import binance_stocks_constants as constants
from .binance_stocks_utils import extract_payload, is_exchange_information_valid


def number(raw, name, *, default=None):
    if raw is None:
        if default is not None:
            return default
        raise ValueError(f"Missing {name}")
    try:
        value = Decimal(str(raw))
    except InvalidOperation:
        raise ValueError(f"Invalid {name}") from None
    if not value.is_finite() or value <= 0:
        raise ValueError(f"Invalid {name}")
    return value


def timestamp_ms(value):
    return int(value.timestamp() * 1000)


def require_session(exchange, market, now_ms):
    phases = constants.RTH_OPEN_PHASES if market["session"] == "RTH" else constants.EXTENDED_OPEN_PHASES | {"OVERNIGHT"}
    if (market["session"] not in {"RTH", "24H"} or market["phase"] not in phases
            or not market["session_open_ms"] <= now_ms < market["session_close_ms"]):
        raise PermissionError("Waiting for the confirmed trading session")
    metadata = exchange.market_state_metadata
    if (metadata["conflict"] or metadata["phase"] != market["phase"]
            or metadata["source"] not in {"BINANCE", "XNYS"}
            or metadata["trading_date"] != market["trading_date"]
            or metadata["valid_until"] * 1000 <= now_ms):
        raise PermissionError("Market phase is unknown, expired, or in conflict")
    if market["phase"] == "OVERNIGHT" and (
        metadata["source"] != "BINANCE"
        or not market["session_open_ms"] <= metadata["event_timestamp"] * 1000 <= now_ms
    ):
        raise PermissionError("Waiting for a verified Binance overnight transition")


def require_quote(market, now_ms):
    quote_at = market["quote_at_ms"]
    if (quote_at < market["session_open_ms"]
            or not 0 <= now_ms - quote_at <= constants.QUOTE_STALE_SECONDS * 1000):
        raise PermissionError("REST quote is stale or may predate the active session")


def require_limit(market, side, quantity, price):
    if market["tradability"] not in {side, "BUY_SELL", "BOTH", "ALL"}:
        raise PermissionError(f"Exchange rules do not currently allow {side}")
    if not market["min_price"] <= price <= market["max_price"]:
        raise ValueError("Limit price is outside the current REST quote price band")
    if price % market["tick_size"] or price % Decimal("0.01"):
        raise ValueError("Limit price violates tick size or two-decimal precision")
    if not market["min_qty"] <= quantity or quantity % market["step_size"]:
        raise ValueError("Quantity violates minimum quantity or step size")
    if market["max_qty"] is not None and quantity > market["max_qty"]:
        raise ValueError("Quantity exceeds maximum")
    if quantity != quantity.to_integral_value() and (
        not market["fractional"] or market["phase"] != "MARKET_OPEN" and not market["fractional_extended"]
    ):
        raise ValueError("Fractional quantities are unavailable in this session")
    principal = quantity * price
    if principal < market["min_notional"] or (
        market["max_notional"] is not None and principal > market["max_notional"]
    ):
        raise ValueError("Order notional violates exchange limits")


async def session_market(exchange, symbol, session, *, for_preview=False):
    from stocks_runtime.market_calendar import xnys_market_state

    symbol = str(symbol).upper()
    now_ms = exchange._session_now_ms
    window = xnys_market_state(datetime.fromtimestamp(now_ms() / 1000, tz=timezone.utc), session=session)
    result = dict(
        symbol=symbol, session=session, eligible=False, reason="", phase=window.phase,
        trading_date=window.trading_date, session_open_ms=timestamp_ms(window.session_open),
        session_close_ms=timestamp_ms(window.session_close), day_close_ms=timestamp_ms(window.day_close),
        phase_source=exchange.market_state_metadata["source"], bid=None, ask=None, quote_at_ms=None,
        quote_source=None, received_at_ms=None, tick_size=None, step_size=None, min_qty=None,
        max_qty=None, min_notional=None, max_notional=None, min_price=None, max_price=None,
        overnight_supported=None,
    )
    try:
        response = await exchange._api_get(path_url=constants.EXCHANGE_INFO_PATH_URL, params={"symbol": symbol})
        entries = [r for r in exchange._symbols_from_exchange_info(response) if r.get("symbol") == symbol]
        if len(entries) != 1 or not is_exchange_information_valid(entries[0]):
            raise ValueError("Missing or inactive direct equity trading rules")
        rule = entries[0]
        if rule.get("overnightSupported") is False or rule.get("extendedSession") is False:
            result["overnight_supported"] = False
        elif rule.get("overnightSupported") is True and rule.get("extendedSession") is True:
            result["overnight_supported"] = True
        if session == "24H" and result["overnight_supported"] is not True:
            raise PermissionError("24H trading is not confirmed for this symbol")
        reference_only = False
        try:
            require_session(exchange, result, now_ms())
        except PermissionError as exc:
            if not for_preview:
                raise
            reference_only = True
            result["reason"] = str(exc)
        status = str(rule.get("tradingStatus", rule.get("status", "TRADING"))).upper()
        active = {"TRADING", "ACTIVE", "NORMAL", "TRADING_RESUMED"}
        if status not in active or exchange._trading_status.get(symbol) not in active:
            raise PermissionError("Trading status is unknown or suspended")
        tradability = str(rule.get("tradability", "NONE")).upper()
        ws_direction = exchange._tradability.get(symbol, "NONE")
        both = {"BUY_SELL", "BOTH", "ALL"}
        allowed = [s for s in ("BUY", "SELL") if tradability in both | {s} and ws_direction in both | {s}]
        if not allowed:
            raise PermissionError("Tradability is unknown or suspended")
        down, up = number(rule.get("multiplierDown"), "multiplierDown"), number(rule.get("multiplierUp"), "multiplierUp")
        if not down <= 1 <= up:
            raise ValueError("Invalid price band multipliers")
        step = number(rule.get("stepSize", rule.get("quantityIncrement")), "stepSize")
        result.update(
            tradability="BUY_SELL" if len(allowed) == 2 else allowed[0],
            fractional=rule.get("fractionable") is True, fractional_extended=rule.get("fractionableEh") is True,
            step_size=step, tick_size=number(rule.get("tickSize", rule.get("priceIncrement")), "tickSize",
                                             default=Decimal("0.01")),
            min_qty=number(rule.get("minQty"), "minQty", default=step),
            max_qty=number(rule["maxQty"], "maxQty") if rule.get("maxQty") is not None else None,
            min_notional=number(rule.get("minNotional"), "minNotional"),
            max_notional=number(rule["maxNotional"], "maxNotional") if rule.get("maxNotional") is not None else None,
            multiplier_down=down, multiplier_up=up,
        )
        started = now_ms()
        quote = extract_payload(await exchange._api_get(path_url=constants.QUOTE_PATH_URL, params={"symbol": symbol}))
        received = now_ms()
        if not isinstance(quote, dict) or quote.get("symbol", quote.get("s")) != symbol:
            raise ValueError("REST quote is missing or belongs to another symbol")
        bid = number(quote.get("bidPrice", quote.get("bp")), "bid")
        ask = number(quote.get("askPrice", quote.get("ap")), "ask")
        if bid > ask or ask * down > bid * up:
            raise ValueError("Crossed quote or empty price band")
        for field, alias in (("bidSize", "bs"), ("askSize", "as")):
            if field in quote or alias in quote:
                number(quote.get(field, quote.get(alias)), field)
        # Binance REST caches its latest BBO for up to five seconds. When
        # origin time is absent the request start bounds its age conservatively.
        origin = quote.get("T")
        quote_at = int(number(origin, "quote timestamp")) if origin is not None else started - 5000
        if for_preview:
            try:
                require_session(exchange, result, received)
                require_quote({**result, "quote_at_ms": quote_at}, received)
            except PermissionError as exc:
                reference_only = True
                result["reason"] = str(exc)
            if reference_only:
                if 0 <= received - quote_at <= constants.QUOTE_STALE_SECONDS * 1000:
                    result.update(reference_ask=ask, reference_quote_at_ms=quote_at)
                return result
        result.update(bid=bid, ask=ask, quote_at_ms=quote_at, received_at_ms=received,
                      quote_source="BINANCE_REST_BBO", min_price=ask * down, max_price=bid * up)
        require_session(exchange, result, received)
        require_quote(result, received)
        result["eligible"] = True
    except (ValueError, PermissionError, IOError, TimeoutError, InvalidOperation) as exc:
        result["reason"] = str(exc) if isinstance(exc, (ValueError, PermissionError)) else "Market data unavailable"
    return result
