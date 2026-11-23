"""Read models and server-side sizing for the Telegram stock desk."""
from decimal import Decimal, ROUND_DOWN

from stocks_runtime.executor_config import equity_fee_reserve
from stocks_runtime.policy import SAFE_TICKER
from stocks_runtime.session_orders import (
    OFFSETS, common_increment, order_price, order_quantity, principal_for,
)


CENT = Decimal(".01")
ZERO = Decimal(0)
CATALOG = {
    "AAPL": "苹果", "QQQ": "纳斯达克 100 ETF", "SPY": "标普 500 ETF", "TSLA": "特斯拉",
    "NVDA": "英伟达", "MU": "美光科技", "SKHY": "SK 海力士美国存托股", "AMD": "超威半导体",
    "MSFT": "微软", "GOOGL": "Alphabet A", "AVGO": "博通", "META": "Meta",
    "SNDK": "闪迪", "ANT": "Anthropic",
}
ANALYST = {
    "MU": ("强烈买入", "1631.56", "TradingView / FactSet",
           "https://www.tradingview.com/symbols/NASDAQ-MU/forecast-price-target/"),
    "SKHY": ("强烈买入", "268.50", "TipRanks", "https://www.tipranks.com/stocks/skhy/forecast"),
    "SNDK": ("强烈买入", "270.46", "TradingView / FactSet",
             "https://www.tradingview.com/symbols/NASDAQ-SNDK/forecast-price-target/"),
}


def decimal(value):
    return Decimal(str(value if value is not None else 0))


def truncated(value, step=CENT):
    return (value / step).to_integral_value(rounding=ROUND_DOWN) * step


def identity(symbol):
    display_symbol = "SKHY" if symbol == "SKHYV" else symbol
    listing = ("AMEX:" if display_symbol == "SPY" else "NASDAQ:") + display_symbol
    response = {"symbol": symbol, "name": CATALOG.get(display_symbol, symbol),
                "kind": "ETF" if display_symbol in {"QQQ", "SPY"} else "STOCK",
                "tradingview_symbol": listing if display_symbol in CATALOG and display_symbol != "ANT" else None}
    if display_symbol in ANALYST:
        rating, target, source, url = ANALYST[display_symbol]
        response["analyst"] = {
            "rating": rating, "target": target, "currency": "USD", "source": source, "url": url,
            "as_of": "2026-11-22", "months": 12,
        }
    return response


def funding(snapshot):
    if not snapshot or snapshot["usdc_available"] is None:
        return None
    return decimal(snapshot["usdc_available"])


def spendable(snapshot, usage):
    free = funding(snapshot)
    reserved = decimal(usage["pending_buy_principal"]) + decimal(usage["fee_reserve"])
    return (max(ZERO, free - reserved) if free is not None else None), reserved


def summarize_position(wallet, lots, inventory_known):
    symbol = wallet["symbol"]
    owned = [lot for lot in lots if lot["symbol"] == symbol]
    managed = sum((decimal(lot["total_base"]) for lot in owned), ZERO)
    manual = sum((decimal(lot["available_base"]) for lot in owned if lot["owner_id"] == "unassigned"), ZERO)
    strategy = sum((decimal(lot["total_base"]) for lot in owned if lot["owner_id"].startswith(":round:")), ZERO)
    known_cost = sum((decimal(lot["cost_quote"]) for lot in owned), ZERO)
    cost = (known_cost / managed if inventory_known and managed > 0 and managed == decimal(wallet["total"])
            and all(decimal(lot["cost_quote"]) > 0 for lot in owned) else None)
    return {
        **identity(symbol), **wallet, "wallet_symbol": wallet["asset"],
        "manual_sellable": min(manual, wallet["available"]) if inventory_known else None,
        "strategy_held": strategy if inventory_known else None, "average_cost": cost,
    }


async def portfolio(state, seconds, *, include_history=True):
    account = getattr(state, "stocks_live_account", None)
    snapshot = account.current if account else None
    policy, ledger = state.stocks_policy, state.stocks_ledger
    usage = await ledger.capital_usage(policy.prices)
    spend, reserved = spendable(snapshot, usage)
    inventory_known = bool(policy.history and policy.history.ready and not policy.history.external_latched)
    lots = await ledger.managed_position_rows() if snapshot else []
    active = {row["symbol"] for row in await ledger.whitelist_rows() if row["enabled"]}
    info = state.stocks_market_info
    items = info if isinstance(info, list) else next(
        (info[key] for key in ("symbols", "data", "items", "rows") if isinstance(info.get(key), list)), []
    ) if isinstance(info, dict) else []
    by_symbol = {row.get("symbol"): row for row in items if isinstance(row, dict)}
    catalog = [
        dict(identity(symbol), buyable=symbol in active and symbol in policy.symbols,
             overnight_supported=(by_symbol[symbol].get("overnightSupported") is True
                                  and by_symbol[symbol].get("extendedSession") is True)
             if symbol in by_symbol else None)
        for symbol in CATALOG if symbol in policy.symbols
    ]
    valuation = await account.performance(seconds, include_history=include_history) if account else {}
    return {
        **valuation, "status": "fresh" if snapshot else "unavailable",
        "cash_available": spend, "cash_wallet_available": funding(snapshot), "cash_reserved": reserved,
        "observed_at_ms": snapshot["observed_at_ms"] if snapshot else None,
        "positions": [summarize_position(wallet, lots, inventory_known) for wallet in snapshot["items"]] if snapshot else None,
        "catalog": catalog, "market_phase": getattr(state.stocks_connector, "market_phase", "UNKNOWN"),
    }


async def ticket(state, symbol, session, kind, side, offset):
    if (not SAFE_TICKER.fullmatch(symbol) or session not in {"RTH", "24H"} or kind not in {"MARKET", "LIMIT"}
            or side not in {"BUY", "SELL"} or offset not in OFFSETS or kind == "MARKET" and (session != "RTH" or offset)):
        raise ValueError("预设、时段或订单类型无效")
    ledger, policy = state.stocks_ledger, state.stocks_policy
    account = getattr(state, "stocks_live_account", None)
    snapshot = account.current if account else None
    market = await state.stocks_session_orders.snapshot(symbol, session)
    usage = await ledger.capital_usage(policy.prices)
    cash, _ = spendable(snapshot, usage)
    entry = await ledger.whitelist_entry(symbol)
    limits = await ledger.active_limits()
    wallet = next((row for row in snapshot["items"] if row["symbol"] == symbol), None) if snapshot else None
    inventory_known = bool(snapshot and policy.history and policy.history.ready and not policy.history.external_latched)
    sellable = (min(wallet["available"], await ledger.managed_available("unassigned", symbol))
                if wallet and inventory_known else ZERO if inventory_known else None)
    symbol_cap = min(limits.max_symbol_exposure, decimal(entry["max_position_notional"])) if entry else ZERO
    principal_cap = max(ZERO, min(
        limits.max_order_notional, symbol_cap - decimal(usage["by_symbol"].get(symbol)),
        limits.max_managed_exposure - decimal(usage["principal_and_mtm"]),
    ))
    equity_room = max(ZERO, decimal(usage["quote_total"]) - decimal(usage["principal_and_mtm"]) - decimal(usage["fee_reserve"]))
    maximum = (max(ZERO, truncated(min(cash, equity_room, principal_cap + equity_fee_reserve(principal_cap))))
               if cash is not None and principal_cap > 0 else ZERO)

    if symbol not in policy.symbols:
        blocked = "币安当前未提供此股票的可交易规则"
    elif session == "24H" and market.get("overnight_supported") is not True:
        blocked = "此标的的 24 小时资格未核实"
    elif market.get("eligible") and market.get("tradability", "BUY_SELL") not in {side, "BUY_SELL", "ALL", "BOTH"}:
        blocked = "币安当前不接受此方向的委托"
    elif side == "BUY" and (not entry or not entry["enabled"] or symbol not in CATALOG):
        blocked = "此标的未开放买入"
    elif side == "BUY" and (cash is None or not policy.new_risk_ready()):
        blocked = "等待资金钱包与成交对账"
    elif side == "SELL" and sellable is None:
        blocked = "等待核实可卖股数"
    else:
        blocked = None

    request = {"symbol": symbol, "session": session, "side": side, "offset_pct": offset}
    price = order_price(request, market)[1] if market.get("eligible") else None
    options = []
    fractions = (("25%", 25), ("50%", 50), ("75%", 75), ("MAX", 100))
    if side == "BUY":
        choices = [
            (key, truncated((cash or ZERO) * percent / 100) if key != "MAX" else maximum)
            for key, percent in fractions
        ] + [(str(amount), Decimal(amount)) for amount in (50, 100, 200, 300)]
    else:
        step = market.get("step_size") or getattr(
            getattr(state.stocks_connector, "trading_rules", {}).get(f"{symbol}-USDC"), "min_base_amount_increment", None
        )
        if step is not None:
            step = decimal(step)
            if not market.get("fractional") and market.get("fractional") is not None:
                step = common_increment(step, Decimal(1))
        if not step or step <= 0:
            blocked = blocked or "等待核实股票交易步长"
        choices = [(key, truncated((sellable or ZERO) * percent / 100, step) if step else ZERO)
                   for key, percent in fractions]

    for key, amount in choices:
        issue, shares, principal, fee = blocked, None, None, None
        base = cash if side == "BUY" else sellable
        if side == "BUY" and (amount < Decimal(".36") or amount > maximum):
            issue = issue or "超过含费可用预算或当前限额"
        if side == "SELL" and amount <= 0:
            issue = issue or "没有符合交易步长的可卖股数"
        if not issue:
            draft = dict(request, **{"quote_budget" if side == "BUY" else "shares": str(amount)})
            if side == "BUY":
                principal = truncated(principal_for(amount))
                fee = equity_fee_reserve(principal)
            else:
                shares = amount
            if price is not None:
                try:
                    shares = order_quantity(draft, market, price)
                    principal = price * shares
                    fee = equity_fee_reserve(principal)
                except ValueError as exc:
                    issue = str(exc)
        options.append(dict(key=key, label={"BUY": "最大可买", "SELL": "全部可卖"}[side] if key == "MAX" else key,
                            amount=amount, fee=fee, principal=principal, shares=shares,
                            market_principal=principal_for(amount) if side == "BUY" and not issue else None,
                            remaining=max(ZERO, base - amount) if base is not None else None,
                            enabled=issue is None, reason=issue))
    return {
        **{key: market.get(key) for key in ("eligible", "phase", "trading_date", "quote_at_ms")},
        "symbol": symbol, "session": session, "kind": kind, "side": side, "offset": offset,
        "reason": blocked or market.get("reason"),
        "eligible_at_ms": market.get("received_at_ms") if market.get("eligible") else (
            market.get("next_open_ms") or market.get("session_open_ms")
        ),
        "bid": market.get("bid") if market.get("eligible") else None,
        "ask": market.get("ask") if market.get("eligible") else None,
        "indicative_price": price, "cash_available": cash, "sellable": sellable, "options": options,
    }
