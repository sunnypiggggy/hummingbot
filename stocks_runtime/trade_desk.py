"""Read models and server-side sizing for the Telegram stock desk."""
from collections import Counter
from decimal import Decimal, ROUND_DOWN

from stocks_runtime.account_costs import account_quote_symbol
from stocks_runtime.executor_config import equity_fee_reserve
from stocks_runtime.ledger import LedgerUnavailable
from stocks_runtime.live_account import position_mark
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
           "https://www.tradingview.com/symbols/NASDAQ-MU/forecast-price-target/", 56, 48, "1150", "3000"),
    "SKHY": ("强烈买入", "268.50", "TipRanks", "https://www.tipranks.com/stocks/skhy/forecast",
             8, 8, "200", "400"),
    "SNDK": ("强烈买入", "270.46", "TradingView / FactSet",
             "https://www.tradingview.com/symbols/NASDAQ-SNDK/forecast-price-target/", 34, 20, "163", "450"),
}


def decimal(value):
    return Decimal(str(value if value is not None else 0))


def truncated(value, step=CENT):
    return (value / step).to_integral_value(rounding=ROUND_DOWN) * step


def identity(symbol):
    display_symbol = account_quote_symbol(symbol)
    listing = ("AMEX:" if display_symbol == "SPY" else "NASDAQ:") + display_symbol
    response = {"symbol": symbol, "name": CATALOG.get(display_symbol, symbol),
                "kind": "ETF" if display_symbol in {"QQQ", "SPY"} else "STOCK",
                "tradingview_symbol": listing if display_symbol in CATALOG and display_symbol != "ANT" else None}
    if display_symbol in ANALYST:
        rating, target, source, url, coverage, target_coverage, low, high = ANALYST[display_symbol]
        response["analyst"] = {
            "rating": rating, "target": target, "currency": "USD", "source": source, "url": url,
            "as_of": "2026-11-22", "months": 12, "coverage": coverage,
            "target_coverage": target_coverage, "low": low, "high": high,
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


def summarize_position(wallet, lots, inventory_known, manual_sellable=None, *, mark=None, basis=None,
                       inventory_symbol=None):
    symbol = wallet["symbol"]
    owned = [lot for lot in lots if lot["symbol"] in {symbol, inventory_symbol}]
    shares = decimal(wallet["total"])
    strategy = sum((decimal(lot["total_base"]) for lot in owned if lot["owner_id"].startswith(":round:")), ZERO)
    if basis is not None and (basis.shares <= 0 or basis.shares + basis.unverified_shares != shares):
        basis = None
    known_cost = basis.total_cost if basis is not None else None
    cost = known_cost / basis.shares if basis is not None else None
    mark_price, mark_at_ms = mark if mark is not None else (None, None)
    market_value = mark_price * shares if mark_price is not None else None
    pnl = mark_price * basis.shares - known_cost if mark_price is not None and basis is not None else None
    return {
        **identity(symbol), **wallet, "wallet_symbol": wallet["asset"],
        "manual_sellable": manual_sellable,
        "strategy_held": strategy if inventory_known else None, "average_cost": cost,
        "mark_price": mark_price, "mark_at_ms": mark_at_ms, "mark_kind": "BID" if mark is not None else None,
        "mark_symbol": account_quote_symbol(symbol) if mark is not None else None,
        "cost_total": known_cost,
        "cost_source": "BINANCE_FILLS" if basis is not None else None,
        "cost_at_ms": basis.observed_through_ms if basis is not None else None,
        "cost_buy_fees": basis.purchase_fees if basis is not None else None,
        "cost_basis_shares": basis.shares if basis is not None else None,
        "cost_unverified_shares": basis.unverified_shares if basis is not None else None,
        "market_value": market_value, "unrealized_pnl": pnl,
        "unrealized_pnl_pct": pnl / known_cost * 100 if pnl is not None else None,
    }


async def portfolio(state, seconds, *, include_history=True):
    account = getattr(state, "stocks_live_account", None)
    connector = getattr(state, "stocks_connector", None)
    snapshot = account.current if account else None
    policy, ledger = state.stocks_policy, state.stocks_ledger
    usage = await ledger.capital_usage({}, value_positions=False)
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
    valuation_marks = account.equity_marks(snapshot) if account else None
    valuation = await account.performance(seconds, include_history=include_history, snapshot=snapshot) if account else {}
    positions = None
    if snapshot:
        costs = getattr(state, "stocks_account_costs", None)
        account_costs = await costs.current(snapshot) if costs is not None else {}
        funded_wallets = [row for row in snapshot["items"] if decimal(row["total"]) > ZERO]
        funded_listings = Counter(account_quote_symbol(row["symbol"]) for row in funded_wallets)
        positions = []
        for wallet in funded_wallets:
            symbol = wallet["symbol"]
            ticker = account_quote_symbol(symbol)
            trade_symbol = ticker if policy.mode == "LIVE" else symbol
            listed = trade_symbol in policy.symbols
            ambiguous = policy.mode == "LIVE" and funded_listings[ticker] > 1
            can_query = inventory_known and listed and not ambiguous
            available = await ledger.wallet_sell_capacity(trade_symbol) if can_query else None
            position = summarize_position(
                wallet, lots, inventory_known, available,
                mark=valuation_marks.get(ticker) if valuation_marks is not None else position_mark(connector, ticker),
                basis=account_costs.get(symbol),
                inventory_symbol=trade_symbol if listed and not ambiguous else None)
            position["trade_symbol"] = trade_symbol if listed else None
            if not listed:
                position["sell_block_reason"] = "币安当前未提供此股票的交易规则"
            elif ambiguous:
                position["sell_block_reason"] = "资金钱包存在同一证券的多条持仓，可卖股数待核实"
            positions.append(position)
    return {
        **valuation, "status": "fresh" if snapshot else "unavailable",
        "equity_status": valuation.get("status", "unavailable"),
        "equity_at_ms": valuation.get("observed_at_ms"),
        "cash_wallet_total": snapshot["usdc_total"] if snapshot else None,
        "cash_available": spend, "cash_wallet_available": funding(snapshot), "cash_reserved": reserved,
        "observed_at_ms": snapshot["observed_at_ms"] if snapshot else None,
        "positions": positions,
        "catalog": catalog, "market_phase": getattr(connector, "market_phase", "UNKNOWN"),
    }


async def ticket(state, symbol, session, kind, side, offset):
    if (not SAFE_TICKER.fullmatch(symbol) or session not in {"RTH", "24H"} or kind not in {"MARKET", "LIMIT"}
            or side not in {"BUY", "SELL"} or offset not in OFFSETS or kind == "MARKET" and (session != "RTH" or offset)):
        raise ValueError("预设、时段或订单类型无效")
    ledger, policy = state.stocks_ledger, state.stocks_policy
    account = getattr(state, "stocks_live_account", None)
    snapshot = account.current if account else None
    market = await state.stocks_session_orders.snapshot(symbol, session)
    valuation_error = None
    try:
        usage = await ledger.capital_usage(policy.prices, value_positions=side == "BUY")
    except LedgerUnavailable as exc:
        valuation_error = str(exc)
        usage = await ledger.capital_usage({}, value_positions=False)
    cash, _ = spendable(snapshot, usage)
    entry = await ledger.whitelist_entry(symbol)
    limits = await ledger.active_limits()
    wallet_sell = side == "SELL" and policy.mode == "LIVE"
    sellable = None
    if side == "SELL" and symbol in policy.symbols:
        if wallet_sell:
            if policy.live_authorized and policy.new_risk_ready():
                sellable = await ledger.wallet_sell_capacity(symbol)
        elif snapshot and policy.history and policy.history.ready and not policy.history.external_latched:
            wallet = next((row for row in snapshot["items"] if row["symbol"] == symbol), None)
            sellable = min(wallet["available"], await ledger.managed_available("unassigned", symbol)) if wallet else ZERO
    maximum = ZERO
    if side == "BUY" and valuation_error is None and usage["quote_total"] is not None:
        symbol_cap = min(limits.max_symbol_exposure, decimal(entry["max_position_notional"])) if entry else ZERO
        principal_cap = max(ZERO, min(
            limits.max_order_notional, symbol_cap - decimal(usage["by_symbol"].get(symbol)),
            limits.max_managed_exposure - decimal(usage["principal_and_mtm"]),
        ))
        equity_room = max(ZERO, usage["quote_total"] - usage["principal_and_mtm"] - usage["fee_reserve"])
        if cash is not None and principal_cap > 0:
            maximum = max(ZERO, truncated(min(cash, equity_room, principal_cap + equity_fee_reserve(principal_cap))))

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
    elif side == "BUY" and (valuation_error is not None or usage["quote_total"] is None):
        blocked = valuation_error or "等待核实账户权益"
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
        "indicative_price": price, "cash_available": cash, "sellable": sellable,
        "wallet_sell": wallet_sell, "options": options,
    }
