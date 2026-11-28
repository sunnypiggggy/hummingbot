"""A single confirmed stock round, backed by durable DAY child orders."""

import asyncio
import hashlib
import json
import logging
import time
from datetime import date
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from stocks_runtime.auth import auth_user
from stocks_runtime.executor_config import equity_fee_reserve, session_round_owner
from stocks_runtime.ledger import LedgerConflict, LedgerLimitExceeded, LedgerUnavailable
from hummingbot.connector.exchange.binance_stocks.binance_stocks_constants import QUOTE_STALE_SECONDS
from stocks_runtime.session_orders import (
    MAINTENANCE_REASON, WaitingForFractionalSession, amount_text, common_increment, order_quantity,
)

log = logging.getLogger(__name__)
router = APIRouter(prefix="/stocks/session-rounds", dependencies=[Depends(auth_user)])
ZERO = Decimal(0)
CENT = Decimal(".01")
TERMINAL = {"FILLED", "CANCELED", "EXPIRED", "REJECTED"}
BUY_ACCESS_WAIT = "等待账户权限、资金钱包及成交对账"
PARALLEL_LIMITS = "PARALLEL_LIMITS"
AFTER_BUYS = "AFTER_BUYS"
ON_TOUCH = "ON_TOUCH"


def dispatch_mode(terms):
    return terms.get("_buy_dispatch_override") or terms.get("buy_dispatch", "ON_TRIGGER")


def take_profit_timing(terms, progress):
    return progress.get("take_profit_timing_override") or terms.get("take_profit_timing", ON_TOUCH)


class RoundTerms(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")
    symbol: str = Field(pattern=r"^[A-Z0-9][A-Z0-9.\-]{0,14}$")
    session: Literal["RTH", "24H"] = "24H"
    first_drop: Literal[1, 2, 3, 5]
    first_amount: Literal[50, 100, 200, 300]
    spacing: Literal[1, 2, 3, 5]
    adds: Literal[0, 1, 2, 3]
    add_amount: Literal[50, 100, 200, 300]
    take_mode: Literal["NET", "PERCENT"]
    take_value: int
    buy_dispatch: Literal["ON_TRIGGER", "PARALLEL_LIMITS"] = "ON_TRIGGER"
    take_profit_timing: Literal["ON_TOUCH", "AFTER_BUYS"] = ON_TOUCH

    @model_validator(mode="after")
    def valid_target(self):
        values = (5, 10, 20, 50) if self.take_mode == "NET" else (1, 2, 3, 5)
        if self.take_value not in values:
            raise ValueError("无效的单轮止盈目标")
        return self

    def persisted(self):
        # Preserve the exact persisted terms of intents created before either option existed.
        omitted = set()
        if self.buy_dispatch == "ON_TRIGGER":
            omitted.add("buy_dispatch")
        if self.take_profit_timing == ON_TOUCH:
            omitted.add("take_profit_timing")
        return self.model_dump(exclude=omitted)


def initial_progress():
    return {
        "state": "WAITING_ANCHOR",
        "reason": "已确认，等待可交易盘口",
        "anchor": None,
        "confirmed_at_ms": time.time_ns() // 1_000_000,
        "levels": [],
        "children": [],
        "stop_buys": False,
        "buy_paused": False,
        "exiting": False,
        "force_close": False,
        "qty": "0",
        "buy_cost": "0",
        "sale_net": "0",
        "target_price": None,
    }


def decimal(value):
    value = Decimal(str(value))
    if not value.is_finite() or value < 0:
        raise ValueError("Invalid stock round evidence")
    return value


def aligned(price, tick, rounding):
    return (price / tick).to_integral_value(rounding=rounding) * tick


def additional_fee(gross, prior_gross=ZERO, paid=ZERO):
    """Estimate the fee for the unfilled shares on this particular DAY order."""
    return max(ZERO, equity_fee_reserve(prior_gross + gross) - paid) if gross else ZERO


def estimated_exit(qty, price, buy_cost, sale_net=ZERO, *, order=None):
    if qty <= 0 or price is None:
        return None
    shares = qty
    prior_gross = prior_fee = ZERO
    if order is not None:
        shares = decimal(order.get("quantity") or order["size"]) - decimal(order["cumulative_base"])
        if not ZERO < shares <= qty:
            return None
        prior_gross = decimal(order["cumulative_quote"])
        prior_fee = decimal(order["cumulative_fee"])
    gross = shares * price
    fee = additional_fee(gross, prior_gross, prior_fee)
    net = gross - fee
    return dict(price=amount_text(price), shares=amount_text(shares), gross=amount_text(gross),
                fee=amount_text(fee), net=amount_text(net),
                round_profit=amount_text(sale_net + net - buy_cost) if shares == qty else None,
                basis="ORDER_LIMIT" if order is not None else "TARGET")


def price_target(terms, bought, spent, qty, proceeds, tick, active_sell=None):
    if qty <= 0:
        return None
    if terms["take_mode"] == "PERCENT":
        return aligned(spent / bought * (1 + Decimal(terms["take_value"]) / 100), tick, ROUND_CEILING)
    required = spent - proceeds + terms["take_value"]
    prior_gross = decimal(active_sell["cumulative_quote"]) if active_sell else ZERO
    prior_fee = decimal(active_sell["cumulative_fee"]) if active_sell else ZERO
    low, high = 1, max(1, int((required + CENT) / (qty * tick)) + 1)

    def enough(n):
        gross = qty * n * tick
        return gross - additional_fee(gross, prior_gross, prior_fee) >= required

    while not enough(high):
        high *= 2
    while low < high:
        middle = (low + high) // 2
        if enough(middle):
            high = middle
        else:
            low = middle + 1
    return tick * low


def indicative_levels(terms, anchor, tick):
    levels = []
    for index in range(terms["adds"] + 1):
        rate = Decimal(100 - terms["first_drop"] - index * terms["spacing"]) / 100
        price = aligned(anchor * rate, tick, ROUND_DOWN)
        amount = terms["add_amount"] if index else terms["first_amount"]
        levels.append({"price": format(price, ".2f"), "budget": str(amount)})
    return levels


def projected_purchase(order, remaining_budget, rules, price):
    if order and order.get("quantity"):
        quantity = max(ZERO, decimal(order["quantity"]) - decimal(order["cumulative_base"]))
        gross = quantity * price
        fee = additional_fee(gross, decimal(order["cumulative_quote"]), decimal(order["cumulative_fee"]))
    else:
        if order and decimal(order["cumulative_base"]):
            raise ValueError("Original partial order quantity is not yet verified")
        quantity = order_quantity({"side": "BUY", "quote_budget": str(remaining_budget)}, rules, price)
        gross = quantity * price
        fee = additional_fee(gross)
    return quantity, gross + fee


def take_profit_order_view(progress, active):
    verified = bool(active and active.get("exchange_order_id")
                    and active["state"] in {"OPEN", "PARTIALLY_FILLED"}
                    and progress["state"] != "RECONCILING")
    if progress["state"] == "COMPLETED":
        state = "COMPLETED"
    elif progress["state"] == "RECONCILING" or active and (
        active["state"] == "CANCEL_PENDING" or progress.get("take_profit_paused") and not progress.get("force_close")
    ):
        state = "PENDING_RECONCILIATION"
    elif verified:
        state = active["state"]
    elif progress.get("take_profit_paused") and not progress.get("force_close"):
        state = "PAUSED"
    else:
        state = "WAITING"
    return dict(
        id=active.get("id") if active else None,
        state=state,
        limit_price=active["price"] if verified else None,
        filled_qty=active["cumulative_base"] if verified else None,
        remaining_qty=amount_text(decimal(active.get("quantity") or active["size"])
                                  - decimal(active["cumulative_base"]))
        if verified and (active.get("quantity") or active.get("size")) else None,
        unsellable_qty=progress.get("take_profit_unsellable_qty"),
        reason=progress.get("reason"),
    )


def projection(terms, progress, book=None, *, preview=False):
    """Display actual broker fills and hypothetical future fills without touching the ledger."""
    book = book or {}
    reconciling = progress.get("state") == "RECONCILING"
    finished = progress.get("state") == "COMPLETED"
    force_close = bool(progress.get("force_close"))
    stamp = book.get("quote_at_ms")
    now = time.time_ns() // 1_000_000
    usable = bool(not finished and not reconciling and book.get("eligible")
                  and book.get("bid") is not None and book.get("ask") is not None
                  and decimal(book["ask"]) >= decimal(book["bid"]) > 0 and stamp is not None
                  and 0 <= now - stamp <= QUOTE_STALE_SECONDS * 1000 and now < (book.get("session_close_ms") or 0))
    rules = {**progress.get("projection_rules", {}), **{k: v for k, v in book.items() if v is not None}}
    reference = book.get("reference_ask") if preview and not usable else None
    reference_at = book.get("reference_quote_at_ms") if reference is not None else None
    if reference is not None and terms["session"] == "RTH":
        rules["phase"] = "MARKET_OPEN"
    tick = common_increment(decimal(rules["tick_size"]), CENT) if rules.get("tick_size") else None
    children = progress.get("children", [])
    sells = [c for c in children if c["side"] == "SELL"]
    live_sell = next((c for c in reversed(sells) if c["state"] not in TERMINAL), None)
    displayed_sell = live_sell
    if force_close and live_sell and (not live_sell.get("force_close") or not live_sell.get("exchange_order_id")):
        displayed_sell = None
    sold = sum((decimal(c["cumulative_base"]) for c in sells), ZERO)
    sell_fees = sum((decimal(c["cumulative_fee"]) for c in sells), ZERO)
    net = sum((decimal(c["cumulative_quote"]) for c in sells), ZERO) - sell_fees
    buying = not (finished or reconciling or progress.get("exiting") or progress.get("stop_buys"))
    has_anchor = progress.get("anchor") is not None
    buy_permission = book.get("tradability") in {"BUY", "BUY_SELL", "BOTH", "ALL"}
    sell_permission = book.get("tradability") in {"SELL", "BUY_SELL", "BOTH", "ALL"}
    levels = progress.get("levels", [])
    preview_ask = book.get("ask") if preview and usable else reference
    if preview_ask and buy_permission and tick:
        levels = indicative_levels(terms, decimal(preview_ask), tick)
    if not levels:
        levels = [{"price": None, "budget": terms["add_amount"] if i else terms["first_amount"]}
                  for i in range(terms["adds"] + 1)]
    rows, next_buy = [], None
    bought = spent = buy_fees = scenario_qty = scenario_cost = ZERO
    can_estimate = bool(tick and rules.get("step_size") and rules.get("min_qty") is not None
                        and rules.get("min_notional") is not None)
    break_terms = dict(terms, take_mode="NET", take_value=0)
    def exits(qty, cost, remaining, proceeds=ZERO, active=None):
        if not qty or remaining <= 0 or tick is None or reconciling:
            return None, None
        return tuple(amount_text(price_target(t, qty, cost, remaining, proceeds, tick, active))
                     for t in (break_terms, terms))

    for index, level in enumerate(levels):
        attempts = [c for c in children if c["side"] == "BUY" and c.get("level") == index]
        filled = sum((decimal(c["cumulative_base"]) for c in attempts), ZERO)
        fees = sum((decimal(c["cumulative_fee"]) for c in attempts), ZERO)
        cost = sum((decimal(c["cumulative_quote"]) for c in attempts), fees)
        bought += filled
        spent += cost
        buy_fees += fees
        scenario_qty += filled
        scenario_cost += cost
        active = next((c for c in reversed(attempts) if c["state"] not in TERMINAL), None)
        budget = decimal(level["budget"])
        left = max(ZERO, budget-cost).quantize(CENT, rounding=ROUND_DOWN)
        complete = any(c["state"] == "FILLED" for c in attempts)
        minimum = rules.get("min_notional")
        exhausted = filled and minimum is not None and left - equity_fee_reserve(left) < decimal(minimum)
        pending = buying and not complete and not exhausted
        status = ("FILLED" if complete else "PARTIAL" if filled else "OPEN" if active else
                  "SKIPPED" if not buying and not reconciling else "WAITING")
        price = level["price"]
        if not preview and has_anchor and pending and not active and next_buy is None:
            next_buy = {"index": index, "price": price, "budget": amount_text(left)}
        basis = "ACTUAL" if filled else "NONE"
        break_even, target = exits(bought, spent, bought) if filled else (None, None)
        if pending and price is not None and can_estimate:
            try:
                projected_qty, projected_cost = projected_purchase(active, left, rules, decimal(price))
                scenario_qty += projected_qty
                scenario_cost += projected_cost
                if not filled:
                    basis = "ESTIMATE"
                    break_even, target = exits(scenario_qty, scenario_cost, scenario_qty)
            except ValueError:
                can_estimate = False
        rows.append(dict(index=index, buy_price=price, budget=amount_text(budget), status=status, basis=basis,
                         trigger_drop_pct=terms["first_drop"] + index * terms["spacing"],
                         filled_qty=amount_text(filled), break_even=break_even, target=None if force_close else target))
    qty = bought-sold
    break_even, target = exits(bought, spent, qty, net, live_sell)
    sell_order = take_profit_order_view(progress, displayed_sell)
    estimate = None
    if not reconciling and not finished and not progress.get("take_profit_unsellable_qty"):
        if sell_order["limit_price"] is not None:
            estimate = estimated_exit(qty, decimal(sell_order["limit_price"]), spent, net, order=displayed_sell)
        elif preview and can_estimate and rows[-1]["target"] is not None:
            estimate = estimated_exit(scenario_qty, decimal(rows[-1]["target"]), scenario_cost)
        elif target is not None and not force_close:
            estimate = estimated_exit(qty, decimal(target), spent, net)
    return dict(levels=rows, anchor=progress.get("anchor"), next=next_buy, eligible=usable,
                bid=amount_text(decimal(book["bid"])) if usable and sell_permission else None,
                ask=amount_text(decimal(book["ask"])) if usable and buy_permission else None,
                reference_ask=amount_text(decimal(reference)) if reference is not None and buy_permission else None,
                reference_quote_at_ms=reference_at if buy_permission else None,
                quote_at_ms=stamp if usable else None, quote_source=book.get("quote_source") if usable else None,
                phase=book.get("phase"), reason=progress.get("reason") or book.get("reason"),
                accounting_verified=not reconciling and qty >= 0,
                qty=amount_text(qty) if qty >= 0 else None, buy_cost=amount_text(spent), buy_fees=amount_text(buy_fees),
                sale_net=amount_text(net), sell_fees=amount_text(sell_fees), break_even=break_even,
                target=None if force_close else target, force_close=force_close,
                estimated_exit=estimate,
                take_profit_paused=bool(progress.get("take_profit_paused")), take_profit_order=sell_order,
                locked_exit_price=sell_order["limit_price"])


def take_profit_buy_complete(progress, min_notional):
    if any(c["side"] == "BUY" and c["state"] not in TERMINAL for c in progress["children"]):
        return False
    return bool(progress["stop_buys"] or (
        progress["levels"] and not progress["buy_paused"]
        and SessionRounds._next_buy_level(progress, min_notional) is None
    ))


def early_take_profit_action(terms, progress):
    children = progress["children"]
    if (progress["state"] in {"COMPLETED", "RECONCILING"} or progress.get("force_close")
            or not children or any(c["state"] not in TERMINAL for c in children)
            or not decimal(progress["qty"])):
        return None
    rules = progress.get("projection_rules", {})
    minimum = decimal(rules["min_notional"]) if rules.get("min_notional") is not None else None
    if not (progress["exiting"] or take_profit_buy_complete(progress, minimum)):
        return None
    if progress.get("take_profit_paused"):
        return "RESUME"
    return "MIGRATE" if take_profit_timing(terms, progress) == ON_TOUCH else None


class SessionRounds:
    def __init__(self, ledger, orders):
        self.ledger = ledger
        self.orders = orders
        self.table = f"{ledger.SCHEMA}.session_rounds"
        self.books = {}
        # The existing ledger lease allows one active Runtime for this database.
        # Serialize local operators with the worker without holding a SQL connection over I/O.
        self.lock = asyncio.Lock()

    async def initialize(self):
        await self.ledger._pool.execute(
            f"""CREATE TABLE IF NOT EXISTS {self.table} (
            id TEXT PRIMARY KEY, terms JSONB NOT NULL, progress JSONB NOT NULL,
            completed BOOLEAN NOT NULL DEFAULT FALSE, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )"""
        )
        await self.ledger._pool.execute(f"ALTER TABLE {self.table} ADD COLUMN IF NOT EXISTS buy_dispatch_override TEXT")

    @staticmethod
    def _decode(row):
        terms, progress = (
            json.loads(value) if isinstance(value, str) else value
            for value in (row["terms"], row["progress"])
        )
        override = row["buy_dispatch_override"]
        if override == PARALLEL_LIMITS:
            terms = {**terms, "_buy_dispatch_override": override}
        return terms, progress

    async def _load(self, key):
        row = await self.ledger._pool.fetchrow(
            f"SELECT terms,progress,buy_dispatch_override FROM {self.table} WHERE id=$1", key,
        )
        if row is None:
            raise KeyError(key)
        return self._decode(row)

    async def get(self, key):
        terms, progress = await self._load(key)
        return self._response(terms, progress)

    def _response(self, terms, progress):
        book = self.books.get((terms["symbol"], terms["session"]))
        public_terms = {key: value for key, value in terms.items() if key != "_buy_dispatch_override"}
        return {**public_terms, **progress, "buy_dispatch": dispatch_mode(terms),
                "take_profit_timing": take_profit_timing(terms, progress),
                "early_take_profit_action": early_take_profit_action(terms, progress),
                "force_close": bool(progress.get("force_close")), "projection": projection(terms, progress, book)}

    async def list(self, state, cursor, limit):
        if cursor and not await self.ledger._pool.fetchval(f"SELECT 1 FROM {self.table} WHERE id=$1", cursor):
            raise KeyError(cursor)
        rows = await self.ledger._pool.fetch(
            f"""SELECT id,terms,progress,buy_dispatch_override FROM {self.table}
            WHERE ($1::boolean IS NULL OR completed=$1)
            AND ($2::text IS NULL OR (created_at,id) < (SELECT created_at,id FROM {self.table} WHERE id=$2))
            ORDER BY created_at DESC,id DESC LIMIT $3""",
            {"active": False, "completed": True, "all": None}[state], cursor, limit+1,
        )
        return {"rows": [self._response(*self._decode(row)) for row in rows[:limit]],
                "next_cursor": rows[limit-1]["id"] if len(rows)>limit else None}

    async def _save(self, key, progress, db=None):
        progress["revision"] = progress.get("revision", 0) + 1
        await (db if db is not None else self.ledger._pool).execute(
            f"UPDATE {self.table} SET progress=$2::jsonb,completed=$3 WHERE id=$1",
            key,
            json.dumps(progress),
            progress["state"] == "COMPLETED",
        )

    def _require_mutation(self):
        if getattr(self.orders.state, "stocks_reconcile_only", False):
            raise PermissionError(MAINTENANCE_REASON)

    def _buy_ready(self):
        state = self.orders.state
        return getattr(state, "stocks_economic_authorized", False) and state.stocks_policy.new_risk_ready()

    async def confirm(self, terms):
        self._require_mutation()
        async with self.lock:
            inserted = await self.ledger._pool.fetchval(
                f"""INSERT INTO {self.table} (id,terms,progress)
                VALUES($1,$2::jsonb,$3::jsonb) ON CONFLICT(id) DO NOTHING RETURNING id""",
                terms["id"],
                json.dumps(terms),
                json.dumps(initial_progress()),
            )
            existing, _ = await self._load(terms["id"])
            existing.pop("_buy_dispatch_override", None)
            if existing != terms:
                raise LedgerConflict("同一编号已确认其他策略参数")
            if inserted:
                await self._step(terms["id"])
        return await self.get(terms["id"])

    async def close(self, key, operation_id):
        self._require_mutation()
        async with self.lock:
            _, progress = await self._load(key)
            operations = progress.setdefault("operations", {})
            previous = operations.get(operation_id)
            if previous is not None and previous != "close":
                raise LedgerConflict("该操作编号已用于其他指令")
            if previous is None:
                operations[operation_id] = "close"
                if progress.get("force_close") or progress["state"] == "COMPLETED":
                    await self._save(key, progress)
                else:
                    # Serialize with any active delivery. Freeze all earlier children
                    # and the user's instruction atomically before releasing the worker.
                    async with self.orders.lock:
                        progress.update(force_close=True, stop_buys=True, exiting=True, buy_paused=False,
                                        force_close_at_ms=time.time_ns() // 1_000_000,
                                        target_price=None, next_buy_price=None, next_budget=None,
                                        state="EXITING", reason="已停止买入，正在核实本轮可卖股数")
                        async with self.ledger._pool.acquire() as db, db.transaction():
                            await self.orders.request_round_cancellations(key, db)
                            await self._save(key, progress, db)
                    await self._step(key)
        return await self.get(key)

    async def stop(self, key, operation_id):
        self._require_mutation()
        async with self.lock:
            terms, progress = await self._load(key)
            if operation_id not in progress.setdefault("operations", {}) and progress["state"] != "COMPLETED":
                progress["operations"][operation_id] = "stop"
                progress.update(stop_buys=True, next_buy_price=None, next_budget=None)
                progress["reason"] = "停止后续买单，核实在途委托，已成交股数继续止盈"
                if dispatch_mode(terms) == PARALLEL_LIMITS:
                    await self._cancel_parallel_buys(key, progress)
                else:
                    await self._save(key, progress)
                await self._step(key)
        return await self.get(key)

    async def _cancel_parallel_buys(self, key, progress):
        async with self.orders.lock:
            async with self.ledger._pool.acquire() as db, db.transaction():
                await self.orders.request_round_cancellations(key, db, buy_only=True)
                await self._save(key, progress, db)

    async def resume(self, key, operation_id):
        self._require_mutation()
        async with self.lock:
            _, progress = await self._load(key)
            if (
                operation_id not in progress.setdefault("operations", {})
                and progress["buy_paused"]
                and not progress["stop_buys"]
                and not progress["exiting"]
            ):
                progress["operations"][operation_id] = "resume"
                progress["buy_paused"] = False
                progress["state"], progress["reason"] = "WAITING", "已恢复，等待新盘口"
                await self._save(key, progress)
        return await self.get(key)

    async def run(self, stop):
        while not stop.is_set():
            try:
                rows = await self.ledger._pool.fetch(
                    f"SELECT id FROM {self.table} WHERE NOT completed ORDER BY created_at"
                )
                for row in rows:
                    try:
                        async with self.lock:
                            await self._step(row["id"])
                    except Exception as exc:
                        log.warning(
                            "Stock round %s waiting for reconciliation (%s)", row["id"], type(exc).__name__
                        )
            except Exception as exc:
                log.warning("Stock round scan unavailable (%s)", type(exc).__name__)
            try:
                await asyncio.wait_for(stop.wait(), timeout=2)
            except asyncio.TimeoutError:
                pass

    async def _step(self, key):
        terms, progress = await self._load(key)
        if progress["state"] == "COMPLETED":
            return
        before = json.dumps(progress, sort_keys=True)
        await self.evaluate(terms, progress)
        if before != json.dumps(progress, sort_keys=True):
            await self._save(key, progress)

    async def child_record(self, key):
        try:
            return await self.orders.get(key)
        except KeyError:
            return None

    async def evaluate(self, terms, progress):
        """Only a recorded child may be dispatched. All subsequent effects reuse that child's ID."""
        symbol = terms["symbol"]
        parallel = dispatch_mode(terms) == PARALLEL_LIMITS
        early_take_profit = take_profit_timing(terms, progress) == AFTER_BUYS
        recovering = progress["state"] == "RECONCILING"
        reconcile_only = getattr(self.orders.state, "stocks_reconcile_only", False)
        last = progress["children"][-1] if progress["children"] else None
        active_buys, active_sell = {}, None
        buy_just_finished = False
        bought = sold = spent = proceeds = ZERO
        cache_key = (symbol, terms["session"])
        try:
            snapshot = await self.orders.snapshot(*cache_key)
        except Exception as exc:
            self.books.pop(cache_key, None)
            if not (recovering or reconcile_only or progress.get("force_close")
                    or isinstance(exc, (LedgerUnavailable, OSError))):
                raise
            snapshot = {"eligible": False}
        self.books[cache_key] = snapshot
        market = snapshot if snapshot.get("eligible") else None
        day = date.fromisoformat(str(market["trading_date"])).isoformat() if market else None
        rollover = bool(day and progress.get("verified_day") and day != progress["verified_day"])
        if rollover and progress["children"]:
            history = self.orders.state.stocks_policy.history
            if not history or not history.ready:
                progress.update(state="RECONCILING", reason="等待新交易日核实上一日委托与成交")
                return
        for child in progress["children"]:
            previous_state = child["state"]
            if previous_state not in TERMINAL or (
                (recovering or rollover or progress.get("force_close")) and child.get("registered")
            ):
                if not await self._sync_child(progress, child):
                    return
                buy_just_finished |= (
                    previous_state not in TERMINAL and child["state"] in TERMINAL and child["side"] == "BUY"
                )
            if child["state"] not in TERMINAL:
                if child["side"] == "BUY" and active_sell is None and (
                    not active_buys or parallel and child["level"] not in active_buys
                ):
                    active_buys[child["level"]] = child
                elif child["side"] == "SELL" and active_sell is None and not active_buys:
                    active_sell = child
                else:
                    progress.update(state="RECONCILING", reason="本轮有多笔未终结委托，等待核对")
                    return
            base, gross, paid = (
                decimal(child[f]) for f in ("cumulative_base", "cumulative_quote", "cumulative_fee")
            )
            if child["side"] == "BUY":
                bought += base
                spent += gross + paid
            else:
                sold += base
                proceeds += gross - paid
        if buy_just_finished:
            cutoff = snapshot.get("received_at_ms") or (market and market["quote_at_ms"]) or time.time_ns() // 1_000_000
            progress["last_buy_quote_ms"] = max(cutoff, progress.get("last_buy_quote_ms", 0))
        qty = bought - sold
        active = active_sell or next(iter(active_buys.values()), None)
        if qty < 0:
            progress.update(state="RECONCILING", reason="策略成交股数等待核实")
            return
        progress.update(qty=str(qty), buy_cost=str(spent), sale_net=str(proceeds))
        if not qty:
            progress.pop("take_profit_unsellable_qty", None)
        if day:
            progress["verified_day"] = day
        if ((recovering or parallel and progress["exiting"]) and progress["children"] and not active) or (
            progress.get("force_close") and (not active or active.get("force_close"))
        ):
            owned = await self.ledger.managed_total(session_round_owner(terms["id"]), symbol)
            if owned != qty:
                progress.update(state="RECONCILING", reason="本轮成交余量与专属库存不一致，等待核对")
                return
        if (progress["exiting"] or progress["stop_buys"]) and not active and not qty:
            progress.update(
                state="COMPLETED",
                reason="本轮已结束",
                net_profit=str(proceeds - spent),
                next_buy_price=None,
                next_budget=None,
                target_price=None,
            )
            return
        # Persist sizing filters only when they change. Quotes remain in memory.
        keys = ("tick_size", "step_size", "min_qty", "max_qty", "min_notional", "max_notional",
                "fractional", "fractional_extended")
        rules = {**progress.get("projection_rules", {}), **{
            k: str(v) if isinstance(v, Decimal) else v for k in keys if (v := snapshot.get(k)) is not None
        }}
        if rules:
            progress["projection_rules"] = rules
        tick = common_increment(decimal(rules["tick_size"]), CENT) if rules.get("tick_size") else None
        target = price_target(terms, bought, spent, qty, proceeds, tick) if tick else None
        progress["target_price"] = str(target) if target is not None else None
        if progress.get("force_close"):
            progress["target_price"] = None
        elif active_sell:
            progress["target_price"] = active_sell["price"]
        minimum = decimal(rules["min_notional"]) if rules.get("min_notional") is not None else None
        candidate = None
        if not (active or progress["exiting"] or progress["stop_buys"]):
            candidate = self._next_buy_level(progress, minimum)
            progress.update(next_buy_price=candidate[1]["price"] if candidate else None,
                            next_budget=str(candidate[3]) if candidate else None)
        if not reconcile_only:
            if parallel and active_buys and (progress["exiting"] or progress["stop_buys"]):
                progress.update(state="EXITING" if progress["exiting"] else "BUYING",
                                reason="等待本轮所有买单撤余并核实最终成交")
                return
            if progress["stop_buys"] and active_buys:
                await self._cancel_child(progress, active)
                return
            if progress.get("force_close"):
                await self._liquidate(terms, progress, active, last, qty, market, day)
                return
            if progress.get("take_profit_paused"):
                if active_sell:
                    await self._cancel_child(progress, active_sell)
                    progress["state"] = "EXITING"
                else:
                    progress.update(state="PAUSED", reason="止盈单已撤，等待确认恢复挂单")
                return
        if reconcile_only or not market:
            if progress["exiting"] or (active and active["side"] == "SELL"):
                progress["state"] = "EXITING"
            elif active:
                progress["state"] = "BUYING"
            elif progress["buy_paused"]:
                progress["state"] = "PAUSED"
            else:
                progress["state"] = "WAITING_ANCHOR" if progress["anchor"] is None else "WAITING"
            progress["reason"] = (snapshot.get("reason") or "等待合资格盘口") if not market else MAINTENANCE_REASON
            return
        ask, bid = decimal(market["ask"]), decimal(market["bid"])
        observed = int(market["quote_at_ms"])
        if not (ask >= bid > 0 and tick and observed > 0):
            return
        buy_allowed = market.get("tradability") in {"BUY", "BUY_SELL", "BOTH", "ALL"}
        sell_allowed = market.get("tradability") in {"SELL", "BUY_SELL", "BOTH", "ALL"}
        if progress["anchor"] is None:
            if not buy_allowed or observed < max(
                progress["confirmed_at_ms"], market.get("session_open_ms") or 0
            ):
                progress["reason"] = "等待确认后允许买入的首个可用卖一"
                return
            progress.update(
                anchor=str(ask),
                anchor_at_ms=observed,
                anchor_trading_date=day,
                state="WAITING",
                reason="已锁定首个可用卖一，等待首档",
            )
            progress["levels"] = indicative_levels(terms, ask, tick)
            progress.update(
                next_buy_price=progress["levels"][0]["price"], next_budget=progress["levels"][0]["budget"]
            )
            if not parallel:
                return
        advance_exit = early_take_profit and not active and qty and (
            progress.get("resting_take_profit") or (
                (not progress["exiting"] or progress["stop_buys"])
                and take_profit_buy_complete(progress, minimum)
            )
        )
        if qty and sell_allowed and bid >= target and not progress["exiting"] and not advance_exit:
            progress["exiting"] = True
            progress.update(next_buy_price=None, next_budget=None)
            progress["state"], progress["reason"] = "EXITING", "已触及止盈，核实买入余量"
            if parallel:
                await self._cancel_parallel_buys(terms["id"], progress)
            return
        if active and (not parallel or active_sell):
            if active["side"] == "BUY" and progress["exiting"]:
                await self._cancel_child(progress, active)
            elif active["state"] == "PREPARED":
                await self._dispatch_prepared(terms, progress, active, day)
            else:
                progress["state"] = "BUYING" if active["side"] == "BUY" else "EXITING"
                if active["day"] != day:
                    progress["reason"] = "等待原委托完成对账"
                elif active_sell:
                    progress["reason"] = active.get("reason") or "等待止盈委托成交"
                else:
                    progress["reason"] = "等待本档委托成交"
            return
        if progress["exiting"] or advance_exit:
            progress["state"] = "EXITING"
            if not sell_allowed:
                progress["reason"] = "等待允许卖出的交易时段"
            elif qty and (advance_exit or bid >= target):
                await self._stage_take_profit(terms, progress, last, qty, target, market, day, observed,
                                              early_take_profit, parallel)
            else:
                progress["reason"] = "等待买一达到重算后的止盈目标"
            return
        if progress["buy_paused"]:
            progress["state"] = "PAUSED"
        if progress["stop_buys"] or progress["buy_paused"]:
            return
        if parallel:
            await self._stage_parallel_levels(terms, progress, market, day, observed, active_buys, buy_allowed)
            return
        self._choose_next_buy(terms, progress, day, ask, observed, buy_allowed, candidate)

    async def _stage_take_profit(self, terms, progress, last, qty, target, market, day, observed,
                                 early, parallel):
        if (last and last["side"] == "SELL" and last["state"] in {"CANCELED", "REJECTED", "EXPIRED"}
                and day <= last["day"] and progress.get("take_profit_resumed_from") != last["id"]):
            progress["reason"] = "本日止盈委托已终结，下一交易日重新核查"
            return
        if early:
            owned = await self.ledger.managed_total(session_round_owner(terms["id"]), terms["symbol"])
            if owned != qty:
                progress.update(state="RECONCILING", reason="本轮成交余量与专属库存不一致，等待核对")
                return
            progress.pop("take_profit_unsellable_qty", None)
            try:
                order_quantity({"side": "SELL", "shares": str(qty)}, market, target)
            except WaitingForFractionalSession as exc:
                progress["reason"] = str(exc)
                return
            except ValueError as exc:
                step = market.get("step_size")
                if (qty < decimal(market["min_qty"]) or qty * target < decimal(market["min_notional"])
                        or step and qty % decimal(step)
                        or market.get("fractional") is False and qty != qty.to_integral_value()):
                    progress["take_profit_unsellable_qty"] = amount_text(qty)
                progress["reason"] = str(exc)
                return
            progress.update(exiting=True, resting_take_profit=True, next_buy_price=None, next_budget=None)
        self._prepare(terms, progress, day, "SELL", None, qty, target, observed)
        if early or parallel:
            await self._save(terms["id"], progress)
            await self._dispatch_prepared(terms, progress, progress["children"][-1], day)

    async def _liquidate(self, terms, progress, active, last, qty, market, day):
        progress.update(state="EXITING", target_price=None)
        if active and not active.get("force_close"):
            await self._cancel_child(progress, active)
            return
        if active and decimal(active["size"]) - decimal(active["cumulative_base"]) > qty:
            await self._cancel_child(progress, active)
            progress["reason"] = "清仓委托余量超过最新核实股数，撤余后重新核对"
            return
        if active and active["state"] != "PREPARED":
            progress["reason"] = "按原清仓委托跟踪已成交股数及余量"
            return
        if not market or market.get("tradability") not in {"SELL", "ALL", "BUY_SELL", "BOTH"}:
            progress["reason"] = "等待允许卖出的交易时段和有效买一"
            return
        now = time.time_ns() // 1_000_000
        observed = market.get("quote_at_ms")
        if (observed is None or observed < max(progress["force_close_at_ms"], market.get("session_open_ms") or 0)
                or not 0 <= now - observed <= QUOTE_STALE_SECONDS * 1000
                or now >= (market.get("session_close_ms") or market.get("day_close_ms") or 0)):
            progress["reason"] = "等待清仓确认后的新鲜买一"
            return
        if not active and last and last.get("force_close") and day <= last["day"] and last["state"] in {"REJECTED","EXPIRED"}:
            reason = last.get("reason") or "本交易日的清仓委托已终结"
            progress["reason"] = f"{reason}。下一交易日核实剩余股数并重新定价"
            return
        if not active and last and last.get("force_close") and observed <= last["prepared_quote_ms"]:
            progress["reason"] = "等待下一笔新鲜买一为剩余股份定价"
            return
        bid, ask = decimal(market["bid"]), decimal(market["ask"])
        tick = common_increment(decimal(market["tick_size"]), CENT)
        if bid <= 0 or ask < bid or tick <= 0:
            progress["reason"] = "暂未取得有效双边盘口或最小价位"
            return
        price = aligned(bid, tick, ROUND_DOWN)
        if price <= 0:
            progress["reason"] = "买一低于可提交的最小价位"
            return
        if active:
            if active["day"] == day and (now - active["prepared_quote_ms"] > QUOTE_STALE_SECONDS*1000
                                         or decimal(active["price"]) > price):
                # No session order exists for PREPARED. Save its refreshed limit
                # first so restart recovers exactly the parameters to dispatch.
                active.update(price=str(price), prepared_quote_ms=observed)
                progress["reason"] = "已更新待提交清仓单的买一限价"
                return
            await self._dispatch_prepared(terms, progress, active, day)
            return
        self._prepare(terms, progress, day, "SELL", None, qty, price, observed)
        progress["children"][-1].update(force_close=True, prepared_quote_ms=observed)
        progress["reason"] = "已按新鲜买一确定本轮清仓限价，提交前复核库存与盘口"

    @staticmethod
    def _remaining_buy_levels(progress, min_notional):
        for n, level in enumerate(progress["levels"]):
            attempts = [c for c in progress["children"] if c.get("level") == n]
            if any(c["state"] == "FILLED" or c["state"] not in TERMINAL for c in attempts):
                continue
            paid = sum(
                (decimal(c["cumulative_quote"]) + decimal(c["cumulative_fee"]) for c in attempts), ZERO
            )
            # Each order accepts a whole-cent budget. Residual sub-cents stay with the account.
            remaining = max(ZERO, decimal(level["budget"]) - paid).quantize(CENT, rounding=ROUND_DOWN)
            inadequate = min_notional is not None and remaining - equity_fee_reserve(remaining) < min_notional
            if inadequate and paid > 0:
                continue
            yield n, level, attempts, remaining, inadequate

    @staticmethod
    def _next_buy_level(progress, min_notional):
        return next(SessionRounds._remaining_buy_levels(progress, min_notional), None)

    async def _stage_parallel_levels(self, terms, progress, market, day, observed, active_buys, buy_allowed):
        if any(child["day"] != day for child in active_buys.values()):
            progress.update(state="BUYING", reason="等待核实上个交易日的买单和余量")
            return
        if not buy_allowed or not self._buy_ready():
            progress["reason"] = BUY_ACCESS_WAIT if buy_allowed else "等待允许买入的交易时段"
            return
        candidates = list(self._remaining_buy_levels(progress, decimal(market["min_notional"])))
        draft = dict(progress, children=list(progress["children"]))
        for n, level, attempts, budget, inadequate in candidates:
            if inadequate or attempts and attempts[-1]["state"] == "EXPIRED" and day <= attempts[-1]["day"]:
                continue
            self._prepare(terms, draft, day, "BUY", n, budget, decimal(level["price"]), observed)
        batch = draft["children"][len(progress["children"]):]
        if not batch:
            reason = ("各档委托已登记，等待成交或可提交盘口" if active_buys else
                      "等待各档满足最小金额或进入下一交易日" if candidates else "所有买档已完成，等待止盈")
            progress.update(state="BUYING" if active_buys else "WAITING", reason=reason)
            return

        async def persist(db):
            draft["reason"] = "各档预算已预留，正在提交限价委托"
            await self._save(terms["id"], draft, db)

        try:
            await self.orders.stage_round_buys(batch, terms=terms, market=market, persist=persist,
                                               confirmed_at_ms=progress["confirmed_at_ms"])
        except (PermissionError, LedgerUnavailable) as exc:
            progress["reason"] = str(exc)[:200]
            return
        except (LedgerLimitExceeded, ValueError) as exc:
            # All reservations roll back before any economic request on validation failure.
            progress.update(state="PAUSED", buy_paused=True, reason=str(exc)[:200])
            return
        progress.update(draft)
        for child in batch:
            if not await self._sync_child(progress, child):
                return
        if not progress["buy_paused"]:
            progress["reason"] = "各档已登记，等待成交或可提交盘口"

    def _choose_next_buy(self, terms, progress, day, ask, observed, buy_allowed, candidate):
        progress["state"] = "WAITING"
        if candidate is None:
            progress["reason"] = "所有可执行买档已完成，等待止盈"
            return
        n, level, attempts, remaining, inadequate = candidate
        if inadequate:
            progress["reason"] = "本档预算低于当前最小委托金额"
        elif attempts and attempts[-1]["state"] == "EXPIRED" and day <= attempts[-1]["day"]:
            progress["reason"] = "等待下一交易日核查剩余预算"
        elif (buy_allowed and ask <= decimal(level["price"])
              and observed > progress.get("last_buy_quote_ms", progress["anchor_at_ms"])):
            if self._buy_ready():
                self._prepare(terms, progress, day, "BUY", n, remaining, decimal(level["price"]), observed)
            else:
                progress["reason"] = BUY_ACCESS_WAIT
        else:
            progress["reason"] = "等待新的可用卖一触及下一档"

    async def _dispatch_prepared(self, terms, progress, active, day):
        key, symbol = terms["id"], terms["symbol"]
        if active["day"] != day:
            active["state"] = "EXPIRED"  # never registered; previous DAY cannot be dispatched
            return
        if active["side"] == "BUY" and not self._buy_ready():
            progress["reason"] = BUY_ACCESS_WAIT
            return
        payload = {
            "id": active["id"],
            "symbol": symbol,
            "session": terms["session"],
            "side": active["side"],
            "target_trading_date": day,
        }
        payload["quote_budget" if active["side"] == "BUY" else "shares"] = active["size"]
        try:
            await self.orders.child(payload, round_id=key, limit_price=decimal(active["price"]))
        except (LedgerLimitExceeded, LedgerUnavailable, PermissionError, ValueError) as exc:
            # A registration preceding an ambiguous response is always reconciled by its original ID.
            if (active["side"] == "SELL" and not active.get("force_close")
                    and take_profit_timing(terms, progress) == AFTER_BUYS):
                progress.update(state="EXITING", reason=str(exc)[:200])
                return
            if isinstance(exc, LedgerUnavailable):
                raise
            if await self.child_record(active["id"]) is None:
                if isinstance(exc, PermissionError) and active["side"] == "BUY" and not self._buy_ready():
                    progress["reason"] = BUY_ACCESS_WAIT
                    return
                active["state"] = "REJECTED"
                if active.get("force_close"):
                    active["reason"] = str(exc)[:200]
                    progress.update(state="EXITING", reason=active["reason"])
                    return
                progress.update(state="PAUSED", buy_paused=True, reason=str(exc)[:200])
                info = getattr(exc, "context", {})
                if getattr(exc, "code", "") == "资金不足" and "available" in info:
                    shortage = max(ZERO, decimal(active["size"]) - decimal(info["available"]))
                    progress["reason"] += f"，本档还缺 {shortage:.2f} USDC"

    async def _sync_child(self, progress, child):
        order = await self.child_record(child["id"])
        if order is None:
            if child["state"] == "PREPARED":
                return True
            progress.update(state="RECONCILING", reason="等待原子单回执")
            return False

        child["registered"] = True
        if order.get("exchange_order_id"):
            child["exchange_order_id"] = order["exchange_order_id"]
        if order.get("quantity") is not None:
            child["quantity"] = str(order["quantity"])
        if order.get("verified_terminal_base") is not None:
            child["verified_terminal_base"] = str(order["verified_terminal_base"])
        state = str(order["state"]).upper()
        fields = ("cumulative_base", "cumulative_quote", "cumulative_fee")
        totals = [order.get(field) for field in fields]
        local = not order.get("registered_id") and state in {"LOCKED", "WAITING_QUOTE"}
        if local and all(value is None for value in totals):
            totals = [ZERO] * len(fields)
        if (
            state in {"UNKNOWN", "RECONCILING", "SUBMITTING"}
            or any(v is None for v in totals)
            or state in TERMINAL
            and not order.get("accounting_verified")
        ):
            progress.update(state="RECONCILING", reason="按原委托编号核实成交和费用")
            return False

        # Binance can report an automatic DAY close as a cancellation.
        if state == "CANCELED" and order.get("cancel_sent") and not order.get("cancel_requested"):
            state = "EXPIRED"
        if child["state"] in TERMINAL and state not in TERMINAL:
            progress.update(state="RECONCILING", reason="前日已终结子单状态变更，等待原编号核实")
            return False
        if any(decimal(value) < decimal(child[field]) for field, value in zip(fields, totals)):
            progress.update(state="RECONCILING", reason="累计成交或费用回退，等待核实")
            return False
        if (child["state"] not in TERMINAL and child["side"] == "SELL" and not child.get("force_close")
                and not progress.get("force_close") and state in {"CANCELED", "EXPIRED", "REJECTED"}
                and (state == "CANCELED" or order.get("cancel_requested"))):
            progress["take_profit_paused"] = True
        if (
            child["state"] not in TERMINAL
            and state in {"REJECTED", "CANCELED"}
            and not progress["exiting"]
            and not progress["stop_buys"]
        ):
            progress.update(
                state="PAUSED", buy_paused=True, reason=order.get("reason") or "子单未完成，买入已暂停"
            )
        if child["side"] == "SELL":
            if order.get("reason"):
                child["reason"] = str(order["reason"])[:200]
            else:
                child.pop("reason", None)
        child.update(state=state, **{field: str(decimal(value)) for field, value in zip(fields, totals)})
        return True

    async def _cancel_child(self, progress, child):
        if child["state"] == "PREPARED":
            child["state"] = "CANCELED"
        elif child["state"] != "CANCEL_PENDING":
            await self.orders.cancel(child["id"])
        progress["reason"] = "等待原委托撤余并核实最终成交和费用"

    @staticmethod
    def _prepare(terms, progress, day, side, level, size, price, observed):
        seq = len(progress["children"])
        child_id = "rnd-" + hashlib.sha256(f"{terms['id']}|{seq}".encode()).hexdigest()[:32]
        progress["children"].append(
            {
                "id": child_id,
                "side": side,
                "level": level,
                "day": day,
                "size": str(size),
                "price": str(price),
                "state": "PREPARED",
                "cumulative_base": "0",
                "cumulative_quote": "0",
                "cumulative_fee": "0",
            }
        )
        progress["state"] = "BUYING" if side == "BUY" else "EXITING"
        progress["reason"] = "已确定子单，发单前复查盘口"
        if side == "BUY":
            progress["last_buy_quote_ms"] = observed


def round_service(request):
    service = getattr(request.app.state, "stocks_session_rounds", None)
    if service is None:
        raise HTTPException(503, "单轮策略服务未就绪")
    return service


def require_live(request):
    state = request.app.state
    if getattr(state, "stocks_reconcile_only", False):
        raise HTTPException(409, MAINTENANCE_REASON)
    if (
        state.stocks_settings.mode != "LIVE"
        or request.headers.get("X-Stock-Expected-Mode") != "LIVE"
        or not state.stocks_economic_authorized
    ):
        raise HTTPException(409, "单轮策略需要与本次确认一致的 LIVE 授权")


async def check_round_access(state, symbol):
    approved = await state.stocks_ledger.whitelist_entry(symbol)
    if not approved or not approved["enabled"]:
        raise HTTPException(422, "股票未获准新增买入")
    if state.stocks_settings.mode not in {"LIVE", "SHADOW"}:
        raise HTTPException(409, "此规则适用于实盘及只读预检")
    if state.stocks_settings.mode == "LIVE" and not state.stocks_policy.new_risk_ready():
        raise HTTPException(409, "等待账户与成交对账完成")


@router.post("/preview")
async def preview_round(terms: RoundTerms, request: Request):
    state = request.app.state
    await check_round_access(state, terms.symbol)
    parallel = terms.buy_dispatch == PARALLEL_LIMITS
    try:
        if parallel and state.stocks_settings.mode == "LIVE":
            await state.stocks_session_orders.preview_round_buy_budgets(terms.persisted())
        market = await state.stocks_session_orders.preview_snapshot(terms.symbol, terms.session)
    except (LedgerLimitExceeded, PermissionError) as exc:
        raise HTTPException(409, str(exc)) from exc
    except (LedgerUnavailable, OSError, TimeoutError) as exc:
        raise HTTPException(503, "无法核实股票交易资格") from exc
    if terms.session == "24H" and market.get("overnight_supported") is False:
        raise HTTPException(422, "该标的不支持 24 小时交易")
    chart = projection(terms.persisted(), {"state":"PREVIEW"}, market, preview=True)
    return {
        "allowed": True,
        "runtime_mode": state.stocks_settings.mode,
        "target_session": terms.session,
        "projection": chart,
        "total_budget": terms.first_amount + terms.adds * terms.add_amount,
        "buy_dispatch": terms.buy_dispatch,
        "take_profit_timing": terms.take_profit_timing,
        "indicative_ask": chart["ask"],
        "quote_at_ms": chart["quote_at_ms"],
        "anchor": None,
        "reason": "确认后锁定首个合资格卖一，一次预留各档预算并提交合资格限价买单" if parallel else
                  "确认后锁定首个可用卖一；各档触发时使用资金",
    }


@router.post("")
async def submit_round(terms: RoundTerms, request: Request):
    require_live(request)
    service = round_service(request)
    try:
        existing = await service.get(terms.id)
    except KeyError:
        existing = None
    if existing is None:
        # Confirmation persists the terms before its first book read. A preflight
        # here would consume and discard the first eligible post-confirmation ask.
        await check_round_access(request.app.state, terms.symbol)
    try:
        return await service.confirm(terms.persisted())
    except LedgerConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("")
async def list_rounds(request: Request, state: Literal["active","completed","all"]="active",
                      cursor: str | None=Query(None, pattern=r"^[A-Za-z0-9_-]{8,64}$"),
                      limit: int=Query(50, ge=1, le=100)):
    try:
        return await round_service(request).list(state, cursor, limit)
    except KeyError as exc:
        raise HTTPException(422, "轮次分页游标无效") from exc


@router.get("/{key}")
async def round_status(key: str, request: Request):
    try:
        return await round_service(request).get(key)
    except KeyError as exc:
        raise HTTPException(404, "单轮策略不存在") from exc


class RoundOperation(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")


class TakeProfitApproval(RoundOperation):
    model_config = ConfigDict(extra="forbid")
    evidence: str = Field(pattern=r"^[0-9a-f]{64}$")


class TakeProfitCancellation(RoundOperation):
    model_config = ConfigDict(extra="forbid")
    child_id: str = Field(pattern=r"^rnd-[0-9a-f]{32}$")


async def _take_profit_result(awaitable):
    try:
        return await awaitable
    except KeyError as exc:
        raise HTTPException(404, "单轮策略不存在或数据待核实") from exc
    except LedgerConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(409, str(exc)) from exc
    except (LedgerUnavailable, OSError, TimeoutError, ArithmeticError, ValueError) as exc:
        raise HTTPException(503, "暂时无法核实止盈委托、成交或库存") from exc


@router.post("/{key}/early-take-profit/preview")
async def preview_early_take_profit(key: str, request: Request):
    from stocks_runtime.round_take_profit import preview_change

    if request.app.state.stocks_settings.mode != "LIVE":
        raise HTTPException(409, "仅实盘轮次可迁移或恢复止盈挂单")
    return await _take_profit_result(preview_change(round_service(request), key))


@router.post("/{key}/early-take-profit")
async def approve_early_take_profit(key: str, operation: TakeProfitApproval, request: Request):
    from stocks_runtime.round_take_profit import enable

    require_live(request)
    return await _take_profit_result(enable(round_service(request), key, operation.id, operation.evidence))


@router.post("/{key}/early-take-profit/cancel")
async def cancel_early_take_profit(key: str, operation: TakeProfitCancellation, request: Request):
    from stocks_runtime.round_take_profit import cancel

    require_live(request)
    return await _take_profit_result(cancel(round_service(request), key, operation.id, operation.child_id))


@router.post("/{key}/close")
async def close_round(key: str, operation: RoundOperation, request: Request):
    require_live(request)
    try:
        return await round_service(request).close(key, operation.id)
    except KeyError as exc:
        raise HTTPException(404, "单轮策略不存在") from exc
    except LedgerConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/{key}/stop")
async def stop_round(key: str, operation: RoundOperation, request: Request):
    require_live(request)
    try:
        return await round_service(request).stop(key, operation.id)
    except KeyError as exc:
        raise HTTPException(404, "单轮策略不存在") from exc


@router.post("/{key}/resume")
async def resume_round(key: str, operation: RoundOperation, request: Request):
    require_live(request)
    try:
        return await round_service(request).resume(key, operation.id)
    except KeyError as exc:
        raise HTTPException(404, "单轮策略不存在") from exc
