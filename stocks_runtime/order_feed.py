"""Read-only, identity-based order history for the Stocks Mini App."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import time
from collections import defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation

from stocks_runtime.binance_client import BinanceOrderNotFoundError
from stocks_runtime.ledger import ACTIVE_INTENT_STATES, SCHEDULED_INTENT_STATES, TERMINAL_ORDER_STATES


PAGE_SIZE = 20
EXTERNAL_WINDOW_MS = 7 * 86400 * 1000
TERMINAL = TERMINAL_ORDER_STATES | {"CANCELLED", "COMPLETED", "POSITION_HOLD", "TERMINATED", "STOPPED"}
VENUE_STATES = TERMINAL_ORDER_STATES | {"CANCELLED", "NEW", "ACCEPTED", "OPEN", "PARTIALLY_FILLED"}
ZERO = Decimal(0)


def _object(value):
    return json.loads(value) if isinstance(value, str) else value or {}


def _number(value):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def _ms(value):
    try:
        return int(value.timestamp() * 1000) if isinstance(value, datetime) else int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


def _state(value):
    state = str(value or "UNKNOWN").upper()
    return "CANCELED" if state == "CANCELLED" else state


def _card(key, kind, source, symbol, state, *, side=None, sort_at_ms=0, filled=False, pending=None, **fields):
    return dict(key=key, kind=kind, source=source, symbol=symbol, side=side, state=state,
                sort_at_ms=sort_at_ms, filled=filled, pending=state not in TERMINAL if pending is None else pending,
                **fields)


def _operation(action, target):
    return {"action": action, "target": target}


def _managed_order(order, session, intent, schedule, can_control):
    session = session or {}
    intent = intent or {}
    schedule = schedule or {}
    order = order or {}
    request = _object(session.get("request"))
    config = _object(intent.get("config"))
    round_id = request.get("round_id") or config.get("round_id")
    cid = order.get("client_order_id") or session.get("client_order_id")
    exchange_id = order.get("exchange_order_id")
    sid = session.get("id")
    eid = order.get("executor_id") or session.get("id")
    key = f"session:{sid}" if sid else f"order:{cid}"
    venue_state = _state(order.get("status"))
    quantity = _number(order.get("verified_terminal_base"))
    if quantity is None:
        quantity = _number(session.get("quantity") if sid else order.get("requested_base"))
    base = _number(order.get("cumulative_base"))
    cached_size = _number(order.get("execution_base"))
    verified = bool(exchange_id and venue_state in VENUE_STATES and base is not None and base >= 0)
    if sid and venue_state == "FILLED":
        verified = verified and quantity is not None and quantity > 0 and base == quantity
    if verified and cached_size is not None and cached_size > base:
        verified = False
    local_state = _state(session.get("state"))
    if verified and venue_state in TERMINAL:
        state = "EXPIRED" if sid and local_state == "EXPIRED" and venue_state == "CANCELED" else venue_state
    elif venue_state in VENUE_STATES and not verified and exchange_id:
        state = "RECONCILING"
    elif sid:
        state = local_state
        if state == "FILLED" or (state in TERMINAL and exchange_id and not verified):
            state = "RECONCILING"
        elif verified and state not in {"CANCEL_PENDING", "RECONCILING"}:
            state = "PARTIALLY_FILLED" if base > 0 else "OPEN"
    else:
        state = venue_state
        if state == "FILLED" and not verified:
            state = "RECONCILING"
    filled_qty = base if verified else cached_size
    if filled_qty is None and state in {"REJECTED", "CANCELED", "EXPIRED"} and not exchange_id:
        filled_qty = ZERO
    quote = _number(order.get("cumulative_quote")) if verified else None
    price = _number(session.get("locked_price") or config.get("price") or config.get("entry_price"))
    if quote is not None and base > 0 and quote > 0:
        price = quote / base
    event_ms = _ms(order.get("last_execution_ms"))
    sort_at = max(event_ms, _ms(order.get("updated_at")), _ms(session.get("updated_at")),
                  _ms(session.get("confirmed_at_ms")))
    controls = []
    if can_control and not round_id and state not in TERMINAL | {"CANCEL_PENDING", "RECONCILING"}:
        if sid and not session.get("cancel_requested"):
            controls = [_operation("session_cancel", sid)]
        elif not sid and intent.get("status") in ACTIVE_INTENT_STATES - {"CLOSING"}:
            controls = _executor_controls(intent)
    return _card(
        key, "order", "managed", order.get("symbol") or request.get("symbol"), state,
        side=order.get("side") or request.get("side"), sort_at_ms=sort_at,
        session=request.get("session"), order_type=order.get("order_type") or "LIMIT",
        filled=bool(filled_qty and filled_qty > 0), execution_count=order.get("execution_count") or 0,
        completed_at_ms=(event_ms or sort_at or None) if state in TERMINAL else None,
        round_id=round_id, quantity=quantity, filled_qty=filled_qty,
        remaining_qty=max(ZERO, quantity-filled_qty) if quantity is not None and filled_qty is not None else None,
        price=price, fee=_number(order.get("cumulative_fee")) if verified else None,
        reason=session.get("reason"), executor_id=eid, schedule_id=schedule.get("schedule_id"),
        session_order_id=sid, client_order_id=cid, exchange_order_id=exchange_id, controls=controls,
        last_execution_at_ms=event_ms or None,
    )


def _executor_controls(intent):
    controls = [_operation("pause", intent["executor_id"])]
    if intent["executor_type"] == "position_executor":
        controls.append(_operation("close", intent["executor_id"]))
    return controls


def _standalone_intent(intent, schedule, can_control):
    schedule = schedule or {}
    eid, sid = intent["executor_id"], schedule.get("schedule_id")
    state = _state(schedule.get("status") if sid and schedule["status"] != "ACTIVE" else intent["status"])
    config = _object(intent.get("config"))
    controls = []
    if can_control and state not in TERMINAL | {"CLOSING", "RECONCILING", "UNKNOWN", "ACTIVATING"}:
        if sid and state in SCHEDULED_INTENT_STATES and not schedule.get("cancel_requested"):
            controls = [_operation("cancel_schedule", sid)]
        elif not sid and state in ACTIVE_INTENT_STATES:
            controls = _executor_controls(intent)
    quantity = schedule.get("requested_shares") if sid else intent.get("requested_base")
    price = schedule.get("frozen_price") if sid else config.get("price") or config.get("entry_price")
    at_ms = max(_ms(schedule.get("updated_at")), _ms(intent.get("updated_at")), _ms(intent.get("created_at")))
    return _card(
        f"schedule:{sid}" if sid else f"executor:{eid}", "schedule" if sid else "executor",
        "managed", intent["symbol"], state, side=intent["side"], sort_at_ms=at_ms,
        executor_id=eid, schedule_id=sid, quantity=_number(quantity), price=_number(price),
        session=schedule.get("target_session"), order_type=config.get("execution_strategy"),
        reason=schedule.get("last_block_reason"), completed_at_ms=(at_ms or None) if state in TERMINAL else None,
        controls=controls,
    )


def _round(row, children, can_control):
    terms, progress = _object(row["terms"]), _object(row["progress"])
    key = row["id"]
    state = _state(progress.get("state"))
    last_sell = max((_ms(c.get("last_execution_at_ms")) for c in children if c["side"] == "SELL"), default=0)
    sort_at = max(_ms(row.get("created_at")), _ms(progress.get("confirmed_at_ms")),
                  max((c["sort_at_ms"] for c in children), default=0))
    bought = sum((c["filled_qty"] for c in children if c["side"] == "BUY" and c["filled"]), ZERO)
    sold = sum((c["filled_qty"] for c in children if c["side"] == "SELL" and c["filled"]), ZERO)
    remaining = _number(progress.get("qty"))
    controls = []
    if can_control and state not in TERMINAL | {"RECONCILING"}:
        if state == "PAUSED" and not progress.get("stop_buys"):
            controls.append(_operation("round_resume", key))
        if not progress.get("stop_buys"):
            controls.append(_operation("round_stop", key))
        if remaining is not None and remaining > 0 and not progress.get("force_close"):
            controls.append(_operation("round_close", key))
    return _card(
        f"round:{key}", "round", "managed", terms.get("symbol"), state, sort_at_ms=sort_at, round_id=key,
        filled=any(c["filled"] for c in children),
        bought=bought if state != "RECONCILING" or bought else None,
        sold=sold if state != "RECONCILING" or sold else None,
        remaining=remaining if state != "RECONCILING" else None,
        net_profit=_number(progress.get("net_profit")) if state == "COMPLETED" else None,
        completed_at_ms=(last_sell or sort_at or None) if state == "COMPLETED" else None,
        order_count=len(children), execution_count=sum(c.get("execution_count", 0) for c in children),
        session=terms.get("session"), reason=progress.get("reason"), controls=controls,
    )


async def _load_ledger(state):
    ledger = state.stocks_ledger
    schema = ledger.SCHEMA
    # All cards and their counts come from one ledger snapshot. Fills are loaded
    # individually only when a card opens, never as a side effect of paging.
    async with ledger._pool.acquire() as db, db.transaction(isolation="repeatable_read", readonly=True):
        orders = await db.fetch(f"""SELECT o.*,e.execution_base,e.last_execution_ms,e.execution_count
            FROM {schema}.managed_orders o LEFT JOIN (
                SELECT order_id,sum(quantity) AS execution_base,max(executed_at) AS last_execution_ms,
                       count(*) AS execution_count
                  FROM {schema}.equity_history_executions WHERE ownership='managed' GROUP BY order_id
            ) e ON e.order_id=o.exchange_order_id""")
        sessions = await db.fetch(f"SELECT * FROM {schema}.session_orders")
        schedules = await db.fetch(f"SELECT * FROM {schema}.scheduled_executors")
        intents = await db.fetch(f"SELECT * FROM {schema}.executor_intents")
        rounds = await db.fetch(f"SELECT id,terms,progress,created_at FROM {schema}.session_rounds")
    return orders, sessions, schedules, intents, rounds


def _ledger_cards(records, can_control):
    orders, sessions, schedules, intents, rounds = records
    session_by_client = {row["client_order_id"]: row for row in sessions}
    schedule_by_executor = {row["executor_id"]: row for row in schedules}
    intent_by_id = {row["executor_id"]: row for row in intents}
    client_ids = {row["client_order_id"] for row in orders}
    exchange_ids = {row["exchange_order_id"] for row in orders if row["exchange_order_id"]}
    items, round_children, by_executor = {}, defaultdict(list), defaultdict(list)

    def add_order(order, session):
        eid = order["executor_id"] if order is not None else session["id"]
        item = _managed_order(order, session, intent_by_id.get(eid), schedule_by_executor.get(eid), can_control)
        items[item["key"]] = item
        by_executor[eid].append(item)
        if item["round_id"]:
            round_children[item["round_id"]].append(item)

    for order in orders:
        add_order(order, session_by_client.get(order["client_order_id"]))
    for session in sessions:
        if session["client_order_id"] not in client_ids:
            add_order(None, session)
    for intent in intents:
        eid = intent["executor_id"]
        owned = by_executor.get(eid)
        if not owned:
            item = _standalone_intent(intent, schedule_by_executor.get(eid), can_control)
            round_id = _object(intent["config"]).get("round_id")
            if round_id:
                item["round_id"] = round_id
                item["controls"] = []
                round_children[round_id].append(item)
            items[item["key"]] = item
        elif intent["executor_type"] == "position_executor" and intent["status"] in ACTIVE_INTENT_STATES:
            latest = max(owned, key=_sort_key)
            latest["pending"] = True
            latest["executor_state"] = intent["status"]
            if can_control and intent["status"] != "CLOSING" and not latest["controls"]:
                latest["controls"] = _executor_controls(intent)

    aliases = set()
    for row in rounds:
        progress = _object(row["progress"])
        aliases.update(progress.get("operations", {}))
        children = round_children[row["id"]]
        by_session = {c.get("session_order_id") for c in children}
        for child in progress.get("children", []):
            if child["id"] in by_session:
                continue
            # A prepared child can predate an actual order registration.
            item = _card(f"session:{child['id']}", "order", "managed", _object(row["terms"]).get("symbol"),
                         _state(child["state"]), side=child.get("side"), round_id=row["id"],
                         session_order_id=child["id"], quantity=_number(child.get("size")),
                         price=_number(child.get("price")), execution_count=0, last_execution_at_ms=None, controls=[])
            children.append(item)
            items[item["key"]] = item
        card = _round(row, children, can_control)
        items[card["key"]] = card
    return items, round_children, client_ids, exchange_ids, aliases


def _external_order(order):
    status = _state(order.get("status"))
    if status not in VENUE_STATES:
        status = "RECONCILING"
    quantity = _number(order.get("qty"))
    filled_qty = _number(order.get("filledQty"))
    if filled_qty is not None and filled_qty < 0:
        filled_qty = None
        status = "RECONCILING"
    if status in {"FILLED", "PARTIALLY_FILLED"} and not filled_qty:
        status = "RECONCILING"
    updated = _ms(order.get("updatedAt") or order.get("createdAt"))
    return _card(
        f"external:{order['orderId']}", "order", "external", order.get("symbol"), status,
        side=order.get("side"), sort_at_ms=updated, filled=bool(filled_qty and filled_qty > 0),
        completed_at_ms=(updated or None) if status in TERMINAL else None,
        client_order_id=order.get("clientOrderId"), exchange_order_id=order["orderId"],
        order_type=order.get("orderType"), session=order.get("session"), quantity=quantity, filled_qty=filled_qty,
        remaining_qty=max(ZERO, quantity-filled_qty) if quantity is not None and filled_qty is not None else None,
        price=_number(order.get("avgFilledPrice") or order.get("limitPrice")), fee=_number(order.get("fee")), controls=[],
    )


async def _external_cards(state, end_ms, client_ids, exchange_ids, view, unresolved_pairs):
    client = state.stocks_read_client
    reads = [client.open_orders()]
    if view != "pending":
        reads.append(client.order_history(limit=None, start_ms=max(0, end_ms-EXTERNAL_WINDOW_MS), end_ms=end_ms))
    results = await asyncio.gather(*reads, return_exceptions=True)
    rows, warnings = {}, set()
    for index, result in enumerate(results):
        source_warning = ("币安未结委托" if index == 0 else "币安账户委托历史") + "待核对"
        if not isinstance(result, list):
            warnings.add(source_warning)
            continue
        for order in result:
            if not isinstance(order, dict) or not isinstance(order.get("orderId"), str) or not order["orderId"]:
                warnings.add(source_warning)
                continue
            oid, cid = order.get("orderId"), order.get("clientOrderId")
            if cid is not None and not isinstance(cid, str):
                warnings.add(source_warning)
                continue
            if oid in exchange_ids or cid in client_ids:
                continue
            if ((cid and cid.startswith(state.stocks_ledger.order_prefix))
                    or (not cid and (order.get("symbol"), order.get("side")) in unresolved_pairs)):
                warnings.add("部分币安委托正在按原编号核对")
                continue
            item = _external_order({"status": "NEW", **order} if index == 0 else order)
            previous = rows.get(item["key"])
            if previous is None or (item["sort_at_ms"], not item["pending"]) > (
                previous["sort_at_ms"], not previous["pending"]
            ):
                rows[item["key"]] = item
    return list(rows.values()), sorted(warnings)


def _sort_key(item):
    return item["sort_at_ms"], item["key"]


def _cursor(view, round_id, end_ms, item):
    data = json.dumps([view, round_id, end_ms, *_sort_key(item)], separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _decode_cursor(cursor, view, round_id):
    try:
        previous_view, previous_round, end_ms, at_ms, key = json.loads(
            base64.b64decode(cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True)
        )
        if (previous_view != view or previous_round != round_id or type(end_ms) is not int
                or not 0 < end_ms <= time.time_ns() // 1_000_000
                or type(at_ms) is not int or at_ms < 0 or not isinstance(key, str)):
            raise ValueError()
    except (ValueError, TypeError, UnicodeError, binascii.Error):
        raise ValueError("订单分页条件已变化，请刷新") from None
    return end_ms, (at_ms, key)


def _can_control(state):
    return (state.stocks_settings.mode == "LIVE" and getattr(state, "stocks_economic_authorized", False)
            and not getattr(state, "stocks_reconcile_only", False))


async def order_feed(state, view, cursor=None, round_id=None, intent_ids=()):
    end_ms, boundary = _decode_cursor(cursor, view, round_id) if cursor else (time.time_ns() // 1_000_000, None)
    items, children, client_ids, exchange_ids, aliases = _ledger_cards(await _load_ledger(state), _can_control(state))
    for item in items.values():
        aliases.update(item.get(k) for k in (
            "round_id", "executor_id", "schedule_id", "session_order_id", "client_order_id", "exchange_order_id",
        ))
    occupied = set(children) & {item["round_id"] for item in items.values() if item["kind"] == "round"}
    if round_id:
        item = items.get(f"round:{round_id}")
        if item is None:
            raise KeyError(round_id)
        cards, warnings = [item], []
    else:
        cards = [i for i in items.values() if i["kind"] == "round" or i.get("round_id") not in occupied]
        unresolved_pairs = {(i["symbol"], i["side"]) for i in items.values()
                            if i["kind"] == "order" and i.get("client_order_id") and not i.get("exchange_order_id")
                            and i["state"] in {"PENDING", "SUBMITTING", "UNKNOWN", "RECONCILING"}}
        external, warnings = await _external_cards(state, end_ms, client_ids, exchange_ids, view, unresolved_pairs)
        cards.extend(external)
    if view == "pending":
        cards = [i for i in cards if i["pending"]]
    elif view == "filled":
        cards = [i for i in cards if i["filled"]]
    if boundary is not None:
        cards = [i for i in cards if _sort_key(i) < boundary]
    cards.sort(key=_sort_key, reverse=True)
    page = [dict(i, cursor=_cursor(view, round_id, end_ms, i)) for i in cards[:PAGE_SIZE]]
    return dict(items=page, next_cursor=page[-1]["cursor"] if len(cards) > PAGE_SIZE else None, warnings=warnings,
                matched_intent_ids=sorted(aliases.intersection(intent_ids)), runtime_mode=state.stocks_settings.mode)


async def _managed_details(state, orders):
    exchange_ids = [i["exchange_order_id"] for i in orders if i.get("exchange_order_id")]
    by_order = defaultdict(list)
    if exchange_ids:
        schema = state.stocks_ledger.SCHEMA
        records = await state.stocks_ledger._pool.fetch(f"""SELECT execution_id,order_id,executed_at,side,quantity,price
            FROM {schema}.equity_history_executions WHERE ownership='managed' AND order_id=ANY($1::text[])
            ORDER BY executed_at,execution_id""", exchange_ids)
        for row in records:
            by_order[row["order_id"]].append(dict(id=row["execution_id"], at_ms=row["executed_at"], side=row["side"],
                                                 quantity=row["quantity"], price=row["price"]))
    return [dict(i, executions=by_order[i.get("exchange_order_id")]) for i in orders]


async def order_detail(state, key):
    items, children, _, _, _ = _ledger_cards(await _load_ledger(state), _can_control(state))
    mode = state.stocks_settings.mode
    item = items.get(key)
    if item is None and key.startswith("external:"):
        exchange_id = key.split(":", 1)[1]
        item = next((i for i in items.values() if i.get("exchange_order_id") == exchange_id), None)
        if item is None:
            try:
                raw = await state.stocks_read_client.order_detail(order_id=exchange_id)
            except BinanceOrderNotFoundError:
                raise KeyError(key) from None
            if (raw.get("clientOrderId") or "").startswith(state.stocks_ledger.order_prefix):
                raise ValueError("币安委托归属待核对")
            item = _external_order(raw)
            executions = {}
            for trade in raw.get("trades") or []:
                execution_id = trade.get("executionId")
                if execution_id:
                    executions[execution_id] = dict(id=execution_id, at_ms=_ms(trade.get("executionAt")),
                                                     side=item["side"], quantity=_number(trade.get("qty")),
                                                     price=_number(trade.get("price")))
            return dict(item, runtime_mode=mode, orders=[dict(item, executions=list(executions.values()))],
                        warnings=[])
    if item is None:
        # A queued card may have become an order while the screen was open.
        field = {"schedule": "schedule_id", "executor": "executor_id"}.get(key.partition(":")[0])
        if field:
            item = max((i for i in items.values() if i.get(field) == key.partition(":")[2]), key=_sort_key, default=None)
    if item is None:
        raise KeyError(key)
    related = children[item["round_id"]] if item["kind"] == "round" else [item]
    orders = await _managed_details(state, sorted(related, key=_sort_key))
    warnings = ["部分逐笔成交明细待核对"] if any(
        i["filled"] and sum((row["quantity"] for row in i["executions"]), ZERO) != i["filled_qty"] for i in orders
    ) else []
    return dict(item, key=key, runtime_mode=mode, orders=orders, warnings=warnings)
