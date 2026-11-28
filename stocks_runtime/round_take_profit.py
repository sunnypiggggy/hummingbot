"""Verified, per-round authorization to migrate or resume take-profit orders."""

import asyncio
import hashlib
import hmac
import json
from decimal import Decimal

from hummingbot.connector.exchange.binance_stocks.binance_stocks_fills import cumulative_fill
from stocks_runtime.adoption import wallet_evidence
from stocks_runtime.executor_config import session_round_owner
from stocks_runtime.ledger import LedgerConflict, LedgerUnavailable
from stocks_runtime.session_orders import amount_text, common_increment
from stocks_runtime.session_rounds import (
    AFTER_BUYS, CENT, TERMINAL, ZERO, decimal, early_take_profit_action, estimated_exit, price_target,
    take_profit_timing,
)


ENABLE = "early-take-profit"
CANCEL = "early-take-profit/cancel"
FILL_FIELDS = ("cumulative_base", "cumulative_quote", "cumulative_fee")


async def _candidate(service, key):
    terms, progress = await service._load(key)
    policy = service.orders.state.stocks_policy
    if not policy.new_risk_ready() or terms["symbol"] not in policy.symbols:
        raise LedgerUnavailable("等待资金钱包、证券规则与成交对账")
    mode = early_take_profit_action(terms, progress)
    if mode is None:
        raise LedgerConflict("本轮尚有未完成买档、待核对委托，或当前状态无需迁移或恢复")
    children = progress["children"]
    rules = progress.get("projection_rules", {})
    if not rules.get("tick_size"):
        raise LedgerUnavailable("报价步长待核实")

    schema = service.ledger.SCHEMA
    async with service.ledger._pool.acquire() as db:
        stored = await db.fetch(f"SELECT id FROM {schema}.session_orders WHERE request->>'round_id'=$1", key)
    known = {r["id"] for r in stored}
    if not known <= {c["id"] for c in children}:
        raise LedgerConflict("原策略存在未核实的委托")
    buy_shares = sell_shares = cost = proceeds = ZERO
    receipts = []
    for child in children:
        fills = tuple(decimal(child[field]) for field in FILL_FIELDS)
        row = await service.child_record(child["id"]) if child["id"] in known else None
        if row is not None:
            if (not row["accounting_verified"] or row["state"] not in TERMINAL
                    or row["request"].get("round_id") != key or row["symbol"] != terms["symbol"]
                    or row["side"] != child["side"] or row["request"]["session"] != terms["session"]
                    or row["exchange_order_id"] and row["locked_price"] != decimal(child["price"])
                    or tuple(row[field] for field in FILL_FIELDS) != fills
                    or row.get("exchange_order_id") != child.get("exchange_order_id")):
                raise LedgerConflict("原子单与累计成交或费用不一致")
            if row["exchange_order_id"]:
                receipts.append((row["exchange_order_id"], row["client_order_id"], child["side"],
                                 row["venue_status"], str(row["locked_price"]), *map(amount_text, fills)))
        elif child.get("registered") or child["state"] == "FILLED":
            raise LedgerConflict("原委托编号待核实")
        if (row is None or not row["exchange_order_id"]) and any(fills):
            raise LedgerConflict("有成交的委托缺少币安编号")
        base, quote, fee = fills
        if child["side"] == "BUY":
            buy_shares += base
            cost += quote + fee
        else:
            sell_shares += base
            proceeds += quote - fee

    shares = buy_shares - sell_shares
    if (shares <= 0 or shares != decimal(progress["qty"]) or cost != decimal(progress["buy_cost"])
            or proceeds != Decimal(progress["sale_net"]) or len({r[0] for r in receipts}) != len(receipts)):
        raise LedgerConflict("策略剩余股数、成本或成交编号待核实")
    target = price_target(terms, buy_shares, cost, shares, proceeds, common_increment(decimal(rules["tick_size"]), CENT))
    fingerprint = hashlib.sha256(json.dumps({"terms": terms, "mode": mode, "target": amount_text(target),
        "children": [(c["id"], c["state"]) for c in children], "receipts": receipts}, sort_keys=True).encode()).hexdigest()
    result = dict(id=key, allowed=True, mode=mode, symbol=terms["symbol"], session=terms["session"],
                  shares=amount_text(shares), target=amount_text(target), sale_net=amount_text(proceeds), evidence=fingerprint,
                  estimated_exit=estimated_exit(shares, target, cost, proceeds),
                  take_profit_timing=AFTER_BUYS if mode == "MIGRATE" else take_profit_timing(terms, progress))
    return result, progress, receipts


async def _signed_wallet(service, result, receipts):
    client = service.orders.state.stocks_read_client
    symbol = result["symbol"]
    if await client.open_orders(symbol):
        raise LedgerConflict("该标的仍有币安在途委托，等待核实")
    details = await asyncio.gather(*(client.order_detail(order_id=r[0]) for r in receipts))
    for (oid, cid, side, status, price, *fills), detail in zip(receipts, details):
        venue_status = detail.get("status")
        if venue_status == "CANCELLED":
            venue_status = "CANCELED"
        if (detail.get("orderId") != oid or detail.get("clientOrderId") != cid or detail.get("side") != side
                or detail.get("symbol") != symbol or venue_status != status
                or detail.get("session", detail.get("tradingSession")) != result["session"]
                or decimal(detail.get("limitPrice")) != decimal(price)
                or cumulative_fill(detail) != tuple(map(Decimal, fills))):
            raise LedgerConflict("币安原委托、成交或手续费与账本不一致")
    snapshot = await client.funding_snapshot()
    try:
        free, _, _ = wallet_evidence(snapshot, symbol, service.ledger.freshness_seconds)
    except (ValueError, KeyError, ArithmeticError) as exc:
        raise LedgerUnavailable("币安签名钱包股数待核实") from exc
    if free < Decimal(result["shares"]):
        raise LedgerConflict("币安可用股数低于本轮核实库存")
    return snapshot


async def _check_owned(service, db, result, snapshot, *, lock=False):
    schema = service.ledger.SCHEMA
    free, total, observed = wallet_evidence(snapshot, result["symbol"], service.ledger.freshness_seconds)
    shares = Decimal(result["shares"])
    row = await db.fetchrow(f"SELECT total_base,available_base FROM {schema}.inventory_lots "
                            "WHERE owner_id=$1 AND symbol=$2" + (" FOR UPDATE" if lock else ""),
                            session_round_owner(result["id"]), result["symbol"])
    assigned = await db.fetchval(f"SELECT COALESCE(SUM(total_base),0) FROM {schema}.inventory_lots WHERE symbol=$1",
                                 result["symbol"])
    if not row or row["total_base"] != shares or row["available_base"] != shares or free < shares or total < assigned:
        raise LedgerConflict("策略专属库存、预留与币安资金钱包不一致")
    return dict(available=amount_text(free), total=amount_text(total), observed_at_ms=observed)


async def preview_change(service, key):
    result, _, receipts = await _candidate(service, key)
    snapshot = await _signed_wallet(service, result, receipts)
    async with service.ledger._pool.acquire() as db:
        await _check_owned(service, db, result, snapshot)
    return result


async def enable(service, key, operation_id, evidence):
    service._require_mutation()
    schema = service.ledger.SCHEMA
    audit_key = f"round-take-profit:{key}:{operation_id}"

    async def replay(progress):
        previous = progress.get("operations", {}).get(operation_id)
        if previous is None:
            return False
        saved = await service.ledger._pool.fetchval(f"SELECT payload->>'evidence' FROM {schema}.audit_events WHERE event_id=$1",
                                                    audit_key)
        if previous != ENABLE or saved != evidence:
            raise LedgerConflict("操作编号已绑定其他参数")
        return True

    async with service.lock:
        _, progress = await service._load(key)
        if await replay(progress):
            return await service.get(key)
        result, _, receipts = await _candidate(service, key)
    if not hmac.compare_digest(evidence, result["evidence"]):
        raise LedgerConflict("止盈条款或成交已更新，请重新预检")
    snapshot = await _signed_wallet(service, result, receipts)
    async with service.lock, service.orders.lock:
        _, progress = await service._load(key)
        if await replay(progress):
            return await service.get(key)
        current, progress, _ = await _candidate(service, key)
        if current != result:
            raise LedgerConflict("确认期间策略已更新，请重新预检")
        async with service.ledger._pool.acquire() as db, db.transaction():
            await db.execute("SELECT pg_advisory_xact_lock($1)", service.ledger.TX_LOCK_ID)
            if not await db.fetchval(f"SELECT live_authorized AND NOT external_activity_latched FROM {schema}.runtime_state WHERE singleton"):
                raise LedgerUnavailable("实盘授权或成交对账不可用")
            wallet = await _check_owned(service, db, result, snapshot, lock=True)
            progress.setdefault("operations", {})[operation_id] = ENABLE
            if result["mode"] == "MIGRATE":
                progress["take_profit_timing_override"] = AFTER_BUYS
                progress["resting_take_profit"] = True
            else:
                progress["take_profit_paused"] = False
                progress["take_profit_resumed_from"] = progress["children"][-1]["id"]
            await service._save(key, progress, db)
            await db.execute(f"INSERT INTO {schema}.audit_events(event_id,event_type,severity,payload) "
                             "VALUES($1,'SESSION_ROUND_TAKE_PROFIT_AUTHORIZED','INFO',$2::jsonb)",
                             audit_key, json.dumps({**result, "receipts": receipts, "operation_id": operation_id,
                                                    "wallet": wallet}))
    return await service.get(key)


async def cancel(service, key, operation_id, child_id):
    service._require_mutation()
    async with service.lock, service.orders.lock:
        _, progress = await service._load(key)
        operations = progress.setdefault("operations", {})
        if existing := operations.get(operation_id):
            if existing != CANCEL or progress.get("take_profit_cancellations", {}).get(operation_id) != child_id:
                raise LedgerConflict("撤单编号已绑定其他委托")
            return await service.get(key)
        row = await service.child_record(child_id)
        if (progress.get("force_close") or row is None or row["request"].get("round_id") != key
                or row["side"] != "SELL" or row["state"] not in {"OPEN", "PARTIALLY_FILLED"}
                or row["cancel_requested"] or not row["accounting_verified"]
                or not any(c["id"] == child_id and not c.get("force_close") and c["state"] not in TERMINAL
                           for c in progress["children"])):
            raise LedgerConflict("原止盈挂单已变化，请重新预检")
        async with service.ledger._pool.acquire() as db, db.transaction():
            status = await db.execute(f"UPDATE {service.orders.table} SET cancel_requested=TRUE,updated_at=now() "
                                      "WHERE id=$1 AND NOT cancel_requested AND state=ANY($2::text[])",
                                      child_id, ["OPEN", "PARTIALLY_FILLED"])
            if status != "UPDATE 1":
                raise LedgerConflict("原止盈挂单已变化，请重新预检")
            operations[operation_id] = CANCEL
            progress.setdefault("take_profit_cancellations", {})[operation_id] = child_id
            progress.update(take_profit_paused=True, reason="等待止盈撤单与最终成交核对")
            await service._save(key, progress, db)
    return await service.get(key)
