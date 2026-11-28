"""Explicit custody of an existing direct-equity holding, with no entry order."""

from __future__ import annotations

import asyncio
import json
import re
import time
from decimal import Decimal

from stocks_runtime.executor_config import build_position_executor_config, normalize_executor_config


SOURCE = "binance_funding_wallet"


def decimal_value(value, *, positive=False):
    number = Decimal(str(value))
    if not number.is_finite() or number < 0 or (positive and not number):
        raise ValueError("Expected a finite positive amount" if positive else "Expected a non-negative amount")
    return number


def _wallet_row_amounts(row):
    amounts = [decimal_value(row[key]) for key in ("available", "locked", "freeze", "withdrawing")]
    total = sum(amounts)
    if "total" in row and decimal_value(row["total"]) != total:
        raise ValueError("Funding Wallet components do not reconcile")
    return amounts[0], total


def wallet_evidence(snapshot, symbol, max_age, now=None, *, legacy_symbol=None):
    if not snapshot or snapshot.get("source") != SOURCE:
        raise ValueError("A verified Funding Wallet stock balance is required")
    stamp = int(snapshot["observed_at_ms"])
    age = (time.time() if now is None else now) - stamp / 1000
    if not 0 <= age <= max_age:
        raise ValueError("Funding Wallet balance is stale")
    if "items" in snapshot:
        assets = {f"EQ_{symbol}"}
        if legacy_symbol:
            assets.add(f"EQ_{legacy_symbol}")
        matches = [row for row in snapshot["items"] if row.get("asset") in assets]
        if not matches or len({row["asset"] for row in matches}) != len(matches):
            raise ValueError("No unique direct-equity balance for this symbol")
        balances = [_wallet_row_amounts(row) for row in matches]
        funded = [(free, total) for free, total in balances if total]
        if len(funded) > 1:
            raise ValueError("Both current and legacy Funding Wallet balances require reconciliation")
        free, total = funded[0] if funded else balances[0]
    else:
        row = snapshot
        if row.get("symbol", symbol) != symbol or row.get("asset", f"EQ_{symbol}") != f"EQ_{symbol}":
            raise ValueError("Funding Wallet symbol mismatch")
        free, total = _wallet_row_amounts(row)
    return free, total, stamp


async def initialize_adoptions(connection, schema):
    await connection.execute(
        f"""
      CREATE TABLE IF NOT EXISTS {schema}.live_adoptions (
        executor_id TEXT PRIMARY KEY REFERENCES {schema}.executor_intents(executor_id),
        symbol TEXT NOT NULL, quantity NUMERIC NOT NULL, cost_basis NUMERIC NOT NULL,
        entry_mark NUMERIC NOT NULL, accepted_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
        evidence JSONB NOT NULL, config JSONB NOT NULL, phase TEXT NOT NULL,
        state JSONB NOT NULL DEFAULT '{{}}', reason TEXT);
      ALTER TABLE {schema}.managed_orders ADD COLUMN IF NOT EXISTS sell_lot_reserved BOOLEAN NOT NULL DEFAULT FALSE;
      ALTER TABLE {schema}.managed_orders ADD COLUMN IF NOT EXISTS position_role TEXT;
      ALTER TABLE {schema}.managed_orders ADD COLUMN IF NOT EXISTS first_fill_at TIMESTAMPTZ;
      CREATE TABLE IF NOT EXISTS {schema}.live_position_checkpoints (
        executor_id TEXT PRIMARY KEY REFERENCES {schema}.executor_intents(executor_id),
        state JSONB NOT NULL, phase TEXT NOT NULL, reason TEXT, updated_at TIMESTAMPTZ NOT NULL DEFAULT now());
      ALTER TABLE {schema}.executor_intents ADD COLUMN IF NOT EXISTS release_requested TEXT
    """
    )


def _record(row):
    result = dict(row)
    for key in ("config", "evidence", "state"):
        if isinstance(result.get(key), str):
            result[key] = json.loads(result[key])
    result["status"] = result["phase"]
    return result


async def mark_finished(db, schema, executor_id, outcome):
    """Keep ambiguous orders frozen even if the executor already stopped."""
    s = schema
    unresolved = await db.fetchval(f"""SELECT EXISTS(SELECT 1 FROM {s}.managed_orders o
      JOIN {s}.executor_intents i USING(executor_id)
      WHERE (o.executor_id=$1 OR i.source_owner=$1)
      AND o.status NOT IN ('FILLED','CANCELED','EXPIRED','REJECTED','FAILED'))""", executor_id)
    await db.execute(
        f"UPDATE {s}.live_position_checkpoints SET phase=$2,reason=$3 WHERE executor_id=$1",
        executor_id, "RECONCILING" if unresolved else "FINISHED", outcome)
    await db.execute(f"""UPDATE {s}.live_adoptions a SET reason=$3,
      phase=CASE WHEN $2 THEN 'RECONCILING' WHEN l.total_base=0 THEN 'CLOSED'
                 WHEN $3='POSITION_HOLD' THEN 'RELEASED' ELSE 'REVIEW_REQUIRED' END
      FROM {s}.inventory_lots l WHERE a.executor_id=$1 AND l.owner_id=a.executor_id AND l.symbol=a.symbol""",
      executor_id, unresolved, outcome)


class LiveAdoptions:
    def __init__(self, ledger):
        self.ledger = ledger
        self.lock = asyncio.Lock()

    async def preview(self, executor_id, symbol, quantity, reference_price, protection, evidence):
        return await self._claim(executor_id, symbol, quantity, reference_price, protection, evidence, False)

    async def confirm(self, executor_id, symbol, quantity, reference_price, protection, evidence):
        return await self._claim(executor_id, symbol, quantity, reference_price, protection, evidence, True)

    async def _claim(self, executor_id, symbol, quantity, reference_price, protection, evidence, commit):
        s = self.ledger.SCHEMA
        if s != "binance_stocks":
            raise ValueError("Stock adoption is restricted to the LIVE ledger")
        symbol = symbol.upper()
        if not re.fullmatch(r"[A-Z][A-Z0-9.]{0,14}", symbol) or not re.fullmatch(
            r"[a-zA-Z0-9_-]{8,64}", executor_id
        ):
            raise ValueError("Invalid stock symbol or adoption ID")
        quantity = decimal_value(quantity, positive=True)
        cost = decimal_value(reference_price, positive=True)
        config = build_position_executor_config(
            executor_id=executor_id,
            symbol=symbol,
            amount=quantity,
            entry_order_type="LIMIT",
            entry_price=cost,
            stop_loss=protection["stop_loss"],
            time_limit=protection["time_limit"],
            take_profit=protection.get("take_profit"),
            trailing_activation=protection.get("trailing_activation"),
            trailing_delta=protection.get("trailing_delta"),
        )
        config = normalize_executor_config(config)
        async with self.ledger._pool.acquire() as db, db.transaction():
            await db.execute("SELECT pg_advisory_xact_lock($1)", self.ledger.TX_LOCK_ID)
            existing = await db.fetchrow(f"SELECT * FROM {s}.live_adoptions WHERE executor_id=$1", executor_id)
            if existing:
                result = _record(existing)
                if result["config"] != config:
                    raise ValueError("Adoption ID already used with different parameters")
                return {**result, "idempotent_replay": True}
            if await db.fetchval(
                f"SELECT EXISTS(SELECT 1 FROM {s}.executor_intents WHERE executor_id=$1)", executor_id
            ):
                raise ValueError("This ID already belongs to another stock executor")
            if commit and not await db.fetchval(
                f"SELECT live_authorized FROM {s}.runtime_state WHERE singleton"
            ):
                raise ValueError("LIVE execution has not been authorized")
            free, total, stamp = wallet_evidence(evidence, symbol, self.ledger.freshness_seconds)
            current_free, current_total, _ = wallet_evidence(
                self.ledger.funding_snapshot, symbol, self.ledger.freshness_seconds
            )
            if (free, total) != (current_free, current_total):
                raise ValueError("Stock balance changed during preview; refresh this holding")
            mark = decimal_value(evidence.get("mark_bid"), positive=True)
            assigned = await db.fetchval(
                f"SELECT COALESCE(sum(total_base),0) FROM {s}.inventory_lots WHERE symbol=$1", symbol
            )
            assigned += await self.ledger._wallet_sell_remaining(db, symbol)
            # Existing managed shares must never be allocated again, even if the
            # exchange has not yet reflected a concurrent order in its balance.
            # The wallet does not identify which owner a frozen share belongs
            # to. Allocate only free shares left after existing managed claims.
            available = max(Decimal(0), free - assigned)
            if quantity > available:
                raise ValueError(f"Only {available} unassigned {symbol} shares are available")
            if await db.fetchval(
                f"""SELECT EXISTS(SELECT 1 FROM {s}.managed_orders WHERE symbol=$1
                 AND (updated_at >= to_timestamp($2::double precision / 1000) OR
                   (side='SELL' AND status NOT IN ('CANCELED','FILLED','FAILED','REJECTED','EXPIRED'))))""",
                symbol,
                stamp,
            ):
                raise ValueError("Stock orders changed since the balance was read; refresh the preview")
            result = {
                "executor_id": executor_id,
                "symbol": symbol,
                "quantity": quantity,
                "available": available,
                "cost_basis": cost,
                "entry_mark": mark,
                "config": config,
                "status": "PREVIEW",
                "would_submit": False,
                "evidence": evidence,
            }
            if not commit:
                return result
            encoded = json.dumps(config, default=str)
            # ADOPT is neither a new BUY nor a pending SELL. The new lot is the
            # only exposure. A future SELL has this executor as its source owner.
            await db.execute(
                f"""INSERT INTO {s}.executor_intents
              (executor_id,executor_type,symbol,side,requested_base,estimated_notional,status,config)
              VALUES($1,'position_executor',$2,'ADOPT',$3,0,'RUNNING',$4::jsonb)""",
                executor_id,
                symbol,
                quantity,
                encoded,
            )
            await db.execute(
                f"""INSERT INTO {s}.inventory_lots (owner_id,symbol,total_base,available_base,cost_quote)
              VALUES($1,$2,$3,$3,$4)""",
                executor_id,
                symbol,
                quantity,
                quantity * mark,
            )
            saved = await db.fetchrow(
                f"""INSERT INTO {s}.live_adoptions
              (executor_id,symbol,quantity,cost_basis,entry_mark,evidence,config,phase)
              VALUES($1,$2,$3,$4,$5,$6::jsonb,$7::jsonb,'PENDING') RETURNING *""",
                executor_id,
                symbol,
                quantity,
                cost,
                mark,
                json.dumps(evidence, default=str),
                encoded,
            )
            await db.execute(
                f"""INSERT INTO {s}.audit_events(event_id,event_type,severity,payload)
              VALUES($1,'STOCK_POSITION_ADOPTED','INFO',$2::jsonb)""",
                f"adoption:{executor_id}",
                json.dumps(
                    {
                        "executor_id": executor_id,
                        "symbol": symbol,
                        "quantity": str(quantity),
                        "observed_at_ms": stamp,
                    }
                ),
            )
            return {**_record(saved), "idempotent_replay": False}

    async def pending(self):
        async with self.ledger._pool.acquire() as db:
            rows = await db.fetch(
                f"""SELECT * FROM {self.ledger.SCHEMA}.live_adoptions
              WHERE phase IN ('PENDING','ACTIVE','RECONCILING') ORDER BY accepted_at"""
            )
            return [_record(r) for r in rows]

    async def get(self, executor_id):
        async with self.ledger._pool.acquire() as db:
            row = await db.fetchrow(
                f"SELECT * FROM {self.ledger.SCHEMA}.live_adoptions WHERE executor_id=$1", executor_id
            )
        return _record(row) if row else None

    async def checkpoint_executor(self, executor_id, executor):
        if not hasattr(executor, "synchronize_managed_remaining"):
            return
        state = executor.recovery_checkpoint()
        async with self.ledger._pool.acquire() as db, db.transaction():
            s = self.ledger.SCHEMA
            await db.execute("SELECT pg_advisory_xact_lock($1)", self.ledger.TX_LOCK_ID)
            await db.execute(
                f"""INSERT INTO {s}.live_position_checkpoints AS old(executor_id,state,phase)
              VALUES($1,$2::jsonb,'ACTIVE') ON CONFLICT(executor_id) DO UPDATE
              SET state=excluded.state,updated_at=now()
              WHERE old.state IS DISTINCT FROM excluded.state AND old.phase='ACTIVE'""",
                executor_id,
                json.dumps(state, default=str),
            )

    async def set_phase(self, executor_id, phase, reason=None):
        async with self.ledger._pool.acquire() as db:
            await db.execute(
                f"""UPDATE {self.ledger.SCHEMA}.live_adoptions SET phase=$2,reason=$3
              WHERE executor_id=$1 AND phase NOT IN ('CLOSED','RELEASED')""",
                executor_id,
                phase,
                reason,
            )

    async def checkpoint(self, executor_id, state):
        async with self.ledger._pool.acquire() as db:
            await db.execute(
                f"""UPDATE {self.ledger.SCHEMA}.live_adoptions SET state=$2::jsonb
              WHERE executor_id=$1 AND state IS DISTINCT FROM $2::jsonb""",
                executor_id,
                json.dumps(state, default=str),
            )

    async def outstanding(self, executor_id):
        async with self.ledger._pool.acquire() as db:
            rows = await db.fetch(
                f"""SELECT o.* FROM {self.ledger.SCHEMA}.managed_orders o
              JOIN {self.ledger.SCHEMA}.executor_intents i USING(executor_id)
              WHERE (i.executor_id=$1 OR i.source_owner=$1) AND o.status<>ALL($2::text[])""",
                executor_id,
                ["FILLED", "CANCELED", "EXPIRED", "REJECTED", "FAILED"],
            )
            return [dict(r) for r in rows]

    async def finish_if_adopted(self, executor_id, close_type):
        async with self.ledger._pool.acquire() as db, db.transaction():
            await db.execute("SELECT pg_advisory_xact_lock($1)", self.ledger.TX_LOCK_ID)
            await mark_finished(db, self.ledger.SCHEMA, executor_id, close_type)

    async def recovery_records(self):
        """Retrieve the persisted entry state for native and adopted positions."""
        s = self.ledger.SCHEMA
        async with self.ledger._pool.acquire() as db:
            rows = await db.fetch(
                f"""
              SELECT i.executor_id,i.config,i.symbol,i.created_at, a.quantity,a.cost_basis,a.accepted_at,
                     COALESCE(c.state,a.state,'{{}}') AS state,
                     COALESCE(a.phase,c.phase,'RECONCILING') AS phase,
                     COALESCE(l.total_base,0) AS remaining
              FROM {s}.executor_intents i
              LEFT JOIN {s}.live_adoptions a USING(executor_id)
              LEFT JOIN {s}.live_position_checkpoints c USING(executor_id)
              LEFT JOIN {s}.inventory_lots l ON l.owner_id=i.executor_id AND l.symbol=i.symbol
              WHERE i.executor_type='position_executor' AND i.release_requested IS NULL AND
                ((a.executor_id IS NOT NULL AND a.phase IN ('PENDING','ACTIVE','RECONCILING')
                  AND i.status IN ('RUNNING','EXIT_PENDING','CLOSING')) OR
                 (a.executor_id IS NULL AND i.status IN ('RUNNING','EXIT_PENDING','CLOSING')
                  AND COALESCE(c.phase,'')<>'FINISHED'))
              ORDER BY i.created_at"""
            )
            return [_record(r) for r in rows]

    async def mark_recovery(self, executor_id, phase, reason=None):
        async with self.ledger._pool.acquire() as db, db.transaction():
            s = self.ledger.SCHEMA
            await db.execute("SELECT pg_advisory_xact_lock($1)", self.ledger.TX_LOCK_ID)
            await db.execute(
                f"""INSERT INTO {s}.live_position_checkpoints(executor_id,state,phase,reason)
              VALUES($1,'{{}}',$2,$3) ON CONFLICT(executor_id) DO UPDATE SET phase=$2,reason=$3""",
                executor_id,
                phase,
                reason,
            )
            await db.execute(
                f"""UPDATE {s}.live_adoptions SET phase=$2,reason=$3 WHERE executor_id=$1
              AND phase NOT IN ('CLOSED','RELEASED')""",
                executor_id,
                phase,
                reason,
            )

    async def orders(self, executor_id):
        async with self.ledger._pool.acquire() as db:
            rows = await db.fetch(
                f"""SELECT * FROM {self.ledger.SCHEMA}.managed_orders
              WHERE executor_id=$1 ORDER BY created_at,client_order_id""",
                executor_id,
            )
            return [dict(r) for r in rows]


async def _track_confirmed_order(app, connector, pair, row):
    detail = await app.state.stocks_read_client.order_detail(client_order_id=row["client_order_id"])
    return await track_confirmed_order(connector, pair, row, detail)


async def track_confirmed_order(connector, pair, row, detail):
    from hummingbot.connector.exchange.binance_stocks.binance_stocks_constants import ORDER_STATE
    from hummingbot.core.data_type.common import OrderType, TradeType
    from hummingbot.core.data_type.in_flight_order import InFlightOrder

    cid = row["client_order_id"]
    oid = row["exchange_order_id"]
    status = detail.get("orderStatus", detail.get("status"))
    if (
        not oid
        or detail.get("orderId") != oid
        or detail.get("clientOrderId") != cid
        or detail.get("side") != row["side"]
        or detail.get("symbol") != row["symbol"]
        or status not in {"NEW", "ACCEPTED", "OPEN", "PARTIALLY_FILLED"}
    ):
        raise ValueError("Existing stock order has not reached a confirmed open state")
    if cid in connector.in_flight_orders:
        tracked = connector.in_flight_orders[cid]
        if tracked.exchange_order_id != oid or tracked.trading_pair != pair:
            raise ValueError("Tracked stock order identity mismatch")
        return tracked
    price = decimal_value(detail.get("price"), positive=True) if row["order_type"] == "LIMIT" else Decimal("NaN")
    tracked = InFlightOrder(
        client_order_id=cid,
        exchange_order_id=oid,
        trading_pair=pair,
        order_type=OrderType[row["order_type"]],
        trade_type=TradeType[row["side"]],
        price=price,
        amount=row["requested_base"],
        creation_timestamp=row["created_at"].timestamp(),
        initial_state=ORDER_STATE[status],
    )
    # Seed the connector's counters from signed cumulative fills. This writes
    # only confirmed deltas in the idempotent ledger, with no exchange request.
    for update in await connector._trade_updates_from_detail(tracked, detail):
        tracked.update_with_trade_update(update)
    existing = connector.in_flight_orders.get(cid)
    if existing is not None:
        if existing.exchange_order_id != oid or existing.trading_pair != pair:
            raise ValueError("Tracked stock order identity mismatch")
        return existing
    connector._order_tracker.start_tracking_order(tracked)
    return tracked


def recovery_state(record, orders):
    """Rebuild holdings from confirmed orders; never recreate a BUY entry."""
    from stocks_runtime.ledger import TERMINAL_ORDER_STATES

    adopted = record["accepted_at"] is not None
    state = dict(record.get("state") or {})
    initial = record["quantity"] if adopted else Decimal(0)
    entry_quote = initial * record["cost_basis"] if adopted else Decimal(0)
    exit_base = exit_quote = fees = Decimal(0)
    pending = {}
    first_fill = record["accepted_at"].timestamp() if adopted else state.get("first_fill_timestamp")
    for row in orders:
        if row["side"] == "BUY" and adopted:
            raise ValueError("Adopted position contains an unexpected entry order")
        if row["status"] not in TERMINAL_ORDER_STATES:
            role = row["position_role"]
            if role not in {"open_order_id", "close_order_id", "take_profit_order_id"} or role in pending:
                raise ValueError("Stock order role cannot be recovered unambiguously")
            pending[role] = row
        else:
            fees += row["cumulative_fee"]
            if row["side"] == "BUY":
                initial += row["cumulative_base"]
                entry_quote += row["cumulative_quote"]
            else:
                exit_base += row["cumulative_base"]
                exit_quote += row["cumulative_quote"]
        if row["side"] == "BUY" and row["cumulative_base"] and row.get("first_fill_at"):
            candidate = row["first_fill_at"].timestamp()
            first_fill = min(first_fill, candidate) if first_fill else candidate
    if record["remaining"] and not first_fill:
        raise ValueError("First confirmed entry time is unavailable")
    if not adopted and not orders:
        raise ValueError("Native position has no confirmed stock order evidence")
    if not adopted and not state and record["config"]["triple_barrier_config"].get("trailing_stop"):
        raise ValueError("Trailing protection checkpoint is unavailable")
    for role in ("open_order_id", "close_order_id", "take_profit_order_id"):
        state[role] = pending[role]["client_order_id"] if role in pending else None
    status = state.get("status", "RUNNING")
    if status not in {"RUNNING", "SHUTTING_DOWN", "NOT_STARTED"}:
        raise ValueError("Position checkpoint is not resumable")
    if "close_order_id" in pending and status != "SHUTTING_DOWN":
        raise ValueError("In-flight close has no corresponding exit checkpoint")
    state.update(
        entry_filled_backup=str(initial),
        entry_quote_backup=str(entry_quote),
        exit_filled_backup=str(exit_base),
        exit_quote_backup=str(exit_quote),
        fees_quote_backup=str(fees),
        first_fill_timestamp=first_fill,
        recovered_entry_frozen=True,
        exit_only=adopted,
    )
    return state, pending


async def start_or_resume_adopted(app, record):
    from hummingbot.strategy_v2.models.base import RunnableStatus
    from utils.executor_log_capture import current_executor_id

    manager = app.state.stocks_adoptions
    service = app.state.executor_service
    executor_id = record["executor_id"]
    if executor_id in service._active_executors:
        return
    config = record["config"]
    symbol, pair = record["symbol"], config["trading_pair"]
    orders = await manager.orders(executor_id)
    state, pending = recovery_state(record, orders)
    if not record["remaining"] and not pending:
        await manager.finish_if_adopted(executor_id, "COMPLETED")
        await manager.ledger.release_intent(executor_id, "COMPLETED")
        return
    if record["remaining"]:
        _, total, _ = wallet_evidence(manager.ledger.funding_snapshot, symbol, manager.ledger.freshness_seconds)
        holdings = await manager.ledger.managed_positions()
        if symbol not in holdings or total < holdings[symbol].total:
            raise ValueError("Wallet cannot cover assigned stock ownership")
    connector = app.state.stocks_connector
    if pair not in connector.order_book_tracker.order_books and not await connector.add_trading_pair(pair):
        raise ValueError("Stock order book subscription is not ready")
    await service._prepare_market("stocks_managed", "binance_stocks", pair)
    if pair not in connector.trading_rules or not connector.latest_quote(symbol):
        raise ValueError("Stock market rules or current bid/ask are unavailable")
    interface = service._get_trading_interface("stocks_managed")
    cls, _, typed = service._validate_executor_config(config, default_timestamp=interface.current_timestamp)
    executor = cls(
        strategy=interface,
        config=typed,
        update_interval=service.update_interval,
        max_retries=service.max_retries,
    )
    if record["accepted_at"]:
        executor.adopt_existing_position(
            record["quantity"], record["cost_basis"], record["accepted_at"].timestamp()
        )
    for row in pending.values():
        await _track_confirmed_order(app, connector, pair, row)
    executor.restore_recovery_checkpoint(state)
    for role, attr in (
        ("open_order_id", "_open_order"),
        ("close_order_id", "_close_order"),
        ("take_profit_order_id", "_take_profit_limit_order"),
    ):
        tracked = getattr(executor, attr)
        if role in pending and (tracked is None or tracked.order is None):
            raise ValueError("Confirmed working order could not be attached to executor")
    executor.synchronize_managed_remaining(await manager.ledger.managed_total(executor_id, symbol))
    await manager.mark_recovery(executor_id, "ACTIVE")
    service._executor_metadata[executor_id] = {
        "account_name": "stocks_managed",
        "connector_name": "binance_stocks",
        "config": config,
        "controller_id": "stocks-runtime",
        "created_at": record["created_at"],
        "executor_type": "position_executor",
    }
    service._active_executors[executor_id] = executor
    token = current_executor_id.set(executor_id)
    try:
        resume_status = executor.status
        executor._status = RunnableStatus.NOT_STARTED
        executor.start()
        if resume_status == RunnableStatus.SHUTTING_DOWN:
            executor._status = resume_status
    except Exception:
        executor.stop()
        service._active_executors.pop(executor_id, None)
        service._executor_metadata.pop(executor_id, None)
        raise
    finally:
        current_executor_id.reset(token)


async def reconcile_adoptions(app):
    manager = getattr(app.state, "stocks_adoptions", None)
    history = getattr(app.state, "stocks_history", None)
    settings = app.state.stocks_settings
    if not (
        manager
        and settings.mode == "LIVE"
        and settings.live_authorized
        and settings.disclaimer_confirmed
        and history
        and history.ready
    ):
        return
    async with manager.lock:
        for record in await manager.recovery_records():
            executor_id = record["executor_id"]
            try:
                active = app.state.executor_service._active_executors.get(executor_id)
                if active:
                    await manager.checkpoint_executor(executor_id, active)
                else:
                    await start_or_resume_adopted(app, record)
            except Exception as exc:
                # Keep the holding and its reservations intact across failures.
                # Record only the error class, never raw signed API arguments.
                await manager.mark_recovery(executor_id, "RECONCILING", type(exc).__name__)
