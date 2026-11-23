"""Recover confirmed managed orders and check the account for new external trades."""

from __future__ import annotations

import asyncio
import time
from decimal import Decimal

from hummingbot.connector.exchange.binance_stocks.binance_stocks_fills import cumulative_fill


TERMINAL = {"FILLED", "CANCELED", "CANCELLED", "EXPIRED", "REJECTED"}
ORDER_STATES = TERMINAL | {"NEW", "ACCEPTED", "PARTIALLY_FILLED"}
WINDOW_MS = 86_400_000
OVERLAP_MS = 60_000


class HistoryReconciler:
    def __init__(self, ledger, baseline_ms, cursor_ms):
        self.ledger = ledger
        self.baseline_ms = baseline_ms
        self.last_complete_ms = cursor_ms
        self.status = "UNKNOWN"
        self.external_latched = False
        self._lock = asyncio.Lock()

    @classmethod
    async def initialize(cls, ledger, activation_ms):
        schema = ledger.SCHEMA
        async with ledger._pool.acquire() as db, db.transaction():
            await db.execute(f"""
                CREATE TABLE IF NOT EXISTS {schema}.equity_history_checkpoint (
                    singleton BOOLEAN PRIMARY KEY CHECK(singleton),
                    baseline_ms BIGINT NOT NULL, cursor_ms BIGINT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'UNKNOWN')
            """)
            await db.execute(f"""
                CREATE TABLE IF NOT EXISTS {schema}.equity_history_executions (
                    execution_id TEXT PRIMARY KEY, order_id TEXT NOT NULL, symbol TEXT NOT NULL,
                    side TEXT NOT NULL, executed_at BIGINT NOT NULL, quantity NUMERIC NOT NULL,
                    price NUMERIC NOT NULL, ownership TEXT NOT NULL)
            """)
            await db.execute(f"""
                INSERT INTO {schema}.equity_history_checkpoint(singleton,baseline_ms,cursor_ms)
                VALUES(TRUE,$1,$1) ON CONFLICT(singleton) DO NOTHING
            """, activation_ms)
            row = await db.fetchrow(f"SELECT * FROM {schema}.equity_history_checkpoint WHERE singleton")
            latched = await db.fetchval(f"SELECT external_activity_latched FROM {schema}.runtime_state WHERE singleton")
        instance = cls(ledger, row["baseline_ms"], row["cursor_ms"])
        instance.external_latched = bool(latched)
        return instance

    @property
    def ready(self):
        age_ms = int(time.time() * 1000) - self.last_complete_ms
        return self.status == "READY" and 0 <= age_ms <= 30_000

    async def _mark_unknown(self):
        self.status = "UNKNOWN"
        async with self.ledger._pool.acquire() as db:
            await db.execute(f"UPDATE {self.ledger.SCHEMA}.equity_history_checkpoint SET status='UNKNOWN' WHERE singleton")

    async def refresh(self, client):
        async with self._lock:
            try:
                return await self._refresh(client)
            except Exception:
                await self._mark_unknown()
                raise

    async def _managed_orders(self):
        async with self.ledger._pool.acquire() as db:
            orders = await db.fetch(f"""
                SELECT client_order_id,exchange_order_id,symbol,side,status
                FROM {self.ledger.SCHEMA}.managed_orders
            """)
        by_client = {row["client_order_id"]: row for row in orders}
        by_exchange = {}
        for row in orders:
            order_id = row["exchange_order_id"]
            if order_id:
                if order_id in by_exchange:
                    raise ValueError("conflicting managed equity order identities")
                by_exchange[order_id] = row
        return by_client, by_exchange

    async def tag_orders(self, records):
        if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
            raise ValueError("invalid Binance order list")
        by_client, by_exchange = await self._managed_orders()
        ids = [row["orderId"] for row in records if row.get("orderId")]
        async with self.ledger._pool.acquire() as db:
            rows = await db.fetch(f"""
                SELECT DISTINCT order_id FROM {self.ledger.SCHEMA}.equity_history_executions
                WHERE ownership='external' AND order_id=ANY($1::text[])
            """, ids)
        external = {row["order_id"] for row in rows}
        result = []
        for row in records:
            oid, cid = row.get("orderId"), row.get("clientOrderId")
            known = by_exchange.get(oid) or by_client.get(cid)
            managed = None
            if known and (not cid or cid == known["client_order_id"]) and (
                not known["exchange_order_id"] or oid == known["exchange_order_id"]
            ):
                managed = True
            elif not known and oid in external:
                managed = False
            result.append(dict(row, managed_by_this_runtime=managed,
                               external_inventory_ownership="not_applicable" if managed else "unknown"))
        return result

    @staticmethod
    def _match(detail, by_client, by_exchange, prefix):
        order_id = detail.get("orderId")
        client_id = detail.get("clientOrderId")
        if not isinstance(order_id, str) or not order_id:
            raise ValueError("unverified equity order identity")
        known = by_exchange.get(order_id) or by_client.get(client_id)
        if known:
            if ((known["exchange_order_id"] and known["exchange_order_id"] != order_id)
                    or client_id != known["client_order_id"]
                    or detail.get("side") != known["side"] or detail.get("symbol") != known["symbol"]):
                raise ValueError("conflicting managed equity order detail")
            return known
        if not isinstance(client_id, str) or not client_id or client_id.startswith(prefix):
            raise ValueError("equity order ownership is unresolved")
        return None

    async def _refresh(self, client):
        now = int(time.time() * 1000)
        if now < self.last_complete_ms:
            raise ValueError("equity history clock moved behind checkpoint")
        start = max(self.baseline_ms, self.last_complete_ms - OVERLAP_MS)
        end = min(now, start + WINDOW_MS)
        trades = await client.history_window("trade", start, end)
        orders = await client.history_window("order", start, end)
        by_client, by_exchange = await self._managed_orders()
        # The order endpoint can resolve ownership even when placement timed out
        # before the local exchange ID was saved. Query pending intents by their stable client ID.
        details = {}
        for known in by_client.values():
            if known["status"] not in TERMINAL and not known["exchange_order_id"]:
                detail = await client.order_detail(client_order_id=known["client_order_id"])
                details[detail["orderId"]] = detail
        order_ids = set(details)
        order_ids.update(row["orderId"] for row in trades)
        order_ids.update(row["orderId"] for row in orders if row["orderId"] in by_exchange)
        order_ids.update(oid for oid, row in by_exchange.items() if row["status"] not in TERMINAL)
        ownership = {}
        for order_id in order_ids:
            if order_id not in details:
                details[order_id] = await client.order_detail(order_id=order_id)
            detail = details[order_id]
            known = self._match(detail, by_client, by_exchange, self.ledger.order_prefix)
            if known:
                status = detail.get("status")
                if status not in ORDER_STATES:
                    raise ValueError("unrecognized managed equity order status")
                base, quote, fee = cumulative_fill(detail)
                await self.ledger.record_cumulative_fill(
                    client_order_id=known["client_order_id"], exchange_order_id=order_id,
                    cumulative_base=base, cumulative_quote=quote, cumulative_fee=fee, status=status,
                )
            ownership[order_id] = "managed" if known else "external"
        evidence = []
        for trade in trades:
            order_id = trade["orderId"]
            detail = details[order_id]
            ts = trade["executionAt"]
            quantity, price = Decimal(str(trade["qty"])), Decimal(str(trade["price"]))
            if (type(ts) is not int or not start <= ts <= end
                    or trade.get("symbol") != detail.get("symbol") or not trade.get("symbol")
                    or trade.get("side") != detail.get("side") or trade.get("side") not in {"BUY", "SELL"}
                    or not quantity.is_finite() or quantity <= 0 or not price.is_finite() or price <= 0):
                raise ValueError("inconsistent equity execution evidence")
            evidence.append((trade["executionId"], order_id, trade["symbol"], trade["side"],
                             ts, quantity, price, ownership[order_id]))
        return await self._commit(evidence, end, now)

    async def _commit(self, evidence, end, now):
        schema = self.ledger.SCHEMA
        status = "READY" if end == now else "CATCHING_UP"
        async with self.ledger._pool.acquire() as db, db.transaction():
            for row in evidence:
                # Replays must carry exactly the same economic and ownership evidence.
                stored = await db.fetchrow(f"""
                    INSERT INTO {schema}.equity_history_executions AS e
                    (execution_id,order_id,symbol,side,executed_at,quantity,price,ownership)
                    VALUES($1,$2,$3,$4,$5,$6,$7,$8)
                    ON CONFLICT(execution_id) DO UPDATE SET execution_id=e.execution_id
                    RETURNING execution_id,order_id,symbol,side,executed_at,quantity,price,ownership
                """, *row)
                if tuple(stored.values()) != row:
                    raise ValueError("conflicting repeated equity execution")
                if row[-1] == "external":
                    await db.execute(f"""
                        UPDATE {schema}.runtime_state SET external_activity_latched=TRUE, updated_at=now()
                        WHERE singleton AND NOT external_activity_latched
                    """)
                    await db.execute(f"""
                        INSERT INTO {schema}.audit_events(event_id,event_type,severity,payload)
                        VALUES('equity-execution:' || $1, 'EXTERNAL_EQUITY_ACTIVITY', 'CRITICAL',
                            jsonb_build_object('executionId',$1::text,'symbol',$2::text,'side',$3::text,
                            'time',$4::bigint,'reason','non_runtime_equity_trade_after_activation'))
                        ON CONFLICT DO NOTHING
                    """, row[0], row[2], row[3], row[4])
            changed = await db.fetchval(f"""
                UPDATE {schema}.equity_history_checkpoint SET cursor_ms=$1,status=$2
                WHERE singleton AND cursor_ms=$3 RETURNING cursor_ms
            """, end, status, self.last_complete_ms)
            if changed is None:
                raise RuntimeError("equity history checkpoint changed concurrently")
            latched = bool(await db.fetchval(f"SELECT external_activity_latched FROM {schema}.runtime_state WHERE singleton"))
        self.last_complete_ms = end
        self.status = status
        self.external_latched = latched
        return latched
