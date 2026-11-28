"""Recover confirmed managed orders and check the account for new external trades."""

from __future__ import annotations

import asyncio
import time
from decimal import Decimal, ROUND_HALF_UP

from hummingbot.connector.exchange.binance_stocks.binance_stocks_fills import cumulative_fill
from stocks_runtime.binance_client import BinanceOrderNotFoundError
from stocks_runtime.ledger import TerminalBuyProof


TERMINAL = {"FILLED", "CANCELED", "CANCELLED", "EXPIRED", "REJECTED"}
ORDER_STATES = TERMINAL | {"NEW", "ACCEPTED", "PARTIALLY_FILLED"}
WINDOW_MS = 86_400_000
OVERLAP_MS = 60_000
UNSENT_ORDER_GRACE_MS = 120_000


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
                SELECT o.client_order_id,o.exchange_order_id,o.symbol,o.side,o.status,
                    o.requested_base,o.verified_terminal_base,o.order_type,o.dispatch_started,i.executor_type,
                    i.config->>'round_id' AS round_id,
                    (EXTRACT(EPOCH FROM o.created_at) * 1000)::bigint AS created_at_ms
                FROM {self.ledger.SCHEMA}.managed_orders o
                JOIN {self.ledger.SCHEMA}.executor_intents i USING(executor_id)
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

    @staticmethod
    def _execution(trade, symbol, side, start, end):
        ts = trade["executionAt"]
        quantity, price = Decimal(str(trade["qty"])), Decimal(str(trade["price"]))
        execution_id = trade["executionId"]
        if (not isinstance(execution_id, str) or not execution_id
                or type(ts) is not int or not start <= ts <= end
                or trade.get("symbol") != symbol or not symbol
                or trade.get("side") != side or side not in {"BUY", "SELL"}
                or not quantity.is_finite() or quantity <= 0 or not price.is_finite() or price <= 0):
            raise ValueError("inconsistent equity execution evidence")
        return execution_id, ts, quantity, price

    async def _terminal_buy_proof(self, client, known, detail, totals, window_evidence, start, end):
        """Verify the entire symbol history before accepting the reported eight-decimal fill."""
        symbol, order_id = known["symbol"], known["exchange_order_id"]
        markets = await client.exchange_info()
        if isinstance(markets, dict):
            markets = markets.get("symbols")
        matches = [row for row in markets if isinstance(row, dict) and row.get("symbol") == symbol]
        listing_at = matches[0].get("listingTime") if len(matches) == 1 else None
        wallet = await client.funding_snapshot()
        observed_at = wallet["observed_at_ms"]
        if type(listing_at) is not int or not 0 < listing_at <= observed_at:
            raise ValueError("missing listing date for terminal buy verification")
        trades, orders, open_orders = await asyncio.gather(
            client.history_window("trade", listing_at, observed_at, symbol),
            client.history_window("order", listing_at, observed_at, symbol),
            client.open_orders(symbol),
        )
        if len(trades) != 1 or len(orders) != 1 or open_orders:
            raise ValueError("terminal buy verification requires a sole completed equity order")
        order, trade = orders[0], trades[0]
        base, quote, fee = totals
        for receipt in (detail, order):
            if (receipt.get("orderId") != order_id or receipt.get("clientOrderId") != known["client_order_id"]
                    or receipt.get("symbol") != symbol or receipt.get("side") != "BUY"
                    or receipt.get("status") != "FILLED" or receipt.get("orderType") != "LIMIT"
                    or receipt.get("quote") != "USDC" or Decimal(receipt["qty"]) != base
                    or (Decimal(receipt["filledQty"]), Decimal(receipt["filledTotal"]),
                        Decimal(receipt["fee"])) != totals):
                raise ValueError("inconsistent signed terminal buy receipts")
        limit_price = Decimal(detail["limitPrice"])
        if (detail.get("session") != order.get("session") or detail.get("session") not in {"24H", "RTH"}
                or not limit_price.is_finite() or limit_price <= 0 or Decimal(order["limitPrice"]) != limit_price):
            raise ValueError("inconsistent signed terminal limit parameters")
        execution_id, ts, quantity, price = self._execution(trade, symbol, "BUY", listing_at, observed_at)
        detail_trades = detail.get("trades")
        if (trade.get("orderId") != order_id or trade.get("quote") != "USDC" or trade.get("orderType") != "LIMIT"
                or quantity != base or price > limit_price or not isinstance(detail_trades, list)
                or len(detail_trades) != 1
                or (detail_trades[0].get("executionId"), detail_trades[0].get("executionAt"),
                    Decimal(detail_trades[0]["qty"]), Decimal(detail_trades[0]["price"])) !=
                   (execution_id, ts, quantity, price)
                or Decimal(trade["total"]) != quote or quote <= 0
                or quote not in {quantity * price, (quantity * price).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)}):
            raise ValueError("inconsistent signed terminal buy executions")
        proof = TerminalBuyProof(
            execution_id=execution_id, exchange_order_id=order_id, client_order_id=known["client_order_id"],
            symbol=symbol, execution_at_ms=ts, base=base, price=price, quote=quote, fee=fee,
            listing_at_ms=listing_at, wallet=wallet, limit_price=limit_price, session=detail["session"],
        )
        overlapping = [row for row in window_evidence if row[0] == execution_id or row[1] == order_id
                       or row[2] == symbol]
        expected = [proof.history_row()] if start <= ts <= end else []
        if overlapping != expected:
            raise ValueError("signed terminal buy conflicts with the reconciliation window")
        return proof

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
        orders_by_client = {
            row["clientOrderId"]: row["orderId"]
            for row in orders
            if isinstance(row, dict) and row.get("clientOrderId") and row.get("orderId")
        }
        missing = {}
        for known in by_client.values():
            if known["status"] not in TERMINAL and not known["exchange_order_id"]:
                cid = known["client_order_id"]
                try:
                    detail = await client.order_detail(client_order_id=cid)
                    details[detail["orderId"]] = detail
                except BinanceOrderNotFoundError:
                    matched_oid = orders_by_client.get(cid)
                    if matched_oid:
                        detail = await client.order_detail(order_id=matched_oid)
                        details[detail["orderId"]] = detail
                        continue
                    missing[cid] = known
        order_ids = set(details)
        order_ids.update(row["orderId"] for row in trades)
        order_ids.update(row["orderId"] for row in orders if row["orderId"] in by_exchange)
        order_ids.update(oid for oid, row in by_exchange.items() if row["status"] not in TERMINAL)
        # History may omit clientOrderId. Signed detail can still match a report
        # found through its exchange ID, even if the client-ID lookup missed it.
        unresolved_symbols = {
            (row["symbol"], row["side"]) for row in missing.values() if row.get("dispatch_started") is not False
        }
        if unresolved_symbols:
            order_ids.update(row["orderId"] for row in orders
                             if (row.get("symbol"), row.get("side")) in unresolved_symbols)
            if any(now - (row.get("created_at_ms") or now) >= UNSENT_ORDER_GRACE_MS
                   for row in missing.values() if row.get("dispatch_started") is not False):
                order_ids.update(row["orderId"] for row in await client.open_orders()
                                 if (row.get("symbol"), row.get("side")) in unresolved_symbols)
        ownership = {}
        managed = []
        for order_id in order_ids:
            if order_id not in details:
                details[order_id] = await client.order_detail(order_id=order_id)
            detail = details[order_id]
            known = self._match(detail, by_client, by_exchange, self.ledger.order_prefix)
            if known:
                status = detail.get("status")
                if status not in ORDER_STATES:
                    raise ValueError("unrecognized managed equity order status")
                managed.append((order_id, detail, known, status, cumulative_fill(detail)))
                missing.pop(known["client_order_id"], None)
            ownership[order_id] = "managed" if known else "external"
        evidence = []
        for trade in trades:
            order_id = trade["orderId"]
            detail = details[order_id]
            execution_id, ts, quantity, price = self._execution(
                trade, detail.get("symbol"), detail.get("side"), start, end)
            evidence.append((execution_id, order_id, trade["symbol"], trade["side"],
                             ts, quantity, price, ownership[order_id]))
        for order_id, detail, known, status, totals in managed:
            base, quote, fee = totals
            arguments = {}
            if (status == "FILLED" and known.get("executor_type") == "session_limit"
                    and known.get("order_type") == "LIMIT" and known.get("round_id")
                    and known["side"] == "BUY" and known["exchange_order_id"] == order_id
                    and known["status"] not in TERMINAL and known["verified_terminal_base"] is None
                    and TerminalBuyProof.matches_shortfall(known["requested_base"], base)):
                arguments["terminal_buy_proof"] = await self._terminal_buy_proof(
                    client, known, detail, totals, evidence, start, end)
            await self.ledger.record_cumulative_fill(
                client_order_id=known["client_order_id"], exchange_order_id=order_id,
                cumulative_base=base, cumulative_quote=quote, cumulative_fee=fee, status=status,
                **arguments,
            )
        unresolved = False
        for cid, known in missing.items():
            if known.get("dispatch_started") is not False:
                # A missing signed lookup, even after the grace window, cannot
                # establish whether a request that may have been sent was accepted.
                unresolved = True
            elif now - known["created_at_ms"] >= UNSENT_ORDER_GRACE_MS:
                await self.ledger.record_cumulative_fill(
                    client_order_id=cid, exchange_order_id=None, cumulative_base=Decimal(0),
                    cumulative_quote=Decimal(0), cumulative_fee=Decimal(0), status="REJECTED",
                    unsubmitted_observed_ms=now,
                )
        if unresolved:
            return await self._commit(evidence, end, now, unresolved=True)
        return await self._commit(evidence, end, now)

    async def _commit(self, evidence, end, now, *, unresolved=False):
        schema = self.ledger.SCHEMA
        status = "UNKNOWN" if unresolved else ("READY" if end == now else "CATCHING_UP")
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
