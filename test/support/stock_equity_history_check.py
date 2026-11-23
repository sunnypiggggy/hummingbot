"""PostgreSQL acceptance for a fresh isolated stock history schema and simulated broker."""
import asyncio
import os
import time
from decimal import Decimal
from urllib.parse import urlparse

from stocks_runtime.ledger import PostgresManagedLedger
from stocks_runtime.reconciliation import HistoryReconciler


class Venue:
    def __init__(self, stamp):
        self.trades = []
        self.details = {}
        self.fail = False
        for i, client_id in enumerate(["x-HBSTK-proof", "manual-client"]):
            oid = str(i + 1)
            self.trades.append(dict(orderId=oid, executionId="fill-" + oid, symbol="ABC", side="BUY",
                                    executionAt=stamp, qty="0.4", price="10"))
            self.details[oid] = dict(orderId=oid, clientOrderId=client_id, symbol="ABC", side="BUY",
                                     status="FILLED", filledQty="0.4", filledTotal=None,
                                     avgFilledPrice="10", fee="0.1")

    async def history_window(self, kind, start_ms, end_ms):
        if self.fail:
            raise IOError("synthetic missing page")
        if kind == "order":
            return list(self.details.values())
        return [t for t in self.trades if start_ms <= t["executionAt"] <= end_ms]

    async def order_detail(self, *, client_order_id=None, order_id=None):
        if order_id:
            return self.details[order_id]
        return next(d for d in self.details.values() if d["clientOrderId"] == client_order_id)


async def check():
    dsn = os.environ["DATABASE_URL"]
    if urlparse(dsn).path != "/hummingbot_stocks_retention_test":
        raise RuntimeError("requires the isolated stocks acceptance database")
    schema = "equity_history_proof"
    ledger = PostgresManagedLedger(dsn, schema=schema)
    await ledger.initialize()
    try:
        async with ledger._pool.acquire() as db:
            assert await db.fetchval("SELECT current_database()") == "hummingbot_stocks_retention_test"
            await db.execute(f"""
                INSERT INTO {schema}.executor_intents
                (executor_id,executor_type,symbol,side,requested_base,estimated_notional,status,config)
                VALUES('proof','position_executor','ABC','BUY',0.4,4,'RUNNING','{{}}')
            """)
        await ledger.register_order(client_order_id="x-HBSTK-proof", executor_id="proof",
                                    symbol="ABC", side="BUY", requested_base=Decimal(".4"), order_type="LIMIT")
        now = int(time.time() * 1000)
        venue = Venue(now - 1000)
        rec = await HistoryReconciler.initialize(ledger, now - 2000)
        assert not rec.ready
        assert await rec.refresh(venue)
        assert rec.ready and rec.external_latched
        async with ledger._pool.acquire() as db:
            assert await db.fetchval(f"SELECT COUNT(*) FROM {schema}.equity_history_executions") == 2
            assert await db.fetchval(f"SELECT COUNT(*) FROM {schema}.audit_events WHERE event_type='EXTERNAL_EQUITY_ACTIVITY'") == 1
            assert await db.fetchval(f"SELECT SUM(total_base) FROM {schema}.inventory_lots") == Decimal(".4")
        tagged = await rec.tag_orders([{"orderId": "1"}, {"orderId": "2"}, {"orderId": "unverified"}])
        assert [r["managed_by_this_runtime"] for r in tagged] == [True, False, None]
        after_restart = await HistoryReconciler.initialize(ledger, now + 500)
        assert after_restart.baseline_ms == rec.baseline_ms and after_restart.external_latched
        venue.details["1"]["fee"] = "0.15"
        assert await after_restart.refresh(venue)
        async with ledger._pool.acquire() as db:
            assert await db.fetchval(f"SELECT cumulative_fee FROM {schema}.managed_orders") == Decimal(".15")
            assert await db.fetchval(f"SELECT SUM(fees_quote) FROM {schema}.inventory_lots") == Decimal(".15")
            assert await db.fetchval(f"SELECT SUM(total_base) FROM {schema}.inventory_lots") == Decimal(".4")
        last_good = after_restart.last_complete_ms
        venue.fail = True
        try:
            await after_restart.refresh(venue)
        except IOError:
            pass
        else:
            raise AssertionError("missing pages must fail")
        assert not after_restart.ready and after_restart.last_complete_ms == last_good
        async with ledger._pool.acquire() as db:
            row = await db.fetchrow(f"SELECT status,cursor_ms FROM {schema}.equity_history_checkpoint")
            assert row["status"] == "UNKNOWN" and row["cursor_ms"] == last_good
        print("PASS: history ownership, external latch, fee correction, duplicate replay, restart and missing page")
    finally:
        await ledger.close()


if __name__ == "__main__":
    asyncio.run(check())
