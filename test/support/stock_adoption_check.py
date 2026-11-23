"""Exercise live-ledger transactions against an explicitly isolated test database."""

import asyncio
import os
import time
import uuid
from decimal import Decimal as D
from urllib.parse import urlsplit

import asyncpg

from hummingbot.connector.exchange.binance_stocks.binance_stocks_order_context import position_order_context
from stocks_runtime.adoption import LiveAdoptions, recovery_state
from stocks_runtime.ledger import LedgerConflict, LedgerLimitExceeded, PostgresManagedLedger


async def check():
    url = os.environ["DATABASE_URL"].replace("postgresql+asyncpg://", "postgresql://", 1)
    name = "hummingbot_stocks_retention_test"
    if urlsplit(url).path != "/" + name:
        raise RuntimeError("Stock adoption checks require the dedicated disposable database")
    db = await asyncpg.connect(url)
    try:
        assert await db.fetchval("SELECT current_database()") == name
    finally:
        await db.close()
    ledger = PostgresManagedLedger(url)
    await ledger.initialize()
    try:
        manager = LiveAdoptions(ledger)
        await ledger.set_live_authorized(True)
        token = uuid.uuid4().hex[:8]
        symbol = "TEST" + token.upper()
        lot = f"adopt-{token}"
        other = f"other-{token}"
        protection = dict(stop_loss="0.1", time_limit=3600, take_profit="0.2")
        evidence = dict(
            source="binance_funding_wallet",
            symbol=symbol,
            asset=f"EQ_{symbol}",
            mark_bid="11",
            available="10",
            total="10",
            locked="0",
            freeze="0",
            withdrawing="0",
            observed_at_ms=int(time.time() * 1000),
        )
        ledger.funding_snapshot = evidence
        for action in (manager.preview, manager.preview):
            result = await action(lot, symbol, D(7), D(8), protection, evidence)
            assert result["status"] == "PREVIEW"
        assert await manager.get(lot) is None
        claims = await asyncio.gather(
            *(manager.confirm(x, symbol, D(7), D(8), protection, evidence) for x in (lot, other)),
            return_exceptions=True,
        )
        assert sum(isinstance(row, ValueError) for row in claims) == 1
        adopted = next(row for row in claims if isinstance(row, dict))
        lot = adopted["executor_id"]
        assert not adopted["idempotent_replay"] and await ledger.managed_total(lot, symbol) == 7
        assert (await manager.confirm(lot, symbol, D(7), D(8), protection, {}))["idempotent_replay"]
        async with ledger._pool.acquire() as db:
            assert (
                await db.fetchval(
                    "SELECT cash FROM (SELECT cost_quote AS cash FROM binance_stocks.inventory_lots "
                    "WHERE owner_id=$1 AND symbol=$2) v",
                    lot,
                    symbol,
                )
                == 77
            )
            assert not await db.fetchval(
                "SELECT EXISTS(SELECT 1 FROM binance_stocks.managed_orders " "WHERE executor_id=$1)", lot
            )
        ctx = position_order_context.set((lot, "take_profit_order_id", {"status": "RUNNING"}))
        args = dict(
            client_order_id=f"x-HBSTK-{token}",
            executor_id=lot,
            symbol=symbol,
            side="SELL",
            requested_base=D("4"),
            order_type="LIMIT",
        )
        try:
            try:
                await ledger.register_order(**dict(args, side="BUY"))
                raise AssertionError("An adopted executor may never buy")
            except LedgerConflict:
                pass
            await ledger.register_order(**args)
        finally:
            position_order_context.reset(ctx)
        assert await ledger.managed_available(lot, symbol) == 3
        try:
            await ledger.reserve_intent(
                executor_id="reduce-" + token,
                executor_type="order_executor",
                symbol=symbol,
                side="SELL",
                requested_base=D(4),
                estimated_notional=D(44),
                config={},
                source_owner=lot,
            )
            raise AssertionError("Child exit reused its parent's reserved shares")
        except LedgerLimitExceeded:
            pass
        fill = dict(
            client_order_id=args["client_order_id"],
            exchange_order_id="exchange-" + token,
            cumulative_base=D(2),
            cumulative_quote=D(26),
            cumulative_fee=D(".35"),
            status="PARTIALLY_FILLED",
        )
        await ledger.record_cumulative_fill(**fill)
        await ledger.record_cumulative_fill(**fill)
        await ledger.record_cumulative_fill(**dict(fill, status="CANCELED"))
        await ledger.record_cumulative_fill(**dict(fill, status="CANCELED", cumulative_fee=D(".36")))
        await ledger.record_cumulative_fill(**fill)
        assert await ledger.managed_total(lot, symbol) == await ledger.managed_available(lot, symbol) == 5
        record = next(r for r in await manager.recovery_records() if r["executor_id"] == lot)
        state, pending = recovery_state(record, await manager.orders(lot))
        assert state["exit_only"] and state["entry_filled_backup"] == "7"
        assert D(state["exit_filled_backup"]) == 2 and D(state["fees_quote_backup"]) == D(".36") and not pending
        async with ledger._pool.acquire() as db:
            row = await db.fetchrow(
                "SELECT realized_pnl_quote,fees_quote FROM binance_stocks.inventory_lots "
                "WHERE owner_id=$1 AND symbol=$2",
                lot,
                symbol,
            )
            assert row["realized_pnl_quote"] == 4 and row["fees_quote"] == D(".36")
        print("Verified concurrent adoption, idempotency, exit-only execution, cumulative fees and recovery.")
    finally:
        await ledger.close()


if __name__ == "__main__":
    asyncio.run(check())
