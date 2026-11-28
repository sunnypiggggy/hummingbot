"""Recover Stock dispatch and cancellation using a disposable PostgreSQL ledger."""

import json
import os
import time
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hummingbot.connector.exchange.binance_stocks.binance_stocks_order_context import position_order_context
from stocks_runtime.binance_client import BinanceOrderNotFoundError
from stocks_runtime.ledger import LedgerConflict
from stocks_runtime.reconciliation import HistoryReconciler
from stocks_runtime.session_orders import SessionOrders
from test.stocks_runtime.test_async_orders import AsyncStocksOrderSchedulerTests, row
from test.stocks_runtime.test_session_rounds_postgres import temporary_round_ledger


pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires loopback PostgreSQL"),
]
ZERO, ONE = Decimal(0), Decimal(1)


async def test_history_releases_only_sell_proven_unsubmitted():
    async with temporary_round_ledger() as ledger:
        reconciler = await HistoryReconciler.initialize(ledger, int(time.time() * 1000) - 600_000)
        ledger.funding_snapshot = {
            "source": "binance_funding_wallet", "observed_at_ms": int(time.time() * 1000),
            "items": [
                {"asset": f"EQ_{symbol}", "total": ONE, "available": ONE, "locked": ZERO,
                 "freeze": ZERO, "withdrawing": ZERO}
                for symbol in ("AAPL", "MU", "NVDA")
            ],
        }
        for symbol, dispatch in (("AAPL", False), ("MU", True), ("NVDA", None)):
            async with ledger._pool.acquire() as db:
                await db.execute("""INSERT INTO binance_stocks.executor_intents
                    (executor_id,executor_type,symbol,side,requested_base,estimated_notional,status,config)
                    VALUES($1,'position_executor',$1,'BUY',1,100,'RUNNING','{}')""", symbol)
                await db.execute("""INSERT INTO binance_stocks.inventory_lots
                    (owner_id,symbol,total_base,available_base,cost_quote) VALUES($1,$1,1,1,100)""", symbol)
            cid = ledger.order_prefix + symbol
            token = position_order_context.set((symbol, "close_order_id", {}))
            try:
                await ledger.register_order(client_order_id=cid, executor_id=symbol, symbol=symbol, side="SELL",
                                            requested_base=ONE, order_type="LIMIT", track_dispatch=dispatch is not None)
                if dispatch:
                    await ledger.mark_order_dispatch_started(cid)
            finally:
                position_order_context.reset(token)
        async with ledger._pool.acquire() as db:
            await db.execute("UPDATE binance_stocks.managed_orders SET created_at=now()-interval '3 minutes'")
        venue = AsyncMock()
        venue.history_window.return_value = []
        venue.open_orders.return_value = []
        venue.order_detail.side_effect = BinanceOrderNotFoundError("signed detail missing")

        await reconciler.refresh(venue)
        assert reconciler.status == "UNKNOWN"
        async with ledger._pool.acquire() as db:
            records = await db.fetch("""SELECT o.symbol,o.status,l.available_base
                FROM binance_stocks.managed_orders o JOIN binance_stocks.inventory_lots l
                ON o.executor_id=l.owner_id ORDER BY o.symbol""")
            assert [tuple(record.values()) for record in records] == [
                ("AAPL", "REJECTED", ONE), ("MU", "PENDING", ZERO), ("NVDA", "PENDING", ZERO),
            ]
            assert await db.fetchval("""SELECT count(*) FROM binance_stocks.audit_events
                WHERE event_type='UNSENT_MANAGED_ORDER_NOT_FOUND'""") == 1
        with pytest.raises(LedgerConflict, match="no longer pending"):
            await ledger.mark_order_dispatch_started(ledger.order_prefix + "AAPL")

        async def late_detail(*, client_order_id):
            symbol = client_order_id.removeprefix(ledger.order_prefix)
            return dict(clientOrderId=client_order_id, orderId="venue-" + symbol,
                        symbol=symbol, side="SELL", status="FILLED", filledQty="1", filledTotal="90", fee=".25")

        venue.order_detail.side_effect = late_detail
        await reconciler.refresh(venue)
        assert reconciler.ready
        async with ledger._pool.acquire() as db:
            assert await db.fetchval("SELECT sum(total_base) FROM binance_stocks.inventory_lots") == ONE
            assert await db.fetchval("SELECT sum(fees_quote) FROM binance_stocks.inventory_lots") == Decimal(".50")


async def test_locally_unsubmitted_day_order_releases_the_day_reservation():
    now = int(time.time() * 1000)
    async with temporary_round_ledger() as ledger:
        orders = SessionOrders(SimpleNamespace(state=SimpleNamespace(stocks_ledger=ledger)))
        await orders.initialize()
        reconciler = await HistoryReconciler.initialize(ledger, now - 600_000)
        key = "reserved-day"
        cid = ledger.order_prefix + "-day"
        config = json.dumps(dict(id=key, side="BUY", symbol="MU", session="RTH"))
        async with ledger._pool.acquire() as db:
            await db.execute("""INSERT INTO binance_stocks.executor_intents
                (executor_id,executor_type,symbol,side,status,requested_base,estimated_notional,config)
                VALUES($1,'session_limit','MU','BUY','RESERVED',1,100,$2)""", key, config)
            await db.execute("""INSERT INTO binance_stocks.session_orders
                (id,request,state,client_order_id,target_date,confirmed_at_ms,day_close_ms,locked_price,quantity)
                VALUES($1,$2,'SUBMITTING',$3,'2026-11-27',$4,$5,100,1)""",
                key, config, cid, now - 180_000, now + 60_000)
        await ledger.register_order(client_order_id=cid, executor_id=key, symbol="MU", side="BUY",
                                    requested_base=ONE, order_type="LIMIT", track_dispatch=True)
        async with ledger._pool.acquire() as db:
            await db.execute("UPDATE binance_stocks.managed_orders SET created_at=now()-interval '3 minutes'")
        venue = AsyncMock()
        venue.history_window.return_value = []
        venue.order_detail.side_effect = BinanceOrderNotFoundError("signed detail missing")
        await reconciler.refresh(venue)
        assert reconciler.ready
        receipt = await orders.get(key)
        assert receipt["state"] == "REJECTED"
        assert receipt["accounting_verified"]
        assert receipt["cumulative_base"] == ZERO
        assert (await ledger.executor_record(key))["status"] == "REJECTED"
        assert (await ledger.capital_usage({}))["pending_buy_principal"] == ZERO


@pytest.mark.parametrize("legacy_retry", [False, True])
async def test_cancel_recovers_the_original_executor_after_activation_timeout(legacy_retry):
    scenario = row(order_type="LIMIT")
    schedule_id, executor_id = scenario["schedule_id"], scenario["executor_id"]
    config = json.dumps(scenario["executor_config"])
    async with temporary_round_ledger() as ledger:
        async with ledger._pool.acquire() as db:
            await db.execute("""INSERT INTO binance_stocks.executor_intents
                (executor_id,executor_type,symbol,side,status,requested_base,estimated_notional,config)
                VALUES($1,'order_executor','AAPL','BUY','QUEUED',1,98,$2)""", executor_id, config)
            await db.execute("""INSERT INTO binance_stocks.scheduled_executors
                (schedule_id,executor_id,request_type,request_payload,executor_config,target_session,amount_basis,
                 requested_shares,status,hard_expires_at)
                VALUES($1,$2,'executor','{}',$3,'EXTENDED','FIXED_SHARES',1,'QUEUED',$4)""",
                schedule_id, executor_id, config, scenario["hard_expires_at"])
        scheduler, connector, _, _, created = AsyncStocksOrderSchedulerTests().make_scheduler(scenario)
        scheduler.app.state.stocks_ledger = ledger
        connector.market_phase = "MARKET_OPEN"
        original_create = scheduler.app.state.stocks_raw_create
        cid = ledger.order_prefix + "-activation-timeout"

        async def accepted_then_timeout(*args):
            await original_create(*args)
            await ledger.register_order(client_order_id=cid, executor_id=executor_id, symbol="AAPL",
                                        side="BUY", requested_base=ONE, order_type="LIMIT")
            await ledger.record_cumulative_fill(client_order_id=cid, exchange_order_id="venue-1",
                                                cumulative_base=ZERO, cumulative_quote=ZERO,
                                                cumulative_fee=ZERO, status="NEW")
            raise TimeoutError

        scheduler.app.state.stocks_raw_create = accepted_then_timeout
        await scheduler.tick()
        assert (await ledger.scheduled_record(schedule_id))["status"] == "ACTIVATING"
        if legacy_retry:
            await ledger.transition_schedule(schedule_id, "WAITING_PREFLIGHT", expected={"ACTIVATING"},
                                             reason="activation_retry:TimeoutError")
        # Simulate a restarted service with only the persisted economic order.
        scheduler.app.state.executor_service.runtime.clear()
        result = await scheduler.cancel(schedule_id)
        assert result["cancel_route"] == "executor"
        assert result["schedule"]["status"] == "ACTIVE"
        record = await ledger.executor_record(executor_id)
        assert record["release_requested"] is None
        assert record["orders"][0]["status"] == "NEW"
        assert len(created) == 1
