"""A signed terminal fill can repair the legacy last-digit discrepancy once."""

import json
import os
import time
from decimal import Decimal
from types import SimpleNamespace

import pytest

from stocks_runtime.ledger import LedgerConflict
from stocks_runtime.reconciliation import HistoryReconciler
from stocks_runtime.session_orders import SessionOrders
from test.stocks_runtime.test_session_rounds_postgres import temporary_round_ledger


class SignedReceipts:
    def __init__(self, now):
        self.listing_at = now - 30_000
        self.execution = dict(executionId="venue-fill", executionAt=now - 1_000,
                              qty="0.55580432", price="89.1785")
        self.trade = dict(self.execution, orderId="venue-order", symbol="ANT", side="BUY",
                          quote="USDC", total="49.57", orderType="LIMIT")
        self.order = dict(orderId="venue-order", clientOrderId="x-HBSTK-legacy", symbol="ANT", side="BUY",
                          orderType="LIMIT", session="24H", status="FILLED", quote="USDC", limitPrice="89.33",
                          qty="0.55580432", filledQty="0.55580432", filledTotal="49.57", fee="0.17")
        self.wallet_total = "0.555804321"
        self.conflicting_window = False
        self.terminal_reads = 0

    async def history_window(self, kind, start, end, symbol=None):
        assert symbol in {None, "ANT"}
        if symbol:
            assert start == self.listing_at
            self.terminal_reads += 1
        if start <= self.execution["executionAt"] <= end:
            if kind == "trade":
                trade = self.trade
                if self.conflicting_window and symbol is None:
                    trade = dict(trade, price="89.1786")
                return [trade]
            return [self.order]
        return []

    async def order_detail(self, *, order_id):
        assert order_id == self.order["orderId"]
        return dict(self.order, trades=[self.execution])

    async def exchange_info(self):
        return {"symbols": [{"symbol": "ANT", "listingTime": self.listing_at}]}

    async def open_orders(self, symbol):
        assert symbol == "ANT"
        return []

    async def funding_snapshot(self):
        return dict(source="binance_funding_wallet", observed_at_ms=time.time_ns() // 1_000_000,
                    items=[dict(asset="EQ_ANT", locked=0, freeze=0, withdrawing=0,
                                total=self.wallet_total, available=self.wallet_total)])


async def registered_strategy(ledger, venue, now):
    orders = SessionOrders(SimpleNamespace(state=SimpleNamespace(stocks_ledger=ledger)))
    await orders.initialize()
    reconciler = await HistoryReconciler.initialize(ledger, now - 20_000)
    schema = ledger.SCHEMA
    config = {"id": "legacy-child", "symbol": "ANT", "side": "BUY", "session": "24H", "round_id": "old"}
    async with ledger._pool.acquire() as db, db.transaction():
        await db.execute(f"""INSERT INTO {schema}.executor_intents
            (executor_id,executor_type,symbol,side,requested_base,estimated_notional,fee_reserve,status,config)
            VALUES('legacy-child','session_limit','ANT','BUY',0.555804321,49.65,.35,'RUNNING',$1::jsonb)""",
            json.dumps(config))
        await db.execute(f"""INSERT INTO {schema}.session_orders
            (id,request,state,client_order_id,target_date,confirmed_at_ms,day_close_ms,locked_price,quantity)
            VALUES('legacy-child',$1::jsonb,'UNKNOWN',$2,'2026-11-23',$3,$4,89.33,0.555804321)""",
            json.dumps(config), venue.order["clientOrderId"], now - 2000, now + 50_000)
        await db.execute(f"""INSERT INTO {schema}.managed_orders
            (client_order_id,executor_id,exchange_order_id,symbol,side,order_type,requested_base)
            VALUES($1,'legacy-child',$2,'ANT','BUY','LIMIT',0.555804321)""",
            venue.order["clientOrderId"], venue.order["orderId"])
    return orders, reconciler


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires a designated loopback PostgreSQL")
@pytest.mark.parametrize("conflict", [None, "history", "wallet", "stored_execution", "frozen_limit"])
async def test_terminal_proof_and_stock_credit_are_atomic(conflict):
    async with temporary_round_ledger() as ledger:
        now = time.time_ns() // 1_000_000
        venue = SignedReceipts(now)
        orders, reconciler = await registered_strategy(ledger, venue, now)
        schema = ledger.SCHEMA
        if conflict == "wallet":
            venue.wallet_total = venue.order["filledQty"]
        elif conflict == "history":
            venue.conflicting_window = True
        elif conflict == "stored_execution":
            async with ledger._pool.acquire() as db:
                await db.execute(f"""INSERT INTO {schema}.equity_history_executions VALUES(
                    'venue-fill','other-order','OTHER','SELL',$1,2,3,'external')""",
                    venue.execution["executionAt"])
        elif conflict == "frozen_limit":
            venue.order["limitPrice"] = "89.34"

        if conflict:
            with pytest.raises((LedgerConflict, ValueError)):
                await reconciler.refresh(venue)
            assert not reconciler.ready
        else:
            assert await reconciler.refresh(venue) is False
            assert reconciler.ready
            await ledger.close()
            await ledger.initialize()
            restarted = await HistoryReconciler.initialize(ledger, now)
            assert restarted.last_complete_ms == reconciler.last_complete_ms
            reconciler = restarted
            assert await reconciler.refresh(venue) is False
            assert venue.terminal_reads == 2  # Ordinary replay uses the verified terminal quantity.
            row = await orders.get("legacy-child")
            assert row["state"] == "FILLED" and row["accounting_verified"]
            assert row["quantity"] == Decimal("0.555804321")
            assert row["cumulative_base"] == row["verified_terminal_base"] == Decimal("0.55580432")
            assert row["cumulative_quote"] == Decimal("49.57") and row["cumulative_fee"] == Decimal("0.17")

        async with ledger._pool.acquire() as db:
            order = await db.fetchrow(f"""SELECT o.*,i.status AS intent_status,s.state AS queue_state
                FROM {schema}.managed_orders o JOIN {schema}.executor_intents i USING(executor_id)
                JOIN {schema}.session_orders s USING(client_order_id)""")
            audit = await db.fetchval(f"""SELECT payload FROM {schema}.audit_events
                WHERE event_type='SESSION_TERMINAL_BUY_VERIFIED'""")
            lot = await db.fetchrow(f"SELECT * FROM {schema}.inventory_lots")
            if conflict:
                assert order["status"] == "PENDING" and order["intent_status"] == "RUNNING"
                assert order["queue_state"] == "UNKNOWN" and order["verified_terminal_base"] is None
                assert not order["cumulative_base"] and audit is None and lot is None
                assert reconciler.last_complete_ms == now - 20_000
                return
            assert order["status"] == order["intent_status"] == order["queue_state"] == "FILLED"
            assert order["requested_base"] == Decimal("0.555804321")
            assert lot["owner_id"] == ":round:old"
            assert lot["total_base"] == lot["available_base"] == Decimal("0.55580432")
            assert lot["cost_quote"] == Decimal("49.57") and lot["fees_quote"] == Decimal("0.17")
            assert json.loads(audit)["unassigned_base"] == "1E-9"
            assert await db.fetchval(f"SELECT count(*) FROM {schema}.equity_history_executions") == 1

        venue.order["fee"] = "0.18"
        with pytest.raises(LedgerConflict, match="已核实"):
            await reconciler.refresh(venue)
        assert not reconciler.ready
        assert (await orders.get("legacy-child"))["cumulative_fee"] == Decimal("0.17")
