"""Regression coverage for the read-only order desk against a disposable ledger."""

import json
import os
import time
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from stocks_runtime.auth import auth_user
from stocks_runtime.order_feed import EXTERNAL_WINDOW_MS, PAGE_SIZE, order_detail, order_feed
from stocks_runtime.reconciliation import HistoryReconciler
from stocks_runtime.router import router
from stocks_runtime.session_orders import SessionOrders
from stocks_runtime.session_rounds import SessionRounds
from test.stocks_runtime.test_session_rounds_postgres import temporary_round_ledger


pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires loopback PostgreSQL"),
]


async def order_db(db, key, symbol, side, quantity, filled, value, fee, status, at, round_id=None):
    request = dict(id=key, symbol=symbol, side=side, session="24H", round_id=round_id)
    quantity, filled, value, fee = (Decimal(val) for val in (quantity, filled, value, fee))
    stamp = datetime.fromtimestamp(at / 1000, tz=timezone.utc)
    await db.execute("""INSERT INTO binance_stocks.executor_intents
        (executor_id,executor_type,symbol,side,status,requested_base,estimated_notional,config,created_at,updated_at)
        VALUES($1,'session_limit',$2,$3,$4,$5,$6,$7,$8,$8)""",
        key, symbol, side, status, quantity, value, json.dumps(request), stamp)
    await db.execute("""INSERT INTO binance_stocks.session_orders
        (id,request,state,client_order_id,target_date,confirmed_at_ms,day_close_ms,locked_price,quantity,updated_at)
        VALUES($1,$2,$3,$4,'2026-11-27',$5,$5::bigint+86400000,90,$6,$7)""",
        key, json.dumps(request), status, "x-HBSTK" + key, at, quantity, stamp)
    if filled:
        await db.execute("""INSERT INTO binance_stocks.managed_orders
            (client_order_id,executor_id,symbol,side,order_type,requested_base,exchange_order_id,
             cumulative_base,cumulative_quote,cumulative_fee,status,created_at,updated_at)
            VALUES($1,$2,$3,$4,'LIMIT',$5,$6,$7,$8,$9,$10,$11,$11)""",
            "x-HBSTK" + key, key, symbol, side, quantity, "exchange-" + key, filled, value, fee, status, stamp)


async def ledger_state(ledger, now):
    venue = SimpleNamespace(open_orders=AsyncMock(return_value=[]), order_history=AsyncMock(return_value=[]))
    state = SimpleNamespace(stocks_ledger=ledger, stocks_read_client=venue, stocks_economic_authorized=True,
                            stocks_settings=SimpleNamespace(mode="LIVE"))
    orders = SessionOrders(SimpleNamespace(state=state))
    await orders.initialize()
    await SessionRounds(ledger, orders).initialize()
    await HistoryReconciler.initialize(ledger, now)
    return state, venue


async def test_ant_history_group_survives_the_window_and_deduplicates_orders():
    now = time.time_ns() // 1_000_000
    old = now - EXTERNAL_WINDOW_MS - 86_400_000
    round_id = "ant-round"
    children = [dict(id=f"ant-child-{i}", state="FILLED") for i in range(4)]
    executions = [
        ("ant-child-0", "buy-0", "BUY", ".55580432", "89.18"),
        ("ant-child-1", "buy-1", "BUY", ".57312709", "86.63"),
        ("ant-child-2", "buy-2", "BUY", ".59163489", "83.92"),
        ("ant-child-3", "sell-1", "SELL", "1", "89.43"),
        ("ant-child-3", "sell-2", "SELL", ".7205663", "89.43"),
    ]
    async with temporary_round_ledger() as ledger:
        state, venue = await ledger_state(ledger, now)
        async with ledger._pool.acquire() as db:
            for i, (side, qty, value) in enumerate((
                ("BUY", ".55580432", "49.57"), ("BUY", ".57312709", "49.65"),
                ("BUY", ".59163489", "49.65"), ("SELL", "1.72056630", "153.87"),
            )):
                await order_db(db, f"ant-child-{i}", "ANT", side, qty, qty, value, ".17", "FILLED", old + i, round_id)
            for key, fill, side, qty, price in executions + executions[:1]:
                await db.execute("""INSERT INTO binance_stocks.equity_history_executions
                    (execution_id,order_id,symbol,side,executed_at,quantity,price,ownership)
                    VALUES($1,$2,'ANT',$3,$4,$5,$6,'managed') ON CONFLICT DO NOTHING""",
                    fill, "exchange-" + key, side, old + (30 if side == "SELL" else 5), Decimal(qty), Decimal(price))
            await db.execute("""INSERT INTO binance_stocks.session_rounds (id,terms,progress,completed,created_at)
                VALUES($1,$2,$3,TRUE,to_timestamp($4::double precision/1000))""",
                round_id, json.dumps(dict(symbol="ANT", session="24H")), json.dumps(
                    dict(state="COMPLETED", qty="0", net_profit="4.32", children=children, operations={"old-receipt": "stop"})),
                old)
            await order_db(db, "cancel-sndk", "SNDK", "BUY", "1", "0", "0", "0", "CANCELED", old)
            await order_db(db, "partial-amd", "AMD", "BUY", "1", ".2", "20", ".17", "CANCELED", old)
        venue.order_history.return_value = [
            dict(orderId="exchange-ant-child-3", symbol="ANT", side="SELL", status="FILLED", filledQty="1.72056630"),
            dict(orderId="external-stock", symbol="AAPL", side="BUY", status="FILLED", filledQty="1", updatedAt=now),
        ]
        result = await order_feed(state, "all", intent_ids=("old-receipt", round_id, "cancel-sndk", "absent"))
        assert result["matched_intent_ids"] == ["ant-round", "cancel-sndk", "old-receipt"]
        assert {i["key"] for i in result["items"]} == {
            "external:external-stock", "session:partial-amd", "round:ant-round", "session:cancel-sndk",
        }
        kwargs = venue.order_history.call_args.kwargs
        assert kwargs["end_ms"] - kwargs["start_ms"] == EXTERNAL_WINDOW_MS
        assert kwargs["limit"] is None
        ant, = (i for i in result["items"] if i["symbol"] == "ANT")
        assert ant["completed_at_ms"] == old + 30
        assert ant["state"] == "COMPLETED" and not ant["pending"]
        assert ant["net_profit"] == Decimal("4.32")
        assert ant["bought"] == ant["sold"] == Decimal("1.72056630")
        assert ant["remaining"] == 0
        assert ant["order_count"] == 4 and ant["execution_count"] == 5
        filled = await order_feed(state, "filled")
        assert {i["symbol"] for i in filled["items"]} == {"ANT", "AMD", "AAPL"}
        assert (await order_feed(state, "all", round_id=round_id))["items"][0]["key"] == ant["key"]
        venue.order_history.reset_mock()
        venue.open_orders.reset_mock()
        assert (await order_feed(state, "pending"))["items"] == []
        venue.order_history.assert_not_called()
        venue.open_orders.reset_mock()
        detail = await order_detail(state, ant["key"])
        venue.open_orders.assert_not_called()
        venue.order_history.assert_not_called()
        sell, = (order for order in detail["orders"] if order["side"] == "SELL")
        assert [fill["id"] for fill in sell["executions"]] == ["sell-1", "sell-2"]
        assert sell["fee"] == Decimal(".17")
        assert all("fee" not in fill for fill in sell["executions"])
        assert not detail["warnings"]

        # Exercise exact decimal JSON on the same authorized route used by the Mini App.
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[auth_user] = lambda: "fixture"
        for key, value in vars(state).items():
            setattr(app.state, key, value)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
            response = await api.get("/stocks/desk/order-feed/round:ant-round")
            assert response.status_code == 200
            assert response.json()["sold"] == "1.72056630"
            bad = await api.get("/stocks/desk/order-feed", params={"view": "pending", "cursor": ant["cursor"]})
            assert bad.status_code == 422
        partial = await order_detail(state, "session:partial-amd")
        assert partial["filled"] and partial["remaining_qty"] == Decimal(".8")
        assert not partial["controls"]
        assert partial["state"] == "CANCELED"
        assert partial["warnings"] == ["部分逐笔成交明细待核对"]


async def test_reader_returns_managed_pages_when_signed_queries_fail():
    now = time.time_ns() // 1_000_000
    async with temporary_round_ledger() as ledger:
        state, venue = await ledger_state(ledger, now)
        async with ledger._pool.acquire() as db:
            for i in range(24):
                await order_db(db, f"ordered-{i:03d}", "AAPL", "BUY", "1", "0", "0", "0", "CANCELED", now - 1000)
        venue.open_orders.side_effect = IOError()
        venue.order_history.return_value = [None]
        page = await order_feed(state, "all", intent_ids=("ordered-000", "ordered-023"))
        assert len(page["items"]) == PAGE_SIZE
        assert page["next_cursor"] == page["items"][-1]["cursor"]
        assert page["warnings"] == ["币安未结委托待核对", "币安账户委托历史待核对"]
        assert page["matched_intent_ids"] == ["ordered-000", "ordered-023"]
        more = await order_feed(state, "all", cursor=page["next_cursor"])
        assert len(more["items"]) == 4
        assert more["next_cursor"] is None
        assert len({i["key"] for i in page["items"] + more["items"]}) == 24
