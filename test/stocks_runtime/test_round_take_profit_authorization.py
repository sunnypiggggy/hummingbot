import asyncio
import json
import os
import time
from decimal import Decimal as D
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from stocks_runtime.auth import auth_user
from stocks_runtime.executor_config import session_round_owner
from stocks_runtime.policy import StocksExecutorPolicy
from stocks_runtime.session_orders import SessionOrders, amount_text
from stocks_runtime.session_rounds import SessionRounds, router
from test.stocks_runtime.test_session_rounds_postgres import LocalVenue, temporary_round_ledger


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires designated loopback PostgreSQL")
async def test_existing_round_needs_verified_confirmation_and_cancels_only_its_named_child():
    async with temporary_round_ledger() as ledger:
        await ledger.set_live_authorized(True)
        await ledger.ensure_whitelist({"MU"})
        ledger.set_quote_balances(D(500), D(500))
        wallet = dict(source="binance_funding_wallet", observed_at_ms=int(time.time() * 1000),
                      usdc_available=D(500), usdc_total=D(500), items=[
                          dict(symbol="MU", asset="EQ_MU", available=10, total=10, locked=0, freeze=0, withdrawing=0)])
        ledger.funding_snapshot = wallet
        policy = StocksExecutorPolicy(ledger, "LIVE", True)
        policy.update_market({"MU"}, {"MU": D(100)})
        policy.live_account = SimpleNamespace(current=wallet)
        policy.history = SimpleNamespace(ready=True, external_latched=False)
        venue = LocalVenue(ledger, wallet)
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[auth_user] = lambda: "test-admin"
        app.state.stocks_ledger = ledger
        app.state.stocks_policy = policy
        app.state.stocks_connector = venue
        app.state.stocks_economic_authorized = True
        app.state.stocks_settings = SimpleNamespace(mode="LIVE")
        venue.orders = SessionOrders(app)
        rounds = app.state.stocks_session_rounds = SessionRounds(ledger, venue.orders)
        await venue.orders.initialize()
        await rounds.initialize()
        terms = dict(id="existing-round", symbol="MU", session="24H", first_drop=1, first_amount=100,
                     adds=0, add_amount=50, spacing=1, take_mode="PERCENT", take_value=3)
        key = terms["id"]

        async def pump(count=4):
            for _ in range(count):
                await venue.orders.tick()
                await rounds._step(key)
            return await rounds.get(key)

        await rounds.confirm(terms)
        venue.bid, venue.ask = D("98.95"), D("99")
        opened = await pump()
        buy = await venue.orders.get(opened["children"][0]["id"])
        await venue.fill(buy["client_order_id"], "1", "99", ".35", "FILLED")
        old = await pump()
        assert old["take_profit_timing"] == "ON_TOUCH" and len(venue.posts) == 1
        assert await ledger.managed_total(session_round_owner(key), "MU") == 1

        corrupt_fee = False

        async def order_detail(*, order_id):
            row = next(row for row in await venue.orders.list() if row["exchange_order_id"] == order_id)
            return dict(orderId=order_id, clientOrderId=row["client_order_id"], symbol="MU", side=row["side"],
                        status=row["venue_status"], session="24H", limitPrice=amount_text(row["locked_price"]),
                        filledQty=amount_text(row["cumulative_base"]), filledTotal=amount_text(row["cumulative_quote"]),
                        fee=".36" if corrupt_fee else amount_text(row["cumulative_fee"]))

        async def open_orders(symbol):
            assert symbol == "MU"
            return []

        async def funding_snapshot():
            return {**wallet, "observed_at_ms": int(time.time() * 1000)}

        app.state.stocks_read_client = SimpleNamespace(
            order_detail=order_detail, open_orders=open_orders, funding_snapshot=funding_snapshot)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as api:
            path = f"/stocks/session-rounds/{key}/early-take-profit"
            live = {"X-Stock-Expected-Mode": "LIVE"}
            corrupt_fee = True
            assert (await api.post(path + "/preview")).status_code == 409
            corrupt_fee = False
            preview = await api.post(path + "/preview")
            assert preview.status_code == 200, preview.text
            p = preview.json()
            assert p["mode"] == "MIGRATE" and p["shares"] == "1" and p["target"] == "102.34"
            assert p["estimated_exit"]["net"] == "101.99" and p["estimated_exit"]["round_profit"] == "2.64"
            assert (await pump())["take_profit_timing"] == "ON_TOUCH" and len(venue.posts) == 1
            params = dict(id="take-profit-approval", evidence=p["evidence"])
            assert (await api.post(path, json=params)).status_code == 409
            assert (await api.post(path, json={**params, "evidence": "a" * 64}, headers=live)).status_code == 409
            responses = await asyncio.gather(*(api.post(path, json=params, headers=live) for _ in range(2)))
            assert all(r.status_code == 200 for r in responses), [r.text for r in responses]
            result = responses[0].json()
            assert result["children"] == old["children"] and result["take_profit_timing"] == "AFTER_BUYS"
            async with ledger._pool.acquire() as db:
                sql = await db.fetchval("SELECT terms FROM binance_stocks.session_rounds WHERE id=$1", key)
                assert json.loads(sql) == terms
                assert await db.fetchval("SELECT count(*) FROM binance_stocks.audit_events "
                    "WHERE event_type='SESSION_ROUND_TAKE_PROFIT_AUTHORIZED'") == 1

            submitted = await pump()
            sell = submitted["children"][-1]
            assert len(venue.posts) == 2 and submitted["projection"]["take_profit_order"]["state"] == "OPEN"
            cancellation = {"id": "take-profit-cancel", "child_id": "rnd-" + "0" * 32}
            assert (await api.post(path + "/cancel", json=cancellation, headers=live)).status_code == 409
            cancellation["child_id"] = sell["id"]
            cancelled = await api.post(path + "/cancel", json=cancellation, headers=live)
            assert cancelled.status_code == 200
            assert cancelled.json()["projection"]["take_profit_order"]["state"] == "PENDING_RECONCILIATION"
            await pump()
            sold = await venue.orders.get(sell["id"])
            assert venue.cancels == [sold["client_order_id"]]
            await venue.fill(sold["client_order_id"], ".4", "40.94", ".17", "CANCELED")
            assert (await pump())["take_profit_paused"] and len(venue.posts) == 2
            resume = await api.post(path + "/preview")
            assert resume.status_code == 200, resume.text
            assert resume.json()["mode"] == "RESUME" and resume.json()["shares"] == "0.6"
            approved = await api.post(path, json={"id": "take-profit-resume", "evidence": resume.json()["evidence"]}, headers=live)
            assert approved.status_code == 200, approved.text
            final = await pump()
            assert len(venue.posts) == 3 and D(final["children"][-1]["size"]) == D(".6")
