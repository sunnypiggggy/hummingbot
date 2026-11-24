import os
import time
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from stocks_runtime.ledger import LedgerConflict, LedgerLimitExceeded, LedgerUnavailable
from stocks_runtime.policy import PolicyViolation, StocksExecutorPolicy
from stocks_runtime.session_orders import SessionOrders
from test.stocks_runtime.test_session_rounds_postgres import LocalVenue, temporary_round_ledger


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires a designated loopback PostgreSQL")
async def test_round_buy_batch_rolls_back_and_recovers_ambiguous_ack_without_a_fill():
    async with temporary_round_ledger() as ledger:
        await ledger.set_live_authorized(True)
        await ledger.ensure_whitelist({"MU"})
        ledger.set_quote_balances(D(1000), D(220))
        wallet = dict(source="binance_funding_wallet", observed_at_ms=int(time.time()*1000),
                      usdc_total=D(1000), usdc_available=D(220), items=[])
        ledger.funding_snapshot = wallet
        policy = StocksExecutorPolicy(ledger, "LIVE", True)
        policy.update_market({"MU"}, {"MU": D(100)}, "2026-11-23")
        policy.live_account = SimpleNamespace(current=wallet)
        policy.history = SimpleNamespace(ready=True, external_latched=False)
        venue = LocalVenue(ledger, wallet)
        app = SimpleNamespace(state=SimpleNamespace(stocks_ledger=ledger, stocks_policy=policy,
            stocks_connector=venue, stocks_economic_authorized=True, stocks_settings=SimpleNamespace(mode="LIVE")))
        orders = venue.orders = SessionOrders(app)
        await orders.initialize()
        terms = dict(id="batch-round", symbol="MU", session="24H", first_amount=100, add_amount=100, adds=2)
        children = [dict(id=f"batch-child-{i}", side="BUY", level=i, size="100", price=price,
                         day=venue.trading_date) for i, price in enumerate(("99", "96", "93"))]
        venue.stale = True
        confirmed_at_ms = int(time.time() * 1000) - 6000
        batch = dict(children=children, terms=terms, confirmed_at_ms=confirmed_at_ms)

        async def persist(db):
            await db.execute("CREATE TABLE IF NOT EXISTS round_manifest (id text PRIMARY KEY)")
            await db.execute("INSERT INTO round_manifest VALUES($1) ON CONFLICT DO NOTHING", terms["id"])

        with pytest.raises(PolicyViolation) as violation:
            await orders.preview_round_buy_budgets(terms)
        assert D(violation.value.context["requested"]) == 300
        stale_market = await orders.snapshot("MU")
        with pytest.raises(LedgerUnavailable, match="确认后"):
            await orders.stage_round_buys(children, terms=terms, market=stale_market, persist=persist,
                                          confirmed_at_ms=stale_market["quote_at_ms"] + 1)
        with pytest.raises(LedgerConflict, match="目标交易日"):
            await orders.stage_round_buys([dict(children[0], day="2026-11-24")], terms=terms, market=stale_market,
                                          persist=persist, confirmed_at_ms=confirmed_at_ms)
        with pytest.raises(LedgerLimitExceeded):
            await orders.stage_round_buys(**batch, market=await orders.snapshot("MU"), persist=persist)
        assert not venue.posts and not await orders.list()

        ledger.set_quote_balances(D(1000), D(1000))
        wallet["usdc_available"] = D(1000)
        assert (await orders.preview_round_buy_budgets(terms))["allowed"]

        async def failed_manifest(db):
            await persist(db)
            raise RuntimeError("simulated manifest failure")

        with pytest.raises(RuntimeError, match="manifest"):
            await orders.stage_round_buys(**batch, market=await orders.snapshot("MU"), persist=failed_manifest)
        assert not venue.posts and not await orders.list()
        assert await ledger._pool.fetchval("SELECT to_regclass('round_manifest')") is None

        place_with_ack = venue.place_session_limit

        async def lose_first_ack(**order):
            if venue.posts:
                return await place_with_ack(**order)
            cid = order["client_order_id"]
            await venue.orders.final_guard(**order)
            assert await ledger._pool.fetchval("SELECT id FROM round_manifest") == terms["id"]
            await ledger.register_order(client_order_id=cid, executor_id=order["executor_id"],
                symbol=order["symbol"], side="BUY", requested_base=order["quantity"], order_type="LIMIT")
            venue.posts[cid] = dict(order, exchange_id="local-lost-ack")
            raise TimeoutError("simulated lost acknowledgement")

        venue.place_session_limit = lose_first_ack
        await orders.stage_round_buys(**batch, market=await orders.snapshot("MU"), persist=persist)
        assert len(await orders.list()) == 3 and len(venue.posts) == 1
        first = await orders.get(children[0]["id"])
        assert first["state"] == "UNKNOWN"
        assert first["confirmed_at_ms"] == confirmed_at_ms
        await orders.tick()
        assert len(venue.posts) == 1

        await ledger.bind_exchange_order(first["client_order_id"], "local-lost-ack")
        orders = venue.orders = SessionOrders(app)
        await orders.tick()
        assert [post["price"] for post in venue.posts.values()] == [D(99), D(96), D(93)]
        await venue.fill(first["client_order_id"], "0", "0", "0", "NEW")
        await orders.tick()
        assert all(row["state"] == "OPEN" and row["cumulative_base"] == 0 for row in await orders.list())
        await orders.stage_round_buys(**batch, market=await orders.snapshot("MU"), persist=persist)
        assert len(venue.posts) == 3
