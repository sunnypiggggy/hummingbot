import os
import time
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from stocks_runtime.executor_config import session_round_owner
from stocks_runtime.ledger import LedgerConflict
from stocks_runtime.policy import StocksExecutorPolicy
from stocks_runtime.session_orders import SessionOrders
from stocks_runtime.session_rounds import RoundTerms, SessionRounds
from test.stocks_runtime.test_session_rounds_postgres import LocalVenue, temporary_round_ledger


def test_strategy_dispatch_is_bound_without_changing_old_intents():
    old = dict(id="stock-legacy", symbol="MU", session="24H", first_drop=2, first_amount=100,
               adds=2, add_amount=50, spacing=3, take_mode="PERCENT", take_value=3)
    assert RoundTerms(**old).persisted() == old
    assert RoundTerms(**old, buy_dispatch="ON_TRIGGER").persisted() == old
    assert RoundTerms(**old, buy_dispatch="PARALLEL_LIMITS").persisted()["buy_dispatch"] == "PARALLEL_LIMITS"


class BandedVenue(LocalVenue):
    min_price = 70

    async def session_market(self, symbol, session):
        return dict(await super().session_market(symbol, session), min_price=self.min_price)


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires a designated loopback PostgreSQL")
@pytest.mark.parametrize("case", ["stop", "target", "force_close", "insufficient", "price_band", "rollover"])
async def test_parallel_ladder_does_not_wait_for_an_earlier_fill(case):
    async with temporary_round_ledger() as ledger:
        free = D(175 if case == "insufficient" else 1000)
        await ledger.ensure_whitelist({"MU"})
        await ledger.set_live_authorized(True)
        ledger.set_quote_balances(D(1000), free)
        wallet = dict(source="binance_funding_wallet", observed_at_ms=time.time_ns() // 1_000_000,
                      usdc_total=D(1000), usdc_available=free,
                      items=[dict(asset="EQ_MU", symbol="MU", available=D(3), total=D(3),
                                  locked=D(0), freeze=D(0), withdrawing=D(0))])
        ledger.funding_snapshot = wallet
        venue = BandedVenue(ledger, wallet)
        if case == "price_band":
            venue.min_price = 94
        policy = StocksExecutorPolicy(ledger, "LIVE", True)
        policy.update_market({"MU"}, {"MU": D(100)}, venue.trading_date)
        policy.live_account = SimpleNamespace(current=wallet)
        policy.history = SimpleNamespace(ready=True, external_latched=False)
        app = SimpleNamespace(state=SimpleNamespace(stocks_ledger=ledger, stocks_policy=policy, stocks_connector=venue,
            stocks_economic_authorized=True, stocks_settings=SimpleNamespace(mode="LIVE")))
        orders = venue.orders = SessionOrders(app)
        await orders.initialize()
        rounds = SessionRounds(ledger, orders)
        await rounds.initialize()
        key = "parallel-round"
        owner = session_round_owner(key)
        terms = dict(id=key, symbol="MU", session="24H", first_drop=2, first_amount=100,
                     adds=2, add_amount=50, spacing=3, take_mode="PERCENT", take_value=3,
                     buy_dispatch="PARALLEL_LIMITS")

        state = await rounds.confirm(terms)
        if case == "insufficient":
            assert state["state"] == "PAUSED" and not state["children"]
            assert await ledger.executor_rows() == []
            assert not venue.posts
            return

        assert D(state["anchor"]) == 100
        assert len(state["children"]) == 3
        assert [D(order["price"]) for order in venue.posts.values()] == (
            [98, 95] if case == "price_band" else [98, 95, 92])
        assert all(D(child["cumulative_base"]) == 0 for child in state["children"])
        with pytest.raises(LedgerConflict):
            await rounds.confirm(dict(terms, buy_dispatch="ON_TRIGGER"))
        rounds = SessionRounds(ledger, orders)
        await rounds._step(key)
        assert len(venue.posts) == (2 if case == "price_band" else 3)
        _, _, last = state["children"]
        if case == "price_band":
            parked = await orders.get(last["id"])
            assert parked["state"] == "LOCKED" and not parked["exchange_order_id"]
            venue.min_price = 90
            await orders.tick()
            assert sorted(o["price"] for o in venue.posts.values()) == [92, 95, 98]
            assert (await orders.get(last["id"]))["client_order_id"] == parked["client_order_id"]
            return

        first, second, third = list(venue.posts)
        await venue.fill(first, ".5", "49", ".35", "PARTIALLY_FILLED")
        await rounds._step(key)
        if case == "rollover":
            venue.trading_date = "2026-11-24"
            await rounds._step(key)
            assert len(venue.posts) == 3
            await venue.fill(first, ".5", "49", ".35", "EXPIRED")
            for cid in (second, third):
                await venue.fill(cid, "0", "0", "0", "EXPIRED")
            await orders.tick()
            await rounds._step(key)
            state = await rounds.get(key)
            assert len(venue.posts) == 6
            assert [D(c["size"]) for c in state["children"][3:]] == [D("50.65"), 50, 50]
            assert D(state["buy_cost"]) == D("49.35")
            return

        venue.bid, venue.ask = D(106), D("106.05")
        if case == "force_close":
            await rounds.close(key, "force-op")
        elif case == "stop":
            await rounds.stop(key, "stop-op")
        else:
            await rounds._step(key)
        await orders.tick()
        assert set(venue.cancels) == {first,second,third}
        await rounds._step(key)
        assert all(o["side"] == "BUY" for o in venue.posts.values())

        # Another fill during cancellation must be counted before the sole SELL.
        await venue.fill(first, ".5", "49", ".35", "CANCELED")
        await venue.fill(second, ".2", "19", ".35", "CANCELED")
        await venue.fill(third, "0", "0", "0", "CANCELED")
        await orders.tick()
        for _ in range(4):
            await rounds._step(key)
        sells = [o for o in venue.posts.values() if o["side"] == "SELL"]
        state = await rounds.get(key)
        exit_row = await orders.get(state["children"][-1]["id"])
        assert len(sells) == 1 and sells[0]["quantity"] == D(".7"), (state["reason"], exit_row["reason"])
        assert await ledger.managed_total(owner, "MU") == D(".7")
