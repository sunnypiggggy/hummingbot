"""Cross-day strategy accounting through the real queue, policy and PostgreSQL ledger."""

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from decimal import Decimal as D
from types import SimpleNamespace
from urllib.parse import urlsplit, urlunsplit

import pytest

from stocks_runtime.ledger import LedgerConflict, LedgerLimitExceeded, PostgresManagedLedger
from stocks_runtime.executor_config import session_round_owner
from stocks_runtime.policy import PolicyViolation, StocksExecutorPolicy
from stocks_runtime.session_orders import SessionOrders
from stocks_runtime.session_rounds import SessionRounds


class LocalVenue:
    def __init__(self, ledger, wallet, symbol="MU"):
        self.ledger, self.wallet = ledger, wallet
        self.symbol = symbol
        self.trading_date = "2026-11-23"
        self.bid, self.ask = D("99.95"), D("100")
        self.stale = False
        self.posts = {}
        self.cancels = []
        self.orders = None

    async def session_market(self, symbol, session):
        assert (symbol, session) == (self.symbol, "24H")
        now = int(time.time() * 1000)
        self.wallet["observed_at_ms"] = now
        return dict(eligible=True, bid=self.bid, ask=self.ask, step_size=D(".01"), tick_size=D(".01"),
                    min_qty=D(".01"), max_qty=1000, min_notional=5, max_notional=50000,
                    min_price=70, max_price=140, fractional=True, fractional_extended=True,
                    quote_source="LOCAL_TEST_BBO", quote_at_ms=now - 5000 if self.stale else now,
                    session_open_ms=now-30000, day_close_ms=now+86400000, trading_date=self.trading_date,
                    overnight_supported=True, tradability="BUY_SELL")

    async def place_session_limit(self, **order):
        cid = order["client_order_id"]
        assert cid not in self.posts, "A registered economic order was repeated"
        await self.orders.final_guard(**order)
        await self.ledger.register_order(client_order_id=cid, executor_id=order["executor_id"],
                                         symbol=order["symbol"], side=order["side"],
                                         requested_base=order["quantity"], order_type="LIMIT")
        eid = f"local-{len(self.posts) + 1}"
        self.posts[cid] = dict(order, exchange_id=eid)
        await self.fill(cid, "0", "0", "0", "NEW")
        return eid, time.time()

    async def fill(self, cid, qty, gross, fee, status):
        await self.ledger.record_cumulative_fill(client_order_id=cid, exchange_order_id=self.posts[cid]["exchange_id"],
            cumulative_base=D(qty), cumulative_quote=D(gross), cumulative_fee=D(fee), status=status)

    async def cancel_session_limit(self, *, client_order_id, exchange_order_id, symbol, session):
        assert self.posts[client_order_id]["exchange_id"] == exchange_order_id
        self.cancels.append(client_order_id)
        return True  # Acknowledgement alone does not prove a final filled quantity.


@asynccontextmanager
async def temporary_round_ledger():
    import asyncpg

    dsn = urlsplit(os.environ["STOCKS_SESSION_TEST_DSN"])
    assert dsn.hostname in {"localhost", "127.0.0.1", "::1"}
    name = "stock_round_test_" + uuid.uuid4().hex
    admin = await asyncpg.connect(dsn.geturl())
    await admin.execute(f"CREATE DATABASE {name} ENCODING 'UTF8' TEMPLATE template0")
    ledger = PostgresManagedLedger(urlunsplit(dsn._replace(path="/" + name)))
    try:
        await ledger.initialize()
        yield ledger
    finally:
        await ledger.close()
        await admin.execute(f"DROP DATABASE {name}")
        await admin.close()


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires a designated loopback PostgreSQL")
@pytest.mark.parametrize(("symbol", "wallet_symbol"), [("MU", "MU"), ("SKHY", "SKHYV")])
async def test_wallet_sell_reserves_only_verified_shares_and_excludes_strategy_with_partial_cancel(symbol, wallet_symbol):
    async with temporary_round_ledger() as ledger:
        await ledger.set_live_authorized(True)
        ledger.set_quote_balances(D(500), D(500))
        holding = dict(symbol=wallet_symbol, asset=f"EQ_{wallet_symbol}", total=D(4), available=D(4),
                       locked=0, freeze=0, withdrawing=0)
        wallet = dict(source="binance_funding_wallet", observed_at_ms=int(time.time()*1000),
                      usdc_total=D(500), usdc_available=D(500), items=[holding])
        ledger.funding_snapshot = wallet
        policy = StocksExecutorPolicy(ledger, "LIVE", True)
        policy.update_market({symbol}, {symbol: D(100)})
        policy.live_account = SimpleNamespace(current=wallet)
        policy.history = SimpleNamespace(ready=True, external_latched=False)
        venue = LocalVenue(ledger, wallet, symbol)
        app = SimpleNamespace(state=SimpleNamespace(stocks_ledger=ledger, stocks_policy=policy,
            stocks_connector=venue, stocks_economic_authorized=True, stocks_settings=SimpleNamespace(mode="LIVE")))
        venue.orders = SessionOrders(app)
        await venue.orders.initialize()
        async with ledger._pool.acquire() as db:
            await db.execute(f"""INSERT INTO {ledger.SCHEMA}.inventory_lots
                (owner_id,symbol,total_base,available_base,cost_quote)
                VALUES ('unassigned',$1,0.5,0.5,45),(':round:test-round',$1,1,1,90)""", symbol)
        if wallet_symbol != symbol:
            assert await ledger.wallet_sell_capacity(wallet_symbol) is None
            current = dict(holding, symbol=symbol, asset=f"EQ_{symbol}")
            wallet["items"].append(current)
            assert await ledger.wallet_sell_capacity(symbol) is None
            current.update(total=0, available=0)
            assert await ledger.wallet_sell_capacity(symbol) == 3
            wallet["items"].remove(current)
            async with ledger._pool.acquire() as db:
                await db.execute(f"""INSERT INTO {ledger.SCHEMA}.inventory_lots
                    (owner_id,symbol,total_base,available_base,cost_quote)
                    VALUES (':round:legacy',$1,1,1,90)""", wallet_symbol)
                assert await ledger._wallet_sell_inventory(db, symbol) is None
                await db.execute(f"DELETE FROM {ledger.SCHEMA}.inventory_lots WHERE symbol=$1", wallet_symbol)
        assert await ledger.wallet_sell_capacity(symbol) == 3
        request = dict(id="wallet-001", symbol=symbol, side="SELL", session="24H", shares="1.5", wallet_sell=True)
        venue.stale = True
        assert (await venue.orders.preview(request))["allowed"]
        assert not venue.posts
        await venue.orders.confirm(request)
        assert await ledger.wallet_sell_capacity(symbol) == D("1.5")
        assert await ledger.managed_available("unassigned", symbol) == 0
        with pytest.raises(LedgerLimitExceeded):
            await venue.orders.confirm(dict(request, id="wallet-002", shares="1.51"))
        with pytest.raises(ValueError):
            await venue.orders.confirm(dict(request, id="wallet-003", source_owner="test-round"))
        await ledger.close()
        await ledger.initialize()
        ledger.funding_snapshot = wallet
        venue.orders = SessionOrders(app)
        await venue.orders.initialize()
        venue.stale = False
        await venue.orders.tick()
        assert len(venue.posts) == 1
        assert (await venue.orders.confirm(request))["state"] == "OPEN"
        cid = next(iter(venue.posts))
        assert venue.posts[cid]["symbol"] == symbol
        await venue.fill(cid, ".8", "80", ".4", "PARTIALLY_FILLED")
        assert await ledger.wallet_sell_capacity(symbol) is None  # Newer execution than wallet.
        await venue.orders.cancel(request["id"])
        assert venue.cancels == [cid]
        await venue.fill(cid, ".8", "80", ".4", "CANCELED")
        await venue.orders.tick()
        await venue.fill(cid, ".8", "80", ".8", "CANCELED")
        wallet["items"][0].update(total=D("3.2"), available=D("3.2"))
        await asyncio.sleep(.005)
        wallet["observed_at_ms"] = int(time.time() * 1000)
        assert await ledger.wallet_sell_capacity(symbol) == D("2.2")
        assert await ledger.managed_total(":round:test-round", symbol) == 1
        assert await ledger.managed_total("unassigned", symbol) == 0
        assert await ledger.managed_available("unassigned", symbol) == 0
        assert await ledger.realized_pnl() == D(5)
        row = await venue.orders.get(request["id"])
        assert (row["state"], row["cumulative_base"], row["cumulative_fee"]) == ("CANCELED", D(".8"), D(".8"))
        async with ledger._pool.acquire() as db:
            assert await db.fetchval(f"""SELECT fees_quote FROM {ledger.SCHEMA}.inventory_lots
                WHERE owner_id='unassigned' AND symbol=$1""", symbol) == D(".5")
        wallet["observed_at_ms"] -= 100000000
        assert await ledger.wallet_sell_capacity(symbol) is None


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires a designated loopback PostgreSQL")
@pytest.mark.parametrize("force", [False, True])
async def test_partial_round_recovery_across_days_keeps_manual_stock_and_actual_fees_separate(force):
    async with temporary_round_ledger() as ledger:
        await ledger.ensure_whitelist({"MU"})
        ledger.set_quote_balances(D(1000), D(1000))
        wallet = dict(source="binance_funding_wallet", observed_at_ms=int(time.time()*1000),
                      usdc_total=D(1000), usdc_available=D(1000),
                      items=[dict(symbol="MU", asset="EQ_MU", total=10, available=10, locked=0,
                                  freeze=0, withdrawing=0)])
        ledger.funding_snapshot = wallet
        policy = StocksExecutorPolicy(ledger, "LIVE", True)
        policy.update_market({"MU"}, {"MU": D(100)}, "2026-11-23")
        policy.live_account = SimpleNamespace(current=wallet)
        policy.history = SimpleNamespace(ready=True, external_latched=False)
        venue = LocalVenue(ledger, wallet)
        app = SimpleNamespace(state=SimpleNamespace(stocks_ledger=ledger, stocks_policy=policy,
            stocks_connector=venue, stocks_economic_authorized=True, stocks_settings=SimpleNamespace(mode="LIVE")))

        async def restart():
            venue.orders = SessionOrders(app)
            rounds = SessionRounds(ledger, venue.orders)
            await venue.orders.initialize()
            await rounds.initialize()
            return rounds

        rounds = await restart()
        batch = "test-round-01"
        owner = session_round_owner(batch)
        terms = dict(id=batch, symbol="MU", session="24H", first_drop=1, first_amount=100,
                     adds=0, add_amount=50, spacing=1, take_mode="NET", take_value=5)

        async def pump(count=3):
            for _ in range(count):
                await venue.orders.tick()
                await rounds._step(batch)
            return await rounds.get(batch)

        # Create the pre-existing manual lot through normal order and fill accounting.
        manual = await venue.orders.confirm(dict(id="test-manual-buy", symbol="MU", side="BUY", session="24H",
                                                  quote_budget="50", offset_pct=0))
        await venue.orders.tick()
        cid = manual["client_order_id"]
        old_qty = venue.posts[cid]["quantity"]
        await venue.fill(cid, old_qty, old_qty * D(100), ".35", "FILLED")
        await venue.orders.tick()
        assert await ledger.managed_total("unassigned", "MU") == old_qty == D(".49")

        venue.stale = True
        waiting = await rounds.confirm(terms)
        assert waiting["anchor"] is None
        venue.stale = False
        state = await pump(1)
        assert D(state["anchor"]) == D(100)
        venue.bid, venue.ask = D("98.95"), D("99")
        assert (await rounds.confirm(terms))["children"] == []
        with pytest.raises(LedgerConflict):
            await rounds.confirm(dict(terms, first_amount=200))
        state = await pump()
        assert len(state["children"]) == 1
        key = state["children"][0]["id"]
        cid = (await venue.orders.get(key))["client_order_id"]
        assert venue.posts[cid]["quantity"] == D("1")
        await venue.fill(cid, ".40", "39.60", ".35", "PARTIALLY_FILLED")
        assert D((await pump(1))["qty"]) == D(".40")
        assert await ledger.managed_total(owner, "MU") == D(".40")

        # A date rollover and new worker do not invent a terminal receipt.
        venue.trading_date = "2026-11-24"
        rounds = await restart()
        assert len((await pump())["children"]) == 1
        assert len(venue.posts) == 2
        await venue.fill(cid, ".40", "39.60", ".35", "EXPIRED")
        state = await pump()
        second = state["children"][1]
        assert D(second["size"]) == D("60.05") == D(100) - D("39.60") - D(".35")
        cid2 = (await venue.orders.get(second["id"]))["client_order_id"]
        assert cid2 != cid and venue.posts[cid2]["quantity"] == D(".60")
        await venue.fill(cid2, ".60", "59.40", ".35", "FILLED")
        state = await pump()
        assert (D(state["qty"]), D(state["buy_cost"])) == (D(1), D("99.70"))
        assert D(state["target_price"]) == D("105.05")

        # A manual SELL cannot borrow the round's stock, even with spare wallet shares.
        manual_sell = dict(id="manual-sell-check", symbol="MU", session="24H", side="SELL", shares=".60")
        with pytest.raises((LedgerLimitExceeded, PolicyViolation, LedgerConflict)):
            await venue.orders.confirm(manual_sell)
        with pytest.raises((LedgerLimitExceeded, LedgerConflict, ValueError)):
            await venue.orders.confirm(dict(manual_sell, source_owner=owner))
        venue.bid, venue.ask = D(106), D("106.05")
        state = await pump(4)
        sell = state["children"][-1]
        assert sell["side"] == "SELL" and D(sell["size"]) == D(1)
        assert await ledger.managed_available(owner, "MU") == 0
        sell_cid = (await venue.orders.get(sell["id"]))["client_order_id"]
        await venue.fill(sell_cid, ".40", "42.40", ".35", "PARTIALLY_FILLED")
        assert D((await pump(1))["qty"]) == D(".60")
        if force:
            import asyncio
            venue.bid, venue.ask = D("83"), D("83.05")  # Below both cost and take-profit.
            op = "force-close-op"
            first, replay = await asyncio.gather(rounds.close(batch, op), rounds.close(batch, op))
            assert first["operations"] == replay["operations"] == {op:"close"}
            assert first["force_close"] and first["target_price"] is None
            assert first["projection"]["target"] is None and first["projection"]["locked_exit_price"] is None
            assert (await venue.orders.get(sell["id"]))["cancel_requested"] is True
            assert venue.cancels == [sell_cid] and len(venue.posts) == 4
            rounds = await restart()
            assert (await rounds.close(batch, op))["force_close"]
            await pump()
            assert len(venue.posts) == 4
            await venue.fill(sell_cid, ".45", "47.70", ".35", "CANCELED")
            state = await pump(5)
            exiting = state["children"][-1]
            assert exiting["force_close"] and D(exiting["size"]) == D(".55") and D(exiting["price"]) == 83
            cid3 = (await venue.orders.get(exiting["id"]))["client_order_id"]
            assert venue.posts[cid3]["quantity"] == D(".55")
            await venue.fill(cid3, ".25", "20.75", ".35", "PARTIALLY_FILLED")
            await rounds.close(batch, "another-close-op")
            assert D((await pump())["qty"]) == D(".30")
            assert len(venue.posts) == 5 and venue.cancels == [sell_cid]
            venue.trading_date = "2026-11-25"
            await venue.fill(cid3, ".25", "20.75", ".35", "EXPIRED")
            venue.bid, venue.ask = D("78"), D("78.02")
            rounds = await restart()
            state = await pump(5)
            replacement = state["children"][-1]
            assert replacement["force_close"] and D(replacement["size"]) == D(".30")
            cid4 = (await venue.orders.get(replacement["id"]))["client_order_id"]
            assert venue.posts[cid4]["quantity"] == D(".30") and venue.posts[cid4]["price"] == 78
            await venue.fill(cid4, ".30", "23.40", ".35", "FILLED")
            done = await pump()
            assert done["state"] == "COMPLETED" and D(done["qty"]) == 0
            assert D(done["net_profit"]) == D("-8.90")
            assert (await rounds.close(batch,op)) == done
            assert len(venue.posts) == 6 and await ledger.managed_total("unassigned","MU") == old_qty
            return
        venue.trading_date = "2026-11-25"
        rounds = await restart()
        assert len((await pump())["children"]) == 3
        await venue.fill(sell_cid, ".40", "42.40", ".35", "EXPIRED")
        state = await pump(4)
        exit_order = state["children"][-1]
        assert len(state["children"]) == 4 and D(exit_order["size"]) == D(".60")
        sell_cid2 = (await venue.orders.get(exit_order["id"]))["client_order_id"]
        assert sell_cid2 != sell_cid
        assert D(exit_order["price"]) == D("105.00")
        await venue.fill(sell_cid2, ".60", "63.60", ".35", "FILLED")
        rounds = await restart()
        state = await pump()
        assert state["state"] == "COMPLETED" and D(state["net_profit"]) == D("5.60")
        assert await ledger.managed_total(owner, "MU") == 0
        assert await ledger.managed_available("unassigned", "MU") == old_qty
        assert len(venue.posts) == 5
        assert (await rounds.confirm(terms)) == state
        assert (await ledger.capital_usage(policy.prices))["fee_reserve"] == 0


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires a designated loopback PostgreSQL")
@pytest.mark.parametrize("session,phase,hour", [("24H","OVERNIGHT",1), ("RTH","MARKET_OPEN",15)])
@pytest.mark.parametrize("parallel", [False, True])
async def test_confirmed_round_posts_signed_day_orders_to_loopback(monkeypatch,session,phase,hour,parallel):
    from bidict import bidict
    from hummingbot.connector.exchange.binance_stocks import binance_stocks_constants as constants
    from hummingbot.connector.exchange.binance_stocks.binance_stocks_exchange import BinanceStocksExchange
    from hummingbot.connector.exchange.binance_stocks.binance_stocks_position_provider import ManagedLedgerEquityPositionProvider
    from hummingbot.core.web_assistant.connections.connections_factory import ConnectionsFactory
    from stocks_runtime import session_orders, session_rounds
    from stocks_runtime.market_calendar import xnys_market_state
    from test.hummingbot.connector.exchange.binance_stocks.binance_stocks_stateful_simulator import BinanceStocksStatefulSimulator

    # Drive an overnight session without using the date of the test host, or real credentials.
    opened = datetime(2026, 11, 23, hour, 5, tzinfo=timezone.utc)
    ms = int(opened.timestamp() * 1000)
    clock = SimpleNamespace(time=lambda: ms / 1000, time_ns=lambda: ms * 1_000_000)
    monkeypatch.setattr(session_rounds, "time", clock)
    monkeypatch.setattr(session_orders, "time", clock)
    calendar = xnys_market_state(opened, session=session)
    server = BinanceStocksStatefulSimulator()
    await server.start()
    assert urlsplit(server.base_url).hostname == "127.0.0.1"
    monkeypatch.setattr(constants, "REST_URL", server.base_url)
    monkeypatch.setattr(constants, "WS_URL", server.ws_url)
    try:
        await ConnectionsFactory().close()
        async with temporary_round_ledger() as ledger:
            await ledger.ensure_whitelist({"AAPL"})
            await ledger.set_live_authorized(True)
            ledger.set_quote_balances(D(1000), D(1000))
            wallet = dict(source="binance_funding_wallet", observed_at_ms=int(time.time()*1000),
                          usdc_total=D(1000), usdc_available=D(1000), items=[])
            ledger.funding_snapshot = wallet
            policy = StocksExecutorPolicy(ledger, "LIVE", True)
            policy.update_market({"AAPL"}, {"AAPL": D(200)}, calendar.trading_date)
            policy.live_account = SimpleNamespace(current=wallet)
            policy.history = SimpleNamespace(ready=True, external_latched=False)
            connector = BinanceStocksExchange("key", "secret", trading_pairs=["AAPL-USDC"],
                disclaimer_confirmed=True, position_provider=ManagedLedgerEquityPositionProvider(ledger))
            connector._session_now_ms = lambda: ms
            connector._set_trading_pair_symbol_map(bidict({"AAPL": "AAPL-USDC"}))
            connector.set_economic_authorized(True)
            connector.set_account_authorized(True)
            connector.set_new_risk_gate(policy.new_risk_ready)
            connector.restore_market_state(phase, source="BINANCE",
                event_timestamp=calendar.session_open.timestamp(), valid_until=calendar.valid_until.timestamp(),
                trading_date=calendar.trading_date)
            connector.process_market_state_event({"e": "tradingStatus", "s": "AAPL", "status": "TRADING"})
            connector.process_market_state_event({"e": "tradability", "s": "AAPL", "tradability": "BUY_SELL"})
            server.symbol_rule_overrides.update(overnightSupported=session=="24H", extendedSession=session=="24H", fractionable=True,
                fractionableEh=True, tradability="BUY_SELL", stepSize=".01", minQty=".01", minNotional="5",
                multiplierDown=".9", multiplierUp="1.1")
            server.quote_overrides.update(T=None, bp="199.90", ap="200")
            app = SimpleNamespace(state=SimpleNamespace(stocks_ledger=ledger, stocks_policy=policy,
                stocks_connector=connector, stocks_economic_authorized=True, stocks_settings=SimpleNamespace(mode="LIVE")))
            orders = SessionOrders(app)
            rounds = SessionRounds(ledger, orders)
            await orders.initialize()
            await rounds.initialize()
            connector.set_session_limit_guard(orders.final_guard)

            preview = await orders.preview(dict(id="local-manual-preview", symbol="AAPL", session=session,
                                                side="BUY", offset_pct=0, quote_budget="100"))
            assert preview["eligible"] and not preview["binance_economic_request"]
            assert await orders.get("local-manual-preview") is None and server.place_requests == 0
            key = "local-http-round"
            terms = dict(id=key, symbol="AAPL", session=session, first_drop=1, first_amount=100,
                         adds=0, add_amount=50, spacing=1, take_mode="NET", take_value=5)
            if parallel:
                terms.update(buy_dispatch="PARALLEL_LIMITS", adds=2, spacing=3)
            assert (await rounds.confirm(terms))["anchor"] is None
            ms += 6000  # The official REST BBO can predate the request start by five seconds.
            await rounds._step(key)
            assert D((await rounds.get(key))["anchor"]) == 200
            if parallel:
                wires = list(server.orders.values())
                round_state = await rounds.get(key)
                queued = [await orders.get(child["id"]) for child in round_state["children"]]
                assert server.place_requests == len(wires) == 3, (
                    round_state["reason"], [(o["state"], o["reason"]) for o in queued],
                )
                assert [D(wire["price"]) for wire in wires] == [198, 192, 186]
                assert all(wire["tradingSession"]==session and wire["timeInForce"]=="DAY"
                           and wire["orderStatus"]=="NEW" and wire["filledQuantity"]=="0" for wire in wires)
                assert len((await rounds.confirm(terms))["children"]) == 3
                await orders.tick()
                assert server.place_requests == 3
                return
            chart = (await rounds.get(key))["projection"]
            assert (chart["bid"], chart["ask"]) == ("199.9", "200")
            assert chart["levels"][0]["basis"] == "ESTIMATE" and chart["break_even"] is None
            server.quote_overrides.update(bp="197.9", ap="198")
            ms += 6000
            await rounds._step(key)
            await rounds._step(key)
            child = (await rounds.get(key))["children"][0]
            row = await orders.get(child["id"])
            assert row["state"] == "WAITING_QUOTE" and server.place_requests == 0
            ms += 6000
            cid = row["client_order_id"]

            # Expire the first order's quote inside the real web assistant,
            # after throttling/registration but before authentication or transport.
            delay_next_post = True
            async def delay_once(request):
                nonlocal ms, delay_next_post
                if delay_next_post and request.url.endswith(constants.ORDER_PLACE_PATH_URL):
                    delay_next_post = False
                    ms += 11000
                return request
            connector._web_assistants_factory._rest_pre_processors.append(SimpleNamespace(pre_process=delay_once))
            await orders.tick()
            blocked = await orders.get(child["id"])
            assert not delay_next_post
            assert blocked["state"] == "LOCKED" and blocked["registered_id"] is None
            assert blocked["client_order_id"] == cid and blocked["locked_price"] == D(198)
            assert server.place_requests == server.detail_requests == 0
            reserved = await ledger.executor_record(child["id"])
            assert reserved["status"] == "RESERVED" and not reserved["orders"]
            assert reserved["estimated_notional"] + reserved["fee_reserve"] == 100
            server.quote_overrides.update(bp="196.90", ap="197.00")
            ms += 6000
            await orders.tick()
            assert list(server.orders) == [cid]
            wire = server.orders[cid]  # The loopback receiver has validated the actual request HMAC.
            assert (wire["symbol"], wire["side"], wire["orderType"], wire["tradingSession"], wire["timeInForce"],
                    wire["walletType"], wire["tokenize"]) == ("AAPL", "BUY", "LIMIT", session, "DAY", "CARD", "false")
            assert D(wire["price"]) == D(198) and D(wire["quantity"]) == D(".50")
            record = await ledger.executor_record(child["id"])
            assert record["orders"][0]["client_order_id"] == cid
            assert record["orders"][0]["exchange_order_id"] == wire["orderId"]
            assert (await rounds.confirm(terms))["children"][0]["id"] == child["id"]
            await orders.tick()
            await rounds._step(key)
            assert len((await rounds.get(key))["children"]) == server.place_requests == 1
            page = await rounds.list("active", None, 1)
            assert [r["id"] for r in page["rows"]] == [key]
            assert page["rows"][0]["state"] == "RECONCILING"
            assert page["rows"][0]["projection"]["bid"] is None
            new_key = "local-http-round-next"
            await rounds.confirm({**terms, "id":new_key})
            first = await rounds.list("all", None, 1)
            assert first["next_cursor"] == new_key
            second = await rounds.list("all", first["next_cursor"], 1)
            assert [r["id"] for r in second["rows"]] == [key] and second["next_cursor"] is None
            assert (await rounds.list("completed", None, 10))["rows"] == []
            assert server.place_requests == 1
    finally:
        await ConnectionsFactory().close()
        await server.stop()
