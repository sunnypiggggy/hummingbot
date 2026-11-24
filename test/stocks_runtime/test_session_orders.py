import os
import time
import uuid
from decimal import Decimal as D
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import urlsplit, urlunsplit

import pytest

from stocks_runtime.ledger import LedgerConflict, LedgerLimitExceeded, PostgresManagedLedger
from stocks_runtime.policy import StocksExecutorPolicy
from stocks_runtime.executor_config import equity_fee_reserve, session_round_owner
from stocks_runtime.session_orders import SessionOrders, normalized, order_price, order_quantity
from hummingbot.connector.exchange.binance_stocks.binance_stocks_order_context import SessionPreDispatchBlocked


def quote():
    now = int(time.time()*1000)
    return dict(bid=D("99.81"), ask=D("100.09"), tick_size=D(".05"), step_size=D(".01"),
                min_qty=D(".01"), max_qty=1000, min_notional=5, max_notional=50000,
                min_price=90, max_price=110, fractional=True, fractional_extended=True, phase="OVERNIGHT",
                quote_source="test", eligible=True,
                quote_at_ms=now, session_open_ms=now-10000, day_close_ms=now+86400000,
                trading_date="2026-11-23", overnight_supported=True, tradability="BOTH")


def buy(key):
    return dict(id=key, symbol="MU", side="BUY", session="24H", offset_pct=-1, quote_budget="100")


def test_exact_quantity_rounding_preserves_price_protection_and_budget():
    def priced_terms(request, market):
        anchor, price = order_price(request, market)
        return anchor, price, order_quantity(request, market, price)
    m = quote()
    anchor, price, amount = priced_terms(normalized(buy("order-buy")), m)
    assert (anchor, price, amount) == (D("100.09"), D("99.05"), D("1.00"))
    assert amount * price + D(".35") <= 100
    sell = normalized(dict(id="order-sell", symbol="MU", session="24H", side="SELL",
                           shares=".25", offset_pct=1))
    assert priced_terms(sell, m) == (D("99.81"), D("100.85"), D(".25"))
    with pytest.raises(ValueError):
        priced_terms(dict(sell, shares=".251"), m)
    with pytest.raises(ValueError):
        normalized(dict(buy("order-buy"), limit_price=90))
    exact = dict(m, ask=D("1"), step_size=D(".000001"), tick_size=D(".01"))
    for budget in ("350.34", "350.35", "350.36", "498.99", "500.00"):
        order = normalized(dict(buy("cent-test"), offset_pct=0, quote_budget=budget))
        _, limit, qty = priced_terms(order, exact)
        assert limit*qty + equity_fee_reserve(limit*qty) <= D(budget)
    fractional_tick = dict(m, tick_size=D(".006"), ask=D("20.02"), bid=D("20.01"),
                           fractional_extended=False)
    plain = normalized(dict(buy("price-step"), offset_pct=0, quote_budget="150.00"))
    assert priced_terms(plain, fractional_tick) == (D("20.02"), D("20.01"), 7)
    with pytest.raises(ValueError, match="等待允许碎股"):
        priced_terms(sell, fractional_tick)
    regular = dict(fractional_tick, phase="MARKET_OPEN")
    assert priced_terms(sell, regular)[2] == D(".25")


def test_calculated_buy_uses_common_eight_decimal_increment_without_rounding_sells():
    market = dict(quote(), step_size=D(".000000003"), min_qty=D(".000000003"))
    price = D("89.33")
    order = normalized(dict(buy("order-buy"), quote_budget="50"))
    amount = order_quantity(order, market, price)
    assert amount == D(".55580430")
    assert amount % D(".000000003") == amount % D(".00000001") == 0
    assert amount * price + equity_fee_reserve(amount * price) <= 50
    assert (amount + D(".00000003")) * price + equity_fee_reserve(amount * price) > 50
    sell = normalized(dict(id="order-sell", symbol="MU", session="24H", side="SELL", shares=".555804321"))
    assert order_quantity(sell, market, price) == D(".555804321")


def test_session_authorization_on_real_http_routes():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from stocks_runtime.auth import auth_user, require_session_live_confirmation
    from stocks_runtime.router import router
    from stocks_runtime.session_rounds import router as rounds

    app = FastAPI(redirect_slashes=False)
    app.include_router(router)
    app.include_router(rounds)
    app.middleware("http")(require_session_live_confirmation)
    app.dependency_overrides[auth_user] = lambda: "isolated-test"
    service = SimpleNamespace(confirm=AsyncMock(return_value={"ok":True}),
                              preview=AsyncMock(return_value={"allowed":True}))
    app.state.stocks_session_orders = service
    close_round = AsyncMock(return_value={"ok": True})
    app.state.stocks_session_rounds = SimpleNamespace(close=close_round)
    app.state.stocks_settings = SimpleNamespace(mode="LIVE")
    app.state.stocks_economic_authorized = True
    with TestClient(app) as client:
        routes = ["/stocks/session-orders", "/stocks/session-orders/order-001/cancel",
                  "/stocks/session-rounds", "/stocks/session-rounds/round-001/stop",
                  "/stocks/session-rounds/round-001/resume", "/stocks/session-rounds/round-001/close"]
        for route in routes:
            for headers in [{}, {"X-Stock-Expected-Mode":"PAPER"},
                            [("X-Stock-Expected-Mode","LIVE"), ("X-Stock-Expected-Mode","PAPER")]]:
                assert client.post(route, headers=headers, json=buy("http-test")).status_code == 409
        service.confirm.assert_not_awaited()
        close_round.assert_not_awaited()
        assert client.post(routes[0], headers={"X-Stock-Expected-Mode":"LIVE"}, json=buy("http-test")).status_code == 200
        assert client.post(routes[-1], headers={"X-Stock-Expected-Mode":"LIVE"},
                           json={"id":"force-intent-1"}).status_code == 200
        close_round.assert_awaited_once_with("round-001", "force-intent-1")
        app.state.stocks_settings.mode = "SHADOW"
        assert client.post(routes[0], headers={"X-Stock-Expected-Mode":"LIVE"}, json=buy("http-shadow")).status_code == 409
        assert client.post(routes[-1], headers={"X-Stock-Expected-Mode":"LIVE"},
                           json={"id":"force-intent-2"}).status_code == 409
        assert client.post(routes[0] + "/preview", json=buy("preview-only")).status_code == 200
        app.state.stocks_settings.mode = "PAPER"
        assert client.post(routes[0] + "/preview", json=buy("paper-only")).status_code == 409
        assert client.get(routes[0]).status_code == 409


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires explicitly selected loopback test PostgreSQL")
async def test_persistent_session_orders():
    """Use a new empty database and a connector that only writes local ledger evidence."""
    import asyncpg
    dsn = urlsplit(os.environ["STOCKS_SESSION_TEST_DSN"])
    assert dsn.hostname in {"localhost", "127.0.0.1", "::1"}
    name = "stock_session_test_" + uuid.uuid4().hex
    control = await asyncpg.connect(dsn.geturl())
    await control.execute(f"CREATE DATABASE {name} ENCODING 'UTF8' TEMPLATE template0")
    test_url = urlunsplit(dsn._replace(path="/" + name))
    ledger = PostgresManagedLedger(test_url)
    try:
        await ledger.initialize()
        await ledger.ensure_whitelist({"MU"})
        ledger.set_quote_balances(D(1000), D(1000))
        policy = StocksExecutorPolicy(ledger, "LIVE", True)
        policy.update_market({"MU"}, {"MU": D(100)}, "2026-11-23")
        wallet = dict(source="binance_funding_wallet", observed_at_ms=int(time.time()*1000),
                      usdc_total=D(1000), usdc_available=D(1000),
                      items=[dict(symbol="MU", asset="EQ_MU", available=10, locked=0, freeze=0,
                                  withdrawing=0, total=10)])
        ledger.funding_snapshot = wallet
        policy.live_account = SimpleNamespace(current=wallet)
        policy.history = SimpleNamespace(ready=True, external_latched=False)
        market = dict(quote(), eligible=False, reason="closed")
        posts, cancels = [], []
        async def snapshot(symbol, session):
            return market.copy()
        async def place(**order):
            await service.final_guard(**order)
            posts.append(order)
            await ledger.register_order(client_order_id=order["client_order_id"], executor_id=order["executor_id"],
                                        symbol="MU", side=order["side"], requested_base=order["quantity"], order_type="LIMIT")
            raise TimeoutError("simulated lost response")
        async def cancel(**order):
            cancels.append(order)
            return True
        connector = SimpleNamespace(session_market=snapshot, place_session_limit=place, cancel_session_limit=cancel)
        state = SimpleNamespace(stocks_ledger=ledger, stocks_policy=policy, stocks_connector=connector,
                                stocks_economic_authorized=True, stocks_settings=SimpleNamespace(mode="LIVE"))
        app = SimpleNamespace(state=state)
        service = SessionOrders(app)
        await service.initialize()
        request = buy("session-open-001")
        state.stocks_settings.mode = "SHADOW"
        state.stocks_economic_authorized = False
        assert (await service.preview(request))["locked_price"] is None
        with pytest.raises(PermissionError):
            await service.confirm(request)
        state.stocks_settings.mode = "LIVE"
        state.stocks_economic_authorized = True
        assert await service.get(request["id"]) is None
        first = await service.confirm(request)
        assert first["state"] == "WAITING_QUOTE" and first["locked_price"] is None
        assert (await service.confirm(request))["client_order_id"] == first["client_order_id"]
        with pytest.raises(LedgerConflict):
            await service.confirm(dict(request, offset_pct=1))
        usage = await ledger.capital_usage(policy.prices)
        assert usage["pending_buy_principal"] + usage["fee_reserve"] == 100
        market.update(eligible=True, quote_at_ms=first["confirmed_at_ms"]-10000)
        await service.tick()
        assert not posts and (await service.get(request["id"]))["state"] == "WAITING_QUOTE"
        market.update(quote_at_ms=int(time.time()*1000), min_price=105)
        state.stocks_reconcile_only = True
        await service.tick()
        assert not posts and (await service.get(request["id"]))["state"] == "WAITING_QUOTE"
        with pytest.raises(PermissionError, match="维护核对"):
            await service.cancel(request["id"])
        state.stocks_reconcile_only = False
        await service.tick()
        locked = await service.get(request["id"])
        assert locked["state"] == "LOCKED" and locked["locked_price"] == D("99.05")
        market.update(min_price=90, ask=D("101.04"))
        service = SessionOrders(app)
        await service.tick()
        assert len(posts) == 1 and posts[0]["price"] == D("99.05")
        unknown = await service.get(request["id"])
        assert unknown["state"] == "UNKNOWN" and unknown["cumulative_fee"] is None
        await service.tick()
        await service.cancel(request["id"])
        assert not cancels and len(posts) == 1
        cid = first["client_order_id"]
        async def fill(cid, exchange_id, qty, gross, fee, status):
            await ledger.record_cumulative_fill(client_order_id=cid, exchange_order_id=exchange_id,
                cumulative_base=D(qty), cumulative_quote=D(gross), cumulative_fee=D(fee), status=status)
        with pytest.raises(LedgerConflict):
            await fill(cid, "mock-001", ".1", "9.8", ".35", "FILLED")
        await fill(cid, "mock-001", ".3", "29.4", ".35", "PARTIALLY_FILLED")
        state.stocks_reconcile_only = True
        await service.tick()
        assert not cancels and len(posts) == 1
        state.stocks_reconcile_only = False
        await service.tick()
        assert len(cancels) == 1 and (await service.get(request["id"]))["state"] == "CANCEL_PENDING"
        await fill(cid, "mock-001", ".3", "29.4", ".35", "CANCELED")
        state.stocks_reconcile_only = True
        state.stocks_economic_authorized = False
        await service.tick()
        await service._status(request["id"], "UNKNOWN", "延迟到达的旧状态")
        assert (await service.get(request["id"]))["state"] == "CANCELED"
        assert len(cancels) == len(posts) == 1
        state.stocks_reconcile_only = False
        state.stocks_economic_authorized = True
        assert await ledger.managed_total("unassigned", "MU") == D(".3")
        usage = await ledger.capital_usage(policy.prices)
        assert usage["pending_buy_principal"] == usage["fee_reserve"] == 0

        market.update(eligible=False)
        child = dict(buy("session-round-01"), target_trading_date="2026-11-23")
        round_id = "unassigned"
        owned_lot = session_round_owner(round_id)
        first = await service.child(child, round_id=round_id, limit_price=D("96.29"))
        market.update(eligible=True, quote_at_ms=int(time.time()*1000))
        await service.tick()
        assert posts[-1]["price"] == D("96.25")
        await fill(first["client_order_id"], "mock-002", ".5", "48", ".35", "CANCELED")
        await service.tick()
        assert await ledger.managed_total(owned_lot, "MU") == D(".5")
        assert await ledger.managed_total(round_id, "MU") == D(".3")
        sell = dict(id="session-sell-001", symbol="MU", session="24H", side="SELL", shares=".5")
        with pytest.raises(LedgerLimitExceeded):
            await service.confirm(dict(sell, source_owner=round_id))
        with pytest.raises(ValueError):
            await service.confirm(dict(sell, source_owner=owned_lot))
        with pytest.raises(LedgerConflict):
            await ledger.reserve_intent(executor_id="generic-sell-1", executor_type="order_executor",
                symbol="MU", side="SELL", requested_base=D(".5"), estimated_notional=D(50),
                config={}, source_owner=owned_lot)
        market.update(eligible=False)
        owned = await service.child(dict(sell, target_trading_date=first["target_date"]),
                                    round_id=round_id, limit_price=D("100"))
        assert await ledger.managed_available(owned_lot, "MU") == 0
        await service.cancel(owned["id"])
        assert await ledger.managed_available(owned_lot, "MU") == D(".5")
        later = await service.confirm(buy("session-later-01"))
        market.update(trading_date="2026-11-24")
        await service.tick()
        assert (await service.get(later["id"]))["state"] == "EXPIRED"
        assert len(posts) == 2
        market.update(eligible=False, trading_date="2026-11-23", fractional_extended=False, ask=D("100"))
        tiny = await service.confirm(dict(buy("session-fraction"), quote_budget="20", offset_pct=0))
        market.update(eligible=True, phase="OVERNIGHT", quote_at_ms=int(time.time()*1000))
        await service.tick()
        frozen = await service.get(tiny["id"])
        assert frozen["state"] == "LOCKED" and frozen["quantity"] is None
        assert frozen["anchor"] == frozen["locked_price"] == 100
        service = SessionOrders(app)
        market.update(phase="MARKET_OPEN", ask=D("108"), quote_at_ms=int(time.time()*1000))
        await service.tick()
        submitted = await service.get(tiny["id"])
        assert submitted["locked_price"] == 100 and submitted["quantity"] == D(".19")
        assert submitted["quote_at_ms"] == frozen["quote_at_ms"]
        market.update(eligible=False, fractional=False)
        invalid = await service.confirm(dict(buy("session-minimum"), quote_budget="6", offset_pct=0))
        market.update(eligible=True, quote_at_ms=int(time.time()*1000))
        await service.tick()
        rejected = await service.get(invalid["id"])
        assert rejected["state"] == "REJECTED" and rejected["locked_price"] == rejected["anchor"] == D("108")

        # Signing/transport boundary for a SELL. The stock lot must stay reserved
        # while a fresh quote is obtained; the original quantity, price and CID survive.
        registrations = []
        async def stopped_before_signing(**order):
            await service.final_guard(**order)
            registrations.append(order)
            await ledger.register_order(client_order_id=order["client_order_id"], executor_id=order["executor_id"],
                                        symbol=order["symbol"], side=order["side"],
                                        requested_base=order["quantity"], order_type="LIMIT")
            raise SessionPreDispatchBlocked(order["client_order_id"], "signing blocked by stale quote")

        connector.place_session_limit = stopped_before_signing
        market.update(eligible=False, fractional=True)
        # No active call remains for the other registered ambiguous order.
        retry = await service.confirm(dict(sell, id="session-retry-sell", shares=".1"))
        assert await ledger.managed_available("unassigned", "MU") == D(".2")
        market.update(eligible=True, quote_at_ms=int(time.time()*1000))
        await service.tick()
        blocked = await service.get(retry["id"])
        assert blocked["state"] == "LOCKED" and blocked["registered_id"] is None
        assert blocked["reason"] == "signing blocked by stale quote"
        assert (await ledger.executor_record(retry["id"]))["status"] == "RESERVED"
        assert await ledger.managed_available("unassigned", "MU") == D(".2")
        assert len(registrations) == 1
        service = SessionOrders(app)
        connector.place_session_limit = place
        market.update(bid=D("95"), quote_at_ms=int(time.time()*1000))
        await service.tick()
        assert posts[-1] == registrations[0]
        again = await service.get(retry["id"])
        assert again["state"] == "UNKNOWN" and again["client_order_id"] == retry["client_order_id"]
        assert await ledger.managed_available("unassigned", "MU") == D(".2")
        await service.tick()
        assert posts.count(registrations[0]) == 1
        await fill(retry["client_order_id"], "simulated-sell", ".1", "10", ".35", "FILLED")
        await service.tick()
        assert await ledger.managed_total("unassigned", "MU") == D(".2")
        assert await ledger.managed_available("unassigned", "MU") == D(".2")

        async def inconsistent_evidence(**order):
            await service.final_guard(**order)
            await ledger.register_order(client_order_id=order["client_order_id"], executor_id=order["executor_id"],
                                        symbol=order["symbol"], side=order["side"],
                                        requested_base=order["quantity"], order_type="LIMIT")
            await ledger.bind_exchange_order(order["client_order_id"], "existing-exchange-order")
            raise SessionPreDispatchBlocked(order["client_order_id"], "simulated inconsistent evidence")

        connector.place_session_limit = inconsistent_evidence
        market.update(eligible=False)
        disputed = await service.confirm(buy("disputed-proof"))
        market.update(eligible=True, quote_at_ms=int(time.time()*1000))
        await service.tick()
        disputed = await service.get(disputed["id"])
        assert disputed["state"] == "UNKNOWN" and disputed["registered_id"] and disputed["exchange_order_id"]
    finally:
        await ledger.close()
        await control.execute(f"DROP DATABASE {name}")
        await control.close()
