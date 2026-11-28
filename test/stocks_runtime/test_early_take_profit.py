"""Exercise DAY take-profit orders through the signed loopback exchange and PostgreSQL."""

import asyncio
import json
import os
import time
from datetime import datetime, timezone
from decimal import Decimal as D
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from aiohttp import web
from bidict import bidict

from hummingbot.connector.exchange.binance_stocks import binance_stocks_constants as constants
from hummingbot.connector.exchange.binance_stocks.binance_stocks_exchange import BinanceStocksExchange
from hummingbot.connector.exchange.binance_stocks.binance_stocks_position_provider import ManagedLedgerEquityPositionProvider
from hummingbot.core.web_assistant.connections.connections_factory import ConnectionsFactory
from stocks_runtime import session_orders, session_rounds
from stocks_runtime.executor_config import session_round_owner
from stocks_runtime.market_calendar import xnys_market_state
from stocks_runtime.policy import StocksExecutorPolicy
from test.hummingbot.connector.exchange.binance_stocks.binance_stocks_stateful_simulator import BinanceStocksStatefulSimulator
from test.stocks_runtime.test_session_rounds_postgres import temporary_round_ledger


class AmbiguousAcknowledgementVenue(BinanceStocksStatefulSimulator):
    def __init__(self, drop_first_sell):
        super().__init__()
        self.drop_first_sell = drop_first_sell
        self.hidden_order = None

    async def place_order(self, request):
        response = await super().place_order(request)
        order = json.loads(response.body)["data"]
        if self.drop_first_sell and order["side"] == "SELL":
            self.drop_first_sell = False
            self.hidden_order = order["clientOrderId"]
            raise web.HTTPGatewayTimeout(text="Accepted by the local venue, acknowledgement lost")
        return response

    async def order_detail(self, request):
        if self.hidden_order and request.query.get("clientOrderId") == self.hidden_order:
            await self._signed_params(request)
            self.hidden_order = None
            self.detail_requests += 1
            raise web.HTTPServiceUnavailable(text="Local reconciliation query temporarily unavailable")
        return await super().order_detail(request)


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires a designated loopback PostgreSQL")
@pytest.mark.parametrize("case", ["rollover", "force_close", "manual_cancel", "residual", "touch", "legacy"])
async def test_take_profit_recovery_uses_signed_day_orders(monkeypatch, case):
    in_hours = case == "manual_cancel"
    session, phase, hour = ("RTH", "MARKET_OPEN", 15) if in_hours else ("24H", "OVERNIGHT", 1)
    ms = int(datetime(2026, 11, 23, hour, 5, tzinfo=timezone.utc).timestamp() * 1000)
    clock = SimpleNamespace(time=lambda: ms / 1000, time_ns=lambda: ms * 1_000_000)
    monkeypatch.setattr(session_orders, "time", clock)
    monkeypatch.setattr(session_rounds, "time", clock)
    server = AmbiguousAcknowledgementVenue(drop_first_sell=case == "rollover")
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
            holding = dict(symbol="AAPL", asset="EQ_AAPL", total=D(3), available=D(3),
                           locked=D(0), freeze=D(0), withdrawing=D(0))
            wallet = dict(source="binance_funding_wallet", observed_at_ms=time.time_ns() // 1_000_000,
                          usdc_total=D(1000), usdc_available=D(1000), items=[holding])
            ledger.funding_snapshot = wallet
            policy = StocksExecutorPolicy(ledger, "LIVE", True)
            policy.live_account = SimpleNamespace(current=wallet)
            policy.history = SimpleNamespace(ready=True, external_latched=False)
            connector = BinanceStocksExchange("key", "secret", trading_pairs=["AAPL-USDC"],
                disclaimer_confirmed=True, position_provider=ManagedLedgerEquityPositionProvider(ledger))
            connector._session_now_ms = lambda: ms
            connector._set_trading_pair_symbol_map(bidict({"AAPL": "AAPL-USDC"}))
            connector.set_economic_authorized(True)
            connector.set_account_authorized(True)
            connector.set_new_risk_gate(policy.new_risk_ready)
            connector.process_market_state_event({"e": "tradingStatus", "s": "AAPL", "status": "TRADING"})
            connector.process_market_state_event({"e": "tradability", "s": "AAPL", "tradability": "BUY_SELL"})
            server.symbol_rule_overrides.update(overnightSupported=not in_hours, extendedSession=not in_hours,
                fractionable=True, fractionableEh=True, tradability="BUY_SELL", stepSize=".01", minQty=".01",
                minNotional="5", multiplierDown=".9", multiplierUp="1.1")
            server.quote_overrides.update(T=None, bp="199.90", ap="200")
            app = SimpleNamespace(state=SimpleNamespace(stocks_ledger=ledger, stocks_policy=policy,
                stocks_connector=connector, stocks_economic_authorized=True, stocks_settings=SimpleNamespace(mode="LIVE")))
            key = "early-profit-test-round"
            owner = session_round_owner(key)

            def set_market_day():
                calendar = xnys_market_state(datetime.fromtimestamp(ms / 1000, timezone.utc), session=session)
                policy.update_market({"AAPL"}, {"AAPL": D(200)}, calendar.trading_date)
                connector.restore_market_state(phase, source="BINANCE", trading_date=calendar.trading_date,
                    event_timestamp=calendar.session_open.timestamp(), valid_until=calendar.valid_until.timestamp())

            async def restart_workers():
                orders = session_orders.SessionOrders(app)
                rounds = session_rounds.SessionRounds(ledger, orders)
                await orders.initialize()
                await rounds.initialize()
                connector.set_session_limit_guard(orders.final_guard)
                return orders, rounds

            async def pump(count=3):
                nonlocal ms
                for _ in range(count):
                    ms += 6000  # REST evidence can predate the request by five seconds.
                    if server.quote_overrides["T"] is not None:
                        server.quote_overrides["T"] = ms
                    wallet["observed_at_ms"] = time.time_ns() // 1_000_000
                    await orders.tick()
                    await rounds._step(key)
                return await rounds.get(key)

            async def venue_receipt(cid, status, filled, gross, fee):
                wire = server.orders[cid]
                prior = D(wire["filledQuantity"])
                delta = D(filled) - prior
                holding["total"] += delta if wire["side"] == "BUY" else -delta
                holding["available"] = holding["total"]
                wire.update(orderStatus=status, filledQuantity=str(filled), filledAmount=str(gross), fee=str(fee))
                detail = await connector._request_order_detail(client_order_id=cid)
                await connector._record_detail_if_managed(SimpleNamespace(client_order_id=cid, exchange_order_id=None), detail)
                await asyncio.sleep(.005)  # The next Funding Wallet observation must follow the fill.

            def signed_sells():
                return [wire for wire in server.orders.values() if wire["side"] == "SELL"]

            set_market_day()
            orders, rounds = await restart_workers()
            terms = dict(id=key, symbol="AAPL", session=session, first_drop=1, first_amount=100,
                adds=1, add_amount=50, spacing=3, take_mode="NET", take_value=5, buy_dispatch="PARALLEL_LIMITS")
            if case != "legacy":
                terms["take_profit_timing"] = "AFTER_BUYS"
            await rounds.confirm(session_rounds.RoundTerms(**terms).persisted())
            await pump()
            first, second = list(server.orders)
            assert D(server.orders[first]["quantity"]) == D(".50")
            assert D(server.orders[second]["quantity"]) == D(".25")
            await venue_receipt(first, "FILLED", ".50", "99", ".35")
            await venue_receipt(second, "NEW", 0, 0, 0)
            state = await pump()
            assert D(state["qty"]) == D(".50") and server.place_requests == 2 and not signed_sells()

            if case in {"manual_cancel", "touch"}:
                if case == "manual_cancel":
                    await rounds.stop(key, "test-stop-operation")
                    await orders.tick()
                else:
                    server.quote_overrides.update(bp="210", ap="210.05")
                    assert (await pump())["exiting"]
                    server.quote_overrides.update(bp="199.90", ap="200")
                assert server.cancel_requests == 1 and not signed_sells()
                # A late fill on the canceled buy must be accounted for before the sole SELL.
                await venue_receipt(second, "CANCELED", ".10", "19.20", ".35")
                expected_qty, expected_price = D(".60"), D("207.09")
                if case == "touch":
                    recoiled = await pump()
                    assert D(recoiled["qty"]) == expected_qty and server.place_requests == 2
                    server.quote_overrides.update(bp="208", ap="208.05")
            else:
                await venue_receipt(second, "FILLED", ".25", "48", ".35")
                expected_qty, expected_price = D(".75"), D("204.07")

            if case == "rollover":
                server.quote_overrides.update(bp="170", ap="170.05")
                blocked = await pump()
                assert D(blocked["target_price"]) == expected_price
                assert blocked["projection"]["locked_exit_price"] is None
                assert server.place_requests == 2
                server.quote_overrides.update(bp="199.90", ap="200")

            state = await pump(6)
            assert D(state["qty"]) == expected_qty
            if case == "legacy":
                assert server.place_requests == 2 and not signed_sells()
                assert D(state["target_price"]) == expected_price
                return
            assert len(signed_sells()) == 1, (state["reason"], state["projection"])
            first_sell, = signed_sells()
            cid = first_sell["clientOrderId"]
            assert server.place_requests == 3
            assert (first_sell["tradingSession"], first_sell["timeInForce"], first_sell["orderType"]) == (session, "DAY", "LIMIT")
            assert (D(first_sell["quantity"]), D(first_sell["price"])) == (expected_qty, expected_price)
            if case != "touch":
                assert D(server.quote_overrides["bp"]) < expected_price
            assert await ledger.managed_total(owner, "AAPL") == expected_qty
            assert await ledger.managed_available(owner, "AAPL") == 0
            assert state["projection"]["locked_exit_price"] is None  # No signed lifecycle evidence yet.

            if case == "rollover":
                assert server.detail_requests > 2  # The original acknowledgement and first detail were lost.
                assert state["projection"]["take_profit_order"]["state"] == "PENDING_RECONCILIATION"
                await ledger.close()
                await ledger.initialize()
                ledger.funding_snapshot = wallet
                orders, rounds = await restart_workers()
                await pump()
                assert server.place_requests == 3

            await venue_receipt(cid, "NEW", 0, 0, 0)
            state = await pump()
            assert state["projection"]["take_profit_order"]["state"] == "OPEN"
            assert D(state["projection"]["locked_exit_price"]) == expected_price
            if case == "touch":
                return
            if case == "residual":
                await venue_receipt(cid, "PARTIALLY_FILLED", ".73", "149.65", ".35")
                await pump()
                ms += 86_400_000
                set_market_day()
                await venue_receipt(cid, "EXPIRED", ".73", "149.65", ".35")
                state = await pump(6)
                assert server.place_requests == 3 and len(signed_sells()) == 1
                assert D(state["qty"]) == D(".02") and state["state"] != "COMPLETED"
                assert D(state["projection"]["take_profit_order"]["unsellable_qty"]) == D(".02")
                return
            await venue_receipt(cid, "PARTIALLY_FILLED", ".25", "51.25" if case != "manual_cancel" else "52", ".35")
            state = await pump()
            assert D(state["qty"]) == expected_qty - D(".25")
            assert state["projection"]["take_profit_order"]["state"] == "PARTIALLY_FILLED"

            if case == "manual_cancel":
                await orders.cancel(state["children"][-1]["id"])
                await venue_receipt(cid, "CANCELED", ".25", "52", ".35")
                state = await pump()
                assert state["projection"]["take_profit_order"]["state"] == "PAUSED"
                ms += 86_400_000
                set_market_day()
                orders, rounds = await restart_workers()
                state = await pump()
                assert state["projection"]["take_profit_order"]["state"] == "PAUSED"
                assert server.place_requests == 3 and server.cancel_requests == 2
                return
            if case == "force_close":
                server.quote_overrides.update(bp="190", ap="190.05", T=ms)
                await rounds.close(key, "test-force-close")
                await pump()
                assert server.cancel_requests == 1 and server.place_requests == 3
                await venue_receipt(cid, "CANCELED", ".30", "61.50", ".35")
                state = await pump(6)
                assert state["force_close"] and D(signed_sells()[-1]["price"]) == 190, (
                    state["reason"], state["children"], await orders.get(state["children"][-1]["id"]),
                )
                residual = D(".45")
            else:
                ms += 86_400_000
                set_market_day()
                await pump()
                assert server.place_requests == 3  # Cancel acknowledgement is not a final fill receipt.
                await venue_receipt(cid, "EXPIRED", ".25", "51.25", ".35")
                state = await pump(6)
                assert not state["force_close"] and D(signed_sells()[-1]["price"]) == D("204.30")
                residual = D(".50")
            replacement = signed_sells()[-1]
            assert server.place_requests == 4 and replacement["clientOrderId"] != cid
            assert replacement["timeInForce"] == "DAY" and D(replacement["quantity"]) == residual
            assert D(state["qty"]) == residual == await ledger.managed_total(owner, "AAPL")
            await venue_receipt(replacement["clientOrderId"], "FILLED", residual, residual * D(replacement["price"]), ".35")
            complete = await pump()
            assert complete["state"] == "COMPLETED" and D(complete["qty"]) == 0
            assert D(complete["net_profit"]) == (D("-1.40") if case == "force_close" else D(5))
            assert server.place_requests == 4 and holding["total"] == D(3)
    finally:
        await ConnectionsFactory().close()
        await server.stop()
