from copy import deepcopy
from decimal import Decimal
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from stocks_runtime.policy import PolicyViolation
from stocks_runtime.session_rounds import (
    RoundTerms,
    SessionRounds,
    initial_progress,
    projection,
    preview_round,
    submit_round,
)


class Venue:
    def __init__(self):
        self.book = dict(
            eligible=True,
            overnight_supported=True,
            tradability="BUY_SELL",
            trading_date="2026-11-23",
            bid="99",
            ask="100",
            tick_size=".01",
            min_notional="1",
            quote_at_ms=1000,
        )
        self.records, self.posts, self.cancels = {}, [], []
        self.low_cash = False
        self.state = SimpleNamespace(stocks_economic_authorized=True, stocks_policy=SimpleNamespace(
            history=SimpleNamespace(ready=True)))
        self.state.stocks_policy.new_risk_ready = lambda: self.state.stocks_policy.history.ready

    async def snapshot(self, symbol, session="24H"):
        assert symbol == "MU"
        return dict(self.book)

    async def get(self, key):
        return self.records.get(key)

    async def child(self, data, *, round_id, limit_price):
        if self.low_cash and data["side"] == "BUY":
            raise PolicyViolation("资金不足", "可用资金不足", available="20")
        assert data["id"] not in self.records
        self.posts.append(data)
        self.records[data["id"]] = dict(
            state="OPEN",
            cumulative_quote="0",
            cumulative_base="0",
            cumulative_fee="0",
            accounting_verified=True,
        )

    async def cancel(self, key):
        self.cancels.append(key)
        self.records[key]["state"] = "CANCEL_PENDING"


def scenario():
    venue = Venue()
    rounds = SessionRounds(SimpleNamespace(SCHEMA="test"), venue)
    terms = dict(
        id="round-001",
        session="24H",
        symbol="MU",
        first_drop=2,
        first_amount=100,
        spacing=3,
        adds=2,
        add_amount=50,
        take_mode="PERCENT",
        take_value=5,
    )
    progress = dict(initial_progress(), confirmed_at_ms=1000)
    return rounds, venue, terms, progress


@pytest.mark.asyncio
async def test_confirm_handler_leaves_first_eligible_book_for_persisted_round():
    _, _, values, _ = scenario()
    terms = RoundTerms(**values)
    service = SimpleNamespace(get=AsyncMock(side_effect=KeyError), confirm=AsyncMock(return_value=values))
    now = time.time_ns() // 1_000_000
    book = AsyncMock(return_value={"eligible": True, "bid":"102", "ask": "103", "tradability":"BUY_SELL",
                                   "quote_at_ms":now, "session_close_ms":now+60000, "overnight_supported": True})
    state = SimpleNamespace(
        stocks_settings=SimpleNamespace(mode="LIVE"),
        stocks_economic_authorized=True,
        stocks_policy=SimpleNamespace(new_risk_ready=lambda: True),
        stocks_ledger=SimpleNamespace(whitelist_entry=AsyncMock(return_value={"enabled": True})),
        stocks_session_rounds=service,
        stocks_session_orders=SimpleNamespace(preview_snapshot=book),
    )
    request = SimpleNamespace(app=SimpleNamespace(state=state), headers={"X-Stock-Expected-Mode": "LIVE"})
    assert (await preview_round(terms, request))["indicative_ask"] == "103"
    await submit_round(terms, request)
    assert book.await_count == 1
    service.confirm.assert_awaited_once_with(values)


@pytest.mark.asyncio
async def test_regular_strategy_preview_calculates_ladder_with_non_executable_reference():
    _, _, values, _ = scenario()
    terms = RoundTerms(**{**values, "session": "RTH"})
    stamp = time.time_ns() // 1_000_000
    book = {
        "eligible": False, "phase": "OVERNIGHT", "tradability": "BUY_SELL",
        "reference_ask": "100", "reference_quote_at_ms": stamp,
        "tick_size": "0.01", "step_size": "0.000001", "min_qty": "0.000001",
        "min_notional": "5", "fractional": True, "fractional_extended": False,
    }
    state = SimpleNamespace(
        stocks_settings=SimpleNamespace(mode="LIVE"),
        stocks_policy=SimpleNamespace(new_risk_ready=lambda: True),
        stocks_ledger=SimpleNamespace(whitelist_entry=AsyncMock(return_value={"enabled": True})),
        stocks_session_orders=SimpleNamespace(preview_snapshot=AsyncMock(return_value=book)),
    )
    request = SimpleNamespace(app=SimpleNamespace(state=state))
    preview = await preview_round(terms, request)
    chart = preview["projection"]
    assert preview["indicative_ask"] is None and preview["anchor"] is None
    assert chart["bid"] is None and chart["eligible"] is False and chart["quote_at_ms"] is None
    assert chart["reference_ask"] == "100" and chart["reference_quote_at_ms"] == stamp
    assert [Decimal(row["buy_price"]) for row in chart["levels"]] == [98, 95, 92]
    assert all(Decimal(row["target"]) > Decimal(row["break_even"]) for row in chart["levels"])
    estimate = chart["estimated_exit"]
    assert estimate["price"] == chart["levels"][-1]["target"] and estimate["basis"] == "TARGET"
    assert Decimal(estimate["net"]) == Decimal(estimate["price"]) * Decimal(estimate["shares"]) - Decimal(".35")
    state.stocks_session_orders.preview_snapshot.return_value = {"eligible": False}
    missing = (await preview_round(terms, request))["projection"]
    assert [row["trigger_drop_pct"] for row in missing["levels"]] == [2, 5, 8]
    assert missing["reference_ask"] is None and all(row["target"] is None for row in missing["levels"])
    assert missing["estimated_exit"] is None


@pytest.mark.asyncio
async def test_gap_waits_for_a_distinct_quote_and_protects_filled_shares_when_cash_is_short():
    rounds, venue, terms, p = scenario()
    await rounds.evaluate(terms, p)
    assert [x["price"] for x in p["levels"]] == ["98.00", "95.00", "92.00"]
    venue.book.update(quote_at_ms=1001, ask="90", bid="89")
    await rounds.evaluate(terms, p)
    await rounds.evaluate(terms, p)
    assert len(venue.posts) == 1
    first = venue.records[venue.posts[0]["id"]]
    first.update(state="FILLED", cumulative_base="1", cumulative_quote="90", cumulative_fee=".35")
    await rounds.evaluate(terms, p)
    await rounds.evaluate(terms, p)
    assert len(p["children"]) == 1 and p["target_price"] == "94.87"
    venue.book["quote_at_ms"] = 1002
    venue.low_cash = True
    await rounds.evaluate(terms, p)
    await rounds.evaluate(terms, p)
    assert p["state"] == "PAUSED" and "30.00 USDC" in p["reason"]
    venue.book.update(quote_at_ms=1003, ask="101", bid="100")
    await rounds.evaluate(terms, p)
    await rounds.evaluate(terms, p)
    await rounds.evaluate(terms, p)
    assert len(venue.posts) == 2
    assert venue.posts[1]["side"] == "SELL" and venue.posts[1]["shares"] == "1"


@pytest.mark.asyncio
async def test_take_profit_waits_for_final_cancel_and_fee_before_selling():
    rounds, venue, terms, p = scenario()
    await rounds.evaluate(terms, p)
    venue.book.update(quote_at_ms=1001, ask="98", bid="97")
    await rounds.evaluate(terms, p)
    await rounds.evaluate(terms, p)
    key = venue.posts[0]["id"]
    venue.records[key].update(
        state="PARTIALLY_FILLED", cumulative_base=".6", cumulative_quote="58.8", cumulative_fee=".35"
    )
    venue.book.update(quote_at_ms=1002, ask="106", bid="105")
    await rounds.evaluate(terms, p)
    await rounds.evaluate(terms, p)
    assert venue.cancels == [key] and len(venue.posts) == 1
    venue.records[key].update(state="CANCELED", accounting_verified=False)
    await rounds.evaluate(terms, p)
    assert p["state"] == "RECONCILING" and len(venue.posts) == 1
    venue.records[key].update(accounting_verified=True, cumulative_base=".7", cumulative_quote="68.6")
    rounds.ledger.managed_total = AsyncMock(return_value=Decimal(".7"))
    recovered = deepcopy(p)
    for _ in range(3):
        await rounds.evaluate(terms, recovered)
    assert venue.posts[1]["shares"] == "0.7"
    assert recovered["target_price"] == "103.43"


@pytest.mark.asyncio
async def test_recovered_ant_receipt_uses_actual_inventory_and_ladder_without_eligible_book():
    rounds, venue, terms, p = scenario()
    terms.update(symbol="ANT", first_drop=1, first_amount=50, take_value=3)
    venue.snapshot = AsyncMock(side_effect=lambda *_: dict(venue.book))
    venue.book.update(ask="90.24", bid="90.16")
    await rounds.evaluate(terms, p)
    venue.book.update(quote_at_ms=1001, ask="89.32", bid="89.23")
    await rounds.evaluate(terms, p)
    await rounds.evaluate(terms, p)
    key = venue.posts[0]["id"]
    original_quantity = ".555804321"
    accepted_quantity = ".55580432"
    venue.records[key].update(state="UNKNOWN", quantity=original_quantity)
    await rounds.evaluate(terms, p)
    assert p["state"] == "RECONCILING"

    venue.state.stocks_reconcile_only = True
    venue.snapshot.side_effect = TimeoutError()
    venue.records[key].update(state="FILLED", verified_terminal_base=accepted_quantity,
                              cumulative_base=accepted_quantity, cumulative_quote="49.57", cumulative_fee=".17")
    rounds.ledger.managed_total = AsyncMock(return_value=Decimal(original_quantity))
    await rounds.evaluate(terms, p)
    assert p["state"] == "RECONCILING"
    rounds.ledger.managed_total.return_value = Decimal(accepted_quantity)
    await rounds.evaluate(terms, p)
    assert (p["state"], p["reason"], p["buy_cost"], p["target_price"]) == (
        "WAITING", "等待合资格盘口", "49.74", "92.18",
    )
    assert p["children"][0]["quantity"] == original_quantity
    assert p["children"][0]["verified_terminal_base"] == accepted_quantity
    chart = projection(terms, p, rounds.books[("ANT", "24H")])
    assert chart["accounting_verified"] and chart["qty"] == "0.55580432" and chart["buy_fees"] == "0.17"
    assert (chart["break_even"], chart["target"], chart["bid"], chart["ask"]) == ("90.13", "92.18", None, None)
    assert chart["levels"][0]["status"] == "FILLED"
    assert chart["next"] == {"index": 1, "price": "86.63", "budget": "50"}
    assert p["next_buy_price"] == "86.63" and p["next_budget"] == "50.00"
    venue.state.stocks_reconcile_only = False
    await rounds.evaluate(terms, p)
    assert p["state"] == "WAITING" and p["reason"] == "等待合资格盘口" and len(venue.posts) == 1

    # Even when the authorized take profit is already met during maintenance,
    # the worker must not latch a trigger, prepare, submit, or cancel a child.
    venue.state.stocks_reconcile_only = True
    venue.snapshot.side_effect = lambda *_: dict(venue.book)
    venue.book.update(eligible=True, ask="96", bid="95", quote_at_ms=p["last_buy_quote_ms"] + 1)
    await rounds.evaluate(terms, p)
    assert not p["exiting"] and len(p["children"]) == len(venue.posts) == 1 and not venue.cancels
    venue.state.stocks_reconcile_only = False
    await rounds.evaluate(terms, p)
    await rounds.evaluate(terms, p)
    await rounds.evaluate(terms, p)
    assert len(venue.posts) == 2 and venue.posts[-1]["shares"] == "0.55580432"


@pytest.mark.asyncio
async def test_round_keeps_its_buy_intent_during_transient_history_refresh():
    rounds, venue, terms, p = scenario()
    await rounds.evaluate(terms, p)
    venue.book.update(ask="97", bid="96", quote_at_ms=1001)
    history = venue.state.stocks_policy.history
    history.ready = False
    await rounds.evaluate(terms, p)
    assert p["state"] == "WAITING" and not p["children"]
    history.ready = True
    await rounds.evaluate(terms, p)
    child = p["children"][0]
    history.ready = False
    await rounds.evaluate(terms, p)
    assert child["state"] == "PREPARED" and not venue.posts
    history.ready = True
    await rounds.evaluate(terms, p)
    await rounds.evaluate(terms, p)
    assert [posted["id"] for posted in venue.posts] == [child["id"]]


def test_projection_uses_actual_buys_prior_sales_and_only_incremental_fee_on_active_exit(monkeypatch):
    from stocks_runtime import session_rounds
    monkeypatch.setattr(session_rounds, "time", SimpleNamespace(time_ns=lambda: 1000_000_000))
    _, venue, terms, p = scenario()
    terms.update(take_mode="NET",take_value=10)
    rules = dict(phase="MARKET_OPEN", fractional=True, fractional_extended=True, min_qty=".01",
                 step_size=".01", session_close_ms=100000, quote_at_ms=1000)
    book = {**venue.book, **rules}
    p.update(anchor="100", levels=[dict(price=str(px),budget=b) for px,b in [(98,100),(95,50),(92,50)]])
    def child(side, state, level, qty, gross, fee, price):
        return dict(side=side, state=state, level=level, cumulative_base=qty,
                    cumulative_quote=gross, cumulative_fee=fee, price=price)
    p["children"] = [child("BUY","EXPIRED",0,".4","38",".35","98"),
                     child("BUY","FILLED",0,".6","57",".35","98"),
                     child("BUY","PARTIALLY_FILLED",1,".3","27",".35","95") | {"quantity":".50"}]
    before = deepcopy(p)
    chart = projection(terms,p,book)
    assert p == before
    assert (chart["bid"],chart["ask"],chart["next"]["index"]) == ("99","100",2)
    assert [(l["status"],l["basis"]) for l in chart["levels"]] == [
        ("FILLED","ACTUAL"),("PARTIAL","ACTUAL"),("WAITING","ESTIMATE")]
    assert chart["levels"][0]["filled_qty"] == "1" and chart["levels"][0]["break_even"] == "96.05"
    assert Decimal(chart["break_even"]) == Decimal("94.93") and chart["buy_fees"] == "1.05"
    p["exiting"] = True
    p["children"].append(child("SELL","PARTIALLY_FILLED",None,".3","42",".35","103"))
    chart = projection(terms,p,book)
    assert (chart["next"],chart["qty"],chart["sale_net"],chart["sell_fees"]) == (None,"1","41.65","0.35")
    assert chart["locked_exit_price"] is None
    p["children"][-1].update(exchange_order_id="fixture-receipt", quantity="1.30")
    chart = projection(terms,p,book)
    assert (chart["break_even"],chart["target"],chart["locked_exit_price"]) == ("81.4","91.4","103")
    assert chart["estimated_exit"] == dict(price="103", shares="1", gross="103", fee="0", net="103",
                                          round_profit="21.6", basis="ORDER_LIMIT")
    p["children"][-1]["quantity"] = ".60"
    assert projection(terms, p, book)["estimated_exit"]["round_profit"] is None
    p["children"][-1]["quantity"] = "1.30"
    p["children"][-1]["state"] = "EXPIRED"
    reopened = projection(terms,p,book)
    assert (reopened["break_even"],reopened["target"],reopened["locked_exit_price"]) == ("81.75","91.75",None)
    assert reopened["estimated_exit"] == dict(price="91.75", shares="1", gross="91.75", fee="0.35", net="91.4",
                                             round_profit="10", basis="TARGET")
    assert projection(terms,p,{**book,"eligible":False})["bid"] is None
    assert projection(terms,p,{**book,"session_close_ms":999})["ask"] is None
    assert projection(terms,p,{**book,"tradability":"SELL"})["ask"] is None
    assert projection(terms,p,{**book,"tradability":"BUY"})["bid"] is None
    p["state"] = "RECONCILING"
    pending = projection(terms,p,book)
    assert [pending[k] for k in ("bid","ask","break_even","target","next")] == [None]*5
    assert pending["estimated_exit"] is None


@pytest.mark.asyncio
async def test_force_waits_for_buy_cancel_final_and_permitted_fresh_bid(monkeypatch):
    from stocks_runtime import session_rounds
    now = 100_000
    monkeypatch.setattr(session_rounds, "time", SimpleNamespace(time_ns=lambda: now * 1_000_000))
    rounds, venue, terms, p = scenario()
    await rounds.evaluate(terms, p)
    venue.book.update(quote_at_ms=1100, ask="98", bid="97")
    await rounds.evaluate(terms, p)
    await rounds.evaluate(terms, p)
    buy = venue.records[venue.posts[0]["id"]]
    buy.update(state="UNKNOWN", cumulative_base=".4", cumulative_quote="39", cumulative_fee=".35")
    p.update(force_close=True, force_close_at_ms=90_000, exiting=True, stop_buys=True, target_price=None)
    rounds.ledger.managed_total = AsyncMock(return_value=Decimal(".6"))
    await rounds.evaluate(terms, p)
    assert p["state"] == "RECONCILING" and len(venue.posts) == 1
    buy["state"] = "PARTIALLY_FILLED"
    venue.book["eligible"] = False
    venue.state.stocks_reconcile_only = True
    await rounds.evaluate(terms, p)
    assert not venue.cancels and len(p["children"]) == 1
    venue.state.stocks_reconcile_only = False
    await rounds.evaluate(terms, p)
    assert venue.cancels == [venue.posts[0]["id"]] and len(p["children"]) == 1
    buy.update(state="CANCELED", accounting_verified=False, cumulative_base=".6", cumulative_quote="58.8")
    await rounds.evaluate(terms, p)
    assert p["state"] == "RECONCILING"
    buy["accounting_verified"] = True
    await rounds.evaluate(terms, p)
    assert Decimal(p["qty"]) == Decimal(".6") and p["state"] == "EXITING"
    venue.book.update(eligible=True, quote_at_ms=89_999, session_close_ms=199_000, bid="84.127", ask="84.14")
    await rounds.evaluate(terms,p)
    venue.book.update(quote_at_ms=99_999, tradability="BUY")
    await rounds.evaluate(terms,p)
    assert len(p["children"]) == 1 and len(venue.posts) == 1
    venue.book["tradability"] = "SELL"
    rounds.ledger.managed_total.return_value = Decimal(".25")
    await rounds.evaluate(terms,p)
    assert p["state"] == "RECONCILING" and len(p["children"]) == 1
    rounds.ledger.managed_total.return_value = Decimal(".6")
    await rounds.evaluate(terms,p)
    child = p["children"][-1]
    assert child["force_close"] and Decimal(child["price"]) == Decimal("84.12")
    await rounds.evaluate(terms,p)
    assert len(venue.posts) == 2 and Decimal(venue.posts[-1]["shares"]) == Decimal(".6")


@pytest.mark.asyncio
async def test_force_can_finish_without_an_order_or_quote():
    rounds,venue,terms,p = scenario()
    p.update(force_close=True, force_close_at_ms=0, exiting=True, stop_buys=True)
    venue.snapshot = AsyncMock(side_effect=TimeoutError())
    rounds.ledger.managed_total = AsyncMock(return_value=Decimal(0))
    await rounds.evaluate(terms,p)
    assert p["state"] == "COMPLETED" and not venue.posts and not venue.cancels
