from contextlib import asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from stocks_runtime.account_costs import SPLITS, WalletPositionCosts
from stocks_runtime.position_cost import ConfirmedBuy, PositionCost


@pytest.mark.asyncio
async def test_wallet_cost_uses_verified_valuation_ticker_and_invalidates_on_turnover(monkeypatch):
    now = 1_795_434_500_000
    monkeypatch.setattr("stocks_runtime.account_costs.time.time_ns", lambda: now * 1_000_000)
    fetch = AsyncMock(return_value=[])

    @asynccontextmanager
    async def connection():
        yield SimpleNamespace(fetch=fetch)

    account = SimpleNamespace(
        ledger=SimpleNamespace(SCHEMA="stock_test", _pool=SimpleNamespace(acquire=connection)),
        client=object(),
    )
    history = SimpleNamespace(ready=True)
    listing_time = 1_783_674_300_000
    costs = WalletPositionCosts(account, history, [{"symbol": "SKHY", "listingTime": listing_time}])
    wallet = {"symbol": "SKHYV", "total": Decimal(6)}
    snapshot = {"items": [wallet], "observed_at_ms": now - 10_000}
    basis = PositionCost("SKHY", Decimal(6), Decimal("1090.22"), Decimal(".54"),
                         snapshot["observed_at_ms"], 4, 4)
    verify = AsyncMock(return_value=basis)
    monkeypatch.setattr("stocks_runtime.account_costs.verify_position_cost", verify)

    await costs.refresh(snapshot)
    await costs.refresh(snapshot)
    verify.assert_awaited_once_with(account.client, "SKHY", Decimal(6), listing_time,
                                    snapshot["observed_at_ms"], splits=())
    assert await costs.current(snapshot) == {"SKHYV": basis}
    assert fetch.call_args.args[-1] == ["SKHY", "SKHYV"]
    assert await costs.current({**snapshot, "items": [{**wallet, "total": Decimal(4)}]}) == {}

    # A sell and repurchase can leave the same wallet quantity with a new basis.
    fetch.return_value = [{"symbol": "SKHY", "observed_at": now - 1000}]
    assert await costs.current(snapshot) == {}
    history.ready = False
    fetch.return_value = []
    assert await costs.current(snapshot) == {"SKHYV": basis}
    now += 31_000
    assert await costs.current(snapshot) == {}
    assert SPLITS["SNDK"][0][1] == Decimal(8)


@pytest.mark.asyncio
async def test_signed_cost_remains_available_during_reconciliation_and_rechecks_same_quantity(monkeypatch):
    now = 1_795_434_500_000
    monkeypatch.setattr("stocks_runtime.account_costs.time.time_ns", lambda: now * 1_000_000)
    shares = Decimal(".555804321")
    verified = Decimal(".55580432")

    async def fetch(sql, *_):
        if "o.exchange_order_id" in sql:
            return [{"exchange_order_id": "registered-ant-order", "client_order_id": "local-ant-order",
                     "quantity": shares, "verified_quantity": verified, "execution_id": "signed-execution"}]
        return []

    @asynccontextmanager
    async def connection():
        yield SimpleNamespace(fetch=fetch)

    account = SimpleNamespace(
        ledger=SimpleNamespace(SCHEMA="stock_test", _pool=SimpleNamespace(acquire=connection)),
        client=SimpleNamespace(history_window=AsyncMock(return_value=[])),
    )
    costs = WalletPositionCosts(account, SimpleNamespace(ready=False), [])
    wallet = {"symbol": "ANT", "total": shares}
    snapshot = {"items": [wallet], "observed_at_ms": now - 5_000}
    basis = PositionCost("ANT", verified, Decimal("49.74"), Decimal(".17"),
                         snapshot["observed_at_ms"], 1, 1, Decimal(".000000001"))
    verify = AsyncMock(side_effect=[None, basis])
    monkeypatch.setattr("stocks_runtime.account_costs.verify_position_cost", verify)

    await costs.refresh(snapshot)
    assert verify.await_count == 2
    assert verify.await_args.kwargs["confirmed_buys"] == {
        "registered-ant-order": ConfirmedBuy("local-ant-order", shares, verified, "signed-execution"),
    }
    assert await costs.current(snapshot) == {"ANT": basis}
    account.client.history_window.assert_not_awaited()

    now += 26_000
    snapshot["observed_at_ms"] = now - 1_000
    assert await costs.current(snapshot) == {}
    await costs.refresh(snapshot)
    assert await costs.current(snapshot) == {"ANT": basis}
    account.client.history_window.assert_awaited_once_with(
        "trade", basis.observed_through_ms - costs.tail_overlap_ms, snapshot["observed_at_ms"], "ANT", limit=1,
    )

    # A newly reported fill in the overlap can change the cost even at unchanged shares.
    now += 11_000
    snapshot["observed_at_ms"] = now - 1_000
    account.client.history_window.return_value = [{"executionId": "late-fill"}]
    verify.side_effect = None
    verify.return_value = None
    await costs.refresh(snapshot)
    assert await costs.current(snapshot) == {}
    assert verify.await_count == 4


@pytest.mark.asyncio
async def test_signed_tail_failure_invalidates_cost_while_trading_cursor_is_stale(monkeypatch):
    now = 1_795_434_500_000
    monkeypatch.setattr("stocks_runtime.account_costs.time.time_ns", lambda: now * 1_000_000)

    @asynccontextmanager
    async def connection():
        yield SimpleNamespace(fetch=AsyncMock(return_value=[]))

    account = SimpleNamespace(
        ledger=SimpleNamespace(SCHEMA="stock_test", _pool=SimpleNamespace(acquire=connection)),
        client=SimpleNamespace(history_window=AsyncMock(side_effect=OSError("history unavailable"))),
    )
    costs = WalletPositionCosts(account, SimpleNamespace(ready=False), [])
    wallet = {"symbol": "MU", "total": Decimal(".5")}
    snapshot = {"items": [wallet], "observed_at_ms": now - 1_000}
    basis = PositionCost("MU", wallet["total"], Decimal("535.63"), Decimal(".27"),
                         snapshot["observed_at_ms"], 1, 1)
    monkeypatch.setattr("stocks_runtime.account_costs.verify_position_cost", AsyncMock(return_value=basis))
    await costs.refresh(snapshot)
    assert await costs.current(snapshot) == {"MU": basis}
    now += 15_000
    snapshot["observed_at_ms"] = now - 1_000
    await costs.refresh(snapshot)
    assert await costs.current(snapshot) == {}
