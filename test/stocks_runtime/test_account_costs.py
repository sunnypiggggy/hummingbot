from contextlib import asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from stocks_runtime.account_costs import SPLITS, WalletPositionCosts
from stocks_runtime.position_cost import PositionCost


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
    assert await costs.current(snapshot) == {}
    assert SPLITS["SNDK"][0][1] == Decimal(8)
