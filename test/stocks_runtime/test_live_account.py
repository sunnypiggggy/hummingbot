from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from stocks_runtime.live_account import LiveStocksAccount


@pytest.mark.asyncio
async def test_live_account_retains_only_complete_valuations_and_reads_without_writes(monkeypatch):
    monkeypatch.setattr("stocks_runtime.live_account.time.time", lambda: 100_000)
    now = 100_000_000
    connection = SimpleNamespace(execute=AsyncMock(), fetchrow=AsyncMock(return_value=None))
    pool = MagicMock()
    pool.acquire.return_value.__aenter__.return_value = connection
    ledger = SimpleNamespace(_pool=pool, SCHEMA="binance_stocks", set_quote_balances=MagicMock())
    client = SimpleNamespace(funding_snapshot=AsyncMock(return_value={
        "observed_at_ms": now,
        "usdc_total": Decimal("200"),
        "usdc_available": Decimal("100"),
        "items": [{"symbol": "MU", "asset": "EQ_MU", "total": Decimal("0.5"), "available": Decimal("0.5")}],
    }))
    account = LiveStocksAccount(ledger, client)
    await account.refresh()
    assert account.position_response()["items"][0]["available"] == "0.5"
    await account.record_equity({})
    connection.execute.assert_not_awaited()
    assert (await account.performance(14_400))["status"] == "unavailable"
    await account.record_equity({"MU": Decimal("140")})
    connection.execute.assert_awaited_once()
    assert (await account.performance(14_400))["status"] == "insufficient_history"
    connection.fetchrow.return_value = {"sample_ms": now - 14_400_000, "equity": Decimal("250")}
    report = await account.performance(14_400)
    assert report["equity"] == "270.0"
    assert report["window_equity_change"] == "20.0"
    assert report["window_return_pct"] is None
    connection.execute.assert_awaited_once()

    client.funding_snapshot.side_effect = OSError("upstream unavailable")
    with pytest.raises(OSError):
        await account.refresh()
    assert ledger.funding_snapshot is None
    assert account.position_response()["items"] is None
    assert (await account.performance(14_400))["status"] == "unavailable"
