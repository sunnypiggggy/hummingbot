import os
from contextlib import asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import urlsplit

import pytest

from stocks_runtime.live_account import LiveStocksAccount


@pytest.mark.asyncio
async def test_live_account_retains_only_complete_valuations_and_reads_without_writes(monkeypatch):
    monkeypatch.setattr("stocks_runtime.live_account.time.time", lambda: 100_000)
    now = 100_000_000
    connection = SimpleNamespace(
        execute=AsyncMock(), fetchrow=AsyncMock(return_value=None),
        fetch=AsyncMock(return_value=[
            {"sample_ms": now - 240_000, "equity": Decimal("240"), "valuation_basis": "MID", "segment": 0},
            {"sample_ms": now - 60_000, "equity": Decimal("270.0"), "valuation_basis": "BID", "segment": 1},
        ]),
    )
    pool = MagicMock()
    pool.acquire.return_value.__aenter__.return_value = connection
    ledger = SimpleNamespace(_pool=pool, SCHEMA="binance_stocks", set_quote_balances=MagicMock())
    client = SimpleNamespace(funding_snapshot=AsyncMock(return_value={
        "observed_at_ms": now,
        "usdc_total": Decimal("200"),
        "usdc_available": Decimal("100"),
        "items": [{"symbol": "SKHYV", "asset": "EQ_SKHYV", "total": Decimal("0.5"), "available": Decimal("0.5")}],
    }))
    account = LiveStocksAccount(ledger, client)
    await account.refresh()
    assert account.position_response()["items"][0]["available"] == "0.5"
    await account.record_equity(None)
    connection.execute.assert_not_awaited()
    assert (await account.performance(14_400))["status"] == "unavailable"
    connector = SimpleNamespace(
        latest_quote=MagicMock(return_value=(Decimal("140"), Decimal("144"))),
        _last_quote_timestamp={"SKHY": now / 1000},
    )
    await account.record_equity(connector)
    connection.execute.assert_awaited_once()
    assert "'BID'" in connection.execute.await_args.args[0]
    connector.latest_quote.assert_called_once_with("SKHY")
    assert account.equity_marks(account.current) == {"SKHY": (Decimal("140"), now)}
    assert (await account.performance(14_400))["status"] == "insufficient_history"
    connection.fetchrow.return_value = {
        "sample_ms": now - 14_400_000, "equity": Decimal("250"), "valuation_basis": "MID",
    }
    report = await account.performance(14_400)
    assert report["window_equity_change"] is None
    assert report["window_baseline_status"] == "different_valuation_basis"
    connection.fetchrow.return_value["valuation_basis"] = "BID"
    report = await account.performance(14_400)
    assert report["equity"] == "270.0"
    assert report["cash_wallet_total"] == "200"
    assert report["positions_market_value"] == "70.0"
    assert report["window_equity_change"] == "20.0"
    assert report["window_return_pct"] is None
    connection.execute.assert_awaited_once()

    with monkeypatch.context() as clock:
        clock.setattr("stocks_runtime.live_account.time.time", lambda: (now + account.mark_max_age_ms + 1_000) / 1000)
        assert account.current is not None
        assert account.equity_marks(account.current) is None
        stale = await account.performance(14_400, include_history=True)
        assert stale["equity"] is None
        assert len(stale["history"]) == 2

    client.funding_snapshot.side_effect = OSError("upstream unavailable")
    with pytest.raises(OSError):
        await account.refresh()
    assert ledger.funding_snapshot is None
    assert account.position_response()["items"] is None
    assert (await account.performance(14_400))["status"] == "unavailable"
    report = await account.performance(14_400, include_history=True)
    assert report["equity"] is None
    assert report["history_end_ms"] == now
    assert report["history_status"] == "partial"
    assert report["history"] == [
        {"at_ms": now - 240_000, "equity": "240", "basis": "MID", "segment": 0},
        {"at_ms": now - 60_000, "equity": "270.0", "basis": "BID", "segment": 1},
    ]
    connection.execute.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires explicitly selected loopback test PostgreSQL")
async def test_equity_history_keeps_method_changes_and_holes_within_one_display_bucket(monkeypatch):
    import asyncpg

    dsn = urlsplit(os.environ["STOCKS_SESSION_TEST_DSN"])
    assert dsn.hostname in {"127.0.0.1", "localhost", "::1"}
    now = 100_800_000
    start = now - 3_600_000
    monkeypatch.setattr("stocks_runtime.live_account.time.time", lambda: now / 1000)
    connection = await asyncpg.connect(dsn.geturl())

    @asynccontextmanager
    async def acquire():
        yield connection

    account = LiveStocksAccount(SimpleNamespace(_pool=SimpleNamespace(acquire=acquire), SCHEMA="pg_temp"), None)
    try:
        await connection.execute(
            "CREATE TEMP TABLE account_equity_snapshots ("
            "sample_ms BIGINT PRIMARY KEY, wallet_usdc NUMERIC NOT NULL, equity NUMERIC NOT NULL)"
        )
        await connection.execute(
            "INSERT INTO account_equity_snapshots VALUES ($1,10,100),($2,10,101)",
            start, start + 120_000,
        )
        await account.initialize()
        await connection.execute(
            "INSERT INTO account_equity_snapshots VALUES ($1,10,102,'BID'),($2,10,103,'BID'),($3,10,104,'BID')",
            start + 180_000, start + 240_000, start + 420_000,
        )
        history = await account.performance(7 * 86_400, include_history=True)
        assert history["history_bucket_ms"] == 3_600_000
        assert history["history"] == [
            {"at_ms": start + 120_000, "equity": "101", "basis": "MID", "segment": 0},
            {"at_ms": start + 240_000, "equity": "103", "basis": "BID", "segment": 1},
            {"at_ms": start + 420_000, "equity": "104", "basis": "BID", "segment": 2},
        ]
    finally:
        await connection.close()
