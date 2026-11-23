"""Current funding balances and bounded account valuation observations."""
from __future__ import annotations

import asyncio
import time
from decimal import Decimal

from stocks_runtime.account_costs import account_quote_symbol


class LiveStocksAccount:
    max_age_ms = 30_000
    baseline_tolerance_ms = 180_000

    def __init__(self, ledger, client):
        self.ledger = ledger
        self.client = client
        self.lock = asyncio.Lock()
        self.snapshot = None
        self.valuation = None

    async def initialize(self):
        async with self.ledger._pool.acquire() as connection:
            await connection.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.ledger.SCHEMA}.account_equity_snapshots (
                    sample_ms BIGINT PRIMARY KEY,
                    wallet_usdc NUMERIC NOT NULL,
                    equity NUMERIC NOT NULL
                )
            """)

    @property
    def current(self):
        snapshot = self.snapshot
        if snapshot and 0 <= int(time.time() * 1000) - snapshot["observed_at_ms"] <= self.max_age_ms:
            return snapshot
        return None

    async def refresh(self):
        async with self.lock:
            try:
                snapshot = await self.client.funding_snapshot()
            except Exception:
                self.snapshot = self.ledger.funding_snapshot = None
                raise
            self.snapshot = self.ledger.funding_snapshot = snapshot
            if snapshot["usdc_total"] is not None and snapshot["usdc_available"] is not None:
                self.ledger.set_quote_balances(snapshot["usdc_total"], snapshot["usdc_available"])
            return snapshot

    def position_response(self):
        snapshot = self.current
        return {
            "source": "binance_funding_wallet",
            "status": "fresh" if snapshot else "unavailable",
            "observed_at_ms": snapshot["observed_at_ms"] if snapshot else None,
            "items": [
                {k: str(v) if isinstance(v, Decimal) else v for k, v in row.items()}
                for row in snapshot["items"]
            ] if snapshot else None,
        }

    async def record_equity(self, prices):
        snapshot = self.current
        if snapshot is None or snapshot["usdc_total"] is None:
            self.valuation = None
            return
        value = snapshot["usdc_total"]
        for row in snapshot["items"]:
            if not row["total"]:
                continue
            price = prices.get(account_quote_symbol(row["symbol"]))
            if not price or not price.is_finite() or price <= 0:
                self.valuation = None
                return
            value += row["total"] * price
        observed_at = snapshot["observed_at_ms"]
        self.valuation = (observed_at, value)
        sample_ms = observed_at // 60_000 * 60_000
        async with self.ledger._pool.acquire() as connection:
            await connection.execute(
                f"INSERT INTO {self.ledger.SCHEMA}.account_equity_snapshots VALUES($1,$2,$3) "
                "ON CONFLICT (sample_ms) DO NOTHING",
                sample_ms, snapshot["usdc_total"], value,
            )

    async def performance(self, seconds, *, include_history=False):
        valuation = self.valuation
        response = {
            "scope": "funding_usdc_and_direct_equities",
            "status": "unavailable",
            "observed_at_ms": None,
            "equity": None,
            "window_seconds": seconds,
            "window_equity_change": None,
            # Wallet deposits, withdrawals and transfers are not trading gains.
            "window_return_pct": None,
        }
        if include_history:
            response["history"] = []
        if not valuation or not self.current:
            return response
        observed_at, equity = valuation
        if int(time.time() * 1000) - observed_at > self.max_age_ms:
            return response
        cutoff = observed_at - seconds * 1000
        async with self.ledger._pool.acquire() as connection:
            baseline = await connection.fetchrow(
                f"SELECT sample_ms,equity FROM {self.ledger.SCHEMA}.account_equity_snapshots "
                "WHERE sample_ms BETWEEN $1 AND $2 ORDER BY sample_ms DESC LIMIT 1",
                cutoff - self.baseline_tolerance_ms, cutoff,
            )
            if include_history:
                # Keep the last real sample in each display bucket. A gap is
                # left as a gap and requests never write new observations.
                samples = await connection.fetch(
                    f"""SELECT sample_ms,equity FROM (
                        SELECT DISTINCT ON (sample_ms / $3::bigint) sample_ms,equity
                        FROM {self.ledger.SCHEMA}.account_equity_snapshots
                        WHERE sample_ms BETWEEN $1 AND $2
                        ORDER BY sample_ms / $3::bigint, sample_ms DESC
                    ) AS buckets ORDER BY sample_ms""",
                    cutoff, observed_at, max(60_000, seconds * 1000 // 168),
                )
                response["history"] = [
                    {"at_ms": row["sample_ms"], "equity": str(row["equity"])} for row in samples
                ]
        response.update(
            status="fresh" if baseline else "insufficient_history",
            observed_at_ms=observed_at,
            equity=str(equity),
        )
        if baseline:
            response["window_equity_change"] = str(equity - baseline["equity"])
            response["window_start_at_ms"] = baseline["sample_ms"]
        return response
