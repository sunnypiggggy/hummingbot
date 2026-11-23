"""Read-only, fee-inclusive cost of current Funding Wallet share balances."""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime
from decimal import Decimal

from stocks_runtime.position_cost import verify_position_cost


logger = logging.getLogger(__name__)
DAY_MS = 86_400_000
# Nasdaq confirmed SKHYV became SKHY for the same ADR, CUSIP 78392B206.
# This mapping is used only for reading historical fills and valuing the wallet.
VALUATION_SYMBOLS = {"SKHYV": "SKHY"}
# Sandisk's 8-K records the split effective Nov 19, 2026, 16:01 US Eastern.
SPLITS = {"SNDK": ((int(datetime.fromisoformat("2026-11-19T16:01:00-05:00").timestamp() * 1000), Decimal(8)),)}


def account_quote_symbol(symbol):
    return VALUATION_SYMBOLS.get(symbol, symbol)


class WalletPositionCosts:
    refresh_ms = 300_000
    max_age_ms = 600_000
    retry_ms = 30_000

    def __init__(self, account, history, listings):
        self.account = account
        self.history = history
        self.listed_at = {
            row["symbol"]: row["listingTime"]
            for row in listings
            if isinstance(row, dict) and isinstance(row.get("symbol"), str) and type(row.get("listingTime")) is int
        }
        self.verified = {}
        self.last_attempt = {}

    async def _latest_trades(self, symbols):
        if not symbols or not self.verified:
            return {}
        floor = min(value.observed_through_ms for value in self.verified.values())
        ledger = self.account.ledger
        async with ledger._pool.acquire() as db:
            rows = await db.fetch(f"""SELECT symbol, max(executed_at) AS observed_at
                FROM {ledger.SCHEMA}.equity_history_executions
                WHERE executed_at>$1 AND symbol=ANY($2::text[]) GROUP BY symbol""",
                floor, sorted(set(symbols) | {account_quote_symbol(s) for s in symbols}))
        return {row["symbol"]: row["observed_at"] for row in rows}

    @staticmethod
    def _matches(wallet, basis, trades, age, now):
        symbol = wallet["symbol"]
        return (
            basis is not None and basis.shares == wallet["total"]
            and basis.observed_through_ms <= now <= basis.observed_through_ms + age
            and max(trades.get(symbol, 0), trades.get(account_quote_symbol(symbol), 0)) <= basis.observed_through_ms
        )

    async def current(self, snapshot):
        if not snapshot or not self.history.ready:
            return {}
        wallets = [wallet for wallet in snapshot["items"] if wallet["symbol"] in self.verified]
        trades = await self._latest_trades([wallet["symbol"] for wallet in wallets])
        now = time.time_ns() // 1_000_000
        return {
            wallet["symbol"]: self.verified[wallet["symbol"]]
            for wallet in wallets
            if self._matches(wallet, self.verified.get(wallet["symbol"]), trades, self.max_age_ms, now)
            and self.verified[wallet["symbol"]].observed_through_ms <= snapshot["observed_at_ms"]
        }

    async def refresh(self, snapshot):
        wallets = [wallet for wallet in snapshot["items"] if wallet["total"] > 0]
        symbols = {wallet["symbol"] for wallet in wallets}
        self.verified = {symbol: cost for symbol, cost in self.verified.items() if symbol in symbols}
        self.last_attempt = {symbol: stamp for symbol, stamp in self.last_attempt.items() if symbol in symbols}
        trades = await self._latest_trades(symbols)
        now = time.time_ns() // 1_000_000
        end_ms = snapshot["observed_at_ms"]
        for wallet in wallets:
            symbol, shares = wallet["symbol"], wallet["total"]
            if self._matches(wallet, self.verified.get(symbol), trades, self.refresh_ms, now):
                continue
            completed_ms, attempted_shares = self.last_attempt.get(symbol, (0, None))
            if shares == attempted_shares and now - completed_ms < self.retry_ms:
                continue
            self.last_attempt[symbol] = (now, shares)
            query_symbol = account_quote_symbol(symbol)
            listing = self.listed_at.get(query_symbol)
            start_ms = listing if listing and 0 < listing < end_ms else max(0, end_ms - 365 * DAY_MS)
            try:
                result = await verify_position_cost(
                    self.account.client, query_symbol, shares, start_ms, end_ms,
                    splits=SPLITS.get(query_symbol, ()))
            except (ValueError, OSError, TimeoutError, ArithmeticError) as exc:
                logger.warning("Wallet stock cost unavailable for %s (%s)", symbol, type(exc).__name__)
                continue
            if result is None:
                self.verified.pop(symbol, None)
            else:
                self.verified[symbol] = result

    async def run(self, stop):
        while not stop.is_set():
            try:
                snapshot = self.account.current
                if snapshot and self.history.ready:
                    await self.refresh(snapshot)
            except Exception as exc:
                logger.warning("Wallet stock cost refresh failed (%s)", type(exc).__name__)
            try:
                await asyncio.wait_for(stop.wait(), timeout=5)
            except asyncio.TimeoutError:
                pass
