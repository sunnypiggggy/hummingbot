"""Read-only, fee-inclusive cost of current Funding Wallet share balances."""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime
from decimal import Decimal

from stocks_runtime.position_cost import ConfirmedBuy, verify_position_cost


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
    tail_poll_ms = 10_000
    tail_max_age_ms = 30_000
    tail_overlap_ms = 60_000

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
        self.signed_through = {}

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

    async def _confirmed_buys(self, symbol):
        ledger = self.account.ledger
        schema = ledger.SCHEMA
        async with ledger._pool.acquire() as db:
            rows = await db.fetch(f"""SELECT o.exchange_order_id, min(o.client_order_id) AS client_order_id,
                    min(o.requested_base) AS quantity, min(o.verified_terminal_base) AS verified_quantity,
                    min(a.payload->>'execution_id') AS execution_id
                FROM {schema}.managed_orders o
                JOIN {schema}.session_orders s
                  ON s.client_order_id=o.client_order_id AND s.id=o.executor_id
                JOIN {schema}.audit_events a ON a.event_id='session-terminal-proof:' || o.client_order_id
                  AND a.event_type='SESSION_TERMINAL_BUY_VERIFIED'
                  AND a.payload->>'exchange_order_id'=o.exchange_order_id
                WHERE o.symbol=$1 AND o.side='BUY' AND o.order_type='LIMIT'
                  AND s.request->>'symbol'=$1 AND s.request->>'side'='BUY'
                  AND s.quantity=o.requested_base AND s.quantity>0
                  AND o.status='FILLED' AND s.state='FILLED'
                  AND o.verified_terminal_base=o.cumulative_base
                  AND o.exchange_order_id IS NOT NULL AND o.exchange_order_id<>''
                  AND o.client_order_id<>'' AND a.payload->>'execution_id'<>''
                GROUP BY o.exchange_order_id HAVING count(*)=1""", symbol)
        return {row["exchange_order_id"]: ConfirmedBuy(
                    row["client_order_id"], row["quantity"], row["verified_quantity"], row["execution_id"])
                for row in rows}

    @staticmethod
    def _matches(wallet, basis, trades, age, now):
        symbol = wallet["symbol"]
        return (
            basis is not None and basis.shares + basis.unverified_shares == wallet["total"]
            and basis.observed_through_ms <= now <= basis.observed_through_ms + age
            and max(trades.get(symbol, 0), trades.get(account_quote_symbol(symbol), 0)) <= basis.observed_through_ms
        )

    async def current(self, snapshot):
        if not snapshot:
            return {}
        wallets = [wallet for wallet in snapshot["items"] if wallet["symbol"] in self.verified]
        trades = await self._latest_trades([wallet["symbol"] for wallet in wallets])
        now = time.time_ns() // 1_000_000
        return {
            wallet["symbol"]: self.verified[wallet["symbol"]]
            for wallet in wallets
            if self._matches(wallet, self.verified.get(wallet["symbol"]), trades, self.max_age_ms, now)
            and self.verified[wallet["symbol"]].observed_through_ms <= snapshot["observed_at_ms"]
            and (self.history.ready or
                 0 <= now - self.signed_through.get(wallet["symbol"], 0) <= self.tail_max_age_ms)
        }

    async def refresh(self, snapshot):
        wallets = [wallet for wallet in snapshot["items"] if wallet["total"] > 0]
        symbols = {wallet["symbol"] for wallet in wallets}
        self.verified = {symbol: cost for symbol, cost in self.verified.items() if symbol in symbols}
        self.last_attempt = {symbol: stamp for symbol, stamp in self.last_attempt.items() if symbol in symbols}
        self.signed_through = {symbol: ms for symbol, ms in self.signed_through.items() if symbol in symbols}
        trades = await self._latest_trades(symbols)
        now = time.time_ns() // 1_000_000
        end_ms = snapshot["observed_at_ms"]
        for wallet in wallets:
            symbol, shares = wallet["symbol"], wallet["total"]
            query_symbol = account_quote_symbol(symbol)
            previous = self.verified.get(symbol)
            if self._matches(wallet, previous, trades, self.refresh_ms, now):
                if self.history.ready or end_ms - self.signed_through.get(symbol, 0) < self.tail_poll_ms:
                    continue
                try:
                    # With a stale trading cursor, negative signed evidence keeps the
                    # display basis current. Rebuild on any new or late-reported fill.
                    changed = await self.account.client.history_window(
                        "trade", max(0, previous.observed_through_ms - self.tail_overlap_ms), end_ms,
                        query_symbol, limit=1,
                    )
                except (ValueError, OSError, TimeoutError, ArithmeticError) as exc:
                    self.signed_through.pop(symbol, None)
                    logger.warning("Wallet stock cost check unavailable for %s (%s)", symbol, type(exc).__name__)
                    continue
                if not changed:
                    self.signed_through[symbol] = end_ms
                    continue
                self.verified.pop(symbol, None)
                self.signed_through.pop(symbol, None)
                self.last_attempt.pop(symbol, None)
            completed_ms, attempted_shares = self.last_attempt.get(symbol, (0, None))
            if shares == attempted_shares and now - completed_ms < self.retry_ms:
                continue
            self.last_attempt[symbol] = (now, shares)
            listing = self.listed_at.get(query_symbol)
            start_ms = listing if listing and 0 < listing < end_ms else max(0, end_ms - 365 * DAY_MS)
            splits = SPLITS.get(query_symbol, ())
            try:
                result = await verify_position_cost(
                    self.account.client, query_symbol, shares, start_ms, end_ms,
                    splits=splits,
                )
                if result is None:
                    submitted = await self._confirmed_buys(query_symbol)
                    if submitted:
                        result = await verify_position_cost(
                            self.account.client, query_symbol, shares, start_ms, end_ms,
                            splits=splits, confirmed_buys=submitted,
                        )
            except (ValueError, OSError, TimeoutError, ArithmeticError) as exc:
                logger.warning("Wallet stock cost unavailable for %s (%s)", symbol, type(exc).__name__)
                continue
            if result is None:
                self.verified.pop(symbol, None)
                self.signed_through.pop(symbol, None)
            else:
                self.verified[symbol] = result
                self.signed_through[symbol] = result.observed_through_ms

    async def run(self, stop):
        while not stop.is_set():
            try:
                snapshot = self.account.current
                if snapshot:
                    await self.refresh(snapshot)
            except Exception as exc:
                logger.warning("Wallet stock cost refresh failed (%s)", type(exc).__name__)
            try:
                await asyncio.wait_for(stop.wait(), timeout=5)
            except asyncio.TimeoutError:
                pass
