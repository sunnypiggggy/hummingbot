"""Current funding balances and bounded account valuation observations."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from decimal import Decimal

from hummingbot.connector.exchange.binance_stocks.binance_stocks_constants import QUOTE_STALE_SECONDS
from stocks_runtime.account_costs import account_quote_symbol


def position_mark(connector, symbol):
    """Return the fresh Binance bid and the timestamp validated by the connector."""
    if connector is None:
        return None
    book = connector.latest_quote(symbol)
    timestamp = connector._last_quote_timestamp.get(symbol)
    if book is None or timestamp is None or not book[0].is_finite() or book[0] <= 0:
        return None
    return book[0], int(timestamp * 1000)


def _wallet_positions(snapshot):
    return {row["symbol"]: row["total"] for row in snapshot["items"] if row["total"]}


@dataclass(frozen=True)
class _EquityValuation:
    observed_at_ms: int
    wallet_observed_at_ms: int
    cash: Decimal
    positions: dict[str, Decimal]
    marks: dict[str, tuple[Decimal, int]]
    market_value: Decimal


class LiveStocksAccount:
    max_age_ms = 30_000
    mark_max_age_ms = int(QUOTE_STALE_SECONDS * 1000)
    baseline_tolerance_ms = 180_000
    history_gap_ms = 120_000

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
                );
                ALTER TABLE {self.ledger.SCHEMA}.account_equity_snapshots
                    ADD COLUMN IF NOT EXISTS valuation_basis TEXT NOT NULL DEFAULT 'MID'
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
                self.valuation = None
                self._publish_balances(None)
                raise
            self.snapshot = self.ledger.funding_snapshot = snapshot
            previous_marks = self.valuation.marks if self.valuation is not None else {}
            current = self.current
            self.valuation = self._value_wallet(current, previous_marks.get)
            self._publish_balances(current)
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

    def _current_valuation(self, snapshot, now):
        valuation = self.valuation
        if (
            valuation is None or snapshot is None
            or not 0 <= now - valuation.observed_at_ms <= self.max_age_ms
            or not 0 <= now - snapshot["observed_at_ms"] <= self.max_age_ms
            or valuation.wallet_observed_at_ms > snapshot["observed_at_ms"]
            or valuation.cash != snapshot["usdc_total"]
            or valuation.positions != _wallet_positions(snapshot)
            or any(not 0 <= now - timestamp <= self.mark_max_age_ms for _, timestamp in valuation.marks.values())
        ):
            return None
        return valuation

    def equity_marks(self, snapshot):
        valuation = self._current_valuation(snapshot, int(time.time() * 1000))
        return valuation.marks if valuation is not None else None

    def _value_wallet(self, snapshot, get_mark):
        if snapshot is None or snapshot["usdc_total"] is None:
            return None
        observed_at = int(time.time() * 1000)
        positions = _wallet_positions(snapshot)
        marks = {}
        market_value = Decimal(0)
        for symbol, quantity in positions.items():
            market_symbol = account_quote_symbol(symbol)
            mark = marks.get(market_symbol) or get_mark(market_symbol)
            if mark is None or not 0 <= observed_at - mark[1] <= self.mark_max_age_ms:
                return None
            marks[market_symbol] = mark
            market_value += quantity * mark[0]
        return _EquityValuation(
            observed_at, snapshot["observed_at_ms"], snapshot["usdc_total"], positions, marks, market_value,
        )

    def _publish_balances(self, snapshot):
        if snapshot is None or snapshot["usdc_total"] is None or snapshot["usdc_available"] is None:
            self.ledger.set_quote_balances(Decimal(0), Decimal(0), timestamp=0, account_equity=None)
            return
        valuation = self.valuation
        expiry_ms = snapshot["observed_at_ms"] + self.max_age_ms
        if valuation is not None and valuation.marks:
            expiry_ms = min(expiry_ms, min(stamp for _, stamp in valuation.marks.values()) + self.mark_max_age_ms)
        self.ledger.set_quote_balances(
            snapshot["usdc_total"], snapshot["usdc_available"], timestamp=snapshot["observed_at_ms"] / 1000,
            account_equity=valuation.cash + valuation.market_value if valuation is not None else None,
            equity_valid_until=expiry_ms / 1000,
        )

    async def record_equity(self, connector):
        snapshot = self.current
        valuation = self.valuation = self._value_wallet(snapshot, lambda symbol: position_mark(connector, symbol))
        self._publish_balances(snapshot)
        if valuation is None:
            return
        sample_ms = valuation.observed_at_ms // 60_000 * 60_000
        async with self.ledger._pool.acquire() as connection:
            await connection.execute(
                f"INSERT INTO {self.ledger.SCHEMA}.account_equity_snapshots "
                "(sample_ms,wallet_usdc,equity,valuation_basis) VALUES($1,$2,$3,'BID') "
                "ON CONFLICT (sample_ms) DO NOTHING",
                sample_ms, valuation.cash, valuation.cash + valuation.market_value,
            )

    async def performance(self, seconds, *, include_history=False, snapshot=None):
        now = int(time.time() * 1000)
        valuation = self._current_valuation(self.current if snapshot is None else snapshot, now)
        response = {
            "scope": "funding_usdc_and_direct_equities",
            "status": "unavailable",
            "observed_at_ms": None,
            "equity": None,
            "cash_wallet_total": None,
            "positions_market_value": None,
            "valuation_basis": None,
            "window_baseline_status": "unavailable",
            "window_seconds": seconds,
            "window_equity_change": None,
            # Wallet deposits, withdrawals and transfers are not trading gains.
            "window_return_pct": None,
        }
        if valuation is None and not include_history:
            return response
        history_end = valuation.observed_at_ms if valuation is not None else now
        cutoff = history_end - seconds * 1000
        baseline = None
        async with self.ledger._pool.acquire() as connection:
            if valuation is not None:
                baseline = await connection.fetchrow(
                    f"SELECT sample_ms,equity,valuation_basis FROM {self.ledger.SCHEMA}.account_equity_snapshots "
                    "WHERE sample_ms BETWEEN $1 AND $2 ORDER BY sample_ms DESC LIMIT 1",
                    cutoff - self.baseline_tolerance_ms, cutoff,
                )
            if include_history:
                # Segment before downsampling so a hole cannot disappear inside a bucket.
                bucket_ms = max(60_000, seconds * 1000 // 168)
                samples = await connection.fetch(
                    f"""WITH gaps AS (
                        SELECT sample_ms,equity,valuation_basis,
                            COALESCE(sample_ms-lag(sample_ms) OVER ordered,0)>$4 OR
                            COALESCE(lag(valuation_basis) OVER ordered<>valuation_basis,FALSE) AS gap
                        FROM {self.ledger.SCHEMA}.account_equity_snapshots
                        WHERE sample_ms BETWEEN $1 AND $2
                        WINDOW ordered AS (ORDER BY sample_ms)
                    ), segments AS (
                        SELECT sample_ms,equity,valuation_basis,sum(gap::int) OVER (ORDER BY sample_ms) AS segment
                        FROM gaps
                    )
                    SELECT sample_ms,equity,valuation_basis,segment FROM (
                        SELECT DISTINCT ON (segment,sample_ms / $3::bigint) sample_ms,equity,valuation_basis,segment
                        FROM segments
                        ORDER BY segment,sample_ms / $3::bigint,sample_ms DESC
                    ) AS buckets ORDER BY sample_ms""",
                    cutoff, history_end, bucket_ms, self.history_gap_ms,
                )
                response["history"] = [
                    {"at_ms": row["sample_ms"], "equity": str(row["equity"]),
                     "basis": row["valuation_basis"], "segment": row["segment"]}
                    for row in samples
                ]
                response["history_end_ms"] = history_end
                response["history_bucket_ms"] = bucket_ms
                response["history_status"] = (
                    "insufficient_history" if len(samples) < 2 else
                    "partial" if not baseline or baseline["valuation_basis"] != "BID" or samples[-1]["segment"] > 0
                    else "fresh"
                )
        if valuation is None:
            return response
        equity = valuation.cash + valuation.market_value
        comparable = baseline is not None and baseline["valuation_basis"] == "BID"
        response.update(
            status="fresh" if comparable else "insufficient_history",
            observed_at_ms=valuation.observed_at_ms,
            equity=str(equity),
            cash_wallet_total=str(valuation.cash),
            positions_market_value=str(valuation.market_value),
            valuation_basis="BID",
        )
        if comparable:
            response["window_equity_change"] = str(equity - baseline["equity"])
            response["window_start_at_ms"] = baseline["sample_ms"]
            response["window_baseline_status"] = "available"
        elif baseline is not None:
            response["window_baseline_status"] = "different_valuation_basis"
        return response
