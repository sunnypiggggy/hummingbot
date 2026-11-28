from __future__ import annotations

import hashlib
import json
import re
import time
from contextlib import nullcontext
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from datetime import datetime
from typing import Any, Dict, Optional

from hummingbot.connector.exchange.binance_stocks.binance_stocks_position_provider import EquityPosition
from stocks_runtime.account_costs import LEGACY_EQUITY_LISTINGS, account_quote_symbol
from stocks_runtime.executor_config import session_round_owner


# POSITION_HOLD is an Executor terminal outcome. Its filled shares live in
# inventory_lots; treating the intent as active double-counts that exposure and
# leaves fee reserves locked after the order has completed.
SCHEDULED_INTENT_STATES = {
    "QUEUED", "WAITING_SESSION", "WAITING_PREFLIGHT", "ACTIVATING",
}
ACTIVE_INTENT_STATES = {
    "RESERVED", "RUNNING", "EXIT_PENDING", "CLOSING", *SCHEDULED_INTENT_STATES,
}
TERMINAL_ORDER_STATES = {"FILLED", "CANCELED", "EXPIRED", "REJECTED", "FAILED"}
LEGACY_WALLET_SYMBOL = {listing: legacy for legacy, listing in LEGACY_EQUITY_LISTINGS.items()}
_CASH_ONLY_EQUITY = object()


def _decode_jsonb_fields(row: Any, *fields: str) -> Optional[Dict[str, Any]]:
    """Normalize asyncpg JSONB values across pool/codec configurations.

    asyncpg returns JSONB as text unless a JSON codec is registered.  Tests and
    some deployments register a codec and therefore return dictionaries.  Keep
    the ledger contract stable for both cases so runtime consumers never need
    to guess which representation the connection pool uses.
    """
    if row is None:
        return None
    result = dict(row)
    for field in fields:
        value = result.get(field)
        if isinstance(value, str):
            result[field] = json.loads(value)
    return result


@dataclass(frozen=True)
class LedgerLimits:
    max_order_notional: Decimal = Decimal("500")
    max_managed_exposure: Decimal = Decimal("2000")
    daily_loss_limit: Decimal = Decimal("200")
    max_symbol_exposure: Decimal = Decimal("1000")


@dataclass(frozen=True)
class TerminalBuyProof:
    """Signed evidence for a legacy strategy buy reported to eight decimals."""

    execution_id: str
    exchange_order_id: str
    client_order_id: str
    symbol: str
    execution_at_ms: int
    base: Decimal
    price: Decimal
    quote: Decimal
    fee: Decimal
    listing_at_ms: int
    wallet: dict
    limit_price: Decimal
    session: str

    @staticmethod
    def matches_shortfall(requested: Decimal, reported: Decimal) -> bool:
        return (requested.is_finite() and reported.is_finite() and reported > 0
                and reported.as_tuple().exponent == -8
                and requested - reported == Decimal("0.000000001"))

    def history_row(self):
        return (self.execution_id, self.exchange_order_id, self.symbol, "BUY",
                self.execution_at_ms, self.base, self.price, "managed")


class LedgerConflict(RuntimeError):
    pass


class LedgerLimitExceeded(RuntimeError):
    pass


class LedgerUnavailable(RuntimeError):
    """The limit decision depends on account data that is not currently trustworthy."""

    pass


class PostgresManagedLedger:
    """Transaction ledger for inventory created by the dedicated Stocks runtime.

    The ledger never imports pre-existing account equity.  An order is managed
    only when its executor intent was reserved here and its client order ID was
    registered by the connector running in the same executor context.
    """

    SCHEMA = "binance_stocks"
    LEADER_LOCK_ID = 0x484253544F434B  # "HBSTOCK"
    TX_LOCK_ID = LEADER_LOCK_ID + 1

    def __init__(
        self,
        database_url: str,
        limits: LedgerLimits = LedgerLimits(),
        order_prefix: str = "x-HBSTK",
        freshness_seconds: float = 30.0,
        schema: str = "binance_stocks",
        leader_lock_id: Optional[int] = None,
    ):
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", schema):
            raise ValueError("unsafe PostgreSQL schema name")
        self.SCHEMA = schema
        if leader_lock_id is not None:
            self.LEADER_LOCK_ID = int(leader_lock_id)
            self.TX_LOCK_ID = self.LEADER_LOCK_ID + 1
        self.database_url = database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
        # These values seed a new database once.  They are not ceilings: after
        # initialization PostgreSQL operator_limits is the sole runtime source.
        self.bootstrap_limits = limits
        self.limits = limits
        self.order_prefix = order_prefix
        self.freshness_seconds = freshness_seconds
        self._pool = None
        self._leader_connection = None
        self._quote_wallet_total = Decimal("0")
        self._quote_total: Optional[Decimal] = None
        self._quote_available = Decimal("0")
        self._quote_updated_at = 0.0
        self._equity_valid_until = 0.0
        self.funding_snapshot = None

    async def initialize(self) -> None:
        import asyncpg

        self._pool = await asyncpg.create_pool(self.database_url, min_size=1, max_size=4)
        self._leader_connection = await self._pool.acquire()
        leader = await self._leader_connection.fetchval("SELECT pg_try_advisory_lock($1)", self.LEADER_LOCK_ID)
        if not leader:
            await self._pool.release(self._leader_connection)
            self._leader_connection = None
            raise LedgerConflict("another binance-stocks-runtime instance owns the ledger lease")
        async with self._pool.acquire() as connection:
            await connection.execute(f"CREATE SCHEMA IF NOT EXISTS {self.SCHEMA}")
            await connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.executor_intents (
                    executor_id TEXT PRIMARY KEY,
                    executor_type TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    requested_base NUMERIC NOT NULL,
                    estimated_notional NUMERIC NOT NULL,
                    fee_reserve NUMERIC NOT NULL DEFAULT 0,
                    source_owner TEXT,
                    status TEXT NOT NULL,
                    config JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            await connection.execute(
                f"ALTER TABLE {self.SCHEMA}.executor_intents "
                "ADD COLUMN IF NOT EXISTS fee_reserve NUMERIC NOT NULL DEFAULT 0"
            )
            if self.SCHEMA == "binance_stocks":
                await connection.execute(f"""
                    CREATE TABLE IF NOT EXISTS {self.SCHEMA}.wallet_sell_allocations (
                        executor_id TEXT PRIMARY KEY REFERENCES {self.SCHEMA}.executor_intents(executor_id),
                        managed_reserved NUMERIC NOT NULL CHECK (managed_reserved >= 0),
                        funding_reserved NUMERIC NOT NULL CHECK (funding_reserved >= 0),
                        funding_used NUMERIC NOT NULL DEFAULT 0 CHECK (funding_used BETWEEN 0 AND funding_reserved),
                        managed_fee NUMERIC NOT NULL DEFAULT 0,
                        observed_at_ms BIGINT NOT NULL
                    )""")
            await connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.managed_orders (
                    client_order_id TEXT PRIMARY KEY,
                    executor_id TEXT NOT NULL REFERENCES {self.SCHEMA}.executor_intents(executor_id),
                    exchange_order_id TEXT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    order_type TEXT NOT NULL,
                    requested_base NUMERIC NOT NULL,
                    cumulative_base NUMERIC NOT NULL DEFAULT 0,
                    cumulative_quote NUMERIC NOT NULL DEFAULT 0,
                    cumulative_fee NUMERIC NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            await connection.execute(
                f"ALTER TABLE {self.SCHEMA}.managed_orders ADD COLUMN IF NOT EXISTS verified_terminal_base NUMERIC"
            )
            await connection.execute(
                f"ALTER TABLE {self.SCHEMA}.managed_orders ADD COLUMN IF NOT EXISTS dispatch_started BOOLEAN"
            )
            await connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.inventory_lots (
                    owner_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    total_base NUMERIC NOT NULL DEFAULT 0,
                    available_base NUMERIC NOT NULL DEFAULT 0,
                    cost_quote NUMERIC NOT NULL DEFAULT 0,
                    realized_pnl_quote NUMERIC NOT NULL DEFAULT 0,
                    fees_quote NUMERIC NOT NULL DEFAULT 0,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    PRIMARY KEY(owner_id, symbol)
                )
                """
            )
            await connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.runtime_state (
                    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
                    trading_date TEXT,
                    external_activity_latched BOOLEAN NOT NULL DEFAULT FALSE,
                    live_authorized BOOLEAN NOT NULL DEFAULT FALSE,
                    session_start_pnl NUMERIC NOT NULL DEFAULT 0,
                    market_phase TEXT,
                    market_phase_source TEXT,
                    market_event_at TIMESTAMPTZ,
                    market_valid_until TIMESTAMPTZ,
                    market_trading_date TEXT,
                    market_state_conflict BOOLEAN NOT NULL DEFAULT FALSE,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            await connection.execute(
                f"INSERT INTO {self.SCHEMA}.runtime_state(singleton) VALUES(TRUE) ON CONFLICT DO NOTHING"
            )
            await connection.execute(
                f"ALTER TABLE {self.SCHEMA}.runtime_state "
                "ADD COLUMN IF NOT EXISTS session_start_pnl NUMERIC NOT NULL DEFAULT 0"
            )
            for definition in (
                "market_phase TEXT",
                "market_phase_source TEXT",
                "market_event_at TIMESTAMPTZ",
                "market_valid_until TIMESTAMPTZ",
                "market_trading_date TEXT",
                "market_state_conflict BOOLEAN NOT NULL DEFAULT FALSE",
            ):
                await connection.execute(
                    f"ALTER TABLE {self.SCHEMA}.runtime_state ADD COLUMN IF NOT EXISTS {definition}"
                )
            await connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.audit_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    payload JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            await connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.operator_limits (
                    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
                    max_order_notional NUMERIC NOT NULL,
                    max_symbol_exposure NUMERIC NOT NULL,
                    max_managed_exposure NUMERIC NOT NULL,
                    daily_loss_limit NUMERIC NOT NULL DEFAULT 200,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            await connection.execute(
                f"ALTER TABLE {self.SCHEMA}.operator_limits "
                "ADD COLUMN IF NOT EXISTS daily_loss_limit NUMERIC NOT NULL DEFAULT 200"
            )
            await connection.execute(
                f"""
                INSERT INTO {self.SCHEMA}.operator_limits
                  (singleton,max_order_notional,max_symbol_exposure,max_managed_exposure,daily_loss_limit)
                VALUES(TRUE,$1,$2,$3,$4) ON CONFLICT DO NOTHING
                """,
                self.bootstrap_limits.max_order_notional,
                self.bootstrap_limits.max_symbol_exposure,
                self.bootstrap_limits.max_managed_exposure,
                self.bootstrap_limits.daily_loss_limit,
            )
            await connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.symbol_whitelist (
                    symbol TEXT PRIMARY KEY,
                    enabled BOOLEAN NOT NULL DEFAULT TRUE,
                    max_position_notional NUMERIC NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            await connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.scheduled_executors (
                    schedule_id TEXT PRIMARY KEY,
                    executor_id TEXT NOT NULL UNIQUE
                      REFERENCES {self.SCHEMA}.executor_intents(executor_id),
                    request_type TEXT NOT NULL,
                    request_payload JSONB NOT NULL,
                    executor_config JSONB NOT NULL,
                    target_session TEXT NOT NULL,
                    amount_basis TEXT NOT NULL,
                    quote_budget NUMERIC,
                    frozen_price NUMERIC,
                    requested_shares NUMERIC NOT NULL,
                    status TEXT NOT NULL,
                    target_trading_date TEXT,
                    hard_expires_at TIMESTAMPTZ NOT NULL,
                    next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    last_block_reason TEXT,
                    resulting_executor_id TEXT,
                    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
                    version BIGINT NOT NULL DEFAULT 1,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    activated_at TIMESTAMPTZ,
                    terminal_at TIMESTAMPTZ
                )
                """
            )
            await connection.execute(
                f"CREATE INDEX IF NOT EXISTS scheduled_executors_due_idx "
                f"ON {self.SCHEMA}.scheduled_executors(status,next_attempt_at)"
            )
            if self.SCHEMA == "binance_stocks":
                from stocks_runtime.adoption import initialize_adoptions
                await initialize_adoptions(connection, self.SCHEMA)

    async def close(self) -> None:
        if self._leader_connection is not None:
            await self._leader_connection.execute("SELECT pg_advisory_unlock($1)", self.LEADER_LOCK_ID)
            await self._pool.release(self._leader_connection)
            self._leader_connection = None
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    def set_quote_balances(
        self, total: Decimal, available: Decimal, timestamp: Optional[float] = None, *,
        account_equity: Optional[Decimal] | object = _CASH_ONLY_EQUITY, equity_valid_until: Optional[float] = None,
    ) -> None:
        """Publish cash and marked equity. The default describes an all-cash account."""
        self._quote_wallet_total = Decimal(total)
        self._quote_available = Decimal(available)
        self._quote_updated_at = timestamp if timestamp is not None else time.time()
        if account_equity is _CASH_ONLY_EQUITY:
            account_equity = self._quote_wallet_total
        self._quote_total = Decimal(account_equity) if account_equity is not None else None
        self._equity_valid_until = min(
            self._quote_updated_at + self.freshness_seconds,
            equity_valid_until if equity_valid_until is not None else float("inf"),
        )

    async def quote_balances(self) -> tuple[Decimal, Decimal]:
        return self._quote_wallet_total, self._quote_available

    def _fresh_account_equity(self) -> Optional[Decimal]:
        return self._quote_total if self._quote_updated_at <= time.time() <= self._equity_valid_until else None

    async def is_fresh(self) -> bool:
        if self._pool is None or time.time() - self._quote_updated_at > self.freshness_seconds:
            return False
        try:
            async with self._pool.acquire() as connection:
                return bool(await connection.fetchval("SELECT TRUE"))
        except Exception:
            return False

    async def managed_positions(self) -> Dict[str, EquityPosition]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                f"""
                SELECT symbol, SUM(total_base) AS total, SUM(available_base) AS available
                FROM {self.SCHEMA}.inventory_lots
                GROUP BY symbol
                HAVING SUM(total_base) > 0
                """
            )
        return {
            str(row["symbol"]): EquityPosition(
                total=Decimal(row["total"]),
                available=max(Decimal("0"), Decimal(row["available"])),
            )
            for row in rows
        }

    async def ensure_whitelist(self, symbols: set[str]) -> None:
        """Seed an empty whitelist without re-enabling operator-disabled symbols."""
        if not symbols:
            return
        async with self._pool.acquire() as connection:
            async with connection.transaction():
                for symbol in sorted(symbols):
                    await connection.execute(
                        f"""
                        INSERT INTO {self.SCHEMA}.symbol_whitelist(symbol,enabled,max_position_notional)
                        VALUES($1,TRUE,$2) ON CONFLICT DO NOTHING
                        """,
                        symbol.upper(),
                        self.bootstrap_limits.max_symbol_exposure,
                    )

    async def whitelist_rows(self) -> list[Dict[str, Any]]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                f"SELECT symbol,enabled,max_position_notional,created_at,updated_at "
                f"FROM {self.SCHEMA}.symbol_whitelist ORDER BY symbol"
            )
        return [dict(row) for row in rows]

    async def whitelist_entry(self, symbol: str) -> Optional[Dict[str, Any]]:
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                f"SELECT symbol,enabled,max_position_notional,created_at,updated_at "
                f"FROM {self.SCHEMA}.symbol_whitelist WHERE symbol=$1",
                symbol.upper(),
            )
        return dict(row) if row else None

    async def upsert_whitelist(self, symbol: str, enabled: bool, max_position_notional: Decimal) -> Dict[str, Any]:
        symbol = symbol.upper()
        limit = Decimal(max_position_notional)
        capacity = await self.maximum_settable_capital()
        if limit <= 0 or limit > capacity:
            raise LedgerLimitExceeded(f"symbol limit must be within (0, {capacity}] USDC")
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                f"""
                INSERT INTO {self.SCHEMA}.symbol_whitelist(symbol,enabled,max_position_notional)
                VALUES($1,$2,$3)
                ON CONFLICT(symbol) DO UPDATE SET enabled=$2,max_position_notional=$3,updated_at=now()
                RETURNING symbol,enabled,max_position_notional,created_at,updated_at
                """,
                symbol,
                bool(enabled),
                limit,
            )
        return dict(row)

    async def delete_whitelist(self, symbol: str) -> bool:
        async with self._pool.acquire() as connection:
            result = await connection.execute(
                f"DELETE FROM {self.SCHEMA}.symbol_whitelist WHERE symbol=$1",
                symbol.upper(),
            )
        return result.endswith("1")

    async def active_limits(self, _connection=None) -> LedgerLimits:
        async with (self._pool.acquire() if _connection is None else nullcontext(_connection)) as connection:
            row = await connection.fetchrow(
                f"SELECT max_order_notional,max_symbol_exposure,max_managed_exposure,daily_loss_limit "
                f"FROM {self.SCHEMA}.operator_limits WHERE singleton=TRUE"
            )
        if not row:
            return self.bootstrap_limits
        limits = LedgerLimits(
            max_order_notional=Decimal(row["max_order_notional"]),
            max_managed_exposure=Decimal(row["max_managed_exposure"]),
            daily_loss_limit=Decimal(row["daily_loss_limit"]),
            max_symbol_exposure=Decimal(row["max_symbol_exposure"]),
        )
        self.limits = limits
        return limits

    async def update_limits(
        self, max_order_notional: Decimal, max_symbol_exposure: Decimal, max_managed_exposure: Decimal,
        daily_loss_limit: Optional[Decimal] = None,
    ) -> LedgerLimits:
        order = Decimal(max_order_notional)
        symbol = Decimal(max_symbol_exposure)
        total = Decimal(max_managed_exposure)
        if not (Decimal("0") < order <= symbol <= total):
            raise LedgerLimitExceeded("limits must satisfy 0 < order <= symbol <= total")
        current = await self.active_limits()
        daily = Decimal(daily_loss_limit) if daily_loss_limit is not None else current.daily_loss_limit
        if daily <= 0:
            raise LedgerLimitExceeded("daily loss limit must be positive")
        capacity = await self.maximum_settable_capital()
        if total > capacity:
            raise LedgerLimitExceeded(f"total limit {total} exceeds trusted account capital {capacity} USDC")
        async with self._pool.acquire() as connection:
            await connection.execute(
                f"""
                UPDATE {self.SCHEMA}.operator_limits SET max_order_notional=$1,
                  max_symbol_exposure=$2,max_managed_exposure=$3,daily_loss_limit=$4,updated_at=now()
                WHERE singleton=TRUE
                """,
                order,
                symbol,
                total, daily,
            )
        self.limits = LedgerLimits(order, total, daily, symbol)
        return self.limits

    async def maximum_settable_capital(self) -> Decimal:
        equity = self._fresh_account_equity()
        if equity is None or equity <= 0:
            raise LedgerUnavailable("trusted account capital is unavailable")
        return equity

    async def managed_symbol_exposure(
        self, symbol: str, price: Decimal, exclude_executor_id: Optional[str] = None
    ) -> Decimal:
        async with self._pool.acquire() as connection:
            position = await connection.fetchval(
                f"SELECT COALESCE(SUM(total_base),0) FROM {self.SCHEMA}.inventory_lots WHERE symbol=$1",
                symbol,
            )
            pending = await connection.fetchval(
                f"""
                SELECT COALESCE(SUM(GREATEST(0,i.estimated_notional-COALESCE(o.filled_quote,0))),0)
                FROM {self.SCHEMA}.executor_intents i
                LEFT JOIN (
                  SELECT executor_id,SUM(cumulative_quote) AS filled_quote
                  FROM {self.SCHEMA}.managed_orders WHERE side='BUY' GROUP BY executor_id
                ) o ON o.executor_id=i.executor_id
                WHERE i.symbol=$1 AND i.side='BUY' AND i.status = ANY($2::text[])
                  AND ($3::text IS NULL OR i.executor_id<>$3)
                """,
                symbol,
                list(ACTIVE_INTENT_STATES),
                exclude_executor_id,
            )
        return Decimal(position or 0) * Decimal(price) + Decimal(pending or 0)

    async def managed_available(self, owner_id: str, symbol: str) -> Decimal:
        async with self._pool.acquire() as connection:
            value = await connection.fetchval(
                f"SELECT available_base FROM {self.SCHEMA}.inventory_lots WHERE owner_id=$1 AND symbol=$2",
                owner_id,
                symbol,
            )
        return Decimal(value or 0)

    async def managed_total(self, owner_id: str, symbol: str) -> Decimal:
        return await self.managed_lot_total(owner_id, symbol) or Decimal(0)

    async def managed_lot_total(self, owner_id: str, symbol: str) -> Optional[Decimal]:
        """Distinguish a verified closed lot from missing ownership evidence."""
        async with self._pool.acquire() as connection:
            value = await connection.fetchval(
                f"SELECT total_base FROM {self.SCHEMA}.inventory_lots WHERE owner_id=$1 AND symbol=$2",
                owner_id,
                symbol,
            )
        return Decimal(value) if value is not None else None

    async def _wallet_sell_remaining(self, db, symbol, excluded_id=None):
        s = self.SCHEMA
        return await db.fetchval(f"""SELECT COALESCE(SUM(a.funding_reserved-a.funding_used),0)
            FROM {s}.wallet_sell_allocations a JOIN {s}.executor_intents i USING(executor_id)
            WHERE i.symbol=$1 AND i.status=ANY($2::text[])
              AND ($3::text IS NULL OR i.executor_id<>$3)""", symbol, list(ACTIVE_INTENT_STATES), excluded_id)

    async def _wallet_sell_inventory(self, db, symbol, executor_id=None):
        from stocks_runtime.adoption import wallet_evidence

        if symbol in LEGACY_EQUITY_LISTINGS:
            return None
        # Binance's signed SKHY fills (including settled sells) reconcile with
        # EQ_SKHYV. Use the current listing for all orders and reservations.
        legacy = LEGACY_WALLET_SYMBOL.get(symbol)
        try:
            free, total, observed = wallet_evidence(
                self.funding_snapshot, symbol, self.freshness_seconds, legacy_symbol=legacy)
        except (ValueError, KeyError, ArithmeticError):
            return None
        s = self.SCHEMA
        if legacy and await db.fetchval(f"""SELECT
                EXISTS(SELECT 1 FROM {s}.inventory_lots WHERE symbol=$1 AND total_base>0) OR
                EXISTS(SELECT 1 FROM {s}.executor_intents WHERE symbol=$1 AND status=ANY($2::text[])) OR
                EXISTS(SELECT 1 FROM {s}.managed_orders WHERE symbol=$1 AND
                    (status<>ALL($3::text[]) OR updated_at>=to_timestamp($4::double precision/1000)))""",
                legacy, list(ACTIVE_INTENT_STATES), list(TERMINAL_ORDER_STATES), observed):
            return None
        row = await db.fetchrow(f"""SELECT
                COALESCE(SUM(total_base),0) AS assigned,
                COALESCE(SUM(available_base) FILTER(WHERE owner_id='unassigned'),0) AS manual,
                (SELECT live_authorized AND NOT external_activity_latched FROM {s}.runtime_state WHERE singleton) AS ready,
                EXISTS(SELECT 1 FROM {s}.managed_orders WHERE symbol=$1 AND
                    (updated_at>=to_timestamp($2::double precision/1000) OR (side='SELL' AND status='PENDING'))) AS pending
            FROM {s}.inventory_lots WHERE symbol=$1""", symbol, observed)
        remaining = await self._wallet_sell_remaining(db, symbol, executor_id)
        if not row["ready"] or row["pending"] or total < row["assigned"] + remaining:
            return None
        if executor_id is not None:
            # Re-check the original split without swapping inventory sources as balances change.
            allocation = await db.fetchrow(f"""SELECT a.*, i.requested_base
                FROM {s}.wallet_sell_allocations a JOIN {s}.executor_intents i USING(executor_id)
                WHERE i.executor_id=$1 AND i.symbol=$2 AND i.status=ANY($3::text[])""",
                executor_id, symbol, list(ACTIVE_INTENT_STATES))
            if allocation is None or allocation["funding_used"]:
                return None
            managed = allocation["managed_reserved"]
            available = min(free - (row["assigned"] - row["manual"] - managed) - remaining,
                            total - (row["assigned"] - managed) - remaining, allocation["requested_base"])
        else:
            managed = row["manual"]
            # The wallet does not identify who owns a locked share. Retain all existing
            # claims in the free-balance check until a concrete order supplies that evidence.
            available = min(free - (row["assigned"] - managed) - remaining,
                            total - (row["assigned"] - managed) - remaining)
        return max(Decimal(0), available), managed, observed

    async def wallet_sell_capacity(self, symbol, *, executor_id=None):
        if self.SCHEMA != "binance_stocks":
            return None
        async with self._pool.acquire() as db:
            inventory = await self._wallet_sell_inventory(db, symbol, executor_id)
            return inventory[0] if inventory is not None else None

    async def executor_record(self, executor_id: str) -> Optional[Dict[str, Any]]:
        async with self._pool.acquire() as connection:
            intent = await connection.fetchrow(
                f"SELECT * FROM {self.SCHEMA}.executor_intents WHERE executor_id=$1",
                executor_id,
            )
            if not intent:
                return None
            orders = await connection.fetch(
                f"SELECT * FROM {self.SCHEMA}.managed_orders WHERE executor_id=$1 ORDER BY created_at",
                executor_id,
            )
        result = dict(intent)
        result["orders"] = [dict(row) for row in orders]
        return result

    async def executor_rows(self, active_only: bool = False) -> list[Dict[str, Any]]:
        where = "WHERE status = ANY($1::text[])" if active_only else ""
        async with self._pool.acquire() as connection:
            if active_only:
                rows = await connection.fetch(
                    f"SELECT * FROM {self.SCHEMA}.executor_intents {where} ORDER BY updated_at DESC",
                    list(ACTIVE_INTENT_STATES),
                )
            else:
                rows = await connection.fetch(
                    f"SELECT * FROM {self.SCHEMA}.executor_intents ORDER BY updated_at DESC LIMIT 200"
                )
        return [dict(row) for row in rows]

    async def reserve_intent(
        self,
        *,
        executor_id: str,
        executor_type: str,
        symbol: str,
        side: str,
        requested_base: Decimal,
        estimated_notional: Decimal,
        fee_reserve: Decimal = Decimal("0"),
        config: Dict[str, Any],
        source_owner: Optional[str] = None,
        schedule: Optional[Dict[str, Any]] = None,
        positions_mtm: Decimal = Decimal("0"),
        symbol_position_mtm: Decimal = Decimal("0"),
        max_symbol_limit: Optional[Decimal] = None,
        session_order: Optional[Dict[str, Any]] = None,
        _connection=None,
    ) -> Dict[str, Any]:
        side = side.upper()
        estimated_notional = Decimal(estimated_notional)
        fee_reserve = Decimal(fee_reserve)
        limits = await self.active_limits(_connection)
        if estimated_notional > limits.max_order_notional:
            raise LedgerLimitExceeded(
                f"order notional {estimated_notional} exceeds {limits.max_order_notional} USDC"
            )
        async with (self._pool.acquire() if _connection is None else nullcontext(_connection)) as connection:
            async with connection.transaction():
                await connection.execute("SELECT pg_advisory_xact_lock($1)", self.TX_LOCK_ID)
                existing = await connection.fetchrow(
                    f"SELECT * FROM {self.SCHEMA}.executor_intents WHERE executor_id=$1", executor_id
                )
                canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
                if existing:
                    existing_config = existing["config"]
                    if isinstance(existing_config, str):
                        existing_config = json.loads(existing_config)
                    if existing_config != json.loads(canonical):
                        raise LedgerConflict(f"executor id {executor_id} already exists with different config")
                    return dict(existing)
                state = await connection.fetchrow(
                    f"SELECT external_activity_latched FROM {self.SCHEMA}.runtime_state WHERE singleton=TRUE"
                )
                if side == "BUY" and bool(state["external_activity_latched"]):
                    raise LedgerLimitExceeded("external equity activity is latched; new BUY is blocked")
                pending_principal = Decimal(
                    await connection.fetchval(
                        f"""
                        SELECT COALESCE(SUM(GREATEST(0,i.estimated_notional-COALESCE(o.filled_quote,0))),0)
                        FROM {self.SCHEMA}.executor_intents i
                        LEFT JOIN (
                          SELECT executor_id,SUM(cumulative_quote) AS filled_quote
                          FROM {self.SCHEMA}.managed_orders WHERE side='BUY' GROUP BY executor_id
                        ) o ON o.executor_id=i.executor_id
                        WHERE i.side='BUY' AND i.status = ANY($1::text[])
                        """,
                        list(ACTIVE_INTENT_STATES),
                    )
                )
                pending_fees = Decimal(
                    await connection.fetchval(
                        f"""
                        SELECT COALESCE(SUM(GREATEST(0,i.fee_reserve-COALESCE(o.filled_fee,0))),0)
                        FROM {self.SCHEMA}.executor_intents i
                        LEFT JOIN (
                          SELECT executor_id,SUM(cumulative_fee) AS filled_fee
                          FROM {self.SCHEMA}.managed_orders WHERE side='BUY' GROUP BY executor_id
                        ) o ON o.executor_id=i.executor_id
                        WHERE i.side='BUY' AND i.status=ANY($1::text[])
                        """,
                        list(ACTIVE_INTENT_STATES),
                    ) or 0
                )
                symbol_pending = Decimal(
                    await connection.fetchval(
                        f"""
                        SELECT COALESCE(SUM(GREATEST(0,i.estimated_notional-COALESCE(o.filled_quote,0))),0)
                        FROM {self.SCHEMA}.executor_intents i
                        LEFT JOIN (
                          SELECT executor_id,SUM(cumulative_quote) AS filled_quote
                          FROM {self.SCHEMA}.managed_orders WHERE side='BUY' GROUP BY executor_id
                        ) o ON o.executor_id=i.executor_id
                        WHERE i.side='BUY' AND i.symbol=$1 AND i.status=ANY($2::text[])
                        """,
                        symbol, list(ACTIVE_INTENT_STATES),
                    ) or 0
                )
                if side == "BUY" and pending_principal + pending_fees + estimated_notional + fee_reserve > self._quote_available:
                    raise LedgerLimitExceeded("可用 USDC 不足以冻结本笔预算及费用")
                if side == "BUY" and Decimal(positions_mtm) + pending_principal + estimated_notional > limits.max_managed_exposure:
                    raise LedgerLimitExceeded(
                        f"managed exposure would exceed {limits.max_managed_exposure} USDC"
                    )
                effective_symbol_limit = min(
                    limits.max_symbol_exposure,
                    Decimal(max_symbol_limit) if max_symbol_limit is not None else limits.max_symbol_exposure,
                )
                if side == "BUY" and Decimal(symbol_position_mtm) + symbol_pending + estimated_notional > effective_symbol_limit:
                    raise LedgerLimitExceeded(
                        f"managed {symbol} exposure would exceed {effective_symbol_limit} USDC"
                    )
                if side == "BUY":
                    equity = self._fresh_account_equity()
                    if equity is None:
                        raise LedgerUnavailable("等待核实账户权益")
                    risk = Decimal(positions_mtm) + pending_principal + estimated_notional + pending_fees + fee_reserve
                    if risk > equity:
                        raise LedgerLimitExceeded("account equity is insufficient for principal and fee reserves")
                if side == "SELL":
                    owner = source_owner or "unassigned"
                    if owner.startswith(":round:") and (
                        not session_order or not config.get("round_id") or owner != session_round_owner(config["round_id"])
                    ):
                        raise LedgerConflict("策略专属库存只能由原轮退出")
                    wallet_sell = config.get("wallet_sell") is True
                    managed_reserved = Decimal(requested_base)
                    if wallet_sell:
                        if (self.SCHEMA != "binance_stocks" or owner != "unassigned"
                                or executor_type not in {"order_executor", "session_limit"} or config.get("round_id")
                                or not managed_reserved.is_finite() or managed_reserved <= 0):
                            raise LedgerConflict("普通钱包卖出与原始预留参数不符")
                        inventory = await self._wallet_sell_inventory(connection, symbol)
                        if inventory is None:
                            raise LedgerUnavailable("币安可卖股数待核实")
                        capacity, managed, observed = inventory
                        if capacity < requested_base:
                            raise LedgerLimitExceeded("实际可卖股数不足，策略持仓与挂单预留不可用于本次卖出")
                        managed_reserved = min(managed_reserved, managed)
                    else:
                        available = await connection.fetchval(
                            f"SELECT available_base FROM {self.SCHEMA}.inventory_lots WHERE owner_id=$1 AND symbol=$2",
                            owner, symbol,
                        )
                        if available is None or Decimal(available) < managed_reserved:
                            raise LedgerLimitExceeded(f"managed {symbol} inventory is insufficient for SELL")
                    if managed_reserved:
                        await connection.execute(
                            f"""
                            UPDATE {self.SCHEMA}.inventory_lots
                            SET available_base=available_base-$3, updated_at=now()
                            WHERE owner_id=$1 AND symbol=$2
                            """,
                            owner,
                            symbol,
                            managed_reserved,
                        )
                    source_owner = owner
                await connection.execute(
                    f"""
                    INSERT INTO {self.SCHEMA}.executor_intents
                    (executor_id, executor_type, symbol, side, requested_base, estimated_notional,
                     fee_reserve, source_owner, status, config)
                    VALUES($1,$2,$3,$4,$5,$6,$7,$8,'RESERVED',$9::jsonb)
                    """,
                    executor_id,
                    executor_type,
                    symbol,
                    side,
                    Decimal(requested_base),
                    estimated_notional,
                    fee_reserve,
                    source_owner,
                    canonical,
                )
                if side == "SELL" and wallet_sell:
                    await connection.execute(f"""INSERT INTO {self.SCHEMA}.wallet_sell_allocations
                        (executor_id,managed_reserved,funding_reserved,observed_at_ms) VALUES($1,$2,$3,$4)""",
                        executor_id, managed_reserved, Decimal(requested_base) - managed_reserved, observed)
                if session_order is not None:
                    await connection.execute(
                        f"""INSERT INTO {self.SCHEMA}.session_orders
                        (id,request,client_order_id,target_date,confirmed_at_ms,day_close_ms)
                        VALUES($1,$2::jsonb,$3,$4,$5,$6)""",
                        executor_id, canonical, session_order["client_order_id"],
                        session_order["target_date"], session_order["confirmed_at_ms"], session_order["day_close_ms"],
                    )
                if schedule is not None:
                    schedule_id = str(schedule["schedule_id"])
                    request_payload = json.dumps(
                        schedule.get("request_payload", {}), sort_keys=True,
                        separators=(",", ":"), default=str,
                    )
                    await connection.execute(
                        f"""
                        INSERT INTO {self.SCHEMA}.scheduled_executors
                          (schedule_id,executor_id,request_type,request_payload,executor_config,
                           target_session,amount_basis,quote_budget,frozen_price,requested_shares,
                           status,hard_expires_at,last_block_reason)
                        VALUES($1,$2,$3,$4::jsonb,$5::jsonb,$6,$7,$8,$9,$10,'QUEUED',$11,$12)
                        """,
                        schedule_id,
                        executor_id,
                        str(schedule["request_type"]),
                        request_payload,
                        canonical,
                        str(schedule["target_session"]),
                        str(schedule["amount_basis"]),
                        Decimal(str(schedule["quote_budget"])) if schedule.get("quote_budget") is not None else None,
                        Decimal(str(schedule["frozen_price"])) if schedule.get("frozen_price") is not None else None,
                        Decimal(requested_base),
                        schedule["hard_expires_at"],
                        str(schedule.get("last_block_reason") or "waiting_for_eligible_session"),
                    )
                    await connection.execute(
                        f"UPDATE {self.SCHEMA}.executor_intents SET status='QUEUED',updated_at=now() "
                        "WHERE executor_id=$1",
                        executor_id,
                    )
        return {
            "executor_id": executor_id,
            "status": "QUEUED" if schedule is not None else "RESERVED",
            **({"schedule_id": str(schedule["schedule_id"])} if schedule is not None else {}),
        }

    async def reserve_round_buy_orders(self, reservations, persist):
        """Reserve every new child and the round manifest before any exchange submission."""
        async with self._pool.acquire() as db, db.transaction():
            await db.execute("SELECT pg_advisory_xact_lock($1)", self.TX_LOCK_ID)
            for reservation in reservations:
                if (reservation["side"] != "BUY" or reservation["executor_type"] != "session_limit"
                        or not reservation["config"].get("round_id") or not reservation.get("session_order")):
                    raise LedgerConflict("批量预留仅用于单轮策略买入子单")
                await self.reserve_intent(**reservation, _connection=db)
                if not await db.fetchval(f"SELECT EXISTS (SELECT 1 FROM {self.SCHEMA}.session_orders WHERE id=$1)",
                                         reservation["executor_id"]):
                    raise LedgerConflict("策略子单编号已被其他执行器使用")
            await persist(db)

    async def set_live_authorized(self, authorized: bool) -> None:
        async with self._pool.acquire() as connection:
            await connection.execute(
                f"UPDATE {self.SCHEMA}.runtime_state SET live_authorized=$1, updated_at=now() "
                "WHERE singleton=TRUE",
                bool(authorized),
            )

    async def save_market_state(
        self, *, phase: str, source: str, event_at: datetime, valid_until: datetime,
        trading_date: Optional[str], conflict: bool = False,
    ) -> None:
        async with self._pool.acquire() as connection:
            await connection.execute(
                f"""
                UPDATE {self.SCHEMA}.runtime_state SET market_phase=$1,market_phase_source=$2,
                  market_event_at=$3,market_valid_until=$4,market_trading_date=$5,
                  market_state_conflict=$6,updated_at=now() WHERE singleton=TRUE
                """,
                phase, source, event_at, valid_until, trading_date, bool(conflict),
            )

    async def load_market_state(self) -> Optional[Dict[str, Any]]:
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                f"SELECT market_phase,market_phase_source,market_event_at,market_valid_until,"
                f"market_trading_date,market_state_conflict FROM {self.SCHEMA}.runtime_state "
                "WHERE singleton=TRUE"
            )
        if not row or not row["market_phase"]:
            return None
        return dict(row)

    async def set_trading_date(self, trading_date: str, current_pnl: Decimal) -> None:
        """Reset only the daily loss baseline when Binance tradingDate changes."""
        async with self._pool.acquire() as connection:
            async with connection.transaction():
                await connection.execute("SELECT pg_advisory_xact_lock($1)", self.TX_LOCK_ID)
                previous = await connection.fetchval(
                    f"SELECT trading_date FROM {self.SCHEMA}.runtime_state WHERE singleton=TRUE FOR UPDATE"
                )
                if previous != trading_date:
                    await connection.execute(
                        f"UPDATE {self.SCHEMA}.runtime_state SET trading_date=$1, "
                        "session_start_pnl=$2, updated_at=now() WHERE singleton=TRUE",
                        trading_date,
                        Decimal(current_pnl),
                    )

    async def daily_pnl(self, current_pnl: Decimal) -> Decimal:
        async with self._pool.acquire() as connection:
            baseline = await connection.fetchval(
                f"SELECT session_start_pnl FROM {self.SCHEMA}.runtime_state WHERE singleton=TRUE"
            )
        return Decimal(current_pnl) - Decimal(baseline or 0)

    async def realized_pnl(self) -> Decimal:
        async with self._pool.acquire() as connection:
            value = await connection.fetchval(
                f"SELECT COALESCE(SUM(realized_pnl_quote), 0) FROM {self.SCHEMA}.inventory_lots"
            )
        return Decimal(value or 0)

    @staticmethod
    def _require_mark_price(prices: Dict[str, Decimal], symbol: str) -> Decimal:
        raw = prices.get(symbol)
        if raw is None:
            raw = prices.get(account_quote_symbol(symbol))
        try:
            mark = Decimal(raw)
        except (TypeError, InvalidOperation, ValueError) as exc:
            raise LedgerUnavailable(f"missing fresh mark price for held {symbol}") from exc
        if not mark.is_finite() or mark <= 0:
            raise LedgerUnavailable(f"missing fresh mark price for held {symbol}")
        return mark

    async def managed_pnl(self, prices: Dict[str, Decimal]) -> Decimal:
        """Realized + unrealized managed PnL after all USDC fees."""
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                f"SELECT symbol,total_base,cost_quote,realized_pnl_quote,fees_quote "
                f"FROM {self.SCHEMA}.inventory_lots"
            )
        pnl = Decimal("0")
        for row in rows:
            total_base = Decimal(row["total_base"])
            pnl += Decimal(row["realized_pnl_quote"])
            if total_base > 0:
                mark = self._require_mark_price(prices, str(row["symbol"]))
                pnl += total_base * mark - Decimal(row["cost_quote"])
            else:
                pnl -= Decimal(row["cost_quote"])
            pnl -= Decimal(row["fees_quote"])
        return pnl

    async def managed_exposure(
        self, prices: Dict[str, Decimal], exclude_executor_id: Optional[str] = None
    ) -> Decimal:
        """Managed MTM plus unfilled BUY reservations; external positions are excluded."""
        async with self._pool.acquire() as connection:
            lots = await connection.fetch(
                f"SELECT symbol, SUM(total_base) AS total FROM {self.SCHEMA}.inventory_lots "
                "GROUP BY symbol HAVING SUM(total_base) > 0"
            )
            pending = await connection.fetchval(
                f"""
                SELECT COALESCE(SUM(
                  GREATEST(0, i.estimated_notional - COALESCE(o.filled_quote, 0))
                ), 0)
                FROM {self.SCHEMA}.executor_intents i
                LEFT JOIN (
                  SELECT executor_id, SUM(cumulative_quote) AS filled_quote
                  FROM {self.SCHEMA}.managed_orders WHERE side='BUY' GROUP BY executor_id
                ) o ON o.executor_id=i.executor_id
                WHERE i.side='BUY' AND i.status = ANY($1::text[])
                  AND ($2::text IS NULL OR i.executor_id<>$2)
                """,
                list(ACTIVE_INTENT_STATES),
                exclude_executor_id,
            )
        mtm = sum(
            (Decimal(row["total"]) * self._require_mark_price(prices, str(row["symbol"])) for row in lots),
            Decimal("0"),
        )
        return mtm + Decimal(pending or 0)

    async def capital_usage(
        self, prices: Dict[str, Decimal], exclude_executor_id: Optional[str] = None, *, value_positions: bool = True,
    ) -> Dict[str, Any]:
        """Return principal/MTM and fees separately for limits and funding checks."""
        async with self._pool.acquire() as connection:
            lots = await connection.fetch(
                f"SELECT symbol,SUM(total_base) AS total FROM {self.SCHEMA}.inventory_lots "
                "GROUP BY symbol HAVING SUM(total_base)>0"
            ) if value_positions else ()
            pending = await connection.fetch(
                f"""
                SELECT i.symbol,
                       COALESCE(SUM(GREATEST(0,i.estimated_notional-COALESCE(o.filled_quote,0))),0) AS principal,
                       COALESCE(SUM(GREATEST(0,i.fee_reserve-COALESCE(o.filled_fee,0))),0) AS fees
                FROM {self.SCHEMA}.executor_intents i
                LEFT JOIN (
                  SELECT executor_id,SUM(cumulative_quote) AS filled_quote,SUM(cumulative_fee) AS filled_fee
                  FROM {self.SCHEMA}.managed_orders WHERE side='BUY' GROUP BY executor_id
                ) o ON o.executor_id=i.executor_id
                WHERE i.side='BUY' AND i.status=ANY($1::text[])
                  AND ($2::text IS NULL OR i.executor_id<>$2)
                GROUP BY i.symbol
                """,
                list(ACTIVE_INTENT_STATES), exclude_executor_id,
            )
        by_symbol: Dict[str, Decimal] = {}
        positions_by_symbol: Dict[str, Decimal] = {}
        positions = Decimal("0")
        for row in lots:
            symbol = str(row["symbol"])
            value = Decimal(row["total"]) * self._require_mark_price(prices, symbol)
            positions += value
            by_symbol[symbol] = by_symbol.get(symbol, Decimal("0")) + value
            positions_by_symbol[symbol] = value
        pending_principal = Decimal("0")
        fee_reserve = Decimal("0")
        for row in pending:
            symbol = str(row["symbol"])
            principal = Decimal(row["principal"] or 0)
            pending_principal += principal
            fee_reserve += Decimal(row["fees"] or 0)
            by_symbol[symbol] = by_symbol.get(symbol, Decimal("0")) + principal
        return {
            "positions_mtm": positions if value_positions else None,
            "pending_buy_principal": pending_principal,
            "fee_reserve": fee_reserve,
            "principal_and_mtm": positions + pending_principal if value_positions else None,
            "by_symbol": by_symbol,
            "positions_by_symbol": positions_by_symbol,
            "quote_total": self._fresh_account_equity(),
            "quote_available": self._quote_available,
        }

    async def release_intent(self, executor_id: str, status: str) -> None:
        """Release unfilled SELL reservation exactly once when an executor terminates."""
        async with self._pool.acquire() as connection:
            async with connection.transaction():
                await connection.execute("SELECT pg_advisory_xact_lock($1)", self.TX_LOCK_ID)
                intent = await connection.fetchrow(
                    f"SELECT * FROM {self.SCHEMA}.executor_intents WHERE executor_id=$1 FOR UPDATE",
                    executor_id,
                )
                if intent is None or intent["status"] not in ACTIVE_INTENT_STATES:
                    return
                if self.SCHEMA == "binance_stocks":
                    pending = await connection.fetchval(f"""SELECT EXISTS(SELECT 1 FROM {self.SCHEMA}.managed_orders
                      WHERE executor_id=$1 AND status<>ALL($2::text[]))""", executor_id, list(TERMINAL_ORDER_STATES))
                    if pending:
                        await connection.execute(f"""UPDATE {self.SCHEMA}.executor_intents
                          SET release_requested=$2,status='CLOSING',updated_at=now() WHERE executor_id=$1""",
                          executor_id, status)
                        return
                await self._finish_intent(connection, intent, status)

    async def finish_session_order(self, key, status, reason=None):
        """Release the remainder and publish the terminal DAY state in the same transaction."""
        async with self._pool.acquire() as db, db.transaction():
            await db.execute("SELECT pg_advisory_xact_lock($1)", self.TX_LOCK_ID)
            await self._finish_session_order(db, key, status, reason)

    async def _finish_session_order(self, db, key, status, reason=None):
        row = await db.fetchrow(f"""SELECT s.client_order_id,s.state,o.status AS venue_status,
            o.exchange_order_id,o.dispatch_started FROM {self.SCHEMA}.session_orders s
            LEFT JOIN {self.SCHEMA}.managed_orders o USING(client_order_id) WHERE s.id=$1 FOR UPDATE OF s""", key)
        if row is None or row["state"] in TERMINAL_ORDER_STATES:
            return
        locally_rejected = status == "REJECTED" and row["dispatch_started"] is False
        if row["venue_status"] is not None and (
            row["venue_status"] != status or (not row["exchange_order_id"] and not locally_rejected)
        ):
            raise LedgerConflict("订单已登记，必须先核实交易所终态")
        if status not in {"CANCELED", "REJECTED", "FILLED", "EXPIRED"}:
            raise LedgerConflict("未知终态")
        if row["venue_status"] is None and status == "FILLED":
            raise LedgerConflict("没有可核对的成交")
        intent = await db.fetchrow(f"SELECT * FROM {self.SCHEMA}.executor_intents WHERE executor_id=$1 FOR UPDATE", key)
        if not intent or intent["executor_type"] != "session_limit":
            raise LedgerConflict("缺少原订单预留")
        if intent["status"] in ACTIVE_INTENT_STATES:
            await self._finish_intent(db, intent, status)
        await db.execute(f"UPDATE {self.SCHEMA}.session_orders SET state=$2,reason=$3,updated_at=now() WHERE id=$1",
                         key, status, reason)

    async def restore_unsent_session_order(self, key, cid, proof):
        """Undo only the provisional registration of a managed DAY order proven never dispatched."""
        from hummingbot.connector.exchange.binance_stocks.binance_stocks_order_context import SessionPreDispatchBlocked

        if self.SCHEMA != "binance_stocks" or not isinstance(proof, SessionPreDispatchBlocked) or proof.client_order_id != cid:
            return False
        s = self.SCHEMA
        async with self._pool.acquire() as db, db.transaction():
            await db.execute("SELECT pg_advisory_xact_lock($1)", self.TX_LOCK_ID)
            row = await db.fetchrow(f"""SELECT i.source_owner, s.request FROM {s}.session_orders s
                JOIN {s}.executor_intents i ON i.executor_id=s.id
                JOIN {s}.managed_orders o ON o.executor_id=i.executor_id AND o.client_order_id=s.client_order_id
                WHERE s.id=$1 AND s.client_order_id=$2 AND s.state='SUBMITTING'
                AND NOT s.cancel_requested AND NOT s.cancel_sent AND s.locked_price>0 AND s.quantity>0
                AND i.executor_type='session_limit' AND i.status='RUNNING' AND i.release_requested IS NULL
                AND i.config=s.request AND s.request->>'id'=s.id
                AND i.symbol=s.request->>'symbol' AND i.side=s.request->>'side'
                AND o.symbol=i.symbol AND o.side=i.side AND o.order_type='LIMIT'
                AND o.requested_base=i.requested_base AND o.requested_base=s.quantity
                AND o.status='PENDING' AND o.exchange_order_id IS NULL
                AND o.cumulative_base=0 AND o.cumulative_quote=0 AND o.cumulative_fee=0
                AND o.first_fill_at IS NULL AND o.position_role IS NULL AND NOT o.sell_lot_reserved
                AND NOT EXISTS (SELECT 1 FROM {s}.managed_orders other WHERE other.executor_id=i.executor_id
                                AND other.client_order_id<>o.client_order_id)
                FOR UPDATE OF s,i,o""", key, cid)
            if not row:
                return False
            req = _decode_jsonb_fields(row, "request")["request"]
            expected_owner = None
            if req["side"] == "SELL":
                expected_owner = session_round_owner(req["round_id"]) if req.get("round_id") else req["source_owner"]
            if row["source_owner"] != expected_owner:
                return False
            # A session SELL reserved its lot on confirmation. Registration only
            # verified that allocation; the reservation remains held for this CID.
            await db.execute(f"DELETE FROM {s}.managed_orders WHERE client_order_id=$1 AND executor_id=$2", cid, key)
            await db.execute(f"UPDATE {s}.executor_intents SET status='RESERVED',updated_at=now() WHERE executor_id=$1", key)
            await db.execute(f"UPDATE {s}.session_orders SET state='LOCKED',reason=$2,updated_at=now() WHERE id=$1",
                             key, str(proof))
            await db.execute(f"""INSERT INTO {s}.audit_events AS a(event_id,event_type,severity,payload)
                VALUES($1,'SESSION_DISPATCH_BLOCKED','INFO',
                    jsonb_build_object('executor_id',$2::text,'client_order_id',$3::text,'reason',$4::text,'count',1))
                ON CONFLICT(event_id) DO UPDATE SET payload=EXCLUDED.payload ||
                    jsonb_build_object('count',(a.payload->>'count')::bigint+1)""",
                "session-dispatch-blocked:" + cid, key, cid, str(proof))
            return True

    async def _finish_intent(self, connection, intent, status):
        executor_id = intent["executor_id"]
        if intent["side"] == "SELL":
            filled = await connection.fetchval(
                f"SELECT COALESCE(SUM(cumulative_base), 0) FROM {self.SCHEMA}.managed_orders "
                "WHERE executor_id=$1 AND side='SELL'", executor_id)
            reserved = intent["requested_base"]
            if _decode_jsonb_fields(intent, "config")["config"].get("wallet_sell") is True:
                reserved = await connection.fetchval(f"""SELECT managed_reserved
                    FROM {self.SCHEMA}.wallet_sell_allocations WHERE executor_id=$1""", executor_id)
                if reserved is None:
                    raise LedgerConflict("Missing original wallet sell allocation")
            unfilled = max(Decimal("0"), reserved - filled)
            if unfilled:
                await connection.execute(
                    f"UPDATE {self.SCHEMA}.inventory_lots SET available_base=available_base+$3, "
                    "updated_at=now() WHERE owner_id=$1 AND symbol=$2",
                    intent["source_owner"] or "unassigned", intent["symbol"], unfilled)
        await connection.execute(
            f"UPDATE {self.SCHEMA}.executor_intents SET status=$2, updated_at=now() WHERE executor_id=$1",
            executor_id, status)
        if self.SCHEMA == "binance_stocks" and intent["executor_type"] == "position_executor":
            from stocks_runtime.adoption import mark_finished
            await mark_finished(connection, self.SCHEMA, executor_id, status)

    async def scheduled_record(self, schedule_id: str) -> Optional[Dict[str, Any]]:
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                f"SELECT * FROM {self.SCHEMA}.scheduled_executors WHERE schedule_id=$1",
                schedule_id,
            )
        return _decode_jsonb_fields(row, "request_payload", "executor_config")

    async def scheduled_by_executor(self, executor_id: str) -> Optional[Dict[str, Any]]:
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                f"SELECT * FROM {self.SCHEMA}.scheduled_executors WHERE executor_id=$1",
                executor_id,
            )
        return _decode_jsonb_fields(row, "request_payload", "executor_config")

    async def scheduled_rows(
        self, *, active_only: bool = True, updated_after: Optional[datetime] = None, limit: int = 200
    ) -> list[Dict[str, Any]]:
        statuses = list(SCHEDULED_INTENT_STATES)
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                f"""
                SELECT * FROM {self.SCHEMA}.scheduled_executors
                WHERE ($1::boolean=FALSE OR status=ANY($2::text[]))
                  AND ($3::timestamptz IS NULL OR updated_at>$3)
                ORDER BY updated_at DESC LIMIT $4
                """,
                active_only,
                statuses,
                updated_after,
                int(limit),
            )
        return [
            _decode_jsonb_fields(row, "request_payload", "executor_config")
            for row in rows
        ]

    async def due_scheduled_rows(self, limit: int = 50) -> list[Dict[str, Any]]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                f"""
                SELECT * FROM {self.SCHEMA}.scheduled_executors
                WHERE status=ANY($1::text[]) AND next_attempt_at<=now()
                ORDER BY created_at LIMIT $2 FOR UPDATE SKIP LOCKED
                """,
                list(SCHEDULED_INTENT_STATES),
                int(limit),
            )
        return [
            _decode_jsonb_fields(row, "request_payload", "executor_config")
            for row in rows
        ]

    async def transition_schedule(
        self,
        schedule_id: str,
        status: str,
        *,
        expected: Optional[set[str]] = None,
        reason: Optional[str] = None,
        target_trading_date: Optional[str] = None,
        next_attempt_seconds: float = 0,
        executor_config: Optional[Dict[str, Any]] = None,
        requested_shares: Optional[Decimal] = None,
        estimated_notional: Optional[Decimal] = None,
        resulting_executor_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        intent_status = "RUNNING" if status == "ACTIVE" else status
        async with self._pool.acquire() as connection:
            async with connection.transaction():
                await connection.execute("SELECT pg_advisory_xact_lock($1)", self.TX_LOCK_ID)
                row = await connection.fetchrow(
                    f"SELECT * FROM {self.SCHEMA}.scheduled_executors WHERE schedule_id=$1 FOR UPDATE",
                    schedule_id,
                )
                if row is None or (expected is not None and str(row["status"]) not in expected):
                    return None
                # Closed-market and transient-preflight retries are scheduling
                # heartbeats, not lifecycle transitions. Keep polling due time
                # (and the preflight backoff counter) current without creating
                # a new externally observable version every few seconds.
                same_wait_state = (
                    status in {"WAITING_SESSION", "WAITING_PREFLIGHT"}
                    and str(row["status"]) == status
                    and (reason is None or str(row["last_block_reason"] or "") == str(reason))
                    and (
                        target_trading_date is None
                        or str(row["target_trading_date"] or "") == str(target_trading_date)
                    )
                    and executor_config is None
                    and requested_shares is None
                    and estimated_notional is None
                    and resulting_executor_id is None
                )
                if same_wait_state:
                    await connection.execute(
                        f"""
                        UPDATE {self.SCHEMA}.scheduled_executors SET
                          next_attempt_at=now()+($2::double precision*interval '1 second'),
                          attempt_count=attempt_count+CASE WHEN $3='WAITING_PREFLIGHT' THEN 1 ELSE 0 END
                        WHERE schedule_id=$1
                        """,
                        schedule_id, float(next_attempt_seconds), status,
                    )
                    return _decode_jsonb_fields(
                        await connection.fetchrow(
                            f"SELECT * FROM {self.SCHEMA}.scheduled_executors WHERE schedule_id=$1", schedule_id
                        ),
                        "request_payload",
                        "executor_config",
                    )
                terminal = status in {"CANCELED", "EXPIRED", "REJECTED", "FAILED"}
                activated = status == "ACTIVE"
                config_json = None
                if executor_config is not None:
                    config_json = json.dumps(executor_config, sort_keys=True, separators=(",", ":"), default=str)
                await connection.execute(
                    f"""
                    UPDATE {self.SCHEMA}.scheduled_executors SET
                      status=$2,last_block_reason=COALESCE($3,last_block_reason),
                      target_trading_date=COALESCE($4,target_trading_date),
                      next_attempt_at=now()+($5::double precision*interval '1 second'),
                      attempt_count=attempt_count+CASE WHEN $2 IN ('WAITING_PREFLIGHT','FAILED') THEN 1 ELSE 0 END,
                      executor_config=COALESCE($6::jsonb,executor_config),
                      requested_shares=COALESCE($7,requested_shares),
                      resulting_executor_id=COALESCE($8,resulting_executor_id),
                      activated_at=CASE WHEN $9 THEN now() ELSE activated_at END,
                      terminal_at=CASE WHEN $10 THEN now() ELSE terminal_at END,
                      version=version+1,updated_at=now()
                    WHERE schedule_id=$1
                    """,
                    schedule_id, status, reason, target_trading_date, float(next_attempt_seconds),
                    config_json, requested_shares, resulting_executor_id, activated, terminal,
                )
                await connection.execute(
                    f"""
                    UPDATE {self.SCHEMA}.executor_intents SET
                      status=CASE WHEN release_requested IS NULL AND status=ANY($6::text[])
                                  THEN $2 ELSE status END,
                      config=COALESCE($3::jsonb,config),
                      requested_base=COALESCE($4,requested_base),
                      estimated_notional=COALESCE($5,estimated_notional),updated_at=now()
                    WHERE executor_id=$1
                    """,
                    row["executor_id"], intent_status, config_json, requested_shares, estimated_notional,
                    list(ACTIVE_INTENT_STATES),
                )
                return _decode_jsonb_fields(
                    await connection.fetchrow(
                        f"SELECT * FROM {self.SCHEMA}.scheduled_executors WHERE schedule_id=$1", schedule_id
                    ),
                    "request_payload",
                    "executor_config",
                )

    async def terminalize_schedule(self, schedule_id: str, status: str, reason: str) -> Optional[Dict[str, Any]]:
        async with self._pool.acquire() as connection:
            async with connection.transaction():
                await connection.execute("SELECT pg_advisory_xact_lock($1)", self.TX_LOCK_ID)
                row = await connection.fetchrow(
                    f"SELECT * FROM {self.SCHEMA}.scheduled_executors WHERE schedule_id=$1 FOR UPDATE",
                    schedule_id,
                )
                if row is None:
                    return None
                if str(row["status"]) in {"CANCELED", "EXPIRED", "REJECTED", "FAILED", "ACTIVE"}:
                    return _decode_jsonb_fields(row, "request_payload", "executor_config")
                executor_id = str(row["executor_id"])
                intent = await connection.fetchrow(
                    f"SELECT * FROM {self.SCHEMA}.executor_intents WHERE executor_id=$1 FOR UPDATE",
                    executor_id,
                )
                if self.SCHEMA == "binance_stocks" and await connection.fetchval(
                    f"""SELECT EXISTS(SELECT 1 FROM {self.SCHEMA}.managed_orders WHERE executor_id=$1)""",
                    executor_id,
                ):
                    # Registration and terminalization share this lock. If a
                    # child won the race, only its executor can cancel it.
                    return dict(_decode_jsonb_fields(row, "request_payload", "executor_config"), executor_active=True)
                if intent is not None and intent["status"] in ACTIVE_INTENT_STATES:
                    await self._finish_intent(connection, intent, status)
                await connection.execute(
                    f"""
                    UPDATE {self.SCHEMA}.scheduled_executors SET
                      status=$2,last_block_reason=COALESCE($3,last_block_reason),
                      terminal_at=now(),version=version+1,updated_at=now()
                    WHERE schedule_id=$1
                    """,
                    schedule_id, status, reason,
                )
                return _decode_jsonb_fields(
                    await connection.fetchrow(
                        f"SELECT * FROM {self.SCHEMA}.scheduled_executors WHERE schedule_id=$1", schedule_id
                    ),
                    "request_payload",
                    "executor_config",
                )

    async def is_managed_order(self, client_order_id: str) -> bool:
        async with self._pool.acquire() as connection:
            return bool(await connection.fetchval(
                f"SELECT EXISTS(SELECT 1 FROM {self.SCHEMA}.managed_orders WHERE client_order_id=$1)",
                client_order_id,
            ))

    async def managed_order_ids(self) -> set[str]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(f"SELECT client_order_id FROM {self.SCHEMA}.managed_orders")
        return {str(row["client_order_id"]) for row in rows}

    async def managed_position_rows(self) -> list[Dict[str, Any]]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                f"SELECT * FROM {self.SCHEMA}.inventory_lots WHERE total_base > 0 ORDER BY symbol, owner_id"
            )
        return [dict(row) for row in rows]

    async def market_buy_principal_cap(self, executor_id: str) -> Optional[Decimal]:
        intent = await self.executor_record(executor_id)
        if not intent:
            return None
        config = intent["config"]
        if isinstance(config, str):
            config = json.loads(config)
        if not config.get("market_total_budget"):
            return None
        return Decimal(intent["estimated_notional"])

    async def register_order(
        self,
        *,
        client_order_id: str,
        executor_id: Optional[str],
        symbol: str,
        side: str,
        requested_base: Decimal,
        order_type: str,
        quote_notional: Optional[Decimal] = None,
        track_dispatch: bool = False,
    ) -> None:
        if not client_order_id.startswith(self.order_prefix):
            raise LedgerConflict("connector generated an order outside the dedicated Stocks namespace")
        if not executor_id:
            raise LedgerConflict("Stocks order has no ExecutorService ownership context")
        side = side.upper()
        async with self._pool.acquire() as connection, connection.transaction():
            await connection.execute("SELECT pg_advisory_xact_lock($1)", self.TX_LOCK_ID)
            existing = await connection.fetchrow(
                f"SELECT * FROM {self.SCHEMA}.managed_orders WHERE client_order_id=$1", client_order_id)
            if existing and self.SCHEMA == "binance_stocks":
                # Never send an order a second time after local registration:
                # ambiguous submissions are resolved by signed order detail.
                raise LedgerConflict("Stock client order ID already registered; reconcile its exchange status")
            if self.SCHEMA == "binance_stocks":
                intent = await connection.fetchrow(
                    f"SELECT * FROM {self.SCHEMA}.executor_intents WHERE executor_id=$1", executor_id)
                if (not intent or intent["symbol"] != symbol or intent["status"] not in ACTIVE_INTENT_STATES
                        or intent["release_requested"] is not None):
                    raise LedgerConflict("Stock order has no active matching intent")
                if intent["executor_type"] == "session_limit" and intent["status"] != "RESERVED":
                    raise LedgerConflict("24H 订单的原始预留状态不符")
                if side == "BUY" and intent["side"] != "BUY":
                    raise LedgerConflict("This executor does not own a BUY intent")
                if side == "BUY" and order_type == "MARKET":
                    config = intent["config"]
                    if isinstance(config, str):
                        config = json.loads(config)
                    if config.get("market_total_budget"):
                        snapshot = self.funding_snapshot
                        if (not snapshot or time.time() * 1000 - snapshot["observed_at_ms"] > self.freshness_seconds * 1000
                                or snapshot["usdc_available"] is None
                                or Decimal(snapshot["usdc_available"]) < Decimal(config["market_total_budget"])):
                            raise LedgerLimitExceeded("最新资金钱包无法覆盖原市价预算")
                        if quote_notional is None or not 0 < quote_notional <= intent["estimated_notional"]:
                            raise LedgerLimitExceeded("市价买单超过已确认的本金预算")
                if side == "SELL":
                    if intent["side"] == "BUY" and intent["executor_type"] != "position_executor":
                        raise LedgerConflict("A BUY-only order executor may not submit a SELL")
                    await self._reserve_live_sell(connection, intent, symbol, Decimal(requested_base))
            await connection.execute(
                f"""
                INSERT INTO {self.SCHEMA}.managed_orders
                (client_order_id, executor_id, symbol, side, order_type, requested_base, dispatch_started)
                VALUES($1,$2,$3,$4,$5,$6,$7)
                ON CONFLICT(client_order_id) DO UPDATE SET updated_at=now()
                """,
                client_order_id,
                executor_id,
                symbol,
                side.upper(),
                order_type,
                Decimal(requested_base),
                False if track_dispatch else None,
            )
            if self.SCHEMA == "binance_stocks" and side == "SELL" and not intent["source_owner"]:
                await connection.execute(
                    f"UPDATE {self.SCHEMA}.managed_orders SET sell_lot_reserved=TRUE WHERE client_order_id=$1",
                    client_order_id)
            if self.SCHEMA == "binance_stocks" and intent["executor_type"] == "position_executor":
                from hummingbot.connector.exchange.binance_stocks.binance_stocks_order_context import position_order_context
                origin = position_order_context.get()
                if not origin or origin[0] != executor_id:
                    raise LedgerConflict("Position order has no matching recoverable executor context")
                _, role, state = origin
                await connection.execute(
                    f"UPDATE {self.SCHEMA}.managed_orders SET position_role=$2 WHERE client_order_id=$1",
                    client_order_id, role)
                await connection.execute(f"""INSERT INTO {self.SCHEMA}.live_position_checkpoints(executor_id,state,phase)
                  VALUES($1,$2::jsonb,'ACTIVE') ON CONFLICT(executor_id) DO UPDATE
                  SET state=excluded.state,phase='ACTIVE',updated_at=now()""",
                  executor_id, json.dumps({**state, role: client_order_id}, default=str))
            await connection.execute(
                f"UPDATE {self.SCHEMA}.executor_intents SET status='RUNNING', updated_at=now() WHERE executor_id=$1",
                executor_id,
            )

    async def _reserve_live_sell(self, connection, intent, symbol, quantity):
        from stocks_runtime.adoption import wallet_evidence

        s = self.SCHEMA
        if _decode_jsonb_fields(intent, "config")["config"].get("wallet_sell") is True:
            existing = await connection.fetchval(f"""SELECT EXISTS(SELECT 1 FROM {s}.managed_orders
                WHERE executor_id=$1)""", intent["executor_id"])
            if existing:
                raise LedgerConflict("Wallet sell already registered; reconcile its exchange status")
            inventory = await self._wallet_sell_inventory(connection, symbol, intent["executor_id"])
            if inventory is None:
                raise LedgerUnavailable("币安可卖股数待核实")
            if quantity != intent["requested_base"] or quantity <= 0 or quantity > inventory[0]:
                raise LedgerLimitExceeded("实际可卖股数不足或与已确认股数不符")
            return
        free, total, observed = wallet_evidence(self.funding_snapshot, symbol, self.freshness_seconds)
        if not quantity.is_finite() or quantity <= 0 or free < quantity:
            raise LedgerLimitExceeded("Funding Wallet currently available shares are insufficient for SELL")
        assigned = await connection.fetchval(
            f"SELECT COALESCE(SUM(total_base),0) FROM {s}.inventory_lots WHERE symbol=$1", symbol)
        if total < assigned:
            raise LedgerConflict("Observed shares are below managed stock ownership; reconcile this symbol")
        if await connection.fetchval(f"""SELECT EXISTS(SELECT 1 FROM {s}.managed_orders
                WHERE symbol=$1 AND side='SELL' AND
                  (status='PENDING' OR updated_at>=to_timestamp($2::double precision/1000)))""", symbol, observed):
            raise LedgerConflict("Previous stock order has not been reconciled with a newer wallet balance")
        owner = intent["source_owner"] or intent["executor_id"]
        lot = await connection.fetchrow(
            f"SELECT available_base,total_base FROM {s}.inventory_lots WHERE owner_id=$1 AND symbol=$2 FOR UPDATE",
            owner, symbol)
        if not lot or quantity > lot["total_base"]:
            raise LedgerLimitExceeded("SELL exceeds the assigned stock lot")
        if intent["source_owner"]:
            used = await connection.fetchval(f"""SELECT COALESCE(SUM(CASE WHEN status=ANY($2::text[])
              THEN cumulative_base ELSE requested_base END),0) FROM {s}.managed_orders
              WHERE executor_id=$1 AND side='SELL'""", intent["executor_id"], list(TERMINAL_ORDER_STATES))
            if used + quantity > intent["requested_base"]:
                raise LedgerLimitExceeded("SELL exceeds this order's reserved stock allocation")
        else:
            if quantity > lot["available_base"]:
                raise LedgerLimitExceeded("Stock lot is already reserved for another exit")
            await connection.execute(f"""UPDATE {s}.inventory_lots SET available_base=available_base-$3,
              updated_at=now() WHERE owner_id=$1 AND symbol=$2""", owner, symbol, quantity)

    async def live_exit_capacity(self, owner, symbol):
        """Prevent asynchronous protection from repeatedly submitting a known blocked exit."""
        from stocks_runtime.adoption import wallet_evidence

        try:
            free, total, observed = wallet_evidence(self.funding_snapshot, symbol, self.freshness_seconds)
        except ValueError:
            return Decimal(0)
        async with self._pool.acquire() as connection:
            s = self.SCHEMA
            row = await connection.fetchrow(f"""SELECT COALESCE(SUM(total_base),0) AS assigned,
              COALESCE(SUM(available_base) FILTER(WHERE owner_id=$1),0) AS owned_available,
              EXISTS(SELECT 1 FROM {s}.managed_orders WHERE symbol=$2 AND side='SELL' AND
                (status='PENDING' OR updated_at>=to_timestamp($3::double precision/1000))) AS pending
              FROM {s}.inventory_lots WHERE symbol=$2""", owner, symbol, observed)
            return min(free, row["owned_available"]) if total >= row["assigned"] and not row["pending"] else Decimal(0)

    async def mark_order_dispatch_started(self, client_order_id: str) -> None:
        """Claim the registered client ID before any economic request can leave the connector."""
        async with self._pool.acquire() as connection:
            updated = await connection.execute(f"""
                UPDATE {self.SCHEMA}.managed_orders SET dispatch_started=TRUE,updated_at=now()
                WHERE client_order_id=$1 AND dispatch_started IS FALSE AND status='PENDING'
                  AND exchange_order_id IS NULL
            """, client_order_id)
        if updated != "UPDATE 1":
            raise LedgerConflict("Stock order dispatch is already claimed or no longer pending")

    async def bind_exchange_order(self, client_order_id: str, exchange_order_id: str) -> None:
        async with self._pool.acquire() as connection:
            updated = await connection.execute(
                f"""
                UPDATE {self.SCHEMA}.managed_orders
                SET exchange_order_id=$2, updated_at=now()
                WHERE client_order_id=$1 AND (exchange_order_id IS NULL OR exchange_order_id=$2)
                """,
                client_order_id,
                exchange_order_id,
            )
            if updated != "UPDATE 1":
                raise LedgerConflict("Exchange acknowledgement conflicts with the registered stock order")

    async def record_cumulative_fill(
        self,
        *,
        client_order_id: str,
        exchange_order_id: Optional[str],
        cumulative_base: Decimal,
        cumulative_quote: Decimal,
        cumulative_fee: Decimal,
        status: str,
        terminal_buy_proof: Optional[TerminalBuyProof] = None,
        unsubmitted_observed_ms: Optional[int] = None,
    ) -> None:
        async with self._pool.acquire() as connection:
            async with connection.transaction():
                await connection.execute("SELECT pg_advisory_xact_lock($1)", self.TX_LOCK_ID)
                order = await connection.fetchrow(
                    f"SELECT * FROM {self.SCHEMA}.managed_orders WHERE client_order_id=$1 FOR UPDATE",
                    client_order_id,
                )
                if order is None:
                    raise LedgerConflict(f"fill for unmanaged Stocks order {client_order_id}")
                locally_unsubmitted = unsubmitted_observed_ms is not None
                if locally_unsubmitted:
                    if (exchange_order_id is not None or status != "REJECTED" or terminal_buy_proof is not None
                            or order["dispatch_started"] is not False or order["exchange_order_id"]
                            or any((cumulative_base, cumulative_quote, cumulative_fee, order["cumulative_base"],
                                    order["cumulative_quote"], order["cumulative_fee"]))):
                        raise LedgerConflict("Cannot release a stock order that may have been dispatched")
                    if order["status"] == "REJECTED":
                        return
                    if order["status"] != "PENDING":
                        raise LedgerConflict("Unsubmitted stock order is no longer pending")
                elif not exchange_order_id:
                    raise LedgerConflict("A trade receipt must identify its exchange order")
                if order["exchange_order_id"] and str(order["exchange_order_id"]) != str(exchange_order_id):
                    raise LedgerConflict("Exchange order ID does not match registered stock order")
                status = str(status).upper()
                if status == "CANCELLED":
                    status = "CANCELED"
                verified_base = order.get("verified_terminal_base")
                if verified_base is not None and status in TERMINAL_ORDER_STATES:
                    if (status != "FILLED" or cumulative_base != verified_base
                            or cumulative_quote != order["cumulative_quote"]
                            or cumulative_fee != order["cumulative_fee"]):
                        raise LedgerConflict("交易所终态与已核实的策略成交不一致")
                delta_base = Decimal(cumulative_base) - Decimal(order["cumulative_base"])
                delta_quote = Decimal(cumulative_quote) - Decimal(order["cumulative_quote"])
                delta_fee = Decimal(cumulative_fee) - Decimal(order["cumulative_fee"])
                if (any(not value.is_finite() for value in (delta_base, delta_quote, delta_fee))
                        or Decimal(cumulative_base) > order["requested_base"] and order["side"] == "SELL"):
                    raise LedgerConflict("Invalid stock order cumulative quantities")
                if order["status"] in TERMINAL_ORDER_STATES and status not in TERMINAL_ORDER_STATES:
                    if delta_base <= 0 and delta_quote <= 0 and delta_fee <= 0:
                        return
                    raise LedgerConflict("A nonterminal stock update conflicts with a terminal fill")
                if delta_base < 0 or delta_quote < 0 or delta_fee < 0:
                    if delta_base <= 0 and delta_quote <= 0 and delta_fee <= 0:
                        return
                    raise LedgerConflict(f"non-monotonic cumulative fill for {client_order_id}")
                if order["status"] in TERMINAL_ORDER_STATES and (
                        status != order["status"] or delta_base or delta_quote):
                    raise LedgerConflict("Conflicting final stock order quantities or status")
                if status == order["status"] and not (delta_base or delta_quote or delta_fee) and order["exchange_order_id"]:
                    return
                if not delta_base and delta_quote:
                    raise LedgerConflict("Cumulative quote changed without a change in filled shares")
                intent = await connection.fetchrow(
                    f"SELECT * FROM {self.SCHEMA}.executor_intents WHERE executor_id=$1",
                    order["executor_id"],
                )
                if terminal_buy_proof is not None:
                    await self._persist_terminal_buy_proof(
                        connection, order, intent, terminal_buy_proof, exchange_order_id,
                        (cumulative_base, cumulative_quote, cumulative_fee), status,
                    )
                    verified_base = terminal_buy_proof.base
                terminal_base = order["requested_base"] if verified_base is None else verified_base
                if intent["executor_type"] == "session_limit" and (
                    Decimal(cumulative_base) > order["requested_base"]
                    or (status == "FILLED" and Decimal(cumulative_base) != terminal_base)
                    or (Decimal(cumulative_base) > 0 and Decimal(cumulative_quote) <= 0)
                ):
                    raise LedgerConflict("24H 固定股数委托的成交金额或终态数量无法核对")
                wallet_sell = (order["side"] == "SELL"
                               and _decode_jsonb_fields(intent, "config")["config"].get("wallet_sell") is True)
                if wallet_sell and not locally_unsubmitted:
                    await self._record_wallet_sell(connection, order, Decimal(cumulative_base),
                                                   Decimal(cumulative_fee), delta_quote)
                elif delta_base > 0:
                    if order["side"] == "BUY":
                        owner = self._buy_lot_owner(intent)
                        await connection.execute(
                            f"""
                            INSERT INTO {self.SCHEMA}.inventory_lots
                            (owner_id, symbol, total_base, available_base, cost_quote, fees_quote)
                            VALUES($1,$2,$3,$3,$4,$5)
                            ON CONFLICT(owner_id,symbol) DO UPDATE SET
                              total_base={self.SCHEMA}.inventory_lots.total_base+$3,
                              available_base={self.SCHEMA}.inventory_lots.available_base+$3,
                              cost_quote={self.SCHEMA}.inventory_lots.cost_quote+$4,
                              fees_quote={self.SCHEMA}.inventory_lots.fees_quote+$5,
                              updated_at=now()
                            """,
                            owner,
                            order["symbol"],
                            delta_base,
                            delta_quote,
                            max(Decimal("0"), delta_fee),
                        )
                    else:
                        owner = intent["source_owner"] or intent["executor_id"]
                        lot = await connection.fetchrow(
                            f"SELECT * FROM {self.SCHEMA}.inventory_lots WHERE owner_id=$1 AND symbol=$2 FOR UPDATE",
                            owner,
                            order["symbol"],
                        )
                        if lot is None or Decimal(lot["total_base"]) < delta_base:
                            raise LedgerConflict("confirmed SELL exceeds its managed inventory lot")
                        average_cost = (
                            Decimal(lot["cost_quote"]) / Decimal(lot["total_base"])
                            if Decimal(lot["total_base"]) > 0 else Decimal("0")
                        )
                        realized = delta_quote - delta_base * average_cost
                        await connection.execute(
                            f"""
                            UPDATE {self.SCHEMA}.inventory_lots SET
                              total_base=total_base-$3,
                              cost_quote=GREATEST(0,cost_quote-($3*$4)),
                              realized_pnl_quote=realized_pnl_quote+$5,
                              fees_quote=fees_quote+$6,
                              updated_at=now()
                            WHERE owner_id=$1 AND symbol=$2
                            """,
                            owner,
                            order["symbol"],
                            delta_base,
                            average_cost,
                            realized,
                            max(Decimal("0"), delta_fee),
                        )
                        # Direct SELL intents reserve available_base before the order
                        # is submitted. PositionExecutor exits are internal orders and
                        # therefore consume availability only when their fill confirms.
                        if intent["source_owner"] is None and not order.get("sell_lot_reserved", False):
                            await connection.execute(
                                f"UPDATE {self.SCHEMA}.inventory_lots SET "
                                "available_base=GREATEST(0, available_base-$3), updated_at=now() "
                                "WHERE owner_id=$1 AND symbol=$2",
                                owner,
                                order["symbol"],
                                delta_base,
                            )
                elif delta_fee:
                    owner = (self._buy_lot_owner(intent)
                             if order["side"] == "BUY" else intent["source_owner"] or intent["executor_id"])
                    updated = await connection.execute(f"""UPDATE {self.SCHEMA}.inventory_lots
                      SET fees_quote=fees_quote+$3,updated_at=now() WHERE owner_id=$1 AND symbol=$2""",
                      owner, order["symbol"], delta_fee)
                    if updated != "UPDATE 1":
                        raise LedgerConflict("Fee adjustment has no attributable stock lot")
                if (order.get("sell_lot_reserved", False) and order["status"] not in TERMINAL_ORDER_STATES
                        and status in TERMINAL_ORDER_STATES):
                    await connection.execute(f"""UPDATE {self.SCHEMA}.inventory_lots
                      SET available_base=available_base+$3,updated_at=now() WHERE owner_id=$1 AND symbol=$2""",
                      intent["executor_id"], order["symbol"], order["requested_base"] - Decimal(cumulative_base))
                await connection.execute(
                    f"""
                    UPDATE {self.SCHEMA}.managed_orders SET
                      exchange_order_id=$2, cumulative_base=$3, cumulative_quote=$4,
                      cumulative_fee=$5, status=$6, updated_at=now()
                    WHERE client_order_id=$1
                    """,
                    client_order_id,
                    exchange_order_id,
                    Decimal(cumulative_base),
                    Decimal(cumulative_quote),
                    Decimal(cumulative_fee),
                    status,
                )
                if locally_unsubmitted:
                    await connection.execute(f"""
                        INSERT INTO {self.SCHEMA}.audit_events(event_id,event_type,severity,payload)
                        VALUES('unsent-order-not-found:' || $1, 'UNSENT_MANAGED_ORDER_NOT_FOUND', 'INFO',
                            jsonb_build_object('clientOrderId',$1::text,'symbol',$2::text,'side',$3::text,
                                'time',$4::bigint,'reason','dispatch_not_started'))
                        ON CONFLICT DO NOTHING
                    """, client_order_id, order["symbol"], order["side"], unsubmitted_observed_ms)
                if locally_unsubmitted and intent["executor_type"] == "session_limit":
                    await self._finish_session_order(connection, intent["executor_id"], "REJECTED", "原委托未送出")
                elif terminal_buy_proof is not None:
                    await self._finish_session_order(connection, intent["executor_id"], "FILLED")
                elif (intent.get("release_requested") and intent["status"] in ACTIVE_INTENT_STATES
                        and status in TERMINAL_ORDER_STATES):
                    pending = await connection.fetchval(f"""SELECT EXISTS(SELECT 1 FROM {self.SCHEMA}.managed_orders
                      WHERE executor_id=$1 AND status<>ALL($2::text[]))""", intent["executor_id"], list(TERMINAL_ORDER_STATES))
                    if not pending:
                        await self._finish_intent(connection, intent, intent["release_requested"])
                if self.SCHEMA == "binance_stocks" and delta_base > 0:
                    await connection.execute(f"""UPDATE {self.SCHEMA}.managed_orders SET first_fill_at=now()
                      WHERE client_order_id=$1 AND first_fill_at IS NULL""", client_order_id)

    async def _persist_terminal_buy_proof(self, db, order, intent, proof, exchange_order_id, totals, status):
        from stocks_runtime.adoption import wallet_evidence

        requested = order["requested_base"]
        if (status != "FILLED" or intent["executor_type"] != "session_limit"
                or intent["status"] not in ACTIVE_INTENT_STATES or intent["side"] != "BUY"
                or order["side"] != "BUY" or order["order_type"] != "LIMIT"
                or order["status"] in TERMINAL_ORDER_STATES or order["verified_terminal_base"] is not None
                or any(order[name] != 0 for name in ("cumulative_base", "cumulative_quote", "cumulative_fee"))
                or order["requested_base"] != intent["requested_base"]
                or order["client_order_id"] != proof.client_order_id
                or order["exchange_order_id"] != proof.exchange_order_id or exchange_order_id != proof.exchange_order_id
                or intent["symbol"] != order["symbol"] or order["symbol"] != proof.symbol
                or totals != (proof.base, proof.quote, proof.fee)
                or not proof.matches_shortfall(requested, proof.base)):
            raise LedgerConflict("无法验证旧策略买单的成交终态")
        schema = self.SCHEMA
        row = await db.fetchrow(f"""SELECT state,request,quantity,confirmed_at_ms,client_order_id,locked_price
            FROM {schema}.session_orders WHERE id=$1 FOR UPDATE""", intent["executor_id"])
        config = _decode_jsonb_fields(intent, "config")["config"]
        if (not row or row["state"] not in {"SUBMITTING", "UNKNOWN", "OPEN", "PARTIALLY_FILLED"}
                or row["quantity"] != requested or row["client_order_id"] != proof.client_order_id
                or row["locked_price"] != proof.limit_price or config.get("session") != proof.session
                or _decode_jsonb_fields(row, "request")["request"] != config or not config.get("round_id")):
            raise LedgerConflict("缺少同一策略原单与预留的核实依据")
        free, total, observed_ms = wallet_evidence(proof.wallet, proof.symbol, self.freshness_seconds)
        if (free != requested or total != requested
                or not max(row["confirmed_at_ms"], proof.listing_at_ms) <= proof.execution_at_ms <= observed_ms):
            raise LedgerConflict("资金钱包与旧策略买单记录不一致")
        if await db.fetchval(f"""SELECT
            EXISTS(SELECT 1 FROM {schema}.managed_orders WHERE symbol=$1 AND client_order_id<>$2)
            OR EXISTS(SELECT 1 FROM {schema}.inventory_lots WHERE symbol=$1 AND total_base<>0)""",
            proof.symbol, proof.client_order_id):
            raise LedgerConflict("策略标的存在其他委托或库存，需逐笔核对")
        evidence = proof.history_row()
        stored = await db.fetchrow(f"""
            INSERT INTO {schema}.equity_history_executions AS e
            (execution_id,order_id,symbol,side,executed_at,quantity,price,ownership)
            VALUES($1,$2,$3,$4,$5,$6,$7,$8)
            ON CONFLICT(execution_id) DO UPDATE SET execution_id=e.execution_id
            RETURNING execution_id,order_id,symbol,side,executed_at,quantity,price,ownership
        """, *evidence)
        if tuple(stored.values()) != evidence:
            raise LedgerConflict("成交编号与现存成交记录冲突")
        await db.execute(f"""UPDATE {schema}.managed_orders SET verified_terminal_base=$2
            WHERE client_order_id=$1""", proof.client_order_id, proof.base)
        audit = {
            "executor_id": intent["executor_id"], "client_order_id": proof.client_order_id,
            "exchange_order_id": proof.exchange_order_id, "execution_id": proof.execution_id,
            "symbol": proof.symbol, "owner_id": self._buy_lot_owner(intent), "side": "BUY",
            "requested_base": str(requested), "verified_base": str(proof.base),
            "execution_price": str(proof.price), "cumulative_quote": str(proof.quote),
            "cumulative_fee": str(proof.fee), "wallet_free": str(free), "wallet_total": str(total),
            "wallet_observed_ms": observed_ms, "unassigned_base": str(total - proof.base),
            "execution_at_ms": proof.execution_at_ms, "history_start_ms": proof.listing_at_ms,
            "limit_price": str(proof.limit_price), "session": proof.session,
        }
        await db.execute(f"""INSERT INTO {schema}.audit_events(event_id,event_type,severity,payload)
            VALUES($1,'SESSION_TERMINAL_BUY_VERIFIED','INFO',$2::jsonb)""",
            "session-terminal-proof:" + proof.client_order_id, json.dumps(audit))

    @staticmethod
    def _buy_lot_owner(intent):
        if intent["executor_type"] == "session_limit":
            config = _decode_jsonb_fields(intent, "config")["config"]
            return session_round_owner(config["round_id"]) if config.get("round_id") else "unassigned"
        return "unassigned" if intent["executor_type"] == "order_executor" else intent["executor_id"]

    async def _record_wallet_sell(self, db, order, shares, fee, delta_quote):
        """Attribute only known-cost fills to the managed lot. The order keeps all venue amounts."""
        s = self.SCHEMA
        allocation = await db.fetchrow(f"""SELECT * FROM {s}.wallet_sell_allocations
            WHERE executor_id=$1 FOR UPDATE""", order["executor_id"])
        if not allocation:
            raise LedgerConflict("Missing original wallet sell allocation")
        known = min(shares, allocation["managed_reserved"])
        old_known = min(order["cumulative_base"], allocation["managed_reserved"])
        delta_known = known - old_known
        delta_shares = shares - order["cumulative_base"]
        managed_fee = fee * known / shares if shares else Decimal(0)
        delta_fee = managed_fee - allocation["managed_fee"]
        if delta_known or delta_fee:
            proceeds = delta_quote * delta_known / delta_shares if delta_shares else Decimal(0)
            updated = await db.execute(f"""UPDATE {s}.inventory_lots SET
                total_base=total_base-$2,
                realized_pnl_quote=realized_pnl_quote+$3-CASE WHEN total_base>0 THEN cost_quote/total_base*$2 ELSE 0 END,
                cost_quote=GREATEST(0,cost_quote-CASE WHEN total_base>0 THEN cost_quote/total_base*$2 ELSE 0 END),
                fees_quote=fees_quote+$4, updated_at=now()
                WHERE owner_id='unassigned' AND symbol=$1 AND total_base>=$2""",
                order["symbol"], delta_known, proceeds, delta_fee)
            if updated != "UPDATE 1":
                raise LedgerConflict("Wallet sell exceeds its managed allocation")
        await db.execute(f"""UPDATE {s}.wallet_sell_allocations SET funding_used=$2,managed_fee=$3
            WHERE executor_id=$1""", order["executor_id"], shares - known, managed_fee)

    async def mark_external_activity(self, payload: Dict[str, Any]) -> None:
        event_id = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
        async with self._pool.acquire() as connection:
            async with connection.transaction():
                await connection.execute(
                    f"UPDATE {self.SCHEMA}.runtime_state SET external_activity_latched=TRUE, updated_at=now()"
                )
                await connection.execute(
                    f"""
                    INSERT INTO {self.SCHEMA}.audit_events(event_id,event_type,severity,payload)
                    VALUES($1,'EXTERNAL_EQUITY_ACTIVITY','CRITICAL',$2::jsonb)
                    ON CONFLICT DO NOTHING
                    """,
                    event_id,
                    json.dumps(payload, default=str),
                )

    async def summary(self) -> Dict[str, Any]:
        positions = await self.managed_positions()
        async with self._pool.acquire() as connection:
            state = await connection.fetchrow(
                f"SELECT * FROM {self.SCHEMA}.runtime_state WHERE singleton=TRUE"
            )
            active = await connection.fetchval(
                f"SELECT COUNT(*) FROM {self.SCHEMA}.executor_intents WHERE status = ANY($1::text[])",
                list(ACTIVE_INTENT_STATES),
            )
        return {
            "position_source": "managed_ledger_non_authoritative",
            "external_positions_unknown": True,
            "external_activity_latched": bool(state["external_activity_latched"]),
            "live_authorized": bool(state["live_authorized"]),
            "active_intents": int(active),
            "positions": {
                symbol: {"total": str(position.total), "available": str(position.available)}
                for symbol, position in positions.items()
            },
            "quote_total": str(self._quote_wallet_total),
            "quote_available": str(self._quote_available),
            "fresh": await self.is_fresh(),
        }
