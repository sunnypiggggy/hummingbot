"""PAPER matching watermarks and quote evidence referenced by fills."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from stocks_runtime.database_capacity import capacity


class CompactQuoteStore:
    def __init__(self, schema):
        if schema != "binance_stocks_paper":
            raise ValueError("quote maintenance is restricted to the PAPER schema")
        self.schema = schema

    async def initialize(self, connection):
        s = self.schema
        await connection.execute(f"""
          CREATE TABLE IF NOT EXISTS {s}.paper_quote_latest (
            run_id TEXT,symbol TEXT,event_time TIMESTAMPTZ,event_ids JSONB NOT NULL,
            event_id TEXT,bid NUMERIC,ask NUMERIC,bid_size NUMERIC,ask_size NUMERIC,
            PRIMARY KEY(run_id,symbol));
          CREATE TABLE IF NOT EXISTS {s}.paper_fill_quote_evidence (
            run_id TEXT,event_id TEXT,symbol TEXT,event_time TIMESTAMPTZ,
            bid NUMERIC,ask NUMERIC,bid_size NUMERIC,ask_size NUMERIC,
            PRIMARY KEY(run_id,event_id));
          CREATE TABLE IF NOT EXISTS {s}.paper_quote_migration (
            singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK(singleton),
            last_run TEXT NOT NULL DEFAULT '',last_event TEXT NOT NULL DEFAULT '',
            migrated BIGINT NOT NULL DEFAULT 0,completed BOOLEAN NOT NULL DEFAULT FALSE,
            started_at TIMESTAMPTZ NOT NULL DEFAULT now());
          ALTER TABLE {s}.paper_quote_migration ADD COLUMN IF NOT EXISTS next_block BIGINT NOT NULL DEFAULT 0;
          ALTER TABLE {s}.paper_quote_migration ADD COLUMN IF NOT EXISTS heap_identity BIGINT;
          ALTER TABLE {s}.paper_quote_migration ADD COLUMN IF NOT EXISTS heap_blocks BIGINT;
        """)

    async def seed_legacy(self, connection, run_id):
        """One-time watermark bootstrap. Never use summaries as latest quotes."""
        s = self.schema
        if await connection.fetchval(f"SELECT EXISTS(SELECT 1 FROM {s}.paper_quote_latest WHERE run_id=$1)", run_id):
            return
        await connection.execute(f"""
          INSERT INTO {s}.paper_quote_latest
          WITH maxima AS MATERIALIZED (
            SELECT symbol,max(event_time) AS event_time FROM {s}.paper_quote_events
            WHERE run_id=$1 GROUP BY symbol)
          SELECT q.run_id,q.symbol,q.event_time,jsonb_agg(q.event_id),
            (array_agg(q.event_id ORDER BY q.event_id DESC))[1],
            (array_agg(q.bid ORDER BY q.event_id DESC))[1],
            (array_agg(q.ask ORDER BY q.event_id DESC))[1],
            (array_agg(q.bid_size ORDER BY q.event_id DESC))[1],
            (array_agg(q.ask_size ORDER BY q.event_id DESC))[1]
          FROM {s}.paper_quote_events q JOIN maxima m USING(symbol,event_time)
          WHERE q.run_id=$1 GROUP BY q.run_id,q.symbol,q.event_time
          ON CONFLICT DO NOTHING
        """, run_id)

    async def accept(self, connection, run_id, quote):
        s = self.schema
        stamp = datetime.fromtimestamp(quote.event_time, tz=timezone.utc)
        await connection.execute(f"INSERT INTO {s}.paper_quote_latest "
                                 "(run_id,symbol,event_time,event_ids) VALUES($1,$2,'-infinity','[]') "
                                 "ON CONFLICT DO NOTHING", run_id, quote.symbol)
        row = await connection.fetchrow(f"SELECT event_time,event_ids FROM {s}.paper_quote_latest "
                                        "WHERE run_id=$1 AND symbol=$2 FOR UPDATE", run_id, quote.symbol)
        ids = json.loads(row["event_ids"]) if isinstance(row["event_ids"], str) else row["event_ids"]
        last_time = row["event_time"]
        # asyncpg represents PostgreSQL -infinity as naive datetime.min.
        if last_time.tzinfo is None:
            last_time = last_time.replace(tzinfo=timezone.utc)
        if stamp < last_time or (stamp == last_time and quote.event_id in ids):
            return False
        # Bounded same-timestamp set: reject additional ambiguous liquidity rather
        # than forgetting IDs and permitting replay. Other timestamps unaffected.
        if stamp == last_time and len(ids) >= 256:
            return False
        ids = [quote.event_id] if stamp > last_time else [*ids, quote.event_id]
        await connection.execute(f"UPDATE {s}.paper_quote_latest SET event_time=$3,event_ids=$4::jsonb,"
                                 "event_id=$5,bid=$6,ask=$7,bid_size=$8,ask_size=$9 "
                                 "WHERE run_id=$1 AND symbol=$2", run_id, quote.symbol, stamp,
                                 json.dumps(ids), quote.event_id, quote.bid, quote.ask,
                                 quote.bid_size, quote.ask_size)
        return True

    async def protect_fill(self, connection, run_id, quote):
        await connection.execute(f"INSERT INTO {self.schema}.paper_fill_quote_evidence VALUES($1,$2,$3,$4,$5,$6,$7,$8) "
                                 "ON CONFLICT DO NOTHING", run_id, quote.event_id, quote.symbol,
                                 datetime.fromtimestamp(quote.event_time, tz=timezone.utc),
                                 quote.bid, quote.ask, quote.bid_size, quote.ask_size)

    async def maintenance(self, connection):
        s = self.schema
        # Fold old minute summaries transactionally; do not lose sample counts.
        await connection.execute(f"DELETE FROM {s}.paper_equity_snapshots WHERE snapshot_at<now()-interval '370 days'")
        size = await connection.fetchval("SELECT pg_database_size(current_database())")
        return capacity(size)
