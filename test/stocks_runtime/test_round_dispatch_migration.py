import json
import os
import time
from dataclasses import replace
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from stocks_runtime.executor_config import session_round_owner
from stocks_runtime.ledger import LedgerConflict
from stocks_runtime.round_dispatch_migration import (
    EVENT,
    RoundDispatchEvidence,
    VerifiedRoundBuy,
    migrate_round_buy_dispatch,
    round_terms_sha256,
)
from stocks_runtime.session_orders import SessionOrders
from stocks_runtime.session_rounds import SessionRounds, indicative_levels, initial_progress
from test.stocks_runtime.test_session_rounds_postgres import temporary_round_ledger


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires a designated loopback PostgreSQL")
async def test_migration_preserves_verified_original_round_and_is_idempotent():
    async with temporary_round_ledger() as ledger:
        orders = SessionOrders(SimpleNamespace(state=SimpleNamespace(stocks_ledger=ledger)))
        rounds = SessionRounds(ledger, orders)
        await orders.initialize()
        await rounds.initialize()
        terms = dict(id="original-ant-round", symbol="ANT", session="24H", first_drop=1, first_amount=50,
                     adds=2, add_amount=50, spacing=3, take_mode="PERCENT", take_value=3)
        anchor = D("90.24")
        buys = (VerifiedRoundBuy("round-buy-first", "client-first", "venue-first", D(".55580432"), D("49.57"), D(".17")),
                VerifiedRoundBuy("round-buy-second", "client-second", "venue-second", D(".574"), D("49.65"), D(".17")))
        shares, gross, fees = (sum(b.filled_base for b in buys), sum(b.filled_quote for b in buys),
                               sum(b.fee for b in buys))
        now = time.time_ns() // 1_000_000
        evidence = RoundDispatchEvidence("approved-ant-migration", terms["id"], terms["symbol"],
            round_terms_sha256(terms), anchor, buys, shares + D(".000000001"), shares + D(".000000001"), now)
        levels = indicative_levels(terms, anchor, D(".01"))
        children = [dict(id=buy.child_id, side="BUY", level=i, price=levels[i]["price"], size="50",
                         state="FILLED", exchange_order_id=buy.exchange_order_id, registered=True,
                         cumulative_base=str(buy.filled_base), cumulative_quote=str(buy.filled_quote),
                         cumulative_fee=str(buy.fee)) for i, buy in enumerate(buys)]
        progress = dict(initial_progress(), state="WAITING", anchor=str(anchor), levels=levels, children=children,
                        qty=str(shares), buy_cost=str(gross + fees), projection_rules={"tick_size": ".01"})

        async with ledger._pool.acquire() as db:
            await db.execute("INSERT INTO binance_stocks.session_rounds(id,terms,progress) VALUES($1,$2::jsonb,$3::jsonb)",
                             terms["id"], json.dumps(terms), json.dumps(progress))
            for i, buy in enumerate(buys):
                request = dict(id=buy.child_id, round_id=terms["id"], symbol="ANT", side="BUY", session="24H",
                               quote_budget="50", strategy_price=levels[i]["price"])
                config = json.dumps(request)
                submitted = (buy.filled_base + D(".000000001")) if i == 0 else buy.filled_base
                await db.execute("""INSERT INTO binance_stocks.executor_intents
                    (executor_id,executor_type,symbol,side,requested_base,estimated_notional,fee_reserve,status,config)
                    VALUES($1,'session_limit','ANT','BUY',$2,49.65,.35,'FILLED',$3::jsonb)""",
                    buy.child_id, submitted, config)
                await db.execute("""INSERT INTO binance_stocks.session_orders
                    (id,request,state,client_order_id,target_date,confirmed_at_ms,day_close_ms,locked_price,quantity)
                    VALUES($1,$2::jsonb,'FILLED',$3,'2026-11-23',$4,$5,$6,$7)""",
                    buy.child_id, config, buy.client_order_id, now - 3000, now + 2000, D(levels[i]["price"]), submitted)
                await db.execute("""INSERT INTO binance_stocks.managed_orders
                    (client_order_id,executor_id,exchange_order_id,symbol,side,order_type,requested_base,status,
                     cumulative_base,cumulative_quote,cumulative_fee,verified_terminal_base)
                    VALUES($1,$2,$3,'ANT','BUY','LIMIT',$4,'FILLED',$5,$6,$7,$8)""",
                    buy.client_order_id, buy.child_id, buy.exchange_order_id, submitted,
                    buy.filled_base, buy.filled_quote, buy.fee, buy.filled_base if i == 0 else None)
            await db.execute("""INSERT INTO binance_stocks.inventory_lots
                (owner_id,symbol,total_base,available_base,cost_quote,fees_quote) VALUES($1,'ANT',$2,$2,$3,$4)""",
                session_round_owner(terms["id"]), shares, gross, fees)

            async def migrate(proof=evidence):
                return await migrate_round_buy_dispatch(db, proof, tx_lock_id=ledger.TX_LOCK_ID)

            with pytest.raises(LedgerConflict, match="签名资金钱包"):
                await migrate(replace(evidence, wallet_observed_ms=now - 35000))
            with pytest.raises(LedgerConflict, match="库存"):
                await migrate(replace(evidence, wallet_available=D("0")))
            with pytest.raises(LedgerConflict, match="成交凭证"):
                await migrate(replace(evidence, buys=(replace(buys[0], fee=D(".18")), buys[1])))
            await ledger.set_live_authorized(True)
            with pytest.raises(LedgerConflict, match="派单暂停"):
                await migrate()
            await ledger.set_live_authorized(False)
            await db.execute("""UPDATE binance_stocks.session_rounds SET progress=jsonb_set(progress,'{levels,2,price}','\"83.91\"')
                WHERE id=$1""", terms["id"])
            with pytest.raises(LedgerConflict, match="预算档位已改变"):
                await migrate()
            await db.execute("UPDATE binance_stocks.session_rounds SET progress=$2::jsonb WHERE id=$1",
                             terms["id"], json.dumps(progress))
            assert await db.fetchval("SELECT count(*) FROM binance_stocks.audit_events") == 0

            assert await migrate() is True
            saved = await db.fetchrow("SELECT * FROM binance_stocks.session_rounds WHERE id=$1", terms["id"])
            assert saved["buy_dispatch_override"] == "PARALLEL_LIMITS"
            assert json.loads(saved["terms"]) == terms and json.loads(saved["progress"]) == progress
            assert await db.fetchval("SELECT event_type FROM binance_stocks.audit_events") == EVENT
            assert (await rounds.get(terms["id"]))["buy_dispatch"] == "PARALLEL_LIMITS"

            await ledger.set_live_authorized(True)
            assert await migrate() is False
            with pytest.raises(LedgerConflict, match="不同操作"):
                await migrate(replace(evidence, wallet_total=evidence.wallet_total + 1))
            with pytest.raises(LedgerConflict, match="已存在调度覆盖"):
                await migrate(replace(evidence, operation_id="separate-approval"))
            assert await db.fetchval("SELECT count(*) FROM binance_stocks.audit_events") == 1
