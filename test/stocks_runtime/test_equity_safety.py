import os
import time
from decimal import Decimal as D
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hummingbot.connector.exchange.binance_stocks.binance_stocks_position_provider import (
    ManagedLedgerEquityPositionProvider,
)
from stocks_runtime.ledger import LedgerUnavailable
from stocks_runtime.live_account import LiveStocksAccount
from stocks_runtime.policy import PolicyViolation, StocksExecutorPolicy
from stocks_runtime.trade_desk import portfolio
from test.stocks_runtime.test_session_rounds_postgres import temporary_round_ledger


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("STOCKS_SESSION_TEST_DSN"), reason="requires designated loopback PostgreSQL")
async def test_trusted_equity_gates_buy_and_does_not_gate_verified_sell_or_cash_view():
    async with temporary_round_ledger() as ledger:
        await ledger.ensure_whitelist({"AAPL", "NVDA"})
        await ledger.set_live_authorized(True)
        async with ledger._pool.acquire() as db:
            await db.execute(f"""INSERT INTO {ledger.SCHEMA}.inventory_lots
                (owner_id,symbol,total_base,available_base,cost_quote)
                VALUES ('unassigned','AAPL',3,3,600),('unassigned','NVDA',2,2,100)""")
        now = time.time()
        wallet = dict(source="binance_funding_wallet", observed_at_ms=int(now * 1000),
                      usdc_total=D(400), usdc_available=D(350), items=[
                          dict(symbol="AAPL", asset="EQ_AAPL", total=D(3), available=D(3),
                               locked=D(0), freeze=D(0), withdrawing=D(0)),
                          dict(symbol="NVDA", asset="EQ_NVDA", total=D(2), available=D(2),
                               locked=D(0), freeze=D(0), withdrawing=D(0)),
                      ])
        account = LiveStocksAccount(ledger, SimpleNamespace(funding_snapshot=AsyncMock(return_value=wallet)))
        await account.initialize()
        await account.refresh()
        quotes = {"AAPL": (D(200), D(201)), "NVDA": (D(50), D(51))}
        connector = SimpleNamespace(latest_quote=quotes.get, _last_quote_timestamp=dict.fromkeys(quotes, now))
        policy = StocksExecutorPolicy(ledger, "LIVE", True)
        policy.live_account = account
        policy.history = SimpleNamespace(ready=True, external_latched=False)
        policy.update_market(set(quotes), {symbol: book[0] for symbol, book in quotes.items()})
        buy = dict(id="valuation-buy-01", type="order_executor", connector_name="binance_stocks",
                   trading_pair="AAPL-USDC", side="BUY", amount=".25", price="200", execution_strategy="LIMIT")
        with pytest.raises(LedgerUnavailable, match="账户权益"):
            await policy.preview(buy, None, None)

        await account.record_equity(connector)
        preview = await policy.preview(buy, None, None)
        assert preview["allowed"] and D(preview["trusted_equity"]) == 1100
        snapshot = await ManagedLedgerEquityPositionProvider(ledger).get_snapshot()
        assert snapshot.quote_total == 400 and snapshot.quote_available == 350
        with pytest.raises(PolicyViolation, match="可用现金"):
            await policy.preview(dict(buy, amount="2"), None, None)

        wallet["usdc_total"] = D(401)
        await account.refresh()
        assert D((await policy.preview(buy, None, None))["trusted_equity"]) == 1101
        # AAPL is unavailable to the policy even if a positive mark remains in memory.
        policy.update_market(set(quotes), {"AAPL": D(200), "NVDA": D(50)},
                             price_times={"AAPL": now - 120, "NVDA": now})
        quotes.pop("AAPL")
        await account.record_equity(connector)
        with pytest.raises(LedgerUnavailable, match="AAPL"):
            await policy.preview(buy, None, None)
        sell = dict(buy, id="valuation-sell-01", trading_pair="NVDA-USDC",
                    side="SELL", amount="1", price="50", wallet_sell=True)
        result = await policy.validate_and_reserve(sell, None, None)
        assert result["allowed"] and result["trusted_equity"] is None
        assert (await ledger.executor_record(sell["id"]))["requested_base"] == 1

        state = SimpleNamespace(stocks_ledger=ledger, stocks_policy=policy, stocks_live_account=account,
                                stocks_market_info=[], stocks_connector=connector)
        desk = await portfolio(state, 14_400, include_history=False)
        positions = {row["symbol"]: row for row in desk["positions"]}
        assert positions["AAPL"]["market_value"] is None
        assert positions["NVDA"]["market_value"] == 100
        assert positions["NVDA"]["manual_sellable"] == 1
