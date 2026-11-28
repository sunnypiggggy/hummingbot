from datetime import datetime, timezone
from decimal import Decimal as D
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from hummingbot.core.data_type.common import TradeType
from hummingbot.strategy_v2.executors.binance_stocks_position_executor import BinanceStocksPositionExecutor
from hummingbot.strategy_v2.executors.position_executor.position_executor import PositionExecutor
from hummingbot.strategy_v2.models.executors import CloseType
from stocks_runtime.adoption import recovery_state, wallet_evidence


class LiveAdoptionTests(IsolatedAsyncioTestCase):
    async def test_pending_exit_waits_through_close_and_services_an_open_reprice(self):
        executor = object.__new__(BinanceStocksPositionExecutor)
        executor._managed_store = Mock(return_value=None)
        executor._open_order = executor._take_profit_limit_order = executor._close_order = None
        executor.close_type = CloseType.TIME_LIMIT
        executor._current_retries = 0
        executor.control_close_order = AsyncMock()
        executor.open_and_close_volume_match = Mock(return_value=False)
        for _ in range(10):
            await executor.control_shutdown_process()
        self.assertEqual(executor._current_retries, 0)
        self.assertEqual(executor.control_close_order.await_count, 10)
        executor._close_order = Mock()
        executor._close_order.order.is_open = True
        await executor.control_shutdown_process()
        self.assertEqual(executor.control_close_order.await_count, 11)
    def test_wallet_refuses_stale_and_mismatched_assets(self):
        snapshot = dict(
            source="binance_funding_wallet",
            observed_at_ms=1000,
            items=[dict(asset="EQ_AAPL", available="2", locked="1", freeze=".1", withdrawing="0", total="3.1")],
        )
        self.assertEqual(wallet_evidence(snapshot, "AAPL", 30, 2)[:2], (D(2), D("3.1")))
        for symbol, now in (("TSLA", 2), ("AAPL", 32), ("AAPL", 0)):
            with self.assertRaises(ValueError):
                wallet_evidence(snapshot, symbol, 30, now)

    async def test_expired_adoption_starts_protection_with_no_buy_budget_or_open(self):
        executor = object.__new__(BinanceStocksPositionExecutor)
        executor._recovered_entry_frozen = False
        executor.adopt_existing_position(D("1.5"), D("100"), 1000.0)
        with (
            patch.object(PositionExecutor, "on_start", side_effect=AssertionError("BUY budget")),
            patch.object(PositionExecutor, "control_open_order", side_effect=AssertionError("BUY")),
        ):
            await executor.on_start()
            executor.control_open_order()
        with self.assertRaises(PermissionError):
            executor.place_order(side=TradeType.BUY)
        self.assertEqual(executor._first_fill_timestamp, 1000.0)
        self.assertEqual(executor._entry_quote_backup, D(150))

    def test_restore_recomputes_only_confirmed_cumulative_fills(self):
        start = datetime.now(timezone.utc)
        record = dict(
            quantity=D(10),
            cost_basis=D(100),
            accepted_at=start,
            remaining=D(7),
            config={"triple_barrier_config": {}},
            state={
                "status": "SHUTTING_DOWN",
                "pending_close_type": "TIME_LIMIT",
                "trailing_stop_trigger_pct": "0.12",
                "entry_filled_backup": "99",
                "exit_filled_backup": "99",
            },
        )
        closed = dict(
            side="SELL",
            cumulative_base=D(2),
            cumulative_quote=D(230),
            cumulative_fee=D(1),
            status="CANCELED",
            client_order_id="tp",
            position_role="take_profit_order_id",
        )
        opened = dict(
            side="SELL",
            cumulative_base=D(1),
            cumulative_quote=D(90),
            cumulative_fee=D(".1"),
            status="PARTIALLY_FILLED",
            client_order_id="close",
            position_role="close_order_id",
        )
        state, pending = recovery_state(record, [closed, opened])
        self.assertEqual(state["entry_filled_backup"], "10")
        self.assertEqual(state["exit_filled_backup"], "2")
        self.assertEqual(state["close_order_id"], "close")
        self.assertEqual(list(pending), ["close_order_id"])
        self.assertTrue(state["exit_only"])
        self.assertEqual(state["trailing_stop_trigger_pct"], "0.12")
        with self.assertRaises(ValueError):
            recovery_state(record, [closed, opened, dict(opened, client_order_id="unexpected")])
