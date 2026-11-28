from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from hummingbot.connector.exchange.binance_stocks.binance_stocks_api_user_stream_data_source import (
    BinanceStocksAPIUserStreamDataSource,
)
from hummingbot.connector.exchange.binance_stocks.binance_stocks_constants import ACTIVE_TRADING_STATUSES
from hummingbot.core.data_type.common import OrderType, TradeType
from hummingbot.core.event.events import MarketOrderFailureEvent
from hummingbot.strategy_v2.executors.binance_stocks_position_executor import BinanceStocksPositionExecutor
from hummingbot.strategy_v2.executors.position_executor.data_types import PositionExecutorConfig, TripleBarrierConfig
from hummingbot.strategy_v2.models.base import RunnableStatus
from hummingbot.strategy_v2.models.executors import CloseType, TrackedOrder
from stocks_runtime.async_orders import AsyncStocksOrderScheduler
from stocks_runtime.binance_client import BinanceOrderNotFoundError, _is_order_not_found
from stocks_runtime.ledger import LedgerUnavailable, PostgresManagedLedger
from stocks_runtime.live_account import LiveStocksAccount
from stocks_runtime.reconciliation import HistoryReconciler, UNSENT_ORDER_GRACE_MS
from stocks_runtime.router import WhitelistUpdate, put_whitelist


@pytest.mark.asyncio
async def test_live_account_updates_ledger_with_true_account_equity(monkeypatch):
    monkeypatch.setattr("stocks_runtime.live_account.time.time", lambda: 100_000)
    now = 100_000_000
    connection = SimpleNamespace(execute=AsyncMock())
    pool = MagicMock()
    pool.acquire.return_value.__aenter__.return_value = connection
    ledger = PostgresManagedLedger("postgresql://localhost/test")
    ledger._pool = pool
    client = SimpleNamespace(funding_snapshot=AsyncMock(return_value={
        "observed_at_ms": now,
        "usdc_total": Decimal("400"),
        "usdc_available": Decimal("350"),
        "items": [{"symbol": "AAPL", "asset": "EQ_AAPL", "total": Decimal("3"), "available": Decimal("3")}],
    }))
    account = LiveStocksAccount(ledger, client)
    await account.refresh()
    assert await ledger.quote_balances() == (Decimal("400"), Decimal("350"))
    with pytest.raises(LedgerUnavailable, match="unavailable"):
        await ledger.maximum_settable_capital()

    connector = SimpleNamespace(
        latest_quote=MagicMock(return_value=(Decimal("200"), Decimal("201"))),
        _last_quote_timestamp={"AAPL": now / 1000},
    )
    await account.record_equity(connector)
    assert await ledger.maximum_settable_capital() == Decimal("1000")
    assert await ledger.quote_balances() == (Decimal("400"), Decimal("350"))

    client.funding_snapshot.return_value["usdc_total"] = Decimal("401")
    await account.refresh()
    assert await ledger.maximum_settable_capital() == Decimal("1001")
    with monkeypatch.context() as clock:
        clock.setattr("stocks_runtime.live_account.time.time", lambda: 100_011)
        with pytest.raises(LedgerUnavailable, match="unavailable"):
            await ledger.maximum_settable_capital()


@pytest.mark.asyncio
async def test_ledger_rejects_missing_mark_price_for_held_positions_only():
    connection = SimpleNamespace(
        fetch=AsyncMock(return_value=[
            {
                "symbol": "AAPL", "total_base": Decimal("2"), "cost_quote": Decimal("400"),
                "realized_pnl_quote": Decimal("0"), "fees_quote": Decimal("0.40"),
            },
        ]),
        fetchval=AsyncMock(return_value=Decimal("0")),
    )
    pool = MagicMock()
    pool.acquire.return_value.__aenter__.return_value = connection
    ledger = PostgresManagedLedger("postgresql://localhost/test")
    ledger._pool = pool

    with pytest.raises(LedgerUnavailable, match="AAPL"):
        await ledger.managed_pnl({})

    connection.fetch.return_value = [{"symbol": "AAPL", "total": Decimal("2")}]
    with pytest.raises(LedgerUnavailable, match="AAPL"):
        await ledger.managed_exposure({})

    connection.fetch.side_effect = [[{"symbol": "AAPL", "total": Decimal("2")}], []]
    with pytest.raises(LedgerUnavailable, match="AAPL"):
        await ledger.capital_usage({})

    # Closed lots (total_base == 0) must not require a live quote.
    connection.fetch.side_effect = None
    connection.fetch.return_value = [{
        "symbol": "OLD", "total_base": Decimal("0"), "cost_quote": Decimal("0"),
        "realized_pnl_quote": Decimal("12.50"), "fees_quote": Decimal("0.70"),
    }]
    assert await ledger.managed_pnl({}) == Decimal("11.80")


def _make_position_executor(phase="PRE_MARKET", status="TRADING_RESUMED", now=1000.0):
    connector = SimpleNamespace(
        market_phase=phase,
        _trading_status={"AAPL": status},
        _tradability={"AAPL": "BOTH"},
        latest_quote=MagicMock(return_value=(Decimal("200"), Decimal("201"))),
        trading_rules={"AAPL-USDC": SimpleNamespace(min_order_size=Decimal("0.01"), min_price_increment=Decimal("0.01"))},
        quantize_order_amount=lambda _pair, amt: Decimal(amt),
    )
    strategy = SimpleNamespace(
        current_timestamp=now,
        connectors={"binance_stocks": connector},
        cancel=MagicMock(),
        buy=MagicMock(),
        sell=MagicMock(),
        add_listener=MagicMock(),
        remove_listener=MagicMock(),
        get_in_flight_order=MagicMock(return_value=None),
    )
    config = PositionExecutorConfig(
        id="pos-aapl-p0-test",
        timestamp=now,
        connector_name="binance_stocks",
        trading_pair="AAPL-USDC",
        side=TradeType.BUY,
        amount=Decimal("2"),
        entry_price=Decimal("200"),
        triple_barrier_config=TripleBarrierConfig(
            stop_loss=Decimal("0.03"),
            time_limit=3600,
            open_order_type=OrderType.LIMIT,
            take_profit_order_type=OrderType.LIMIT,
            stop_loss_order_type=OrderType.MARKET,
            time_limit_order_type=OrderType.MARKET,
        ),
    )
    executor = BinanceStocksPositionExecutor(strategy=strategy, config=config)
    return executor, strategy, connector


def test_position_executor_preserves_partial_fills_on_failure_and_accepts_trading_resumed():
    executor, _, _ = _make_position_executor(status="TRADING_RESUMED")
    assert "TRADING_RESUMED" in ACTIVE_TRADING_STATUSES
    assert executor._can_submit_exit()

    in_flight = SimpleNamespace(
        executed_amount_base=Decimal("0.5"),
        executed_amount_quote=Decimal("100"),
        quote_asset="USDC",
        cumulative_fee_paid=lambda token=None: Decimal("0.35"),
        is_open=False,
    )
    tracked = TrackedOrder(order_id="ord-open-1")
    tracked.order = in_flight
    executor._open_order = tracked

    event = MarketOrderFailureEvent(timestamp=1001.0, order_id="ord-open-1", order_type=OrderType.LIMIT)
    executor.process_order_failed_event(None, None, event)

    assert executor._entry_filled_backup == Decimal("0.5")
    assert executor._entry_quote_backup == Decimal("100")
    assert executor._fees_quote_backup == Decimal("0.35")


@pytest.mark.asyncio
async def test_position_executor_preserves_missing_order_and_throttles_close_cancels():
    executor, strategy, connector = _make_position_executor(phase="PRE_MARKET", status="TRADING", now=1000.0)
    executor._entry_filled_backup = Decimal("1")
    executor._status = RunnableStatus.SHUTTING_DOWN
    executor.close_type = CloseType.STOP_LOSS
    executor._close_order = TrackedOrder(order_id="ord-vanished")
    executor.get_in_flight_order = MagicMock(return_value=None)
    executor._submit_session_appropriate_close = MagicMock()

    await executor.control_shutdown_process()
    assert executor._close_order is not None  # still inside grace window

    strategy.current_timestamp = 1006.0
    await executor.control_shutdown_process()
    assert executor._close_order.order_id == "ord-vanished"
    executor._submit_session_appropriate_close.assert_not_called()

    # Cancel throttling during extended-hours reprice
    open_close = TrackedOrder(order_id="ord-close-1")
    open_close.order = SimpleNamespace(is_open=True, executed_amount_base=Decimal("0"))
    executor._close_order = open_close
    executor._close_order_extended = True
    executor._close_order_submitted_at = 1000.0

    await executor.control_close_order()
    assert strategy.cancel.call_count == 1
    strategy.current_timestamp = 1007.0
    await executor.control_close_order()
    assert strategy.cancel.call_count == 1  # throttled inside 5s window
    strategy.current_timestamp = 1012.0
    await executor.control_close_order()
    assert strategy.cancel.call_count == 2


@pytest.mark.asyncio
async def test_position_executor_waits_for_ledger_and_retries_only_verified_remaining():
    executor, strategy, connector = _make_position_executor()
    executor._entry_filled_backup = Decimal("1")
    executor._status = RunnableStatus.SHUTTING_DOWN
    executor.close_type = CloseType.STOP_LOSS
    executor._close_order = TrackedOrder(order_id="original-sell")
    order = {
        "client_order_id": "original-sell", "exchange_order_id": "binance-order",
        "symbol": "AAPL", "side": "SELL", "status": "PENDING",
        "cumulative_base": Decimal("0"), "cumulative_quote": Decimal("0"), "cumulative_fee": Decimal("0"),
    }
    store = SimpleNamespace(
        SCHEMA="binance_stocks", executor_record=AsyncMock(return_value={"orders": [order]}),
        managed_lot_total=AsyncMock(return_value=Decimal("0.6")),
        live_exit_capacity=AsyncMock(return_value=Decimal("0")),
    )
    connector._position_provider = SimpleNamespace(_store=store)
    failure = MarketOrderFailureEvent(timestamp=1001.0, order_id="original-sell", order_type=OrderType.LIMIT)
    executor.process_order_failed_event(None, None, failure)
    await executor.control_shutdown_process()
    strategy.current_timestamp += 30
    await executor.control_shutdown_process()
    strategy.sell.assert_not_called()
    assert executor._close_order.order_id == "original-sell"

    restored, restored_strategy, restored_connector = _make_position_executor(now=1035.0)
    restored_connector._position_provider = SimpleNamespace(_store=store)
    restored.restore_recovery_checkpoint(executor.recovery_checkpoint())
    await restored.control_shutdown_process()
    restored_strategy.sell.assert_not_called()
    assert restored._close_order.order_id == "original-sell"

    order.update(status="CANCELED", cumulative_base=Decimal("0.4"),
                 cumulative_quote=Decimal("80"), cumulative_fee=Decimal("0.05"))
    await restored.control_shutdown_process()
    restored_strategy.sell.assert_not_called()
    assert restored._exit_filled_backup == Decimal("0.4")
    assert restored._fees_quote_backup == Decimal("0.05")
    assert restored.amount_to_close == Decimal("0.6")

    store.live_exit_capacity.return_value = Decimal("0.6")
    restored_strategy.sell.return_value = "replacement-sell"
    restored.process_order_failed_event(None, None, failure)
    store.managed_lot_total.return_value = None
    await restored.control_shutdown_process()
    restored_strategy.sell.assert_not_called()
    assert restored.status == RunnableStatus.SHUTTING_DOWN

    store.managed_lot_total.return_value = Decimal("0.6")
    await restored.control_shutdown_process()
    assert restored_strategy.sell.call_count == 1
    assert restored_strategy.sell.call_args.args[2] == Decimal("0.6")
    assert restored._exit_filled_backup == Decimal("0.4")


@pytest.mark.asyncio
async def test_position_executor_restores_verified_working_order_before_canceling_it():
    executor, strategy, connector = _make_position_executor(now=1007.0)
    executor._entry_filled_backup = Decimal("1")
    executor._status = RunnableStatus.SHUTTING_DOWN
    executor.close_type = CloseType.STOP_LOSS
    executor._close_order = TrackedOrder(order_id="original-sell")
    executor._close_order_extended = True
    executor._close_order_submitted_at = 1000.0
    connector._position_provider = SimpleNamespace(_store=SimpleNamespace(
        SCHEMA="binance_stocks", executor_record=AsyncMock(return_value={"orders": [{
            "client_order_id": "original-sell", "exchange_order_id": "binance-order",
            "symbol": "AAPL", "side": "SELL", "status": "NEW", "order_type": "LIMIT",
            "requested_base": Decimal("1"), "created_at": datetime.fromtimestamp(1000.0, tz=timezone.utc),
        }]}),
    ))
    connector._request_order_detail = AsyncMock(return_value={
        "clientOrderId": "original-sell", "orderId": "some-other-order",
        "symbol": "AAPL", "side": "SELL", "orderStatus": "NEW", "price": "200",
    })
    connector._trade_updates_from_detail = AsyncMock(return_value=[])
    connector.in_flight_orders = {}
    connector._order_tracker = SimpleNamespace(
        fetch_order=MagicMock(return_value=None), start_tracking_order=MagicMock(),
    )

    await executor.control_shutdown_process()
    strategy.cancel.assert_not_called()
    connector._request_order_detail.return_value["orderId"] = "binance-order"
    strategy.current_timestamp = 1008.0
    await executor.control_shutdown_process()
    strategy.cancel.assert_not_called()
    connector._request_order_detail.assert_awaited_once()

    strategy.current_timestamp = 1012.0
    await executor.control_shutdown_process()
    assert executor._close_order.order.exchange_order_id == "binance-order"
    connector._order_tracker.start_tracking_order.assert_called_once()
    assert strategy.cancel.call_args.kwargs["order_id"] == "original-sell"
    strategy.sell.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("close_type", "working_orders"),
    [(CloseType.STOP_LOSS, ("_open_order", "_take_profit_limit_order")),
     (CloseType.POSITION_HOLD, ("_close_order",))],
)
async def test_position_executor_throttles_shutdown_cancels_per_order(close_type, working_orders):
    executor, strategy, _ = _make_position_executor()
    executor._status = RunnableStatus.SHUTTING_DOWN
    executor.close_type = close_type
    for name in working_orders:
        tracked = TrackedOrder(order_id=name)
        tracked.order = SimpleNamespace(is_open=True)
        setattr(executor, name, tracked)

    for now in (1000.0, 1001.0, 1002.0):
        strategy.current_timestamp = now
        await executor.control_shutdown_process()
    assert [call.kwargs["order_id"] for call in strategy.cancel.call_args_list] == list(working_orders)

    strategy.current_timestamp = 1005.0
    await executor.control_shutdown_process()
    assert [call.kwargs["order_id"] for call in strategy.cancel.call_args_list] == list(working_orders) * 2


@pytest.mark.asyncio
async def test_user_stream_disconnects_ws_when_listen_key_renewal_fails():
    ds = BinanceStocksAPIUserStreamDataSource(
        auth=MagicMock(), trading_pairs=["AAPL-USDC"], connector=MagicMock(), api_factory=MagicMock(),
    )
    ws = SimpleNamespace(disconnect=AsyncMock())
    ds._ws_assistant = ws
    ds._current_listen_key = "old-key"
    ds._last_listen_key_refresh = 0.0
    ds._time = lambda: 10_000.0
    ds._get_listen_key = AsyncMock(return_value="different-key")

    with pytest.raises(IOError, match="changed during renewal"):
        await ds._manage_listen_key_loop()

    ws.disconnect.assert_awaited_once()
    assert ds._current_listen_key is None
    assert ds._ws_assistant is None


@pytest.mark.asyncio
async def test_put_whitelist_dynamically_subscribes_ws_trading_pair():
    subscribe = AsyncMock(return_value=True)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        stocks_policy=SimpleNamespace(symbols={"AAPL", "NVDA"}),
        stocks_ledger=SimpleNamespace(upsert_whitelist=AsyncMock(return_value={"symbol": "NVDA", "enabled": True})),
        stocks_connector=SimpleNamespace(
            order_book_tracker=SimpleNamespace(data_source=SimpleNamespace(subscribe_to_trading_pair=subscribe))
        ),
    )))
    payload = WhitelistUpdate(symbol="NVDA", enabled=True, max_position_notional=Decimal("500"))
    result = await put_whitelist("NVDA", payload, request)
    assert result["updated"] is True
    subscribe.assert_awaited_once_with("NVDA-USDC")


@pytest.mark.asyncio
async def test_async_scheduler_protects_activating_cancel_and_rejects_bad_quantization():
    connector = SimpleNamespace(
        ready=True,
        market_phase="MARKET_OPEN",
        _trading_status={"AAPL": "TRADING_RESUMED"},
        _tradability={"AAPL": "BOTH"},
        status_dict={"account_eligible": True, "position_reconciliation_ready": True},
        trading_rules={},
        latest_quote=lambda _s: (Decimal("200"), Decimal("200")),
        quantize_order_amount=lambda _pair, _amt: Decimal("0"),
    )
    row = {
        "schedule_id": "sch-p0", "executor_id": "exec-p0-0001",
        "executor_config": {
            "id": "exec-p0-0001", "type": "order_executor", "connector_name": "binance_stocks",
            "trading_pair": "AAPL-USDC", "side": 1, "amount": "0.5", "execution_strategy": "MARKET",
        },
        "amount_basis": "QUOTE_BUDGET", "quote_budget": Decimal("100"),
        "status": "ACTIVATING", "hard_expires_at": datetime.now(timezone.utc) + timedelta(days=7),
    }
    ledger = SimpleNamespace(
        scheduled_record=AsyncMock(return_value=dict(row)),
        executor_record=AsyncMock(return_value={"orders": [{"client_order_id": "x-HBSTK1"}]}),
        transition_schedule=AsyncMock(return_value={**row, "status": "ACTIVE"}),
        terminalize_schedule=AsyncMock(),
    )
    service = SimpleNamespace(get_executor=AsyncMock(return_value={"status": "RUNNING", "is_active": True}))
    app = SimpleNamespace(state=SimpleNamespace(
        stocks_connector=connector,
        stocks_policy=SimpleNamespace(trading_date="2026-11-28"),
        stocks_ledger=ledger,
        stocks_settings=SimpleNamespace(mode="LIVE", live_authorized=True, disclaimer_confirmed=True),
        executor_service=service,
    ))
    scheduler = AsyncStocksOrderScheduler(app)

    # 1. TRADING_RESUMED passes preflight
    scheduler._connector_preflight(row["executor_config"], "AAPL")

    # 2. Missing trading_rules raises transient PermissionError (no 6-decimal fallback)
    with pytest.raises(PermissionError, match="trading rules"):
        await scheduler._activation_config(row, "AAPL")

    # 3. Present trading_rules with 0 quantized amount raises hard ValueError (no fallback)
    connector.trading_rules["AAPL-USDC"] = object()
    with pytest.raises(ValueError, match="valid order quantity"):
        await scheduler._activation_config(row, "AAPL")

    # 4. Canceling ACTIVATING with an active executor transitions to ACTIVE instead of canceling
    canceled = await scheduler.cancel("sch-p0")
    assert canceled["executor_active"] is True
    assert canceled["cancel_route"] == "executor"
    ledger.terminalize_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_reconciler_resolves_unsent_missing_order_without_locking_unknown(monkeypatch):
    assert not _is_order_not_found(404, {})
    assert not _is_order_not_found(404, {"msg": "Route not found"})
    assert not _is_order_not_found(500, {"code": -2013})
    assert _is_order_not_found(400, {"code": -2013, "msg": "Order does not exist."})
    assert not _is_order_not_found(500, {"code": -1000, "msg": "internal error"})

    now_ms = 2_000_000_000
    monkeypatch.setattr("stocks_runtime.reconciliation.time.time", lambda: now_ms / 1000)

    db = SimpleNamespace(
        execute=AsyncMock(),
        fetchval=AsyncMock(side_effect=[now_ms, False]),
        transaction=MagicMock(),
    )
    db.transaction.return_value.__aenter__.return_value = None
    db.transaction.return_value.__aexit__.return_value = False
    pool = MagicMock()
    pool.acquire.return_value.__aenter__.return_value = db

    ledger = SimpleNamespace(_pool=pool, SCHEMA="binance_stocks", TX_LOCK_ID=1, order_prefix="x-HBSTK",
                             record_cumulative_fill=AsyncMock())
    reconciler = HistoryReconciler(ledger, baseline_ms=now_ms - 600_000, cursor_ms=now_ms - 5_000)
    reconciler._managed_orders = AsyncMock(return_value=(
        {
            "x-HBSTK-unsent": {
                "client_order_id": "x-HBSTK-unsent",
                "exchange_order_id": None,
                "symbol": "AAPL",
                "side": "BUY",
                "status": "PENDING",
                "requested_base": Decimal("1"),
                "verified_terminal_base": None,
                "order_type": "LIMIT",
                "executor_type": "order_executor",
                "round_id": None,
                "created_at_ms": now_ms - UNSENT_ORDER_GRACE_MS - 10_000,
                "dispatch_started": False,
            },
        },
        {},
    ))
    client = SimpleNamespace(
        history_window=AsyncMock(return_value=[]),
        order_detail=AsyncMock(side_effect=BinanceOrderNotFoundError("not found")),
    )

    latched = await reconciler.refresh(client)
    assert latched is False
    assert reconciler.status == "READY"
    assert reconciler.ready is True
    ledger.record_cumulative_fill.assert_awaited_once_with(
        client_order_id="x-HBSTK-unsent", exchange_order_id=None, cumulative_base=Decimal(0),
        cumulative_quote=Decimal(0), cumulative_fee=Decimal(0), status="REJECTED", unsubmitted_observed_ms=now_ms,
    )

    # Generic transport error must still fail closed into UNKNOWN
    client.order_detail = AsyncMock(side_effect=IOError("timeout"))
    with pytest.raises(IOError):
        await reconciler.refresh(client)
    assert reconciler.status == "UNKNOWN"


@pytest.mark.asyncio
async def test_terminalize_schedule_is_atomic_for_both_clean_and_pending_orders():
    executed_sql = []

    class FakeConn:
        def __init__(self, *, has_pending_order):
            self.has_pending_order = has_pending_order
            self.tx_count = 0

        def transaction(self):
            self.tx_count += 1
            cm = MagicMock()
            cm.__aenter__ = AsyncMock(return_value=None)
            cm.__aexit__ = AsyncMock(return_value=False)
            return cm

        async def execute(self, sql, *args):
            executed_sql.append((sql.strip(), args))

        async def fetchrow(self, sql, *args):
            if "FROM binance_stocks.scheduled_executors" in sql and "FOR UPDATE" in sql:
                return {
                    "schedule_id": "sch-1", "executor_id": "exec-1", "status": "WAITING_PREFLIGHT",
                    "request_payload": {}, "executor_config": {},
                }
            if "FROM binance_stocks.executor_intents" in sql:
                return {"executor_id": "exec-1", "status": "WAITING_PREFLIGHT", "side": "BUY"}
            return {
                "schedule_id": "sch-1", "executor_id": "exec-1", "status": "CANCELED",
                "request_payload": {}, "executor_config": {},
            }

        async def fetchval(self, sql, *args):
            if "FROM binance_stocks.managed_orders" in sql:
                return self.has_pending_order
            return None

    # Registration winning the race preserves the schedule and its allocation.
    conn1 = FakeConn(has_pending_order=True)
    pool1 = MagicMock()
    pool1.acquire.return_value.__aenter__.return_value = conn1
    ledger1 = PostgresManagedLedger("postgresql://localhost/test")
    ledger1._pool = pool1
    ledger1._finish_intent = AsyncMock()
    res1 = await ledger1.terminalize_schedule("sch-1", "CANCELED", "canceled_by_operator")
    assert res1["status"] == "WAITING_PREFLIGHT"
    assert res1["executor_active"] is True
    assert conn1.tx_count == 1
    ledger1._finish_intent.assert_not_awaited()
    assert not any("UPDATE binance_stocks.scheduled_executors" in sql for sql, _ in executed_sql)

    # Case 2: no pending managed order -> finishes intent & updates schedule in single transaction
    conn2 = FakeConn(has_pending_order=False)
    pool2 = MagicMock()
    pool2.acquire.return_value.__aenter__.return_value = conn2
    ledger2 = PostgresManagedLedger("postgresql://localhost/test")
    ledger2._pool = pool2
    ledger2._finish_intent = AsyncMock()
    res2 = await ledger2.terminalize_schedule("sch-1", "CANCELED", "canceled_by_operator")
    assert res2["status"] == "CANCELED"
    assert conn2.tx_count == 1
    ledger2._finish_intent.assert_awaited_once()


@pytest.mark.asyncio
async def test_reconciler_waits_within_grace_after_unacknowledged_dispatch(monkeypatch):
    now_ms = 2_000_000_000
    monkeypatch.setattr("stocks_runtime.reconciliation.time.time", lambda: now_ms / 1000)

    db = SimpleNamespace(
        execute=AsyncMock(),
        fetchval=AsyncMock(side_effect=[now_ms, False]),
        transaction=MagicMock(),
    )
    db.transaction.return_value.__aenter__.return_value = None
    db.transaction.return_value.__aexit__.return_value = False
    pool = MagicMock()
    pool.acquire.return_value.__aenter__.return_value = db

    ledger = SimpleNamespace(_pool=pool, SCHEMA="binance_stocks", TX_LOCK_ID=1, order_prefix="x-HBSTK")
    reconciler = HistoryReconciler(ledger, baseline_ms=now_ms - 600_000, cursor_ms=now_ms - 5_000)
    reconciler._managed_orders = AsyncMock(return_value=(
        {
            "x-HBSTK-fresh": {
                "client_order_id": "x-HBSTK-fresh",
                "exchange_order_id": None,
                "symbol": "AAPL",
                "side": "BUY",
                "status": "PENDING",
                "requested_base": Decimal("1"),
                "verified_terminal_base": None,
                "order_type": "LIMIT",
                "executor_type": "order_executor",
                "round_id": None,
                "created_at_ms": now_ms - 10_000,  # within 120s grace
            },
        },
        {},
    ))
    client = SimpleNamespace(
        history_window=AsyncMock(return_value=[]),
        order_detail=AsyncMock(side_effect=BinanceOrderNotFoundError("not found yet")),
    )

    latched = await reconciler.refresh(client)
    assert latched is False
    assert reconciler.status == "UNKNOWN"
    # Must NOT prematurely mark REJECTED inside grace window
    assert not any("SET status='REJECTED'" in str(call.args[0]) for call in db.execute.await_args_list)


@pytest.mark.asyncio
async def test_limits_endpoint_returns_503_when_held_symbol_mark_missing():
    from fastapi import HTTPException
    from stocks_runtime.router import limits as limits_endpoint

    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        stocks_ledger=SimpleNamespace(
            active_limits=AsyncMock(return_value=SimpleNamespace(
                max_order_notional=Decimal("500"), max_symbol_exposure=Decimal("1000"),
                max_managed_exposure=Decimal("2000"), daily_loss_limit=Decimal("200"),
            )),
            capital_usage=AsyncMock(side_effect=LedgerUnavailable("missing fresh mark price for held AAPL")),
            maximum_settable_capital=AsyncMock(return_value=Decimal("2000")),
        ),
        stocks_policy=SimpleNamespace(prices={}),
    )))
    with pytest.raises(HTTPException) as raised:
        await limits_endpoint(request)
    assert raised.value.status_code == 503
    assert "AAPL" in raised.value.detail
