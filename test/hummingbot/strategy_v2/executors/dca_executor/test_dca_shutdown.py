"""DCA shutdown exercises real order and fee updates with an in-memory connector."""

import asyncio
from decimal import Decimal as D
from unittest.mock import AsyncMock, Mock, PropertyMock, patch

import pytest

from hummingbot.connector.trading_rule import TradingRule
from hummingbot.core.data_type.common import OrderType, TradeType
from hummingbot.core.data_type.in_flight_order import InFlightOrder, OrderState, TradeUpdate
from hummingbot.core.data_type.trade_fee import DeductedFromReturnsTradeFee, TokenAmount
from hummingbot.core.event.events import MarketOrderFailureEvent, SellOrderCreatedEvent
from hummingbot.strategy_v2.executors.dca_executor.data_types import DCAExecutorConfig
from hummingbot.strategy_v2.executors.dca_executor.dca_executor import DCAExecutor
from hummingbot.strategy_v2.models.base import RunnableStatus
from hummingbot.strategy_v2.models.executors import CloseType, TrackedOrder
from test.hummingbot.strategy_v2.executors.dca_executor import test_dca_executor as original_fixtures


PAIR = "ETH-USDT"


@pytest.fixture
def executor():
    strategy = original_fixtures.TestDCAExecutor.create_mock_strategy()
    connector = strategy.connectors["binance"]
    type(connector).trading_rules = PropertyMock(return_value={PAIR: TradingRule(
        trading_pair=PAIR, min_order_size=D(".001"), min_base_amount_increment=D(".001"), min_notional_size=D(5),
    )})
    connector.exchange_symbol_associated_to_pair = AsyncMock(return_value="ETHUSDT")
    connector._api_get = AsyncMock(side_effect=AssertionError("unexpected status lookup"))
    connector._all_trade_updates_for_order = AsyncMock(side_effect=AssertionError("unexpected fill lookup"))
    config = DCAExecutorConfig(id="case", timestamp=123, connector_name="binance", trading_pair=PAIR,
                               side=TradeType.BUY, amounts_quote=[D(100)], prices=[D(100)], take_profit=D(".01"))
    with patch.object(DCAExecutor, "get_price", return_value=D(100)), patch("asyncio.sleep", new=AsyncMock()):
        value = DCAExecutor(strategy, config)
        value._status = RunnableStatus.RUNNING
        value.close_type = CloseType.TAKE_PROFIT
        value.place_order = Mock(side_effect=["close-1", "close-2", "close-3"])
        yield value


def trade(order, quantity, *, trade_id="1", fee="0", asset="ETH", price="100"):
    return TradeUpdate(trade_id=trade_id, client_order_id=order.client_order_id, exchange_order_id=order.exchange_order_id,
                       trading_pair=PAIR, fill_timestamp=101, fill_price=D(price), fill_base_amount=D(quantity),
                       fill_quote_amount=D(quantity) * D(price),
                       fee=DeductedFromReturnsTradeFee(flat_fees=[TokenAmount(token=asset, amount=D(fee))]))


def tracked(client, side, total, filled, *, state=OrderState.FILLED, fee="0", asset="ETH", price="100"):
    t = TrackedOrder(client)
    t.order = InFlightOrder(client_order_id=client, exchange_order_id="ex-" + client, trading_pair=PAIR, trade_type=side,
                            order_type=OrderType.LIMIT if side == TradeType.BUY else OrderType.MARKET,
                            initial_state=state, amount=D(total), price=D(price), creation_timestamp=100)
    if D(filled):
        t.order.update_with_trade_update(trade(t.order, filled, fee=fee, asset=asset, price=price))
    return t


def exchange_reply(order, status, executed):
    return {"orderId": order.exchange_order_id, "clientOrderId": order.client_order_id,
            "status": status, "symbol": "ETHUSDT", "executedQty": executed, "side": order.trade_type.name,
            "type": order.order_type.name, "price": str(order.price), "time": 100_000, "origQty": str(order.amount)}


def tick(executor):
    asyncio.run(executor.control_task())


@pytest.mark.parametrize("side,connector_name,fee,asset,amount", [
    (TradeType.BUY, "binance", ".001", "ETH", ".999"),
    (TradeType.BUY, "binance", ".001", "USDT", "1"),
    (TradeType.BUY, "binance", ".001", "BNB", "1"),
    (TradeType.BUY, "binance", "0", "ETH", "1"),
    (TradeType.SELL, "binance", ".001", "ETH", "1"),
    (TradeType.BUY, "binance_perpetual", ".001", "ETH", "1"),
])
def test_only_actual_base_commission_reduces_spot_buy_close(executor, side, connector_name, fee, asset, amount):
    executor.connectors[connector_name] = executor.connectors["binance"]
    executor.config.side, executor.config.connector_name = side, connector_name
    opened = tracked("entry", side, "1", "1", fee=fee, asset=asset)
    executor._open_orders.append(opened)
    duplicate = next(iter(opened.order.order_fills.values()))
    assert not opened.order.update_with_trade_update(duplicate)
    executor.place_close_order_and_cancel_open_orders()
    assert executor.open_filled_amount == 1
    assert executor.place_order.call_args.kwargs["amount"] == D(amount)
    assert executor.place_order.call_args.kwargs["order_type"] == OrderType.MARKET
    executor.place_close_order_and_cancel_open_orders()
    executor.place_order.assert_called_once()


def test_late_entry_fill_and_its_base_fee_reconciled_after_cancel(executor):
    entry = tracked("entry", TradeType.BUY, "1", ".6", state=OrderState.PARTIALLY_FILLED)
    executor._open_orders = [entry]
    executor.place_close_order_and_cancel_open_orders()
    executor.early_stop()  # A repeated stop must preserve the original close reason.
    executor.place_order.assert_not_called()
    executor._strategy.cancel.assert_called_once()
    conn = executor.connectors["binance"]
    first = next(iter(entry.order.order_fills.values()))
    late = trade(entry.order, ".2", trade_id="2", fee=".001")
    conn._api_get.side_effect = [exchange_reply(entry.order, "CANCELED", ".8")] * 2
    conn._all_trade_updates_for_order.side_effect = [[first], [first, late]]
    with patch("time.monotonic", return_value=1000):
        tick(executor)
    executor.place_order.assert_not_called()
    with patch("time.monotonic", return_value=1003):
        tick(executor)
    assert entry.executed_amount_base == D(".8")
    executor.place_order.assert_called_once()
    assert executor.place_order.call_args.kwargs["amount"] == D(".799")
    assert executor.close_type == CloseType.TAKE_PROFIT
    assert conn._api_get.call_args.kwargs["params"] == {"symbol": "ETHUSDT", "orderId": "ex-entry"}


def test_terminal_partial_close_conserves_all_fills_and_never_repeats_pending_order(executor):
    executor._open_orders = [tracked("entry", TradeType.BUY, "1", "1")]
    executor.place_close_order_and_cancel_open_orders()
    conn = executor.connectors["binance"]
    first = tracked("close-1", TradeType.SELL, "1", ".6", state=OrderState.CANCELED, fee=".2", asset="USDT")
    conn._order_tracker.fetch_order.return_value = first.order
    event = SellOrderCreatedEvent(101, OrderType.MARKET, PAIR, D(1), D(100), "close-1", 100, "ex-close-1")
    executor.process_order_created_event(0, conn, event)
    conn._order_tracker.fetch_order.return_value = None
    conn._api_get.side_effect = [exchange_reply(first.order, "CANCELED", ".6")]
    tick(executor)
    executor.place_close_order(D(100))
    assert [call.kwargs["amount"] for call in executor.place_order.call_args_list] == [D(1), D(".4")]
    assert executor.close_filled_amount == D(".6") and len(executor.active_close_orders) == 1
    executor._close_orders[1] = tracked("close-2", TradeType.SELL, ".4", ".4", price="105", fee=".1", asset="USDT")
    tick(executor)
    assert executor.status == RunnableStatus.TERMINATED and executor.close_type == CloseType.TAKE_PROFIT
    assert executor.close_filled_amount == D(1) and executor.close_price == D(102)
    assert executor.close_filled_amount_quote == 102 and executor.filled_amount_quote == 202
    assert executor.cum_fees_quote == D(".3") and executor.net_pnl_quote == D("1.7")
    assert executor.get_custom_info()["order_ids"] == ["entry", "close-1", "close-2"]
    assert {row["client_order_id"] for row in executor._collect_held_position_orders()} == {"entry", "close-1", "close-2"}


def test_restores_missing_close_order_by_original_id_and_verifies_fill_history(executor):
    original = tracked("old-close", TradeType.SELL, "1", ".8", state=OrderState.CANCELED)
    executor._open_orders = [tracked("entry", TradeType.BUY, "1", "1")]
    executor._close_orders = [TrackedOrder("old-close")]
    executor._status = RunnableStatus.SHUTTING_DOWN
    conn = executor.connectors["binance"]
    conn._api_get.side_effect = [TimeoutError(), exchange_reply(original.order, "CANCELED", ".8")]
    conn._all_trade_updates_for_order.side_effect = [[*original.order.order_fills.values()]]
    with patch("time.monotonic", return_value=1000):
        tick(executor)
    executor.place_order.assert_not_called()
    with patch("time.monotonic", return_value=1004):
        tick(executor)
    assert conn._api_get.call_args.kwargs["params"] == {"symbol": "ETHUSDT", "origClientOrderId": "old-close"}
    assert executor.close_filled_amount == D(".8") and executor.place_order.call_args.kwargs["amount"] == D(".2")


def test_legacy_aggregate_without_fee_detail_rebuilds_once_and_ignores_stale_callback(executor):
    entry = tracked("old-entry", TradeType.BUY, "1", "1", fee=".001")
    complete = next(iter(entry.order.order_fills.values()))
    entry.order.order_fills.clear()  # Legacy tracker retained the aggregate only.
    stale_order = entry.order
    executor._open_orders = [entry]
    executor.place_close_order_and_cancel_open_orders()
    executor.place_order.assert_not_called()
    conn = executor.connectors["binance"]
    conn._api_get.side_effect = [exchange_reply(entry.order, "FILLED", "1")]
    conn._all_trade_updates_for_order.side_effect = [[complete]]
    tick(executor)
    assert executor.place_order.call_args.kwargs["amount"] == D(".999")
    assert entry.executed_amount_base == 1
    conn._order_tracker.process_trade_update.assert_not_called()
    conn._order_tracker.fetch_order.return_value = stale_order
    executor.update_tracked_orders_with_order_id("old-entry")
    assert executor.close_target_amount == D(".999")
    executor.place_order.assert_called_once()


def test_mismatched_exchange_identity_blocks_replacement(executor):
    executor._open_orders = [tracked("entry", TradeType.BUY, "1", "1")]
    close = tracked("old-close", TradeType.SELL, "1", ".6", state=OrderState.CANCELED)
    executor._close_orders = [close]
    executor._status = RunnableStatus.SHUTTING_DOWN
    conn = executor.connectors["binance"]
    conn._api_get.side_effect = [{**exchange_reply(close.order, "CANCELED", ".6"), "orderId": "foreign"}]
    tick(executor)
    executor.place_order.assert_not_called()
    conn._all_trade_updates_for_order.assert_not_awaited()
    assert executor.status == RunnableStatus.SHUTTING_DOWN


def test_failed_entry_waits_for_original_identity_then_retries_only_a_verified_zero(executor):
    entry = tracked("entry", TradeType.BUY, "1", "0", state=OrderState.FAILED)
    executor._open_orders = [entry]
    conn = executor.connectors["binance"]
    err = MarketOrderFailureEvent(101, "entry", OrderType.LIMIT, "submission outcome unknown", "TimeoutError")
    executor.process_order_failed_event(0, conn, err)
    conn._api_get.side_effect = [TimeoutError(), exchange_reply(entry.order, "CANCELED", "0")]
    with patch("time.monotonic", return_value=1000):
        tick(executor)
    executor.place_order.assert_not_called()
    with patch("time.monotonic", return_value=1004):
        tick(executor)
    assert executor._current_retries == 1 and entry in executor._failed_orders
    assert executor.place_order.call_args.kwargs["side"] == TradeType.BUY


def test_zero_fill_retries_only_once_per_attempt_and_honors_limit(executor):
    executor._open_orders = [tracked("entry", TradeType.BUY, "1", "1")]
    executor._max_retries = 2
    executor.place_close_order_and_cancel_open_orders()
    conn = executor.connectors["binance"]
    for attempt in (1, 2):
        order = tracked(f"close-{attempt}", TradeType.SELL, "1", "0", state=OrderState.CANCELED)
        executor._close_orders[-1] = order
        conn._api_get.side_effect = [exchange_reply(order.order, "CANCELED", "0")]
        tick(executor)
        executor.evaluate_max_retries()
    assert executor.place_order.call_count == 2
    assert executor.status == RunnableStatus.TERMINATED and executor.close_type == CloseType.FAILED


def test_explicit_base_percent_and_base_commission_on_partial_close(executor):
    opened = tracked("entry", TradeType.BUY, "1", "1")
    fill = next(iter(opened.order.order_fills.values()))
    opened.order.order_fills[fill.trade_id] = fill._replace(
        fee=DeductedFromReturnsTradeFee(percent=D(".001"), percent_token="ETH"))
    executor._open_orders = [opened]
    partial = tracked("sale", TradeType.SELL, ".999", ".6", state=OrderState.CANCELED, fee=".002")
    executor._close_orders = [partial]
    executor._status = RunnableStatus.SHUTTING_DOWN
    executor.connectors["binance"]._api_get.side_effect = [exchange_reply(partial.order, "CANCELED", ".6")]
    tick(executor)
    assert executor.place_order.call_args.kwargs["amount"] == D(".397")


@pytest.mark.parametrize("quantity,expected", [(".0004", ".0004"), (".0309", ".0309"), (".0509", None)])
def test_untradeable_dust_or_floor_and_exact_minimum_notional(executor, quantity, expected):
    executor._open_orders = [tracked("entry", TradeType.BUY, quantity, quantity)]
    executor.place_close_order_and_cancel_open_orders()
    if expected:
        executor.place_order.assert_not_called()
        assert executor.status == RunnableStatus.TERMINATED and executor.close_type == CloseType.TAKE_PROFIT
        assert executor.get_custom_info()["dust_residual"] == D(expected)
    else:
        assert executor.place_order.call_args.kwargs["amount"] == D(".050")
        executor._close_orders[0] = tracked("close-1", TradeType.SELL, ".050", ".050")
        tick(executor)
        assert executor.get_custom_info()["dust_residual"] == D(".0009")


def test_failed_ack_does_not_release_amount_until_definitive_rejection(executor):
    executor._open_orders = [tracked("entry", TradeType.BUY, "1", "1")]
    executor.place_close_order_and_cancel_open_orders()
    ambiguous = MarketOrderFailureEvent(101, "close-1", OrderType.MARKET, "POST timed out", "TimeoutError")
    for _ in range(2):
        executor.process_order_failed_event(0, executor.connectors["binance"], ambiguous)
        executor.place_close_order(D(100))
    executor.place_order.assert_called_once()
    assert executor._current_retries == 0
    rejected = ambiguous._replace(error_type="ValueError", error_message="Below minimum. The order will not be created.")
    for _ in range(2):
        executor.process_order_failed_event(0, executor.connectors["binance"], rejected)
    tick(executor)
    assert executor._current_retries == 1
    assert executor.place_order.call_count == 2


def test_missing_price_or_submission_ack_never_becomes_dust_or_a_second_sell(executor):
    executor._open_orders = [tracked("entry", TradeType.BUY, "1", "1")]
    with patch.object(DCAExecutor, "get_price", return_value=D("NaN")):
        executor.place_close_order_and_cancel_open_orders()
    assert executor.status == RunnableStatus.SHUTTING_DOWN and executor._dust_residual == 0
    executor.place_order.assert_not_called()
    executor.place_order.side_effect = TimeoutError()
    tick(executor)
    tick(executor)
    executor.place_order.assert_called_once()
    assert executor.get_custom_info()["close_submission_unknown"] is True


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="P1: funded executor at zero PnL is flagged inactive for refresh")
def test_funded_position_remains_trading_at_break_even(executor):
    executor._open_orders = [tracked("entry", TradeType.BUY, "1", "1")]
    assert executor.is_trading


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="P1: the live LIMIT take-profit profile still submits MARKET")
def test_live_limit_take_profit_order_type(executor):
    executor._open_orders = [tracked("entry", TradeType.BUY, "1", "1")]
    with patch.object(DCAExecutor, "net_pnl_pct", new_callable=PropertyMock, return_value=D(".02")):
        executor.control_take_profit()
    assert executor.place_order.call_args.kwargs["order_type"] == OrderType.LIMIT
