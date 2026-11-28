import asyncio
import json
import logging
import time
from decimal import Decimal
from typing import Dict, List, Optional, Union

from hummingbot.connector.connector_base import ConnectorBase
from hummingbot.connector.exchange.binance import binance_constants as BINANCE
from hummingbot.connector.markets_recorder import MarketsRecorder
from hummingbot.core.data_type.common import OrderType, PositionAction, PriceType, TradeType
from hummingbot.core.data_type.in_flight_order import InFlightOrder, OrderState
from hummingbot.core.data_type.order_candidate import OrderCandidate, PerpetualOrderCandidate
from hummingbot.core.event.events import (
    BuyOrderCreatedEvent,
    MarketOrderFailureEvent,
    OrderFilledEvent,
    SellOrderCreatedEvent,
)
from hummingbot.logger import HummingbotLogger
from hummingbot.strategy.strategy_v2_base import StrategyV2Base
from hummingbot.strategy_v2.executors.dca_executor.data_types import DCAExecutorConfig, DCAMode
from hummingbot.strategy_v2.executors.executor_base import ExecutorBase
from hummingbot.strategy_v2.models.base import RunnableStatus
from hummingbot.strategy_v2.models.executors import CloseType, TrackedOrder


class DCAExecutor(ExecutorBase):
    _logger = None

    @classmethod
    def logger(cls) -> HummingbotLogger:
        if cls._logger is None:
            cls._logger = logging.getLogger(__name__)
        return cls._logger

    def __init__(self, strategy: StrategyV2Base, config: DCAExecutorConfig, update_interval: float = 1.0,
                 max_retries: int = 15):
        # validate amounts and prices
        if len(config.amounts_quote) != len(config.prices):
            raise ValueError("Amounts and prices lists must have the same length")

        # Initialize super class
        super().__init__(strategy=strategy, connectors=[config.connector_name], config=config,
                         update_interval=update_interval, max_retries=max_retries)
        self.config: DCAExecutorConfig = config

        # validate amounts with exchange trading rules
        if self.is_any_amount_lower_than_min_order_size():
            self.close_execution_by(CloseType.FAILED)
            trading_rules = self.get_trading_rules(connector_name=config.connector_name, trading_pair=config.trading_pair)
            self.logger().error("Please increase the amount of the order:"
                                f"- Current amounts quote: {config.amounts_quote} | Min notional size: {trading_rules.min_notional_size}"
                                f"- Current amounts base: {[amount / price for amount, price in zip(config.amounts_quote, config.prices)]} | Min order size: {trading_rules.min_order_size}")
        # set default bounds
        self.n_levels = len(config.amounts_quote)
        if self.config.mode == DCAMode.TAKER and not self.config.activation_bounds:
            self.config.activation_bounds = [Decimal("0.0001"), Decimal("0.005")]  # 0.01% and 0.5%

        # executors tracking
        self._open_orders: List[TrackedOrder] = []
        self._close_orders: List[TrackedOrder] = []  # for now will be just one order but we can have multiple
        self._failed_orders: List[TrackedOrder] = []
        self._settled_orders = set()
        self._cancel_requested_at = {}
        self._last_order_check = {}
        self._unconfirmed_open_failures = set()
        self._close_submission_unknown = False
        self._dust_residual = Decimal("0")
        self._management_level_orders = {}
        self._trailing_stop_trigger_pct: Optional[Decimal] = None

        # used to track the total amount filled that is updated by the event in case that the InFlightOrder is
        # not available
        self._total_executed_amount_backup: Decimal = Decimal("0")
        self._first_fill_timestamp: Optional[float] = None
        self._stop_loss_trigger_timestamp: Optional[float] = None
        self._stop_loss_snapshot_persisted = False

    @property
    def active_open_orders(self) -> List[TrackedOrder]:
        return self._open_orders

    @property
    def active_close_orders(self) -> List[TrackedOrder]:
        return [tracked for tracked in self._close_orders if not self._order_settled(tracked)]

    @property
    def open_order_type(self) -> OrderType:
        return OrderType.LIMIT if self.config.mode == DCAMode.MAKER else OrderType.MARKET

    @property
    def close_order_type(self) -> OrderType:
        return OrderType.MARKET

    @property
    def open_filled_amount(self) -> Decimal:
        return sum([order.executed_amount_base for order in self.active_open_orders])

    @property
    def open_filled_amount_quote(self) -> Decimal:
        return self.open_filled_amount * self.current_position_average_price

    @property
    def close_filled_amount(self) -> Decimal:
        return sum((order.executed_amount_base for order in self._close_orders), Decimal("0"))

    @property
    def close_target_amount(self) -> Decimal:
        gross = self.open_filled_amount
        if self.config.side != TradeType.BUY or self.is_perpetual_connector(self.config.connector_name):
            return gross
        base = self.config.trading_pair.split("-")[0]
        # Include an actual base commission on a partial closing sale as well.
        fee = Decimal("0")
        for tracked in self._open_orders + self._close_orders:
            if tracked.order:
                for fill in tracked.order.order_fills.values():
                    fee += sum(charge.amount for charge in fill.fee.flat_fees if charge.token == base)
                    if fill.fee.percent_token == base:
                        fee += fill.fill_base_amount * fill.fee.percent
        return gross - fee

    @property
    def close_filled_amount_quote(self) -> Decimal:
        return sum((order.executed_amount_quote for order in self._close_orders), Decimal("0"))

    @property
    def filled_amount(self) -> Decimal:
        return self.open_filled_amount + self.close_filled_amount

    @property
    def filled_amount_quote(self) -> Decimal:
        return self.open_filled_amount_quote + self.close_filled_amount_quote

    @property
    def max_amount_quote(self) -> Decimal:
        return sum(self.config.amounts_quote)

    @property
    def unrealized_pnl_when_last_order_filled(self) -> Decimal:
        last_order_price = self.max_price if self.config.side == TradeType.SELL else self.min_price
        distance_from_last_order_to_break_even = abs(last_order_price - self.target_position_average_price) / \
            self.target_position_average_price
        return self.max_amount_quote * distance_from_last_order_to_break_even

    @property
    def end_time(self):
        if not self.config.time_limit:
            return None
        if self.config.time_limit_from_first_fill:
            first_fill = self.first_fill_timestamp
            if first_fill is None:
                return None
            return first_fill + self.config.time_limit
        return self.config.timestamp + self.config.time_limit

    @property
    def first_fill_timestamp(self) -> Optional[float]:
        if self._first_fill_timestamp is not None:
            return self._first_fill_timestamp
        timestamps = []
        for tracked_order in self._open_orders:
            order = tracked_order.order
            if order is None or tracked_order.executed_amount_base <= Decimal("0"):
                continue
            for fill in getattr(order, "order_fills", {}).values():
                fill_timestamp = getattr(fill, "fill_timestamp", None)
                if fill_timestamp is not None:
                    timestamps.append(float(fill_timestamp))
        if timestamps:
            self._first_fill_timestamp = min(timestamps)
        elif self.open_filled_amount > Decimal("0"):
            # Conservative recovery fallback: never extend an already-open
            # position beyond the original executor deadline when exact fill
            # history is unavailable after a process restart.
            self._first_fill_timestamp = float(self.config.timestamp)
        return self._first_fill_timestamp

    @property
    def is_expired(self):
        return self.end_time and self.end_time <= self._strategy.current_timestamp

    @property
    def min_price(self) -> Decimal:
        return min(self.config.prices)

    @property
    def max_price(self) -> Decimal:
        return max(self.config.prices)

    @property
    def max_loss_quote(self) -> Decimal:
        # TODO: refactor the ExecutorBase class to handle max loss in pct and quote asset since some strategies like
        #  arbitrage and XEMM will need a more complex calculation
        sl = self.config.stop_loss if self.config.stop_loss else Decimal("0")
        return self.max_amount_quote * sl

    @property
    def current_market_price(self):
        """
        This method is responsible for getting the current market price to be used as a reference for control barriers
        """
        price_type = PriceType.BestBid if self.config.side == TradeType.BUY else PriceType.BestAsk
        return self.get_price(self.config.connector_name, self.config.trading_pair, price_type=price_type)

    @property
    def close_price(self):
        """
        This method is responsible for getting the close price, if the executor is active, it will return the current
        market price, otherwise it will return the average price of the closed orders
        """
        if self.status == RunnableStatus.TERMINATED and self.close_filled_amount > 0:
            return self.close_filled_amount_quote / self.close_filled_amount
        else:
            return self.current_market_price

    @property
    def current_position_average_price(self) -> Decimal:
        return sum([order.average_executed_price * order.executed_amount_base for order in self._open_orders]) / \
            self.open_filled_amount if self._open_orders and self.open_filled_amount > Decimal("0") else Decimal("0")

    @property
    def target_position_average_price(self) -> Decimal:
        return sum([price * amount for price, amount in
                    zip(self.config.prices, self.config.amounts_quote)]) / self.max_amount_quote

    @property
    def trade_pnl_pct(self):
        """
        This method is responsible for calculating the trade pnl (Pure pnl without fees)
        """
        if self.current_position_average_price != Decimal("0"):
            if self.config.side == TradeType.BUY:
                return (self.close_price - self.current_position_average_price) / self.current_position_average_price
            else:
                return (self.current_position_average_price - self.close_price) / self.current_position_average_price
        else:
            return Decimal("0")

    @property
    def trade_pnl_quote(self) -> Decimal:
        """
        This method is responsible for calculating the trade pnl in quote asset
        """
        return self.trade_pnl_pct * self.open_filled_amount_quote

    def is_any_amount_lower_than_min_order_size(self):
        """
        This method is responsible for checking if any amount is lower than the minimum order size
        """
        notional_size_check = any([amount < self.connectors[self.config.connector_name].trading_rules[self.config.trading_pair].min_notional_size for amount in self.config.amounts_quote])
        base_amount_size_check = any([amount / price < self.connectors[self.config.connector_name].trading_rules[self.config.trading_pair].min_order_size for amount, price in zip(self.config.amounts_quote, self.config.prices)])
        return notional_size_check or base_amount_size_check

    def get_net_pnl_quote(self) -> Decimal:
        """
        This method is responsible for calculating the net pnl in quote asset
        """
        return self.trade_pnl_quote - self.cum_fees_quote

    def get_net_pnl_pct(self) -> Decimal:
        """
        This method is responsible for calculating the net pnl percentage
        """
        return self.net_pnl_quote / self.open_filled_amount_quote if self.open_filled_amount_quote > Decimal("0") else Decimal("0")

    def get_cum_fees_quote(self) -> Decimal:
        """
        This method is responsible for calculating the cumulative fees in quote asset
        """
        all_orders = self._open_orders + self._close_orders
        return sum([order.cum_fees_quote for order in all_orders])

    async def on_start(self):
        await super().on_start()
        if self.is_expired:
            self.close_execution_by(CloseType.EXPIRED)

    @property
    def all_open_orders_executed(self) -> bool:
        """
        This method is responsible for checking if all orders are completed
        """
        return all([order.is_done for order in self._open_orders]) and len(self._open_orders) == self.n_levels

    async def validate_sufficient_balance(self):
        """
        This method is responsible for checking the budget
        """
        order_candidates = []
        for amount_quote, price in zip(self.config.amounts_quote, self.config.prices):
            amount_base = amount_quote / price
            is_maker = self.config.mode == DCAMode.MAKER
            if self.is_perpetual_connector(self.config.connector_name):
                order_candidate = PerpetualOrderCandidate(
                    trading_pair=self.config.trading_pair,
                    is_maker=is_maker,
                    order_type=self.open_order_type,
                    order_side=self.config.side,
                    amount=amount_base,
                    price=price,
                    leverage=Decimal(self.config.leverage),
                )
            else:
                order_candidate = OrderCandidate(
                    trading_pair=self.config.trading_pair,
                    is_maker=is_maker,
                    order_type=self.open_order_type,
                    order_side=self.config.side,
                    amount=amount_base,
                    price=price,
                )
            order_candidates.append(order_candidate)
        adjusted_order_candidates = self.adjust_order_candidates(self.config.connector_name, order_candidates)
        if any([order_candidate.amount == Decimal("0") for order_candidate in adjusted_order_candidates]):
            self.close_execution_by(CloseType.INSUFFICIENT_BALANCE)
            self.logger().error("Not enough budget to create DCA.")

    async def control_task(self):
        """
        This task is responsible for creating and closing position executors
        """
        if self.status == RunnableStatus.RUNNING:
            if self._unconfirmed_open_failures:
                await self._reconcile_open_failures()
            if not self._unconfirmed_open_failures and self._current_retries < self._max_retries:
                self.control_open_order_process()
            self.control_barriers()
        elif self.status == RunnableStatus.SHUTTING_DOWN:
            await self.control_shutdown_process()

    def control_open_order_process(self):
        """
        This method is responsible for controlling the opening process
        """
        next_level = len(self._open_orders)
        if next_level < self.n_levels:
            close_price = self.get_price(connector_name=self.config.connector_name,
                                         trading_pair=self.config.trading_pair)
            order_price = self.config.prices[next_level]
            if self._is_within_activation_bounds(order_price, close_price) and not self.is_expired:
                self.create_dca_order(level=next_level)

    def create_dca_order(self, level: int):
        """
        This method is responsible for creating a new DCA order
        """
        price = self.config.prices[level]
        amount = self.config.amounts_quote[level] / price
        order_id = self.place_order(connector_name=self.config.connector_name,
                                    trading_pair=self.config.trading_pair, order_type=self.open_order_type,
                                    side=self.config.side, amount=amount, price=price,
                                    position_action=PositionAction.OPEN)
        if order_id:
            tracked = TrackedOrder(order_id=order_id)
            self._open_orders.append(tracked)
            self._management_level_orders[order_id] = (level, tracked)

    def control_barriers(self):
        """
        This method is responsible for controlling the active executors
        """
        self.control_stop_loss()
        if self.status != RunnableStatus.RUNNING:
            return
        self.control_trailing_stop()
        if self.status != RunnableStatus.RUNNING:
            return
        self.control_take_profit()
        if self.status != RunnableStatus.RUNNING:
            return
        self.control_time_limit()

    def control_time_limit(self):
        if self.is_expired:
            self.close_type = CloseType.TIME_LIMIT
            self.place_close_order_and_cancel_open_orders()

    def control_stop_loss(self):
        """
        This method is responsible for controlling the stop loss. In order to trigger the stop loss all the orders must
        be completed and the net pnl must be lower than the stop loss. If it's maker mode, the stop loss will be
        triggered if the net pnl is lower than the stop loss and all the orders were executed, otherwise the stop loss
        will be triggered if the net pnl is lower than the stop loss.
        """
        if self.config.stop_loss and self.open_filled_amount > Decimal("0"):
            if self.config.mode == DCAMode.MAKER:
                protected = (
                    self.config.stop_loss_on_partial_fills
                    or self.all_open_orders_executed
                )
                if protected and self.net_pnl_pct <= -self.config.stop_loss:
                    self._record_stop_loss_trigger()
                    self.place_close_order_and_cancel_open_orders()
            else:
                if self.net_pnl_quote <= -self.max_loss_quote:
                    self._record_stop_loss_trigger()
                    self.place_close_order_and_cancel_open_orders()

    def _record_stop_loss_trigger(self) -> None:
        """Durably expose STOP_LOSS before the executor retention buffer flushes.

        StrategyV2 normally keeps a buffer of recently closed executors in memory
        and only writes older rows to SQLite.  The external live Guard cannot see
        that memory, so a fresh stop could otherwise be invisible for many hours.
        Persisting this snapshot at the trigger gives the Guard an immediate,
        idempotent event source.  The terminal snapshot overwrites the same row.
        """
        if self.close_type == CloseType.STOP_LOSS and self._stop_loss_trigger_timestamp is not None:
            return
        self.close_type = CloseType.STOP_LOSS
        self._stop_loss_trigger_timestamp = float(self._strategy.current_timestamp)
        try:
            MarketsRecorder.get_instance().store_or_update_executor(self)
            self._stop_loss_snapshot_persisted = True
        except Exception:
            # Order protection must continue even if observability storage is
            # temporarily unavailable. The normal orchestrator flush remains a
            # secondary persistence path.
            self.logger().exception(
                "Failed to persist DCA STOP_LOSS trigger snapshot for %s",
                self.config.id,
            )

    def control_trailing_stop(self):
        """
        This method is responsible for controlling the trailing stop. In order to activated the trailing stop the net
        pnl must be higher than the activation price delta. Once the trailing stop is activated, the trailing stop trigger
        will be the activation price delta minus the trailing delta and the stop loss will be triggered if the net pnl
        is lower than the trailing stop trigger. the value of the trailing stop trigger will be updated if the net pnl
        minus the trailing delta is higher than the current value of the trailing stop trigger.
        """
        if self.config.trailing_stop:
            net_pnl_pct = self.get_net_pnl_pct()
            if not self._trailing_stop_trigger_pct:
                if net_pnl_pct > self.config.trailing_stop.activation_price:
                    self._trailing_stop_trigger_pct = net_pnl_pct - self.config.trailing_stop.trailing_delta
            else:
                if net_pnl_pct < self._trailing_stop_trigger_pct:
                    self.close_type = CloseType.TRAILING_STOP
                    self.place_close_order_and_cancel_open_orders()
                if net_pnl_pct - self.config.trailing_stop.trailing_delta > self._trailing_stop_trigger_pct:
                    self._trailing_stop_trigger_pct = net_pnl_pct - self.config.trailing_stop.trailing_delta

    def control_take_profit(self):
        """
        This method is responsible for controlling the take profit. In order to trigger the take profit all the orders must
        be completed and the net pnl must be higher than the take profit. Take profit order is limit type only, if you
        want to use market order, you can use trailing stop instead.
        """
        if self.config.take_profit:
            if self.net_pnl_pct > self.config.take_profit:
                self.close_type = CloseType.TAKE_PROFIT
                self.place_close_order_and_cancel_open_orders()

    def early_stop(self, keep_position: bool = False):
        """
        This method allows strategy to stop the executor early.
        """
        if keep_position:
            self.close_type = CloseType.POSITION_HOLD
            self.cancel_open_orders()
            self.stop()
        elif self.status != RunnableStatus.SHUTTING_DOWN:
            self.close_type = CloseType.EARLY_STOP
            self.place_close_order_and_cancel_open_orders()

    def _collect_held_position_orders(self) -> List[Dict]:
        """Snapshot residual exposure for a forced stop at the shutdown deadline.

        Every open- and close-side fill is reported; the position store nets them by
        side, so a partially-closed DCA resolves to its remaining exposure.
        """
        held = list(self._held_position_orders)
        seen = {order.get("client_order_id") for order in held}
        for tracked in self._open_orders + self._close_orders:
            if (tracked.order and tracked.executed_amount_base > Decimal("0")
                    and tracked.order.client_order_id not in seen):
                seen.add(tracked.order.client_order_id)
                held.append(tracked.order.to_json())
        return held

    def place_close_order_and_cancel_open_orders(self, price: Decimal = Decimal("NaN")):
        """
        This method is responsible for placing the close order
        """
        self._status = RunnableStatus.SHUTTING_DOWN
        self.close_timestamp = self._strategy.current_timestamp
        self.cancel_open_orders()
        self.place_close_order(price)

    def close_execution_by(self, close_type):
        self.close_type = close_type
        self.close_timestamp = self._strategy.current_timestamp
        self.stop()
        if self._stop_loss_snapshot_persisted:
            try:
                MarketsRecorder.get_instance().store_or_update_executor(self)
            except Exception:
                self.logger().exception(
                    "Failed to persist terminal DCA STOP_LOSS snapshot for %s",
                    self.config.id,
                )

    def place_close_order(self, price):
        if (self._close_submission_unknown or any(not self._order_settled(order) for order in self._open_orders)
                or self.active_close_orders):
            return
        remaining = self.close_target_amount - self.close_filled_amount
        if remaining <= 0:
            self.close_execution_by(self.close_type)
            return
        connector = self.connectors[self.config.connector_name]
        rule = self.get_trading_rules(self.config.connector_name, self.config.trading_pair)
        amount = connector.quantize_order_amount(self.config.trading_pair, remaining)
        if not amount.is_finite() or amount < 0 or amount > remaining:
            raise ValueError("Invalid quantized DCA close quantity")
        if amount > 0 and amount >= rule.min_order_size and rule.min_notional_size > 0:
            reference = self.current_market_price
            if not reference.is_finite() or reference <= 0:
                return  # Missing quotes cannot establish dust.
            below_notional = amount * reference < rule.min_notional_size
        else:
            below_notional = False
        if amount <= 0 or amount < rule.min_order_size or below_notional:
            self._dust_residual = remaining
            self.close_execution_by(self.close_type)
            return
        # A submission with no client ID cannot be repeated safely.
        self._close_submission_unknown = True
        try:
            order_id = self.place_order(
                connector_name=self.config.connector_name,
                trading_pair=self.config.trading_pair,
                order_type=OrderType.MARKET,
                amount=amount,
                price=price,
                side=TradeType.SELL if self.config.side == TradeType.BUY else TradeType.BUY,
                position_action=PositionAction.CLOSE,
            )
        except Exception:
            self.logger().exception("DCA close submission has an unknown outcome for %s", self.config.id)
            return
        if order_id:
            self._close_orders.append(TrackedOrder(order_id=order_id))
            self._close_submission_unknown = False

    def cancel_open_orders(self):
        now = time.monotonic()
        for tracked_order in self._open_orders:
            order = tracked_order.order
            if (order and order.is_open and not order.is_pending_cancel_confirmation and not self._order_settled(tracked_order)
                    and now - self._cancel_requested_at.get(tracked_order.order_id, float("-inf")) >= 5):
                self._cancel_requested_at[tracked_order.order_id] = now
                self._strategy.cancel(connector_name=self.config.connector_name, trading_pair=self.config.trading_pair,
                                      order_id=tracked_order.order_id)

    def _is_within_activation_bounds(self, order_price: Decimal, close_price: Decimal) -> bool:
        """
        This method is responsible for checking if the order is within the activation bounds
        """
        activation_bounds = self.config.activation_bounds
        if self.config.mode == DCAMode.MAKER:
            if activation_bounds:
                if self.config.side == TradeType.BUY:
                    return order_price > close_price * (1 - activation_bounds[0])
                else:
                    return order_price < close_price * (1 + activation_bounds[0])
            else:
                return True
        elif self.config.mode == DCAMode.TAKER:
            # Taker mode requires activation bounds for safety. Default to 0.01% and 0.5% if not provided.
            if self.config.side == TradeType.BUY:
                min_price_to_buy = order_price * (1 - activation_bounds[0])
                max_price_to_buy = order_price * (1 + activation_bounds[1])
                return min_price_to_buy < close_price < max_price_to_buy
            else:
                min_price_to_sell = order_price * (1 - activation_bounds[1])
                max_price_to_sell = order_price * (1 + activation_bounds[0])
                return min_price_to_sell < close_price < max_price_to_sell

    def _order_settled(self, tracked):
        if tracked.order_id in self._settled_orders:
            return True
        order = tracked.order
        if order is None:
            return False
        if self.config.connector_name not in {"binance", "binance_us"}:
            return order.is_done
        if order.current_state not in {OrderState.FILLED, OrderState.COMPLETED}:
            return False
        # A FILLED status can arrive before the fee-bearing trade updates.
        has_full_amount = (order.is_filled if order.current_state == OrderState.COMPLETED
                           else order.executed_amount_base == order.amount)
        return has_full_amount and sum(fill.fill_base_amount for fill in order.order_fills.values()) == order.executed_amount_base

    async def _settle_binance_order(self, tracked, connector):
        """Verify partially filled and cancelled orders by their original exchange identity."""
        symbol = await connector.exchange_symbol_associated_to_pair(trading_pair=self.config.trading_pair)
        exchange_id = tracked.order.exchange_order_id if tracked.order else None
        identity = {"orderId": exchange_id} if exchange_id else {"origClientOrderId": tracked.order_id}
        row = await connector._api_get(path_url=BINANCE.ORDER_PATH_URL,
                                       params={"symbol": symbol, **identity},
                                       is_auth_required=True, limit_id=BINANCE.ORDER_PATH_URL)
        close_side = TradeType.SELL if self.config.side == TradeType.BUY else TradeType.BUY
        side = self.config.side if tracked in self._open_orders else close_side
        if (row["symbol"] != symbol or row["side"] != side.name
                or (exchange_id and exchange_id != str(row["orderId"]))
                or (not exchange_id and row["clientOrderId"] != tracked.order_id)):
            raise ValueError("Original DCA order identity mismatch")
        state = BINANCE.ORDER_STATE[row["status"]]
        if tracked.order is None:
            tracked.order = InFlightOrder(
                client_order_id=tracked.order_id, exchange_order_id=str(row["orderId"]),
                trading_pair=self.config.trading_pair, trade_type=side, order_type=OrderType[row["type"]],
                price=Decimal(row["price"]), amount=Decimal(row["origQty"]), creation_timestamp=row["time"] / 1000,
                initial_state=state,
            )
        order = tracked.order
        if state not in {OrderState.FILLED, OrderState.CANCELED, OrderState.FAILED}:
            if not order.is_open:
                tracked.order = InFlightOrder.from_json(order.to_json())
                tracked.order.current_state = state
            return
        executed = Decimal(row["executedQty"])
        if not executed.is_finite() or executed < 0:
            raise ValueError("Invalid cumulative execution on original DCA order")
        previous_fills = sum((fill.fill_base_amount for fill in order.order_fills.values()), Decimal("0"))
        if executed != order.executed_amount_base or executed != previous_fills:
            # Binance's status reply can lead myTrades. Do not size a replacement from an incomplete list.
            if order.exchange_order_id is None:
                order.update_exchange_order_id(str(row["orderId"]))
            fills = {fill.trade_id: fill for fill in await connector._all_trade_updates_for_order(order)}
            if (any(fill.client_order_id != tracked.order_id or fill.exchange_order_id != str(row["orderId"])
                    or fill.trading_pair not in {symbol, self.config.trading_pair}
                    for fill in fills.values()) or sum(fill.fill_base_amount for fill in fills.values()) != executed
                    or not set(order.order_fills).issubset(fills)):
                return
            if previous_fills != order.executed_amount_base:
                # A restored aggregate without its fill details needs an exact private reconstruction.
                restored = order.to_json()
                restored.update(executed_amount_base="0", executed_amount_quote="0", order_fills={})
                order = InFlightOrder.from_json(restored)
            notify_tracker = order is tracked.order
            for fill in fills.values():
                if notify_tracker:
                    connector._order_tracker.process_trade_update(fill)
                order.update_with_trade_update(fill)
            tracked.order = order
        if order.executed_amount_base == executed:
            self._settled_orders.add(tracked.order_id)

    async def _check_original_order(self, tracked):
        if tracked.order is None:
            self.update_tracked_orders_with_order_id(tracked.order_id)
        if self._order_settled(tracked):
            return
        connector = self.connectors[self.config.connector_name]
        if self.config.connector_name in {"binance", "binance_us"}:
            now = time.monotonic()
            if now - self._last_order_check.get(tracked.order_id, float("-inf")) >= 2:
                self._last_order_check[tracked.order_id] = now
                try:
                    await self._settle_binance_order(tracked, connector)
                except (OSError, ValueError, KeyError) as exc:
                    self.logger().warning("Waiting for confirmed DCA order %s (%s)", tracked.order_id, type(exc).__name__)
        elif tracked.order is not None:
            await connector._update_orders_with_error_handler(
                orders=[tracked.order], error_handler=connector._handle_update_error_for_active_order)

    async def _reconcile_open_failures(self):
        for tracked in self._open_orders.copy():
            if tracked.order_id in self._unconfirmed_open_failures:
                await self._check_original_order(tracked)
                if self._order_settled(tracked):
                    self._unconfirmed_open_failures.discard(tracked.order_id)
                    if tracked.executed_amount_base == 0:
                        self._open_orders.remove(tracked)
                        self._failed_orders.append(tracked)
                        self._current_retries += 1

    async def control_shutdown_process(self):
        for tracked in self._open_orders + self._close_orders:
            await self._check_original_order(tracked)
            if (tracked in self._close_orders and self._order_settled(tracked)
                    and tracked.executed_amount_base == 0 and tracked not in self._failed_orders):
                self._failed_orders.append(tracked)
                self._current_retries += 1
        self.cancel_open_orders()
        if self._current_retries < self._max_retries:
            self.place_close_order(Decimal("NaN"))
        await asyncio.sleep(max(0.2, float(self.config.shutdown_retry_seconds)))

    def update_tracked_orders_with_order_id(self, order_id: str):
        all_orders = self._open_orders + self._close_orders
        active_order = next((order for order in all_orders if order.order_id == order_id), None)
        if active_order and order_id not in self._settled_orders:
            in_flight_order = self.get_in_flight_order(self.config.connector_name, order_id)
            if in_flight_order:
                active_order.order = in_flight_order

    def process_order_created_event(self,
                                    event_tag: int,
                                    market: ConnectorBase,
                                    event: Union[BuyOrderCreatedEvent, SellOrderCreatedEvent]):
        """
        This method is responsible for processing the order created event. Here we will add the InFlightOrder to the
        active orders list.
        """
        self.update_tracked_orders_with_order_id(event.order_id)

    def process_order_failed_event(self,
                                   event_tag: int,
                                   market: ConnectorBase,
                                   event: MarketOrderFailureEvent):
        """
        This method is responsible for processing the order failed event. Here we will add the InFlightOrder to the
        failed orders list.
        """
        for orders in (self._open_orders, self._close_orders):
            tracked = next((order for order in orders if order.order_id == event.order_id), None)
            if tracked is None or tracked in self._failed_orders:
                continue
            if self.config.connector_name in {"binance", "binance_us"} and (
                    tracked.executed_amount_base > 0 or (tracked.order and tracked.order.exchange_order_id)
                    or not self._rejected_before_execution(event)):
                # A timeout or a lost-order event can precede a real fill. Keep the
                # original client identity available for exchange reconciliation.
                if orders is self._open_orders and self.status == RunnableStatus.RUNNING:
                    self._unconfirmed_open_failures.add(tracked.order_id)
                return
            self._failed_orders.append(tracked)
            self._settled_orders.add(tracked.order_id)
            if tracked.executed_amount_base == 0 and self.status != RunnableStatus.SHUTTING_DOWN:
                orders.remove(tracked)
            self._current_retries += 1
            self.logger().error("Order %s failed.", event.order_id)

    @staticmethod
    def _rejected_before_execution(event):
        message = event.error_message or ""
        if event.error_type == "ValueError" and "will not be created" in message:
            return True
        try:
            error = json.loads(message.partition("Error: ")[2])
        except ValueError:
            return False
        if not isinstance(error, dict):
            return False
        insufficient = error.get("code") == -2010 and error.get("msg") == "Account has insufficient balance for requested action."
        return error.get("code") in {-1013, -1111} or insufficient

    def evaluate_max_retries(self):
        """
        This method is responsible for evaluating the max retries. If the max retries is reached, the executor will be
        stopped.
        """
        if self._current_retries >= self._max_retries:
            self.close_execution_by(CloseType.FAILED)
            self.logger().error("Max retries reached. Stopping DCA executor.")

    def process_order_filled_event(self, event_tag: int, market: ConnectorBase, event: OrderFilledEvent):
        """
        This method is responsible for processing the order filled event. Here we will update the value of
        _total_executed_amount_backup, that can be used if the InFlightOrder
        is not available.
        """
        if event.order_id in [order.order_id for order in self._open_orders]:
            event_timestamp = getattr(event, "timestamp", None)
            if event_timestamp is not None:
                timestamp = float(event_timestamp)
                if self._first_fill_timestamp is None:
                    self._first_fill_timestamp = timestamp
                else:
                    self._first_fill_timestamp = min(
                        self._first_fill_timestamp, timestamp
                    )
            self._total_executed_amount_backup += event.amount
        self.update_tracked_orders_with_order_id(event.order_id)

    def get_custom_info(self) -> Dict:
        try:
            from scripts.management_trading_snapshot import dca_progress
            management_progress = dca_progress(self)
        except Exception:
            management_progress = None
        return {
            "management_progress": management_progress,
            "side": self.config.side,
            "current_position_average_price": self.current_position_average_price,
            "target_position_average_price": self.target_position_average_price,
            "filled_amount": self.filled_amount,
            "dust_residual": self._dust_residual,
            "close_submission_unknown": self._close_submission_unknown,
            "filled_amount_quote": self.filled_amount_quote,
            "max_amount_quote": self.max_amount_quote,
            "min_price": self.min_price,
            "max_price": self.max_price,
            "max_loss_quote": self.max_loss_quote,
            "current_market_price": self.current_market_price,
            "close_price": self.close_price,
            "close_type": self.close_type,
            "close_timestamp": self.close_timestamp,
            "n_levels": self.n_levels,
            "trailing_stop_trigger_pct": self._trailing_stop_trigger_pct,
            "total_executed_amount_backup": self._total_executed_amount_backup,
            "first_fill_timestamp": self.first_fill_timestamp,
            "stop_loss_trigger_timestamp": self._stop_loss_trigger_timestamp,
            "stop_loss_snapshot_persisted": self._stop_loss_snapshot_persisted,
            "current_retries": self._current_retries,
            "max_retries": self._max_retries,
            "level_id": self.config.level_id,
            "order_ids": [order.order_id for order in self._open_orders + self._close_orders],
            "held_position_orders": self._held_position_orders,
        }
