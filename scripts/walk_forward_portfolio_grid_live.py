"""Budget-isolated live variant of the paper moving portfolio grid.

This file deliberately does not replace ``walk_forward_portfolio_grid.py``. It
keeps the same moving-grid behavior while accounting only for explicitly
reserved quote and base inventory.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from contextlib import closing
import hashlib
import json
import logging
import marshal
import math
import os
import signal
import sqlite3
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional

from pydantic import Field, field_validator, model_validator

from hummingbot.connector.connector_base import ConnectorBase
from hummingbot.core.data_type.common import MarketDict, OrderType, PriceType, TradeType
from hummingbot.core.data_type.trade_fee import DeductedFromReturnsTradeFee
from hummingbot.core.event.events import (
    BuyOrderCompletedEvent,
    MarketOrderFailureEvent,
    OrderCancelledEvent,
    OrderExpiredEvent,
    OrderFilledEvent,
    SellOrderCompletedEvent,
)
from hummingbot.strategy.strategy_v2_base import StrategyV2Base, StrategyV2ConfigBase

from scripts.grid_live_common import (
    BOT_LOSS_LIMIT,
    CAPITAL_LIMIT,
    MIN_ORDER_QUOTE,
    ORDER_REFRESH_SECONDS,
    PAIR_BUDGET,
    PAIR_DRAWDOWN_LIMIT_PCT,
    PAIR_LOSS_LIMIT,
    PORTFOLIO_DRAWDOWN_LIMIT_PCT,
    RISK_STATE_PERSIST_SECONDS,
    STARTUP_ORDER_RECONCILE_SECONDS,
    RESERVE_QUOTE,
    SIDE_BUDGET,
    STRATEGY_BUDGET,
    PairLedger,
    budget_for_quote,
    clip_quantized_buy_levels,
    clip_quantized_sell_levels,
    validate_active_selection,
)
from scripts.btc_v23_buy_guard import read_v23_buy_gate
from scripts.grid_macro_gate import load_runtime_macro_gate
from scripts.grid_xgboost_risk_gate import load_runtime_xgboost_gate
from scripts.risk_recovery import (
    ACTIVE, COOLDOWN, EXITING, LATCHED, REENTRY,
    REQUIRED_HEALTHY_CYCLES,
    advance_integrity_failure, advance_recovery, active_state,
    mark_exit_complete, mark_reentry_complete,
    normalize_state, trigger_state,
)
try:
    from scripts.telegram_notifications import append_event, build_event
except ModuleNotFoundError:
    from live_guard.telegram_notifications import append_event, build_event

RUNTIME_STATE_SCHEMA_VERSION = 13
SUPPORTED_RUNTIME_STATE_SCHEMA_VERSIONS = frozenset(range(2, RUNTIME_STATE_SCHEMA_VERSION + 1))
ORDER_REBUILD_BACKOFF_SECONDS = (5, 15, 30, 60)
UNEXPECTED_ORDER_GAP_SECONDS = 15
PAIR_REFRESH_WARNING_SECONDS = 30
PAIR_REFRESH_RESTRICT_SECONDS = 60
MAKER_LAYER_RETRY_SECONDS = (2, 5, 15)
MAKER_LAYER_ESCALATION_SECONDS = 15
MAKER_LAYER_TOPOLOGY_REFRESH_SECONDS = 30


@dataclass
class GridState:
    lower: Decimal
    upper: Decimal
    levels: List[Decimal]
    moves: int = 0
    last_move_ts: float = 0


class ParameterBuildError(ValueError):
    def __init__(self, pair: str, reason: str):
        super().__init__(f"{pair}: {reason}")
        self.pair = pair


class OrderReconciliationPending(ParameterBuildError):
    """Execution evidence is pending, not a rejected parameter/model candidate."""


class LivePortfolioGridConfig(StrategyV2ConfigBase):
    script_file_name: str = os.path.basename(__file__)
    controllers_config: List[str] = []
    exchange: str = Field("binance")
    trading_pairs: List[str]
    quote_asset: str
    capital_limit_quote: Decimal = CAPITAL_LIMIT
    strategy_budget_quote: Decimal = STRATEGY_BUDGET
    reserve_quote: Decimal = RESERVE_QUOTE
    pair_budget_quote: Decimal = PAIR_BUDGET
    side_budget_quote: Decimal = SIDE_BUDGET
    reserved_base_by_pair: Dict[str, Decimal]
    grid_range: Decimal = Decimal("0.08")
    grid_levels: int = 8
    take_profit: Decimal = Decimal("0.008")
    move_threshold: Decimal = Decimal("0.02")
    min_grid_move_seconds: int = 1800
    order_refresh_time: int = ORDER_REFRESH_SECONDS
    pair_breakers_enabled: bool = True
    pair_loss_breaker_enabled: bool = True
    pair_drawdown_breaker_enabled: bool = True
    portfolio_breakers_enabled: bool = True
    portfolio_loss_breaker_enabled: bool = True
    portfolio_drawdown_breaker_enabled: bool = True
    cost_floor_enabled: bool = True
    inventory_exit_enabled: bool = True
    max_extra_inventory_quote: Decimal = Decimal("10")
    profit_protection_seconds: int = 24 * 60 * 60
    max_extra_inventory_hold_seconds: int = 48 * 60 * 60
    risk_state_persist_seconds: int = RISK_STATE_PERSIST_SECONDS
    startup_order_reconcile_seconds: int = STARTUP_ORDER_RECONCILE_SECONDS
    portfolio_stop_loss_quote: Decimal = BOT_LOSS_LIMIT
    pair_stop_loss_quote: Decimal = PAIR_LOSS_LIMIT
    portfolio_drawdown_limit_pct: Decimal = PORTFOLIO_DRAWDOWN_LIMIT_PCT
    pair_drawdown_limit_pct: Decimal = PAIR_DRAWDOWN_LIMIT_PCT
    fail_closed_seconds: int = 60
    min_order_quote: Decimal = MIN_ORDER_QUOTE
    # FDUSD LIMIT_MAKER fills are fee-free, but forced exit/reentry orders are
    # taker MARKET orders.  Keep the rates separate so a fee conversion outage
    # can never turn a market fee into the maker fallback of zero.
    fee_rate: Decimal = Decimal("0.001")
    taker_fee_rate: Decimal = Decimal("0.001")
    trading_enabled: bool = False
    bootstrap_from_quote: bool = False
    bootstrap_completed: bool = False
    active_selection_file: str = "data/active_selection.json"
    runtime_state_file: str = "data/live_grid_runtime_state.json"
    parameter_poll_seconds: int = 60
    active_parameter_version: str = "bootstrap-static-v1"
    macro_gate_enabled: bool = False
    macro_gate_file: str = "data/macro_gate.json"
    macro_gate_poll_seconds: int = 5
    macro_gate_max_age_seconds: int = 150
    macro_fail_closed: bool = True
    technical_buy_gate_enabled: bool = False
    technical_buy_gate_file: str = "data/xgboost_risk_gate.json"
    technical_buy_gate_poll_seconds: int = 5
    technical_buy_gate_max_age_seconds: int = 150
    technical_buy_fail_closed: bool = True
    technical_model_sha256: str = ""
    technical_feature_sha256: str = ""
    risk_auto_reentry_enabled: bool = False
    continuous_risk_mode: str = Field("off", pattern="^(off|observe|enforce)$")
    continuous_risk_bootstrap_file: str = ""
    continuous_risk_bootstrap_sha256: str = ""
    # Disabled until the shared account's Guard and every FDUSD BUY consumer
    # have been upgraded together. This is not an authorization to trade.
    shared_account_protocol_enabled: bool = False
    shared_account_inventory_directory: str = "/state/account-inventory"

    @field_validator("trading_pairs", mode="before")
    @classmethod
    def parse_pairs(cls, value):
        if isinstance(value, str):
            return [part.strip().upper() for part in value.split(",") if part.strip()]
        return value

    @model_validator(mode="after")
    def validate_safety(self):
        expected = [f"BTC-{self.quote_asset}", f"ETH-{self.quote_asset}"]
        budget = budget_for_quote(self.quote_asset)
        if self.exchange != "binance" or "perpetual" in self.exchange:
            raise ValueError("Live portfolio grid supports Binance spot only.")
        if self.trading_pairs != expected:
            raise ValueError(f"Expected exactly {expected}.")
        if (
            self.capital_limit_quote != budget.capital_limit
            or self.strategy_budget_quote != budget.strategy_budget
        ):
            raise ValueError("Live capital limits do not match the approved quote-asset budget.")
        if (
            self.reserve_quote != budget.reserve_quote
            or self.pair_budget_quote != budget.pair_budget
            or self.side_budget_quote != budget.side_budget
        ):
            raise ValueError("Live reserve and pair allocation do not match the approved budget.")
        if (
            self.portfolio_stop_loss_quote != budget.portfolio_loss_limit
            or self.pair_stop_loss_quote != budget.pair_loss_limit
        ):
            raise ValueError("Live stop losses do not match the approved risk budget.")
        if self.portfolio_drawdown_limit_pct != PORTFOLIO_DRAWDOWN_LIMIT_PCT:
            raise ValueError("Portfolio peak drawdown limit must be exactly 6%.")
        if self.pair_drawdown_limit_pct != PAIR_DRAWDOWN_LIMIT_PCT:
            raise ValueError("Pair peak drawdown limit must be exactly 3%.")
        if self.order_refresh_time != ORDER_REFRESH_SECONDS:
            raise ValueError("Live Grid order refresh time must be exactly 2 hours.")
        if self.inventory_exit_enabled:
            if self.max_extra_inventory_quote != Decimal("10"):
                raise ValueError("Extra inventory must be capped at exactly 10 quote units per pair.")
            if self.profit_protection_seconds != 24 * 60 * 60:
                raise ValueError("Inventory profit protection must last exactly 24 hours.")
            if self.max_extra_inventory_hold_seconds != 48 * 60 * 60:
                raise ValueError("Extra inventory maximum holding time must be exactly 48 hours.")
        if self.risk_state_persist_seconds != RISK_STATE_PERSIST_SECONDS:
            raise ValueError("Live Grid risk state must be persisted every 5 seconds.")
        if self.startup_order_reconcile_seconds != STARTUP_ORDER_RECONCILE_SECONDS:
            raise ValueError("Live Grid startup order reconciliation must last exactly 30 seconds.")
        if set(self.reserved_base_by_pair) != set(self.trading_pairs):
            raise ValueError("Every pair requires a dedicated positive base reservation.")
        if any(value <= 0 for value in self.reserved_base_by_pair.values()):
            raise ValueError("Base reservations must be positive.")
        if self.trading_enabled and self.bootstrap_from_quote and not self.bootstrap_completed:
            raise ValueError("FDUSD inventory bootstrap must finish before live trading can be enabled.")
        if self.quote_asset == "FDUSD":
            if self.macro_gate_enabled and not self.macro_fail_closed:
                raise ValueError("FDUSD live Grid requires a fail-closed FOMC macro gate.")
            if not 1 <= self.macro_gate_poll_seconds <= 30:
                raise ValueError("FOMC macro gate polling must be between 1 and 30 seconds.")
            if not 30 <= self.macro_gate_max_age_seconds <= 180:
                raise ValueError("FOMC macro gate freshness must be between 30 and 180 seconds.")
            if self.technical_buy_gate_enabled and not self.technical_buy_fail_closed:
                raise ValueError("FDUSD live Grid requires a fail-closed XGBoost BUY gate.")
            if Path(self.technical_buy_gate_file).name != "xgboost_risk_gate.json":
                raise ValueError("FDUSD live Grid does not permit a Mechanism 1 technical-gate file.")
            if self.trading_enabled and self.technical_buy_gate_enabled:
                hashes = (self.technical_model_sha256, self.technical_feature_sha256)
                if any(
                    len(value) != 64 or any(character not in "0123456789abcdef" for character in value.lower())
                    for value in hashes
                ):
                    raise ValueError("Enabled FDUSD Grid requires locked XGBoost model and feature hashes.")
            if not 1 <= self.technical_buy_gate_poll_seconds <= 30:
                raise ValueError("Technical BUY gate polling must be between 1 and 30 seconds.")
            if not 30 <= self.technical_buy_gate_max_age_seconds <= 180:
                raise ValueError("Technical BUY gate freshness must be between 30 and 180 seconds.")
        if self.grid_levels < 4 or self.grid_levels % 2:
            raise ValueError("grid_levels must be an even number of at least four.")
        return self

    def update_markets(self, markets: MarketDict) -> MarketDict:
        markets[self.exchange] = markets.get(self.exchange, set()) | set(self.trading_pairs)
        return markets


class LivePortfolioGrid(StrategyV2Base):
    _SHARED_OWNER = "grid:grid-live-fdusd-400"

    def _shared_funding(self):
        if not getattr(self.config, "shared_account_protocol_enabled", False):
            return None
        if self.config.quote_asset != "FDUSD":
            raise RuntimeError("shared funding hooks only support FDUSD")
        from live_guard.account_inventory import UnifiedInventoryLedger, api_key_fingerprint
        shared = getattr(self, "_shared_funding_ledger", None)
        if shared is None:
            shared = UnifiedInventoryLedger(Path(self.config.shared_account_inventory_directory))
            self._shared_funding_ledger = shared
        key = getattr(self.connector, "api_key", "")
        if not key or shared.bound_account_fingerprint() != api_key_fingerprint(key):
            raise RuntimeError("Grid shared funding account is not reconciled")
        if not shared.allocation(self._SHARED_OWNER):
            # A cutover with old live orders needs explicit reconciliation;
            # do not claim that this code has reserved those old orders.
            if not getattr(self, "startup_reconcile_complete", False):
                raise RuntimeError("Grid shared funding awaits startup reconciliation")
            amount = self.config.reserve_quote + sum((row.quote for row in self.ledgers.values()), Decimal("0"))
            shared.register_allocation(
                self._SHARED_OWNER, "FDUSD", amount,
                "grid-fdusd-initial-v1:" + api_key_fingerprint(key), api_key_fingerprint(key),
            )
        cash = self.config.reserve_quote + sum((row.quote for row in self.ledgers.values()), Decimal("0"))
        if abs(Decimal(shared.allocation(self._SHARED_OWNER)["cash"]) - cash) > Decimal("1e-12"):
            raise RuntimeError("Grid cash ledger awaits shared fill reconciliation")
        # Bind the heartbeat to executable code actually loaded in this
        # process, in addition to the source artifact hash on disk.
        hook_bytes = b"".join(marshal.dumps(getattr(type(self), method).__code__) for method in (
            "buy", "sell", "did_fill_order", "_forget_order", "_shared_funding",
        ))
        shared.heartbeat_capability(
            "grid-fdusd", api_key_fingerprint(key), self.loaded_source_sha256,
            proof={"protocol": "registered-owner-v1", "enabled": True,
                   "process_identity": f"{os.getpid()}:{self.loaded_at}",
                   "hook_sha256": hashlib.sha256(hook_bytes).hexdigest(),
                   "loaded_source_sha256": self.loaded_source_sha256},
        )
        return shared

    def buy(self, connector_name, trading_pair, amount, order_type, price=Decimal("NaN"), **kwargs):
        if not self._continuous_entry_allowed(trading_pair):
            raise RuntimeError("Continuous risk budget blocks new Grid entry")
        shared = self._shared_funding()
        if shared is None:
            return super().buy(connector_name, trading_pair, amount, order_type, price, **kwargs)
        if order_type == OrderType.MARKET:
            # A base-quantity MARKET BUY has no maximum quote spend. Do not
            # let a gap consume another registered strategy's quote capital.
            raise RuntimeError("shared funding requires a bounded-price Grid BUY; MARKET reentry is blocked")
        reference = Decimal(str(price))
        if not reference.is_finite() or reference <= 0:
            reference = self.reference_price(trading_pair)
        # The reserve is a maximum spend; actual quote fees settle separately.
        maximum = Decimal(str(amount)) * reference * (Decimal("1") + max(self.config.fee_rate, self.config.taker_fee_rate))
        intent_id = "grid-buy:" + uuid.uuid4().hex
        shared.reserve_quote(self._SHARED_OWNER, intent_id, maximum, base_asset=trading_pair.split("-")[0])
        self._shared_pending_buy_intent = (trading_pair, intent_id)
        try:
            order_id = str(super().buy(connector_name, trading_pair, amount, order_type, price, **kwargs))
            if not order_id:
                raise RuntimeError("Grid BUY returned no order identity")
            shared.attach_reservation_order(self._SHARED_OWNER, intent_id, order_id)
            shared.record_owned_order(self._SHARED_OWNER, order_id, trading_pair, "BUY")
            return order_id
        finally:
            # An exception may be an accepted-but-unknown order. Keep its
            # durable reserve until exchange reconciliation resolves it.
            self._shared_pending_buy_intent = None

    def sell(self, connector_name, trading_pair, amount, order_type, price=Decimal("NaN"), **kwargs):
        shared = self._shared_funding()
        order_id = str(super().sell(connector_name, trading_pair, amount, order_type, price, **kwargs))
        if shared is not None:
            shared.record_owned_order(self._SHARED_OWNER, order_id, trading_pair, "SELL")
        return order_id

    async def _settle_shared_terminal_orders(self, shared) -> None:
        """Release only after terminal REST state and every real fill agree.

        This is a GET-only reconciliation path. Missing tracker history after
        restart keeps the durable reserve and requires accounting recovery.
        """
        for reservation in shared.terminal_quote_reservations(self._SHARED_OWNER):
            order_id = reservation.get("client_order_id")
            tracked = self.connector._order_tracker.all_fillable_orders.get(order_id)
            if tracked is None:
                continue
            symbol = await self.connector.exchange_symbol_associated_to_pair(trading_pair=tracked.trading_pair)
            raw = await self.connector._api_get(
                path_url="/order", params={"symbol": symbol, "origClientOrderId": order_id}, is_auth_required=True,
            )
            if raw.get("status") not in {"CANCELED", "FILLED", "EXPIRED", "EXPIRED_IN_MATCH", "REJECTED"}:
                continue
            trades = await self.connector._api_get(
                path_url="/myTrades", params={"symbol": symbol, "orderId": raw["orderId"]}, is_auth_required=True,
            )
            if sum((Decimal(str(row["qty"])) for row in trades), Decimal("0")) != Decimal(str(raw["executedQty"])):
                continue
            if all(shared.has_settled_trade(self._SHARED_OWNER, tracked.trading_pair + ":" + str(row["id"])) for row in trades):
                shared.release_reservation(self._SHARED_OWNER, reservation["intent_id"])

    def _schedule_shared_terminal_reconciliation(self, shared) -> None:
        if time.time() < getattr(self, "_shared_terminal_next_poll", 0):
            return
        pending = getattr(self, "_shared_terminal_task", None)
        if pending is None or pending.done():
            if pending is not None:
                try:
                    pending.result()
                except Exception as exc:
                    self.logger().warning("Shared terminal reconciliation remains pending: %s", exc)
            self._shared_terminal_task = asyncio.ensure_future(self._settle_shared_terminal_orders(shared))
            self._shared_terminal_next_poll = time.time() + 10

    def __init__(self, connectors: Dict[str, ConnectorBase], config: LivePortfolioGridConfig):
        super().__init__(connectors, config)
        self.config = config
        self.ledgers = {
            pair: PairLedger.create(pair, Decimal(str(config.reserved_base_by_pair[pair])))
            for pair in config.trading_pairs
        }
        self.grid_states: Dict[str, GridState] = {}
        self.next_refresh = 0.0
        self.next_risk_persist = 0.0
        self.awaiting_cancellation = False
        self.portfolio_tripped = False
        self.pair_recovery: Dict[str, Dict[str, Any]] = {
            pair: active_state() for pair in config.trading_pairs
        }
        self.portfolio_recovery: Dict[str, Any] = active_state()
        self.pending_flatten: set[str] = set()
        self.flatten_order_ids: Dict[str, str] = {}
        self.reentry_order_ids: Dict[str, str] = {}
        self.reentry_intents: Dict[str, Dict[str, Any]] = {}
        self._reentry_submission_pair: Optional[str] = None
        self._pending_reentry_fill_events: Dict[str, List[OrderFilledEvent]] = {}
        self._pending_reentry_terminal_events: Dict[str, List[Any]] = {}
        self.pending_inventory_exit: set[str] = set()
        self.inventory_exit_order_ids: Dict[str, str] = {}
        self.excess_inventory_started_at: Dict[str, Optional[float]] = {
            pair: None for pair in config.trading_pairs
        }
        self.buy_order_ids: set[str] = set()
        self.sell_order_ids: set[str] = set()
        # Intents are deliberately process-local.  They let an asynchronous
        # LIMIT_MAKER rejection recover exactly one layer, while a restart
        # continues to use the existing full exchange reconciliation path.
        self.ordinary_order_intents: Dict[str, Dict[str, Any]] = {}
        self.last_market_success = time.time()
        self.first_cycle_failure_at: Optional[float] = None
        self.disabled_logged = False
        self.peak_equity = config.capital_limit_quote
        self.portfolio_episode_baseline = config.capital_limit_quote
        self.active_parameter_version = config.active_parameter_version
        self.active_parameter_sha256 = ""
        self.pair_parameters: Dict[str, Dict[str, Any]] = {
            pair: {
                "profile": "configured_shared",
                "grid_range": config.grid_range,
                "grid_levels": config.grid_levels,
                "take_profit": config.take_profit,
                "minimum_order_quote": config.min_order_quote,
                "move_threshold": config.move_threshold,
                "min_grid_move_seconds": config.min_grid_move_seconds,
                "order_refresh_seconds": config.order_refresh_time,
            }
            for pair in config.trading_pairs
        }
        self.pending_parameter_version: Optional[str] = None
        self.pending_parameters: Optional[Dict[str, Any]] = None
        self.parameter_blocked_pairs: Dict[str, str] = {}
        self.order_build_status: Dict[str, Dict[str, Any]] = {
            pair: self._empty_order_build_status() for pair in config.trading_pairs
        }
        source_path = Path(__file__)
        self.loaded_source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
        self.loaded_at = time.time()
        self.next_parameter_poll = 0.0
        self.selection_mtime_ns = -1
        self.state_invalid_reason: Optional[str] = None
        self.macro_paused = bool(config.macro_gate_enabled and config.macro_fail_closed)
        self.macro_gate_healthy = not config.macro_gate_enabled
        self.macro_reason = "macro_gate_not_checked" if config.macro_gate_enabled else "disabled"
        self.macro_active_lease_ids: List[str] = []
        self.next_macro_poll = 0.0
        self.macro_transition_key: Optional[tuple] = None
        initial_enabled = not config.technical_buy_gate_enabled
        initial_healthy = not config.technical_buy_gate_enabled
        initial_reason = "xgboost_gate_not_checked" if config.technical_buy_gate_enabled else "disabled"
        self.technical_buy_enabled_by_pair = {
            pair: initial_enabled for pair in config.trading_pairs
        }
        self.technical_gate_healthy_by_pair = {
            pair: initial_healthy for pair in config.trading_pairs
        }
        self.technical_reason_by_pair = {
            pair: initial_reason for pair in config.trading_pairs
        }
        self.technical_signal_by_pair: Dict[str, Dict[str, Any]] = {
            pair: {} for pair in config.trading_pairs
        }
        # Aggregate compatibility fields are status-only. Order placement uses
        # the independent per-pair mappings above.
        self.technical_buy_enabled = all(self.technical_buy_enabled_by_pair.values())
        self.technical_gate_healthy = all(self.technical_gate_healthy_by_pair.values())
        self.technical_reason = initial_reason
        self.technical_signal: Dict[str, Any] = {}
        self.next_technical_poll = 0.0
        self.technical_transition_key: Optional[tuple] = None
        self.integrity_failure_grace: Dict[str, Dict[str, Any]] = {}
        self.runtime_events: List[Dict[str, Any]] = []
        # Process-local by design: every process start must reconcile exchange
        # orders before it is allowed to create a fresh grid.  Persisting this
        # flag would let a restart bypass the safety window.
        self.startup_reconcile_started_at: Optional[float] = None
        self.startup_reconcile_quiet_cycles = 0
        self.startup_reconcile_cancel_attempts: Dict[str, float] = {}
        self.startup_reconcile_complete = False
        self._termination_signal_received: Optional[int] = None
        self._termination_task: Optional[asyncio.Task] = None
        self._termination_loop: Optional[asyncio.AbstractEventLoop] = None
        self._restore_state()
        self._install_termination_signal_handlers()

    @property
    def connector(self) -> ConnectorBase:
        return self.connectors[self.config.exchange]

    def on_tick(self):
        if getattr(self, "_is_stop_triggered", False):
            return
        if getattr(self, "_risk_checkpoint_pending", False):
            try:
                self._persist_risk_checkpoint()
            except Exception as exc:
                self.logger().error("Grid accounting checkpoint retry failed: %s", type(exc).__name__)
                return
        if getattr(self.config, "shared_account_protocol_enabled", False) and getattr(self, "startup_reconcile_complete", False):
            try:
                shared = self._shared_funding()
                self._schedule_shared_terminal_reconciliation(shared)
            except Exception as exc:
                self.state_invalid_reason = "shared_funding_unavailable: " + str(exc)
                self.cancel_owned_buy_orders()
                return
        try:
            from scripts.management_trading_snapshot import publish_grid
            publish_grid(self)
        except Exception:
            pass  # Optional read-only telemetry must never affect trading.
        # StrategyV2Base.on_stop() sets this flag before its asynchronous
        # executor cleanup. This custom on_tick must honor it explicitly;
        # otherwise the clock can recreate orders after shutdown cancellation
        # and leave them orphaned for the next process. Order cancellation is
        # deliberately left to TradingCore.shutdown so it has one writer.
        if getattr(self, "_is_stop_triggered", False):
            return
        # The environment switch is a deployment-time interlock. Hummingbot API
        # instances do not inherit the manager container's environment, so the
        # immutable, validated per-instance config is the runtime authority.
        if not self.config.trading_enabled:
            self.cancel_owned_orders()
            if not self.disabled_logged:
                self.logger().warning("Live grid is disabled; owned orders are cancelled and no orders will be submitted.")
                self.disabled_logged = True
            return

        if self.config.bootstrap_from_quote and not self.config.bootstrap_completed:
            self.logger().error("Quote-only inventory bootstrap is incomplete; live orders are blocked.")
            self.cancel_owned_orders()
            return
        if self.state_invalid_reason:
            self.logger().error("Persistent live-grid state is invalid; fail-closed: %s", self.state_invalid_reason)
            self.cancel_owned_orders()
            return
        try:
            prices = {pair: self.reference_price(pair) for pair in self.config.trading_pairs}
            if any(price <= 0 for price in prices.values()):
                raise RuntimeError("A live reference price is unavailable.")
            self.last_market_success = self.current_timestamp
            self._control_risk(prices)
            active = self._reconcile_order_ownership(
                self.get_active_orders(self.config.exchange),
            )
            # The selection is one atomic BTC/ETH contract.  Commit it before
            # evaluating runtime gates so Risk-Off/FOMC/cooldown can delay only
            # ordinary order creation, never the parameter state itself.
            self._poll_parameter_update()
            if self.pending_parameters is not None:
                self._activate_pending_parameters()
                self.next_refresh = 0.0

            # Risk flattening always has priority over a macro pause.
            if self.pending_flatten:
                flatten_pairs = self._flatten_target_pairs()
                self._clear_maker_deferred_layers(flatten_pairs)
                outstanding_grid, outstanding_flatten = self._partition_flatten_orders(
                    active, pairs=flatten_pairs,
                )
                self.cancel_owned_orders(
                    exclude=set(self.flatten_order_ids.values()), pairs=flatten_pairs,
                )
                if not outstanding_grid and not outstanding_flatten:
                    self._restore_inventory(prices)
                self._persist(prices)
                self.first_cycle_failure_at = None
                return

            # This timer-driven Taker action is independent of the XGBoost BUY
            # gate.  It can only sell inventory above the startup baseline.
            if self.config.inventory_exit_enabled and self._process_inventory_exit_policy(prices, active):
                self._clear_maker_deferred_layers(set(self.config.trading_pairs))
                self._persist(prices)
                self.first_cycle_failure_at = None
                return

            self._poll_technical_buy_gate()
            self._poll_macro_gate()
            if self.macro_paused:
                self._clear_maker_deferred_layers(set(self.config.trading_pairs))
                if self._owned_active_orders(active):
                    self.cancel_owned_orders()
                else:
                    self._mark_expected_empty_for_active_gates()
                self._persist(prices)
                self.first_cycle_failure_at = None
                return

            self._clear_ineligible_maker_deferred_layers()

            self._mark_expected_empty_for_active_gates(active)

            if self._advance_risk_recovery(prices, active):
                self._persist(prices)
                self.first_cycle_failure_at = None
                return

            if self._startup_order_reconciliation(active):
                self._persist(prices)
                self.first_cycle_failure_at = None
                return

            if self.portfolio_tripped:
                self._clear_maker_deferred_layers(set(self.config.trading_pairs))
                self._persist(prices)
                self.first_cycle_failure_at = None
                return
            if self._advance_pair_order_refreshes(prices, active):
                self._persist(prices)
                self.first_cycle_failure_at = None
                return
            if self._advance_maker_deferred_layers(active):
                self._persist(prices)
                self.first_cycle_failure_at = None
                return
            if self._check_order_liveness_and_rebuild(prices, active):
                self._persist(prices)
                self.next_risk_persist = (
                    self.current_timestamp + self.config.risk_state_persist_seconds
                )
                self.first_cycle_failure_at = None
                return
            if self.current_timestamp < self.next_refresh:
                if (
                    self.first_cycle_failure_at is not None
                    or self.current_timestamp >= self.next_risk_persist
                ):
                    self._persist(prices)
                    self.next_risk_persist = (
                        self.current_timestamp + self.config.risk_state_persist_seconds
                    )
                self.first_cycle_failure_at = None
                return
            if self._owned_active_orders(active):
                for pair in self.config.trading_pairs:
                    if self._pair_owned_active_orders(pair, active):
                        self._request_pair_order_refresh(pair, reason="scheduled_order_refresh")
                self._advance_pair_order_refreshes(prices, active)
                self.awaiting_cancellation = True
                self.next_refresh = self.current_timestamp + self.config.order_refresh_time
            else:
                # Cancellation callbacks can be lost across a fast parameter
                # cutover or process restart even though the connector has
                # already confirmed that the orders are gone.  This branch is
                # reached only after the connector reports no owned active
                # orders, so prune stale ownership before recording the new
                # generation.  Otherwise reports double-count old and new
                # layers and the persisted ID sets grow on every refresh.
                self._prune_inactive_order_ownership(active)
                self.awaiting_cancellation = False
                self._place_grids(prices)
                self.next_refresh = self.current_timestamp + self.config.order_refresh_time
            self._persist(prices)
            self.next_risk_persist = self.current_timestamp + self.config.risk_state_persist_seconds
            self.first_cycle_failure_at = None
        except Exception as exc:
            if isinstance(exc, OrderReconciliationPending):
                self._wait_for_order_reconciliation(exc.pair, str(exc))
                return
            self.logger().error("Live grid cycle failed: %s", exc)
            if isinstance(exc, ParameterBuildError):
                self.parameter_blocked_pairs[exc.pair] = str(exc)
                self._record_order_build_failure(exc.pair, str(exc))
                self._record_runtime_event(
                    "grid_parameter_pair_restricted",
                    pair=exc.pair,
                    parameter_version=self.active_parameter_version,
                    parameter_sha256=self.active_parameter_sha256,
                    reason=str(exc),
                )
                return
            if self._cycle_failure_requires_trip(self.current_timestamp):
                self._latch_integrity_failure(f"persistent live-grid cycle failure: {type(exc).__name__}")
                self.cancel_owned_orders()

    def _install_termination_signal_handlers(self) -> None:
        """Make Docker SIGTERM follow Hummingbot's graceful shutdown path.

        The headless quickstart process is PID 1 and does not install a SIGTERM
        handler. Linux consequently ignores Docker's default stop signal for
        that process. Registering on the running asyncio loop keeps order
        cancellation and database cleanup inside the normal event loop.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._termination_loop = loop
        for signum in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(signum, self._request_termination, signum)
            except (NotImplementedError, RuntimeError, ValueError):
                # add_signal_handler is unavailable on Windows and can only be
                # installed from the main thread. OCI runs Linux/main-thread.
                continue

    def _request_termination(self, signum: int) -> None:
        if self._termination_signal_received is not None:
            return
        self._termination_signal_received = int(signum)
        self._is_stop_triggered = True
        self.logger().warning(
            "Termination signal %s received; blocking new Grid orders and winding down.",
            signum,
        )
        loop = self._termination_loop
        if loop is not None and loop.is_running():
            self._termination_task = loop.create_task(self._graceful_signal_shutdown())

    async def _graceful_signal_shutdown(self) -> None:
        """Cancel orders, stop the trading core, then terminate PID 1.

        ``run_headless`` otherwise remains in its infinite keep-alive loop even
        after the trading core has stopped, so Docker would eventually SIGKILL
        it. The hard process exit happens only after the bounded graceful
        shutdown attempt.
        """
        exit_code = 0
        try:
            from hummingbot.client.hummingbot_application import HummingbotApplication

            app = HummingbotApplication.main_application()
            completed = await asyncio.wait_for(
                app.trading_core.shutdown(skip_order_cancellation=False),
                timeout=35,
            )
            if not completed:
                exit_code = 1
                self.logger().error("Trading core reported an incomplete Grid shutdown.")
        except Exception:
            exit_code = 1
            self.logger().exception("Grid graceful signal shutdown failed.")
        finally:
            logging.shutdown()
            os._exit(exit_code)

    def _poll_macro_gate(self) -> None:
        if not self.config.macro_gate_enabled:
            self.macro_paused = False
            self.macro_gate_healthy = True
            self.macro_reason = "disabled"
            return
        if self.current_timestamp < self.next_macro_poll:
            return
        self.next_macro_poll = self.current_timestamp + self.config.macro_gate_poll_seconds
        gate = load_runtime_macro_gate(
            Path(self.config.macro_gate_file),
            now=datetime.now(timezone.utc),
            max_age_seconds=self.config.macro_gate_max_age_seconds,
        )
        previous_paused = self.macro_paused
        healthy = bool(gate.get("runtime_gate_healthy"))
        paused = bool(gate.get("pause_new_orders"))
        if not healthy and not self.config.macro_fail_closed:
            paused = False
        lease_ids = sorted(str(value) for value in gate.get("active_lease_ids", []))
        reason = str(gate.get("reason", "unknown"))
        transition = (healthy, paused, tuple(lease_ids), reason)
        self.macro_gate_healthy = healthy
        self.macro_paused = paused
        self.macro_active_lease_ids = lease_ids
        self.macro_reason = reason
        if not healthy:
            if not hasattr(self, "integrity_failure_grace"):
                self.integrity_failure_grace = {}
            previous_failure = self.integrity_failure_grace.get("macro_contract")
            decision = advance_integrity_failure(
                previous_failure,
                reason=reason,
                now=self.current_timestamp,
                grace_seconds=self.config.fail_closed_seconds,
            )
            self.integrity_failure_grace["macro_contract"] = decision
            if decision["expired"]:
                self._record_runtime_event(
                    "macro_contract_failure_latched",
                    reason=reason,
                    classification=decision["classification"],
                    elapsed_seconds=decision["elapsed_seconds"],
                )
                self._latch_integrity_failure(f"FOMC contract unhealthy: {reason}")
            elif not previous_failure:
                self._record_runtime_event(
                    "macro_contract_transport_grace_started",
                    reason=reason,
                    grace_seconds=self.config.fail_closed_seconds,
                )
        else:
            if not hasattr(self, "integrity_failure_grace"):
                self.integrity_failure_grace = {}
            previous_failure = self.integrity_failure_grace.pop("macro_contract", None)
            if previous_failure:
                self._record_runtime_event(
                    "macro_contract_transport_grace_recovered",
                    previous_failure=previous_failure,
                )
        if previous_paused and not paused:
            self.next_refresh = 0.0
            self._record_runtime_event(
                "fomc_gate_resumed_immediate_refresh",
                reason=reason,
                active_lease_ids=lease_ids,
            )
        if transition != self.macro_transition_key:
            self.macro_transition_key = transition
            state = "PAUSED" if paused else "ACTIVE"
            self._record_runtime_event(
                "fomc_gate_transition", paused=paused, healthy=healthy,
                reason=reason, active_lease_ids=lease_ids,
            )
            self.notify(
                f"FOMC MACRO GATE {state}: healthy={healthy} "
                f"leases={','.join(lease_ids) or 'none'} reason={reason}"
            )

    def _poll_technical_buy_gate(self) -> None:
        if not self.config.technical_buy_gate_enabled:
            getattr(self, "integrity_failure_grace", {}).pop("technical_contract", None)
            for pair in self.config.trading_pairs:
                self.technical_buy_enabled_by_pair[pair] = True
                self.technical_gate_healthy_by_pair[pair] = True
                self.technical_reason_by_pair[pair] = "disabled"
                self.technical_signal_by_pair[pair] = {}
            self.technical_buy_enabled = True
            self.technical_gate_healthy = True
            self.technical_reason = "disabled"
            return
        if self.current_timestamp < self.next_technical_poll:
            return
        self.next_technical_poll = (
            self.current_timestamp + self.config.technical_buy_gate_poll_seconds
        )
        gate = load_runtime_xgboost_gate(
            Path(self.config.technical_buy_gate_file),
            now=datetime.now(timezone.utc),
            max_age_seconds=self.config.technical_buy_gate_max_age_seconds,
            expected_model_sha256=self.config.technical_model_sha256 or None,
            expected_feature_sha256=self.config.technical_feature_sha256 or None,
        )
        healthy = bool(gate.get("runtime_gate_healthy"))
        reason = str(gate.get("reason", "unknown"))
        gate_pairs = gate.get("pairs", {})
        transitions = []
        for pair in self.config.trading_pairs:
            pair_signal = dict(gate_pairs.get(pair, {}))
            pair_healthy = bool(healthy and pair_signal)
            enabled = bool(pair_signal.get("buy_enabled")) if pair_healthy else False
            if not pair_healthy and not self.config.technical_buy_fail_closed:
                enabled = True
            native_enabled = enabled
            pair_reason = str(pair_signal.get("reason", reason))
            v23 = read_v23_buy_gate(self.config.technical_buy_gate_file, "grid", pair)
            if v23["enabled"]:
                pair_signal["btc_v23"] = v23
                pair_signal["v22_buy_enabled"] = enabled
                if enabled and not v23["buy_enabled"]:
                    pair_reason = v23["reason"]
                enabled = enabled and v23["buy_enabled"]
            previous_enabled = self.technical_buy_enabled_by_pair[pair]
            previous_signal = self.technical_signal_by_pair.get(pair, {})
            previous_healthy = self.technical_gate_healthy_by_pair.get(pair)
            self.technical_gate_healthy_by_pair[pair] = pair_healthy
            self.technical_buy_enabled_by_pair[pair] = enabled
            self.technical_reason_by_pair[pair] = pair_reason
            self.technical_signal_by_pair[pair] = pair_signal
            transitions.append((pair, pair_healthy, native_enabled, str(pair_signal.get("reason", reason))))
            forced_exit = bool(
                pair_healthy
                and gate.get("execution_policy_version") == "v22-risk-off-forced-exit-v2"
                and pair_signal.get("force_exit")
            )
            v23_exit = bool(pair_healthy and gate.get("execution_authorized") is True and v23.get("force_exit"))
            if (
                (forced_exit or v23_exit)
                and self.pair_recovery[pair].get("phase") == ACTIVE
            ):
                mechanism = "v22_weekly_buy_gate" if forced_exit else "btc_v23_owned_exit"
                event = "v22_forced_exit_triggered" if forced_exit else "btc_v23_exit_triggered"
                trigger = pair_signal if forced_exit else v23
                self.ledgers[pair].halted = True
                self.pending_flatten.add(pair)
                self.pair_recovery[pair] = trigger_state(
                    mechanism=mechanism, scope="technical",
                    now=self.current_timestamp,
                    trigger_value=trigger.get("probability", trigger.get("signal_ts")),
                    signal_price="", reason=str(trigger.get("reason", pair_reason)),
                )
                self._commit_risk_events([(event, {"pair": pair, "event_id": trigger.get("event_id"),
                                                   "reason": self.pair_recovery[pair]["reason"]})])
                if forced_exit:
                    self.cancel_owned_orders()
                else:
                    self.cancel_owned_orders(pairs={pair})
            elif not enabled and native_enabled and v23["enabled"]:
                status = self._order_status(pair)
                cancelled = self._cancel_v23_blocked_buys(pair)
                pair_signal["v23_buy_rebuild_needed"] = bool(
                    previous_signal.get("v23_buy_rebuild_needed") or cancelled
                    or status.get("expected_buy_layers")
                    or any(layer.get("side") == "BUY" for layer in status.get("maker_deferred_layers", []))
                )
                pair_signal["v23_blocked_generation"] = previous_signal.get(
                    "v23_blocked_generation", status.get("refresh_generation"),
                )
                # An intentionally cancelled bid is not a missing Grid layer.
                status["expected_buy_layers"] = 0
            elif not enabled:
                unknown_side_state = self.cancel_owned_buy_orders(pair)
                if unknown_side_state:
                    self.next_refresh = 0.0
                    self._record_runtime_event(
                        "xgboost_risk_off_unknown_sides_sell_rebuild_scheduled",
                        pair=pair, reason=pair_reason,
                    )
            elif not previous_enabled:
                previous_native = previous_signal.get("v22_buy_enabled", previous_signal.get("buy_enabled"))
                previous_v23 = previous_signal.get("btc_v23", {})
                if previous_native is True and previous_v23.get("buy_enabled") is False:
                    status = self._order_status(pair)
                    if (self.pair_recovery[pair].get("phase") == ACTIVE
                            and not self.ledgers[pair].halted and not self.macro_paused
                            and not self.portfolio_tripped and self._continuous_entry_allowed(pair)
                            and (previous_signal.get("v23_buy_rebuild_needed", True)
                                 or previous_signal.get("v23_blocked_generation") != status.get("refresh_generation"))):
                        # Preserve the exchange-snapshot fence for the bids we just cancelled.
                        last_cancel = status.get("last_cancel_attempt_at")
                        self._request_pair_order_refresh(pair, reason="btc_v23_buy_orders_resume")
                        if last_cancel is not None:
                            status["last_cancel_attempt_at"] = last_cancel
                    # Actual exits/reentries emit their lifecycle events from the recovery FSM.
                else:
                    self.next_refresh = 0.0
                    if pair_healthy and previous_healthy and previous_native is False and native_enabled:
                        released_models = ["v22"]
                        if previous_v23.get("force_exit") and v23.get("healthy") and v23["buy_enabled"]:
                            released_models.append("btc_v23")
                        self._record_runtime_event(
                            "xgboost_buy_gate_recovered_immediate_refresh",
                            pair=pair, reason=pair_reason, released_models=released_models,
                        )
        self.technical_buy_enabled = all(self.technical_buy_enabled_by_pair.values())
        self.technical_gate_healthy = all(self.technical_gate_healthy_by_pair.values())
        self.technical_reason = reason
        self.technical_signal = {
            pair: dict(value) for pair, value in self.technical_signal_by_pair.items()
        }
        if not healthy:
            if not hasattr(self, "integrity_failure_grace"):
                self.integrity_failure_grace = {}
            previous_failure = self.integrity_failure_grace.get("technical_contract")
            decision = advance_integrity_failure(
                previous_failure,
                reason=reason,
                now=self.current_timestamp,
                grace_seconds=self.config.fail_closed_seconds,
            )
            self.integrity_failure_grace["technical_contract"] = decision
            if decision["expired"]:
                self._record_runtime_event(
                    "technical_contract_failure_latched",
                    reason=reason,
                    classification=decision["classification"],
                    elapsed_seconds=decision["elapsed_seconds"],
                )
                self._latch_integrity_failure(f"technical contract unhealthy: {reason}")
            elif not previous_failure:
                self._record_runtime_event(
                    "technical_contract_transport_grace_started",
                    reason=reason,
                    grace_seconds=self.config.fail_closed_seconds,
                )
        else:
            if not hasattr(self, "integrity_failure_grace"):
                self.integrity_failure_grace = {}
            previous_failure = self.integrity_failure_grace.pop(
                "technical_contract", None
            )
            if previous_failure:
                self._record_runtime_event(
                    "technical_contract_transport_grace_recovered",
                    previous_failure=previous_failure,
                )
        transition = tuple(transitions)
        if transition != self.technical_transition_key:
            self.technical_transition_key = transition
            state = ",".join(
                f"{pair}:{'ACTIVE' if enabled else 'RISK-OFF'}"
                for pair, _, enabled, _ in transitions
            )
            self.notify(
                f"XGBOOST BUY GATE {state}: model=v22 healthy={healthy} reason={reason}"
            )

    def _latch_integrity_failure(self, reason: str, *, mechanism: str = "infrastructure_integrity_breaker",
                                 decision_sha256: str | None = None) -> None:
        if not hasattr(self, "portfolio_recovery"):
            self.portfolio_recovery = active_state()
        if self.portfolio_recovery.get("phase") == LATCHED:
            return
        if self.portfolio_recovery.get("phase") == EXITING:
            previous = self.portfolio_recovery.get("escalation", {})
            if (self.portfolio_recovery.get("latch_after_exit") is True
                    and previous.get("mechanism") == mechanism and previous.get("reason") == reason):
                return
            # Escalation must not create another economic episode while the
            # original native SELL is still being reconciled.
            self.portfolio_recovery["latch_after_exit"] = True
            self.portfolio_recovery["escalation"] = {"mechanism": mechanism, "reason": reason,
                                                       "observed_at": float(self.current_timestamp)}
        else:
            self.portfolio_recovery = trigger_state(
                mechanism=mechanism, scope="infrastructure" if mechanism == "infrastructure_integrity_breaker" else "portfolio",
                now=self.current_timestamp, trigger_value=reason, signal_price="",
                reason=reason, latch_after_exit=True,
            )
        self.portfolio_tripped = True
        for ledger in self.ledgers.values():
            ledger.halted = True
        self.pending_flatten.update(self.config.trading_pairs)
        if decision_sha256:
            self.portfolio_recovery["cumulative_decision_sha256"] = decision_sha256
        event = "continuous_risk_breached" if mechanism == "cumulative_risk_budget" else "integrity_failure_latched"
        self._commit_risk_events([(event, {"reason": reason, "recovery": self.portfolio_recovery})])
        label = "CUMULATIVE RISK BUDGET" if mechanism == "cumulative_risk_budget" else "INTEGRITY FAILURE"
        self.notify(f"GRID {label} LATCHED: {reason}")

    def _poll_parameter_update(self) -> None:
        if self.current_timestamp < self.next_parameter_poll:
            return
        self.next_parameter_poll = self.current_timestamp + self.config.parameter_poll_seconds
        target = Path(self.config.active_selection_file)
        if not target.exists():
            return
        stat = target.stat()
        if stat.st_mtime_ns == self.selection_mtime_ns:
            return
        self.selection_mtime_ns = stat.st_mtime_ns
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
            parameters = validate_active_selection(payload, self.config.fee_rate)
            version = str(payload["parameter_version"])
            if version == self.active_parameter_version or version == self.pending_parameter_version:
                return
            self.pending_parameter_version = version
            self.pending_parameters = parameters
            self.logger().warning(
                "Validated parameter version %s; cancelling owned orders before activation.", version
            )
        except Exception as exc:
            self.logger().error("Rejected active selection update %s: %s", target, exc)

    def _activate_pending_parameters(self) -> None:
        if self.pending_parameters is None or self.pending_parameter_version is None:
            return
        params = self.pending_parameters
        self.pair_parameters = {
            pair: dict(params["pair_parameters"][pair])
            for pair in self.config.trading_pairs
        }
        self.active_parameter_version = self.pending_parameter_version
        self.active_parameter_sha256 = str(params["selection_sha256"])
        self.grid_states.clear()
        self.parameter_blocked_pairs.clear()
        self.order_build_status = {
            pair: self._empty_order_build_status() for pair in self.config.trading_pairs
        }
        self.pending_parameters = None
        self.pending_parameter_version = None
        self.logger().warning("Activated live-grid parameter version %s.", self.active_parameter_version)

    def _pair_params(self, pair: str) -> Dict[str, Any]:
        params = self.pair_parameters.get(pair)
        if params is None:
            raise ParameterBuildError(pair, "no active pair parameters")
        return params

    def _pair_minimum_order_quote(self, pair: str) -> Decimal:
        configured = Decimal(str(self._pair_params(pair)["minimum_order_quote"]))
        return max(configured, self._exchange_minimum_order_quote(pair))

    def _pair_trading_rule(self, pair: str):
        rules = getattr(self.connector, "trading_rules", {}) or {}
        return rules.get(pair) if isinstance(rules, Mapping) else None

    def _exchange_minimum_order_quote(self, pair: str) -> Decimal:
        rule = self._pair_trading_rule(pair)
        return Decimal(str(getattr(rule, "min_notional_size", "0") or "0"))

    @staticmethod
    def _empty_order_build_status() -> Dict[str, Any]:
        return {
            "state": "UNKNOWN",
            "expected_buy_layers": 0,
            "expected_sell_layers": 0,
            "actual_buy_layers": 0,
            "actual_sell_layers": 0,
            "reason": "not_built_yet",
            "consecutive_empty_cycles": 0,
            "first_empty_at": None,
            "next_retry_at": None,
            "retry_count": 0,
            "first_failure_at": None,
            "last_build_at": None,
            "last_recovered_at": None,
            "persistent_failure_notified": False,
            "episode_id": None,
            "last_price": None,
            "buy_budget": None,
            "minimum_order_quote": None,
            "amount_step": None,
            "refresh_reason": None,
            "refresh_requested_at": None,
            "cancel_started_at": None,
            "last_cancel_attempt_at": None,
            "refresh_generation": 0,
            "refresh_warning_notified": False,
            "refresh_restricted_notified": False,
            "completed_order_ids": [],
            "maker_deferred_layers": [],
            "maker_rejection_count": 0,
            "maker_topology_refresh_count": 0,
            "maker_last_best_bid": None,
            "maker_last_best_ask": None,
            "maker_book_checked_at": None,
            "maker_book_unavailable_since": None,
            "maker_book_next_retry_at": None,
            "maker_longest_recovery_seconds": 0.0,
            "maker_last_recovered_at": None,
        }

    def _mark_expected_empty_for_active_gates(self, active_orders: list | None = None) -> None:
        """Remove stale healthy snapshots only after risk-owned orders are gone."""
        active_orders = list(active_orders or [])
        for pair in self.config.trading_pairs:
            recovery = self.pair_recovery.get(pair, {})
            phase = str(recovery.get("phase") or ACTIVE)
            if phase == ACTIVE and not self.macro_paused:
                continue
            buy_count, sell_count = self._pair_order_counts(pair, active_orders)
            if buy_count + sell_count:
                continue
            reason = (
                f"{recovery.get('mechanism') or 'risk_recovery'}:{phase}"
                if phase != ACTIVE else f"fomc_gate:{self.macro_reason}"
            )
            self._order_status(pair).update({
                "state": "EXPECTED_EMPTY", "reason": reason,
                "expected_buy_layers": 0, "expected_sell_layers": 0,
                "actual_buy_layers": 0, "actual_sell_layers": 0,
                "consecutive_empty_cycles": 0, "first_empty_at": None,
            })

    def _pair_amount_filters(self, pair: str) -> tuple[Decimal, Decimal]:
        rule = self._pair_trading_rule(pair)
        step = Decimal(str(
            getattr(rule, "min_base_amount_increment", "0") or "0"
        ))
        minimum = Decimal(str(getattr(rule, "min_order_size", "0") or "0"))
        if step < 0 or minimum < 0:
            raise ParameterBuildError(pair, "invalid LOT_SIZE filters")
        return step, minimum

    def _order_status(self, pair: str) -> Dict[str, Any]:
        if not hasattr(self, "order_build_status"):
            self.order_build_status = {}
        return self.order_build_status.setdefault(pair, self._empty_order_build_status())

    def _quantized_amount(self, pair: str, amount: Decimal) -> Decimal:
        quantizer = getattr(self.connector, "quantize_order_amount", None)
        if callable(quantizer):
            amount = Decimal(str(quantizer(pair, amount)))
        return max(amount, Decimal("0"))

    def _quantized_price(self, pair: str, price: Decimal) -> Decimal:
        quantizer = getattr(self.connector, "quantize_order_price", None)
        if callable(quantizer):
            price = Decimal(str(quantizer(pair, price)))
        if not price.is_finite() or price <= 0:
            raise ParameterBuildError(pair, "price quantized to a non-positive value")
        return price

    def _maker_book_snapshot(self, pair: str) -> tuple[Decimal, Decimal, Decimal]:
        """Return one internally consistent book snapshot for ordinary Maker orders."""
        getter = getattr(self.connector, "get_price_by_type", None)
        if not callable(getter):
            raise ParameterBuildError(pair, "best bid/ask are unavailable")
        try:
            best_bid = Decimal(str(getter(pair, PriceType.BestBid)))
            best_ask = Decimal(str(getter(pair, PriceType.BestAsk)))
            raw_mid = getter(pair, PriceType.MidPrice)
            mid_price = Decimal(str(raw_mid)) if raw_mid is not None else (
                best_bid + best_ask
            ) / Decimal("2")
        except Exception as exc:
            raise ParameterBuildError(pair, f"best bid/ask are unavailable: {exc}") from exc
        if (
            not best_bid.is_finite() or not best_ask.is_finite()
            or not mid_price.is_finite() or best_bid <= 0 or best_ask <= 0
            or mid_price <= 0 or best_bid >= best_ask
        ):
            raise ParameterBuildError(
                pair,
                f"invalid maker book best_bid={best_bid} best_ask={best_ask} mid={mid_price}",
            )
        status = self._order_status(pair)
        status.update({
            "maker_last_best_bid": str(best_bid),
            "maker_last_best_ask": str(best_ask),
            "maker_book_checked_at": float(self.current_timestamp),
        })
        return best_bid, best_ask, mid_price

    @staticmethod
    def _maker_price_is_safe(side: str, price: Decimal, *,
                             best_bid: Decimal, best_ask: Decimal) -> bool:
        return price < best_ask if side == "BUY" else price > best_bid

    def _maker_layer_id(
        self, pair: str, side: str, price: Decimal, generation: int,
    ) -> str:
        identity = (
            f"{pair}|{side}|{price}|{generation}|{self.active_parameter_sha256}"
        ).encode("utf-8")
        return hashlib.sha256(identity).hexdigest()[:24]

    def _defer_maker_layer(
        self, pair: str, side: str, price: Decimal, amount: Decimal, *,
        generation: int, reason: str, first_deferred_at: float | None = None,
        episode_id: str | None = None, already_notified: bool = False,
    ) -> Dict[str, Any]:
        """Persist one crossed Maker layer without disturbing sibling orders."""
        status = self._order_status(pair)
        layers = list(status.get("maker_deferred_layers") or [])
        layer_id = self._maker_layer_id(pair, side, price, generation)
        existing = next((value for value in layers if value.get("layer_id") == layer_id), None)
        now = float(self.current_timestamp)
        if existing is not None:
            retry_count = int(existing.get("retry_count") or 0) + 1
            retry_delay = MAKER_LAYER_RETRY_SECONDS[min(
                retry_count, len(MAKER_LAYER_RETRY_SECONDS) - 1,
            )]
            existing.update({
                "reason": reason,
                "last_rejected_at": now,
                "pending_order_id": None,
                "retry_count": retry_count,
                "next_retry_at": now + retry_delay,
            })
            status["maker_deferred_layers"] = layers
            return existing
        first_at = float(first_deferred_at if first_deferred_at is not None else now)
        episode = episode_id or f"maker:{layer_id}:{first_at:.3f}"
        layer = {
            "layer_id": layer_id,
            "episode_id": episode,
            "pair": pair,
            "side": side,
            "original_price": str(price),
            "amount": str(amount),
            "parameter_sha256": self.active_parameter_sha256,
            "refresh_generation": int(generation),
            "first_deferred_at": first_at,
            "last_rejected_at": now,
            "retry_count": 0,
            "next_retry_at": now + MAKER_LAYER_RETRY_SECONDS[0],
            "pending_order_id": None,
            "escalation_notified": False,
            "reason": reason,
        }
        layers.append(layer)
        status["maker_deferred_layers"] = layers
        status["maker_rejection_count"] = int(status.get("maker_rejection_count", 0)) + 1
        if not already_notified:
            self._record_runtime_event(
                "grid_maker_layer_deferred", pair=pair, side=side,
                original_price=str(price), amount=str(amount), reason=reason,
                episode_id=episode, layer_id=layer_id,
                refresh_generation=generation,
                best_bid=status.get("maker_last_best_bid"),
                best_ask=status.get("maker_last_best_ask"),
            )
        return layer

    def _submit_ordinary_grid_order(
        self, pair: str, side: str, price: Decimal, amount: Decimal, *,
        generation: int, deferred_layer: Mapping[str, Any] | None = None,
    ) -> str:
        submit = self.buy if side == "BUY" else self.sell
        order_id = str(submit(
            self.config.exchange, pair, amount, OrderType.LIMIT_MAKER, price,
        ))
        ledger = self.ledgers[pair]
        ledger.open_order_ids.add(order_id)
        (self.buy_order_ids if side == "BUY" else self.sell_order_ids).add(order_id)
        if not hasattr(self, "ordinary_order_intents"):
            self.ordinary_order_intents = {}
        self.ordinary_order_intents[order_id] = {
            "pair": pair,
            "side": side,
            "original_price": str(price),
            "amount": str(amount),
            "parameter_sha256": self.active_parameter_sha256,
            "refresh_generation": int(generation),
            "first_deferred_at": (
                deferred_layer.get("first_deferred_at") if deferred_layer else None
            ),
            "episode_id": deferred_layer.get("episode_id") if deferred_layer else None,
            "already_notified": bool(deferred_layer),
        }
        return order_id

    def _complete_deferred_layer(
        self, pair: str, layer: Mapping[str, Any], *, reason: str,
    ) -> None:
        status = self._order_status(pair)
        layer_id = str(layer.get("layer_id"))
        status["maker_deferred_layers"] = [
            value for value in status.get("maker_deferred_layers", [])
            if str(value.get("layer_id")) != layer_id
        ]
        duration = max(
            0.0, float(self.current_timestamp) - float(layer.get("first_deferred_at") or self.current_timestamp),
        )
        status["maker_longest_recovery_seconds"] = max(
            float(status.get("maker_longest_recovery_seconds") or 0), duration,
        )
        status["maker_last_recovered_at"] = float(self.current_timestamp)
        side_key = (
            "expected_buy_layers" if str(layer.get("side")) == "BUY"
            else "expected_sell_layers"
        )
        actual_key = (
            "actual_buy_layers" if str(layer.get("side")) == "BUY"
            else "actual_sell_layers"
        )
        status[side_key] = int(status.get(side_key, 0)) + 1
        status[actual_key] = int(status.get(actual_key, 0)) + 1
        if not status.get("maker_deferred_layers"):
            status.update({
                "state": "HEALTHY",
                "reason": "maker_layer_recovered",
            })
        self._record_runtime_event(
            "grid_maker_layer_recovered", pair=pair,
            side=str(layer.get("side")),
            original_price=str(layer.get("original_price")),
            amount=str(layer.get("amount")), duration_seconds=duration,
            retry_count=int(layer.get("retry_count") or 0), reason=reason,
            episode_id=str(layer.get("episode_id") or layer_id), layer_id=layer_id,
            refresh_generation=layer.get("refresh_generation"),
        )

    def _clear_maker_deferred_layers(self, pairs: set[str]) -> None:
        for pair in pairs:
            if pair in self.config.trading_pairs:
                self._order_status(pair)["maker_deferred_layers"] = []

    def _clear_ineligible_maker_deferred_layers(self) -> None:
        for pair in self.config.trading_pairs:
            status = self._order_status(pair)
            layers = list(status.get("maker_deferred_layers") or [])
            if not layers:
                continue
            if (
                self.pair_recovery.get(pair, {}).get("phase") != ACTIVE
                or self.ledgers[pair].halted
            ):
                status["maker_deferred_layers"] = []
                continue
            if not self.technical_buy_enabled_by_pair.get(pair, False):
                status["maker_deferred_layers"] = []

    def _advance_maker_deferred_layers(self, active_orders: list) -> bool:
        """Retry due crossed layers only; never replace their original Grid price."""
        now = float(self.current_timestamp)
        active_ids = {
            str(getattr(order, "client_order_id", "")) for order in active_orders
        }
        changed = False
        for pair in self.config.trading_pairs:
            status = self._order_status(pair)
            layers = list(status.get("maker_deferred_layers") or [])
            if (
                status.get("reason") == "maker_book_unavailable"
                and now >= float(status.get("maker_book_next_retry_at") or 0)
            ):
                status.update({
                    "state": "UNKNOWN",
                    "reason": "maker_book_retry_due",
                    "maker_book_next_retry_at": None,
                })
                self.next_refresh = 0.0
                return True
            if not layers:
                continue
            gates_allow = bool(
                self.pair_recovery.get(pair, {}).get("phase") == ACTIVE
                and not self.ledgers[pair].halted and not self.macro_paused
                and self.technical_gate_healthy_by_pair.get(pair, False)
                and self.technical_buy_enabled_by_pair.get(pair, False)
            )
            current_generation = int(status.get("refresh_generation") or 0)
            current_parameter = self.active_parameter_sha256
            if not gates_allow:
                status["maker_deferred_layers"] = []
                changed = True
                continue
            for layer in layers:
                if (
                    int(layer.get("refresh_generation") or -1) != current_generation
                    or str(layer.get("parameter_sha256") or "") != current_parameter
                ):
                    status["maker_deferred_layers"] = [
                        value for value in status.get("maker_deferred_layers", [])
                        if value.get("layer_id") != layer.get("layer_id")
                    ]
                    changed = True
                    continue
                pending_order_id = str(layer.get("pending_order_id") or "")
                if pending_order_id:
                    if pending_order_id in active_ids:
                        self._complete_deferred_layer(
                            pair, layer, reason="maker_order_confirmed_active",
                        )
                        changed = True
                        continue
                    age = now - float(layer.get("first_deferred_at") or now)
                    if (
                        age >= MAKER_LAYER_ESCALATION_SECONDS
                        and not bool(layer.get("escalation_notified"))
                    ):
                        layer["escalation_notified"] = True
                        self._record_runtime_event(
                            "grid_maker_layer_retry_delayed", pair=pair,
                            side=layer.get("side"),
                            original_price=layer.get("original_price"),
                            amount=layer.get("amount"), duration_seconds=age,
                            retry_count=layer.get("retry_count"),
                            reason="replacement_order_not_yet_confirmed",
                            episode_id=layer.get("episode_id"),
                            layer_id=layer.get("layer_id"),
                            refresh_generation=layer.get("refresh_generation"),
                        )
                        changed = True
                    if age >= MAKER_LAYER_TOPOLOGY_REFRESH_SECONDS:
                        status["maker_deferred_layers"] = []
                        status["maker_topology_refresh_count"] = int(
                            status.get("maker_topology_refresh_count", 0)
                        ) + 1
                        self._record_runtime_event(
                            "grid_maker_topology_refreshed", pair=pair,
                            reason="replacement_order_unknown_for_30_seconds",
                            duration_seconds=age,
                            episode_id=layer.get("episode_id"),
                            layer_id=layer.get("layer_id"),
                            refresh_generation=layer.get("refresh_generation"),
                        )
                        self._request_pair_order_refresh(
                            pair, reason="replacement_order_unknown_for_30_seconds",
                        )
                        return True
                    continue
                if layer.get("side") == "BUY" and not self._continuous_entry_allowed(pair):
                    # A missing cumulative anchor is an entry wait, not a
                    # maker rejection or a reason to cancel existing siblings.
                    continue
                age = now - float(layer.get("first_deferred_at") or now)
                if (
                    age >= MAKER_LAYER_ESCALATION_SECONDS
                    and not bool(layer.get("escalation_notified"))
                ):
                    layer["escalation_notified"] = True
                    self._record_runtime_event(
                        "grid_maker_layer_retry_delayed", pair=pair,
                        side=layer.get("side"),
                        original_price=layer.get("original_price"),
                        amount=layer.get("amount"), duration_seconds=age,
                        retry_count=layer.get("retry_count"),
                        reason="original_grid_price_still_crosses_book",
                        episode_id=layer.get("episode_id"),
                        layer_id=layer.get("layer_id"),
                        refresh_generation=layer.get("refresh_generation"),
                    )
                    changed = True
                if age >= MAKER_LAYER_TOPOLOGY_REFRESH_SECONDS:
                    status["maker_deferred_layers"] = []
                    status["maker_topology_refresh_count"] = int(
                        status.get("maker_topology_refresh_count", 0)
                    ) + 1
                    self._record_runtime_event(
                        "grid_maker_topology_refreshed", pair=pair,
                        reason="maker_layer_unsafe_for_30_seconds",
                        duration_seconds=age, episode_id=layer.get("episode_id"),
                        layer_id=layer.get("layer_id"),
                        refresh_generation=layer.get("refresh_generation"),
                    )
                    self._request_pair_order_refresh(
                        pair, reason="maker_layer_unsafe_for_30_seconds",
                    )
                    return True
                if now < float(layer.get("next_retry_at") or 0):
                    continue
                side = str(layer["side"])
                price = Decimal(str(layer["original_price"]))
                amount = Decimal(str(layer["amount"]))
                try:
                    best_bid, best_ask, mid_price = self._maker_book_snapshot(pair)
                    minimum = self._pair_minimum_order_quote(pair)
                    amount_step, minimum_amount = self._pair_amount_filters(pair)
                    normalized_price = self._quantized_price(pair, price)
                    normalized_amount = self._quantized_amount(pair, amount)
                    meets_minimum = amount * price >= minimum
                    if side == "BUY" and not meets_minimum and self._is_btc_buy_rounding_remainder(
                        pair, price, amount, minimum,
                    ):
                        budget = self._pair_buy_budget(pair, mid_price, self._available_balance(self.config.quote_asset))
                        meets_minimum = (
                            budget >= minimum and amount * max(price, mid_price) <= budget
                            and self._pair_order_counts(pair, active_orders)[0] == 0
                        )
                    balance_ok = (
                        normalized_amount * normalized_price <= self._available_balance(self.config.quote_asset)
                        if side == "BUY" else
                        normalized_amount <= self._available_balance(pair.split("-", 1)[0])
                    )
                    safe = bool(
                        normalized_price == price and normalized_amount == amount
                        and amount >= minimum_amount
                        and (amount_step <= 0 or amount % amount_step == 0)
                        and meets_minimum and balance_ok
                        and self._maker_price_is_safe(
                            side, price, best_bid=best_bid, best_ask=best_ask,
                        )
                    )
                except ParameterBuildError:
                    safe = False
                if safe:
                    order_id = self._submit_ordinary_grid_order(
                        pair, side, price, amount, generation=current_generation,
                        deferred_layer=layer,
                    )
                    layer["pending_order_id"] = order_id
                    layer["last_submit_at"] = now
                    changed = True
                    continue
                retry_count = int(layer.get("retry_count") or 0) + 1
                layer["retry_count"] = retry_count
                delay = MAKER_LAYER_RETRY_SECONDS[min(
                    retry_count, len(MAKER_LAYER_RETRY_SECONDS) - 1,
                )]
                layer["next_retry_at"] = now + delay
                changed = True
            remaining = list(status.get("maker_deferred_layers") or [])
            if remaining:
                live_buy, live_sell = self._pair_order_counts(pair, active_orders)
                status.update({
                    "state": "HEALTHY_DEFERRED" if live_buy + live_sell else "MAKER_WAIT",
                    "reason": "maker_layers_waiting_for_safe_book",
                    "actual_buy_layers": live_buy,
                    "actual_sell_layers": live_sell,
                })
        return changed

    def _build_sell_orders(
        self, pair: str, levels: List[Decimal], sell_budget: Decimal,
        reference_price: Decimal, cost_floor: Decimal,
    ) -> List[tuple[Decimal, Decimal]]:
        """Clip far SELL levels until every quantized order clears the floor."""
        minimum = self._pair_minimum_order_quote(pair)
        take_profit = Decimal(str(self._pair_params(pair)["take_profit"]))
        return clip_quantized_sell_levels(
            levels,
            sell_budget,
            minimum,
            lambda level: self._quantized_price(pair, max(
                level, reference_price * (Decimal("1") + take_profit), cost_floor,
            )),
            lambda amount: self._quantized_amount(pair, amount),
        )

    def _is_btc_buy_rounding_remainder(
        self, pair: str, price: Decimal, amount: Decimal, strategy_minimum: Decimal,
    ) -> bool:
        if pair != "BTC-FDUSD" or price <= 0 or amount <= 0:
            return False
        rule = self._pair_trading_rule(pair)
        tick = Decimal(str(getattr(rule, "min_price_increment", "0") or "0"))
        exchange_minimum = self._exchange_minimum_order_quote(pair)
        step, minimum_amount = self._pair_amount_filters(pair)
        notional = price * amount
        return (
            tick.is_finite() and tick > 0 and price % tick == 0
            and step > 0 and amount >= minimum_amount and amount % step == 0
            and exchange_minimum.is_finite() and 0 < exchange_minimum <= notional
            and 0 < strategy_minimum - notional < price * step
        )

    def _build_buy_orders(
        self, pair: str, levels: List[Decimal], buy_budget: Decimal, *,
        reference_price: Decimal | None = None,
    ) -> List[tuple[Decimal, Decimal]]:
        """Build nearest BUY layers using upward amount-step normalization."""
        minimum = self._pair_minimum_order_quote(pair)
        amount_step, minimum_amount = self._pair_amount_filters(pair)
        orders = clip_quantized_buy_levels(
            levels,
            buy_budget,
            minimum,
            lambda level: self._quantized_price(pair, level),
            lambda amount: self._quantized_amount(pair, amount),
            amount_step=amount_step,
            minimum_amount=minimum_amount,
        )
        if (orders or pair != "BTC-FDUSD" or not levels or reference_price is None
                or not minimum <= buy_budget < 2 * minimum):
            return orders
        price = self._quantized_price(pair, max(levels))
        if price <= 0:
            return []
        valuation_price = max(price, reference_price)
        amount = self._quantized_amount(pair, min(minimum / price, buy_budget / valuation_price))
        # The single layer met the strategy's nominal minimum before rounding.
        # Only the exchange's lot step may reduce it, within the same funding and inventory limits.
        if (amount * valuation_price <= buy_budget
                and self._is_btc_buy_rounding_remainder(pair, price, amount, minimum)):
            return [(price, amount)]
        return []

    def _pair_buy_budget(self, pair: str, mid_price: Decimal, remaining_quote: Decimal) -> Decimal:
        ledger = self.ledgers[pair]
        budget = min(max(ledger.quote, Decimal("0")), self.config.side_budget_quote, remaining_quote)
        if self.config.inventory_exit_enabled:
            inventory_delta = ledger.inventory_delta()
            extra_quote = max(inventory_delta, Decimal("0")) * mid_price
            baseline_deficit_quote = max(-inventory_delta, Decimal("0")) * mid_price
            budget = min(budget, max(
                baseline_deficit_quote + self.config.max_extra_inventory_quote - extra_quote, Decimal("0"),
            ))
        return budget

    def _wait_for_order_reconciliation(self, pair: str, reason: str) -> None:
        """Preserve the grid and cancel cursor while waiting for exchange proof."""
        status = self._order_status(pair)
        now = float(self.current_timestamp)
        if status.get("refresh_requested_at") is None:
            status["refresh_requested_at"] = now
        if now - float(status["refresh_requested_at"]) >= PAIR_REFRESH_WARNING_SECONDS:
            self._record_order_build_failure(pair, reason)
        # A prolonged wait is reported as an execution fault, but retries must
        # stay on this asynchronous path without resetting the cancel cursor.
        status.update(state="REBUILDING", reason=reason)

    def _record_order_build_failure(self, pair: str, reason: str) -> None:
        status = self._order_status(pair)
        now = float(self.current_timestamp)
        first_failure = status.get("first_failure_at")
        if first_failure is None:
            first_failure = now
            status["first_failure_at"] = now
            status["episode_id"] = f"{pair}:{now:.3f}"
            self._record_runtime_event(
                "grid_order_set_missing", pair=pair, reason=reason,
                episode_id=status["episode_id"],
                price=str(status.get("last_price") or ""),
                buy_budget=str(status.get("buy_budget") or ""),
                minimum_order_quote=str(status.get("minimum_order_quote") or ""),
                amount_step=str(status.get("amount_step") or ""),
            )
        retry_count = int(status.get("retry_count", 0))
        delay = ORDER_REBUILD_BACKOFF_SECONDS[min(
            retry_count, len(ORDER_REBUILD_BACKOFF_SECONDS) - 1
        )]
        status.update({
            "state": "RETRYING" if now - float(first_failure) < 60 else "RESTRICTED",
            "reason": reason,
            "next_retry_at": now + delay,
            "retry_count": retry_count + 1,
        })
        if now - float(first_failure) >= 60 and not status.get("persistent_failure_notified"):
            status["persistent_failure_notified"] = True
            self._record_runtime_event(
                "grid_order_rebuild_failed", pair=pair, reason=reason,
                retry_count=status["retry_count"], episode_id=status.get("episode_id"),
            )

    def _mark_order_build_healthy(
        self, pair: str, *, expected_buy: int, expected_sell: int,
        actual_buy: int, actual_sell: int, reason: str = "orders_submitted",
    ) -> None:
        status = self._order_status(pair)
        previous_state = str(status.get("state", "UNKNOWN"))
        was_failure = status.get("first_failure_at") is not None
        episode_id = status.get("episode_id")
        previous_reason = str(status.get("reason") or "expected_orders_missing")
        first_failure_at = status.get("first_failure_at")
        status.update({
            "state": "HEALTHY" if actual_buy + actual_sell > 0 else "EXPECTED_EMPTY",
            "expected_buy_layers": int(expected_buy),
            "expected_sell_layers": int(expected_sell),
            "actual_buy_layers": int(actual_buy),
            "actual_sell_layers": int(actual_sell),
            "reason": reason,
            "consecutive_empty_cycles": 0,
            "first_empty_at": None,
            "next_retry_at": None,
            "retry_count": 0,
            "first_failure_at": None,
            "last_build_at": float(self.current_timestamp),
            "persistent_failure_notified": False,
            "episode_id": None,
        })
        if was_failure or previous_state in {"MISSING", "RETRYING", "RESTRICTED"}:
            status["last_recovered_at"] = float(self.current_timestamp)
            self._record_runtime_event(
                "grid_order_set_recovered", pair=pair,
                reason="pair_order_set_rebuilt",
                actual_buy_layers=actual_buy, actual_sell_layers=actual_sell,
                episode_id=episode_id,
                error_summary=previous_reason,
                duration_seconds=(
                    max(0.0, float(self.current_timestamp) - float(first_failure_at))
                    if first_failure_at is not None else 0.0
                ),
            )

    def _pair_order_counts(self, pair: str, active_orders: list) -> tuple[int, int]:
        active_ids = {
            str(order.client_order_id)
            for order in active_orders
            if str(getattr(order, "trading_pair", "")) == pair
        }
        return (
            len(active_ids & self.buy_order_ids),
            len(active_ids & self.sell_order_ids),
        )

    def _pair_owned_active_orders(self, pair: str, active_orders: list) -> list:
        active_orders = self._reconcile_order_ownership(active_orders)
        owned = self._owned_order_ids()
        return [
            order for order in active_orders
            if str(getattr(order, "trading_pair", "")) == pair
            and str(getattr(order, "client_order_id", "")) in owned
        ]

    def _request_pair_order_refresh(
        self, pair: str, *, reason: str, completed_order_id: str | None = None,
    ) -> None:
        status = self._order_status(pair)
        if completed_order_id:
            completed = list(status.get("completed_order_ids") or [])
            if completed_order_id not in completed:
                completed.append(completed_order_id)
            status["completed_order_ids"] = completed[-20:]
        if status.get("state") in {
            "REFRESH_REQUESTED", "CANCEL_PENDING", "REBUILDING",
        }:
            return
        now = float(self.current_timestamp)
        retrying = status.get("state") in {"MISSING", "RETRYING", "RESTRICTED"} and status.get("refresh_requested_at") is not None
        requested_at = status.get("refresh_requested_at") if retrying else None
        status.update({
            "state": "REFRESH_REQUESTED",
            "reason": reason,
            "refresh_reason": reason,
            "refresh_requested_at": requested_at if requested_at is not None else now,
            "cancel_started_at": None,
            "last_cancel_attempt_at": status.get("last_cancel_attempt_at") if retrying else None,
            "refresh_generation": int(status.get("refresh_generation", 0)) + (0 if retrying else 1),
            "refresh_warning_notified": False,
            "refresh_restricted_notified": False,
            "consecutive_empty_cycles": 0,
            "first_empty_at": None,
        })

    def _advance_pair_order_refreshes(
        self, prices: Dict[str, Decimal], active_orders: list,
    ) -> bool:
        """Cancel then rebuild one pair generation without overlapping old orders."""
        now = float(self.current_timestamp)
        for pair in self.config.trading_pairs:
            status = self._order_status(pair)
            phase = str(status.get("state", ""))
            if phase not in {"REFRESH_REQUESTED", "CANCEL_PENDING", "REBUILDING"}:
                continue
            if (
                self.pair_recovery.get(pair, {}).get("phase") != ACTIVE
                or self.ledgers[pair].halted
                or self.macro_paused
                or not self.technical_gate_healthy_by_pair.get(pair, False)
            ):
                status.update({
                    "state": "INTENTIONAL_IDLE",
                    "reason": "pair_refresh_aborted_by_active_risk_gate",
                    "refresh_reason": None,
                    "refresh_requested_at": None,
                })
                return True
            pair_orders = self._pair_owned_active_orders(pair, active_orders)
            if status.get("refresh_reason") == "btc_v23_buy_orders_resume":
                protected_ids = {self.flatten_order_ids.get(pair), self.inventory_exit_order_ids.get(pair),
                                 getattr(self, "reentry_order_ids", {}).get(pair)}
                if any(order.client_order_id in protected_ids for order in pair_orders):
                    continue  # The exit/reentry owner reconciles its own order.
            if phase == "REFRESH_REQUESTED":
                status["state"] = "CANCEL_PENDING"
                status["cancel_started_at"] = now
                phase = "CANCEL_PENDING"
            if phase == "CANCEL_PENDING" and pair_orders:
                last_attempt = float(status.get("last_cancel_attempt_at") or 0)
                if now - last_attempt >= 5:
                    self.cancel_owned_orders(active=pair_orders, pairs={pair})
                    status["last_cancel_attempt_at"] = now
                age = now - float(status.get("refresh_requested_at") or now)
                if age >= PAIR_REFRESH_WARNING_SECONDS and not status.get("refresh_warning_notified"):
                    status["refresh_warning_notified"] = True
                    self._record_runtime_event(
                        "grid_pair_refresh_delayed", pair=pair,
                        reason=str(status.get("refresh_reason") or "pair_refresh"),
                        duration_seconds=age,
                        refresh_generation=status.get("refresh_generation"),
                    )
                if age >= PAIR_REFRESH_RESTRICT_SECONDS and not status.get("refresh_restricted_notified"):
                    status["refresh_restricted_notified"] = True
                    self._record_runtime_event(
                        "grid_order_rebuild_failed", pair=pair,
                        reason="pair cancellation remained incomplete",
                        duration_seconds=age,
                        refresh_generation=status.get("refresh_generation"),
                    )
                return True
            if phase == "CANCEL_PENDING":
                self._prune_inactive_order_ownership(active_orders)
                status["state"] = "REBUILDING"
                phase = "REBUILDING"
            if phase == "REBUILDING":
                if now < float(status.get("next_retry_at") or 0):
                    return True
                if self._pair_owned_active_orders(pair, active_orders):
                    status["state"] = "CANCEL_PENDING"
                    return True
                try:
                    self._place_pair_grid(
                        pair, prices[pair], self._available_balance(self.config.quote_asset),
                    )
                except OrderReconciliationPending as exc:
                    self._wait_for_order_reconciliation(pair, str(exc))
                    return True
                except ParameterBuildError as exc:
                    self._record_order_build_failure(pair, str(exc))
                    return True
                self.parameter_blocked_pairs.pop(pair, None)
                self._order_status(pair).update({
                    "refresh_reason": None,
                    "refresh_requested_at": None,
                    "cancel_started_at": None,
                    "last_cancel_attempt_at": None,
                    "refresh_warning_notified": False,
                    "refresh_restricted_notified": False,
                    "completed_order_ids": [],
                })
                return True
        return False

    def _check_order_liveness_and_rebuild(
        self, prices: Dict[str, Decimal], active_orders: list,
    ) -> bool:
        """Detect and rebuild only the affected pair; never cancel its peer."""
        rebuilt = False
        now = float(self.current_timestamp)
        for pair in self.config.trading_pairs:
            status = self._order_status(pair)
            buy_count, sell_count = self._pair_order_counts(pair, active_orders)
            status["actual_buy_layers"] = buy_count
            status["actual_sell_layers"] = sell_count
            expected = int(status.get("expected_buy_layers", 0)) + int(
                status.get("expected_sell_layers", 0)
            )
            actual = buy_count + sell_count
            deferred_layers = list(status.get("maker_deferred_layers") or [])
            pair_active = (
                self.pair_recovery.get(pair, {}).get("phase") == ACTIVE
                and not self.ledgers[pair].halted
                and not self.macro_paused
                and self.technical_gate_healthy_by_pair.get(pair, False)
            )
            if (
                (not self.technical_buy_enabled_by_pair.get(pair, False)
                 or not self._continuous_entry_allowed(pair))
                and int(status.get("expected_sell_layers", 0)) == 0
            ):
                status.update({
                    "state": "INTENTIONAL_IDLE",
                    "expected_buy_layers": 0,
                    "reason": ("technical_buy_gate_blocks_buy"
                               if not self.technical_buy_enabled_by_pair.get(pair, False)
                               else "cumulative_risk_budget_blocks_buy"),
                    "consecutive_empty_cycles": 0,
                    "first_empty_at": None,
                })
                continue
            if pair_active and expected <= 0 and actual == 0 and (
                str(status.get("reason", "")).endswith(":REENTRY")
                or str(status.get("reason", "")).endswith(":COOLDOWN")
            ):
                # Inventory was already bought back. Repair pre-fix snapshots
                # via normal order reconciliation, never another market BUY.
                self._request_pair_order_refresh(pair, reason="risk_reentry_order_refresh")
                rebuilt = True
                continue
            if not pair_active or expected <= 0:
                status["consecutive_empty_cycles"] = 0
                status["first_empty_at"] = None
                continue
            if deferred_layers:
                status.update({
                    "state": "HEALTHY_DEFERRED" if actual > 0 else "MAKER_WAIT",
                    "reason": "maker_layers_waiting_for_safe_book",
                    "consecutive_empty_cycles": 0,
                    "first_empty_at": None,
                })
                continue
            order_set_complete = (
                buy_count >= int(status.get("expected_buy_layers", 0))
                and sell_count >= int(status.get("expected_sell_layers", 0))
            )
            if order_set_complete and actual > 0:
                if status.get("state") in {"MISSING", "RETRYING", "RESTRICTED"}:
                    self._mark_order_build_healthy(
                        pair, expected_buy=int(status.get("expected_buy_layers", 0)),
                        expected_sell=int(status.get("expected_sell_layers", 0)),
                        actual_buy=buy_count, actual_sell=sell_count,
                        reason="active_orders_confirmed",
                    )
                continue
            if status.get("first_empty_at") is None:
                status["first_empty_at"] = now
            status["consecutive_empty_cycles"] = int(
                status.get("consecutive_empty_cycles", 0)
            ) + 1
            empty_age = now - float(status["first_empty_at"])
            if status["consecutive_empty_cycles"] < 3 or empty_age < UNEXPECTED_ORDER_GAP_SECONDS:
                continue
            if status.get("state") not in {"MISSING", "RETRYING", "RESTRICTED"}:
                status["state"] = "MISSING"
                self._record_order_build_failure(pair, "expected_orders_missing")
            self._request_pair_order_refresh(pair, reason="expected_orders_missing")
            rebuilt = True
        return rebuilt

    def _place_grids(self, prices: Dict[str, Decimal]) -> None:
        # Exchange available balances already exclude quantities locked by
        # orders from a previous process.  Ledger budgets retain strategy
        # ownership; the exchange balances add a second, real-time cap.
        remaining_quote = self._available_balance(self.config.quote_asset)
        for pair in self.config.trading_pairs:
            try:
                remaining_quote = self._place_pair_grid(pair, prices[pair], remaining_quote)
                previous_reason = self.parameter_blocked_pairs.pop(pair, None)
                if previous_reason is not None:
                    self._record_runtime_event(
                        "grid_parameter_pair_recovered", pair=pair,
                        parameter_version=self.active_parameter_version,
                        parameter_sha256=self.active_parameter_sha256,
                        reason="pair_parameter_order_build_recovered",
                        previous_reason=previous_reason,
                    )
            except OrderReconciliationPending as exc:
                self._wait_for_order_reconciliation(pair, str(exc))
            except ParameterBuildError as exc:
                reason = str(exc)
                self._record_order_build_failure(pair, reason)
                previous_reason = self.parameter_blocked_pairs.get(pair)
                self.parameter_blocked_pairs[pair] = reason
                self.grid_states.pop(pair, None)
                if previous_reason != reason:
                    self._record_runtime_event(
                        "grid_parameter_pair_restricted", pair=pair,
                        parameter_version=self.active_parameter_version,
                        parameter_sha256=self.active_parameter_sha256,
                        reason=reason,
                    )

    def _place_pair_grid(
        self, pair: str, price: Decimal, remaining_quote: Decimal,
    ) -> Decimal:
        ledger = self.ledgers[pair]
        if ledger.halted:
            return remaining_quote
        self._require_exchange_pair_empty(pair)
        existing = [
            order for order in self._strategy_pair_active_orders()
            if str(getattr(order, "trading_pair", "")) == pair
        ]
        if existing:
            raise ParameterBuildError(
                pair, f"refusing overlapping grid generation: {len(existing)} active orders remain",
            )
        status = self._order_status(pair)
        params = self._pair_params(pair)
        try:
            best_bid, best_ask, mid_price = self._maker_book_snapshot(pair)
        except ParameterBuildError as exc:
            now = float(self.current_timestamp)
            if status.get("maker_book_unavailable_since") is None:
                status["maker_book_unavailable_since"] = now
            status.update({
                "state": "MAKER_WAIT",
                "reason": "maker_book_unavailable",
                "maker_book_next_retry_at": now + MAKER_LAYER_RETRY_SECONDS[0],
                "expected_buy_layers": 0,
                "expected_sell_layers": 0,
                "actual_buy_layers": 0,
                "actual_sell_layers": 0,
                "last_book_error": str(exc),
            })
            return remaining_quote
        status["maker_book_unavailable_since"] = None
        status["maker_book_next_retry_at"] = None
        generation = int(status.get("refresh_generation") or 0) + 1
        status["refresh_generation"] = generation
        state = self.grid_states.get(pair)
        if state is None:
            state = self._new_grid(pair, mid_price)
            self.grid_states[pair] = state
        elif (mid_price > state.upper * (Decimal("1") + params["move_threshold"])
              or mid_price < state.lower * (Decimal("1") - params["move_threshold"])):
            if self.current_timestamp - state.last_move_ts >= params["min_grid_move_seconds"]:
                state = self._new_grid(pair, mid_price, state.moves + 1)
                self.grid_states[pair] = state
        lower_levels = [level for level in state.levels if level < mid_price]
        upper_levels = [level for level in state.levels if level > mid_price]
        buy_budget = self._pair_buy_budget(pair, mid_price, remaining_quote)
        minimum_order_quote = self._pair_minimum_order_quote(pair)
        amount_step, _ = self._pair_amount_filters(pair)
        buy_orders: List[tuple[Decimal, Decimal]] = []
        buy_build_error: Optional[str] = None
        if (lower_levels and self.technical_buy_enabled_by_pair.get(pair, False)
                and self._continuous_entry_allowed(pair)):
            buy_orders = self._build_buy_orders(pair, lower_levels, buy_budget, reference_price=mid_price)
            if buy_budget >= minimum_order_quote and not buy_orders:
                status = self._order_status(pair)
                status.update({
                    "last_price": str(mid_price), "buy_budget": str(buy_budget),
                    "minimum_order_quote": str(minimum_order_quote),
                    "amount_step": str(amount_step),
                })
                buy_build_error = (
                    f"BUY build produced no executable order: price={mid_price} "
                    f"budget={buy_budget} minimum={minimum_order_quote} step={amount_step}"
                )
        base_asset = pair.split("-", 1)[0]
        sell_budget = min(
            max(ledger.base, Decimal("0")), ledger.episode_base_baseline,
            self._available_balance(base_asset),
        )
        sell_orders: List[tuple[Decimal, Decimal]] = []
        if upper_levels and sell_budget > 0:
            cost_floor = (
                ledger.minimum_profitable_sell_price(self._inventory_profit_floor_rate(pair))
                if self.config.cost_floor_enabled else Decimal("0")
            )
            sell_orders = self._build_sell_orders(
                pair, upper_levels, sell_budget, mid_price, cost_floor,
            )
        self._validate_order_generation(pair, buy_orders, sell_orders, sell_budget)
        safe_buy_orders: List[tuple[Decimal, Decimal]] = []
        safe_sell_orders: List[tuple[Decimal, Decimal]] = []
        for side, orders, safe_orders in (
            ("BUY", buy_orders, safe_buy_orders),
            ("SELL", sell_orders, safe_sell_orders),
        ):
            for order_price, amount in orders:
                if self._maker_price_is_safe(
                    side, order_price, best_bid=best_bid, best_ask=best_ask,
                ):
                    safe_orders.append((order_price, amount))
                else:
                    self._defer_maker_layer(
                        pair, side, order_price, amount, generation=generation,
                        reason="pre_submit_price_crosses_latest_book",
                    )
        submitted_quote = Decimal("0")
        submitted_buy = 0
        for order_price, amount in safe_buy_orders:
            self._submit_ordinary_grid_order(
                pair, "BUY", order_price, amount, generation=generation,
            )
            submitted_quote += amount * order_price
            submitted_buy += 1
        remaining_quote = max(remaining_quote - submitted_quote, Decimal("0"))
        for sell_price, amount in safe_sell_orders:
            self._submit_ordinary_grid_order(
                pair, "SELL", sell_price, amount, generation=generation,
            )
        expected_buy = len(safe_buy_orders)
        expected_sell = len(safe_sell_orders)
        if buy_build_error is not None:
            # Preserve and execute the safe SELL side even if a future exchange
            # filter combination makes the BUY side temporarily unbuildable.
            # Persist the missing BUY expectation so liveness recovery does not
            # mistake the surviving SELL orders for a healthy complete set.
            status = self._order_status(pair)
            status.update({
                "expected_buy_layers": min(
                    len(lower_levels), int(buy_budget // minimum_order_quote),
                ),
                "expected_sell_layers": expected_sell,
                "actual_buy_layers": submitted_buy,
                "actual_sell_layers": expected_sell,
            })
            raise ParameterBuildError(pair, buy_build_error)
        if expected_buy + expected_sell == 0:
            reason = (
                "technical_buy_gate_blocks_buy" if not self.technical_buy_enabled_by_pair.get(pair, False)
                else "cumulative_risk_budget_blocks_buy" if not self._continuous_entry_allowed(pair)
                else "insufficient_budget_or_inventory_for_legal_order"
            )
        else:
            reason = "orders_submitted"
        self._mark_order_build_healthy(
            pair, expected_buy=expected_buy, expected_sell=expected_sell,
            actual_buy=submitted_buy, actual_sell=len(safe_sell_orders), reason=reason,
        )
        if status.get("maker_deferred_layers"):
            status.update({
                "state": (
                    "HEALTHY_DEFERRED"
                    if submitted_buy + len(safe_sell_orders) > 0 else "MAKER_WAIT"
                ),
                "reason": "maker_layers_waiting_for_safe_book",
            })
        return remaining_quote

    @staticmethod
    def _validate_order_generation(
        pair: str,
        buy_orders: List[tuple[Decimal, Decimal]],
        sell_orders: List[tuple[Decimal, Decimal]],
        sell_budget: Decimal,
    ) -> None:
        """Reject duplicate prices or inventory-unsafe SELL generations pre-submit."""
        for side, orders in (("BUY", buy_orders), ("SELL", sell_orders)):
            prices = [Decimal(str(order_price)) for order_price, _ in orders]
            if len(prices) != len(set(prices)):
                raise ParameterBuildError(
                    pair, f"duplicate normalized {side} prices in grid generation",
                )
            if any(Decimal(str(amount)) <= 0 for _, amount in orders):
                raise ParameterBuildError(pair, f"non-positive {side} quantity")
        sell_total = sum((Decimal(str(amount)) for _, amount in sell_orders), Decimal("0"))
        if sell_total > sell_budget:
            raise ParameterBuildError(
                pair, f"SELL generation exceeds owned inventory: {sell_total}>{sell_budget}",
            )

    def _available_balance(self, asset: str) -> Decimal:
        value = Decimal(str(self.connector.get_available_balance(asset)))
        if not value.is_finite():
            raise RuntimeError(f"Non-finite available balance for {asset}")
        return max(value, Decimal("0"))

    def _strategy_pair_active_orders(self, active_orders: list | None = None) -> list:
        """Return all connector-tracked orders on Grid's pair-exclusive symbols."""
        candidates = list(active_orders or [])
        candidates.extend(list(getattr(self.connector, "limit_orders", []) or []))
        pairs = set(self.config.trading_pairs)
        by_id = {}
        for order in candidates:
            order_id = str(getattr(order, "client_order_id", ""))
            pair = str(getattr(order, "trading_pair", ""))
            if order_id and pair in pairs:
                by_id[order_id] = order
        return list(by_id.values())

    def _reconcile_order_ownership(self, active_orders: list) -> list:
        """Recover lost IDs from this strategy's durable Order records, never a prefix.

        Adoption repairs tracking only: partial fills remain the responsibility
        of the connector/TradeFill stream and are not booked a second time.
        Unproven and protective orders remain visible and block overlapping grids.
        """
        orders = self._strategy_pair_active_orders(active_orders)
        special = (set(getattr(self, "flatten_order_ids", {}).values())
                   | set(getattr(self, "reentry_order_ids", {}).values())
                   | set(getattr(self, "inventory_exit_order_ids", {}).values()))
        unknown = [order for order in orders
                   if str(order.client_order_id) not in self._owned_order_ids() | special]
        database = self._runtime_database() if unknown else None
        if database is None:
            return orders
        try:
            with closing(sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True, timeout=1)) as conn:
                for order in unknown:
                    order_id, pair = str(order.client_order_id), str(order.trading_pair)
                    row = conn.execute(
                        'SELECT config_file_path, strategy, market, symbol, order_type, '
                        'last_status, exchange_order_id FROM "Order" WHERE id=?', (order_id,),
                    ).fetchone()
                    if not row:
                        continue
                    config, strategy, market, symbol, kind, status, exchange_id = row
                    if (Path(str(config)).name != database.with_suffix('.yml').name
                            or str(strategy) != "walk_forward_portfolio_grid_live"
                            or str(market) != self.config.exchange or str(symbol) != pair
                            or str(kind) != "LIMIT_MAKER"):
                        continue
                    # A terminal database row conflicting with an active connector
                    # order needs reconciliation, not silent deletion or adoption.
                    if any(token in str(status) for token in ("Completed", "Cancelled", "Failure")):
                        continue
                    is_buy = getattr(order, "is_buy", None)
                    if is_buy is None:
                        if str(status) == "BuyOrderCreated":
                            is_buy = True
                        elif str(status) == "SellOrderCreated":
                            is_buy = False
                        else:
                            continue
                    if (str(status) == "BuyOrderCreated" and not is_buy) or (
                        str(status) == "SellOrderCreated" and is_buy
                    ):
                        continue
                    tracked = (getattr(self.connector, "in_flight_orders", {}) or {}).get(order_id)
                    actual_id = getattr(tracked, "exchange_order_id", None)
                    if actual_id is not None and str(actual_id) != str(exchange_id):
                        continue
                    self.ledgers[pair].open_order_ids.add(order_id)
                    self._order_status(pair).pop("reconciliation_error", None)
                    (self.buy_order_ids if is_buy else self.sell_order_ids).add(order_id)
                    self._record_runtime_event(
                        "grid_order_tracking_restored", pair=pair, order_id=order_id,
                        exchange_order_id=str(exchange_id), source="strategy_order_database",
                    )
        except (OSError, sqlite3.Error) as exc:
            # Keep the order visible; it must still block a new generation.
            for order in unknown:
                self._order_status(str(order.trading_pair))["reconciliation_error"] = str(exc)
        return orders

    def _require_exchange_pair_empty(self, pair: str) -> None:
        try:
            self._verify_exchange_pair_empty(pair)
        except ParameterBuildError as exc:
            raise OrderReconciliationPending(
                pair, str(exc).removeprefix(f"{pair}: "),
            ) from exc

    def _verify_exchange_pair_empty(self, pair: str) -> None:
        configured = str(getattr(self.config, "runtime_state_file", "") or "")
        if not configured:
            return  # In-memory fixtures have no Guard contract; production always does.
        path = Path(configured).parent / "grid_exchange_order_snapshot.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            row = payload["pairs"][pair]
            sampled_at = float(row["sampled_at"])
            age = float(self.current_timestamp) - sampled_at
            if payload.get("schema") != "grid-exchange-orders-v1" or not payload.get("account_fingerprint"):
                raise ValueError("unbound exchange order evidence")
            if age < -5 or age > 30:
                raise ValueError("exchange order evidence is stale")
            if sampled_at < float(self._order_status(pair).get("last_cancel_attempt_at") or 0):
                raise ValueError("awaiting exchange verification after cancellation")
            orders = row["orders"]
            if not isinstance(orders, list):
                raise ValueError("invalid exchange order evidence")
            self._order_status(pair)["exchange_open_orders"] = orders
            if orders:
                raise ValueError(f"exchange still has {len(orders)} active orders")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ParameterBuildError(pair, f"订单核对未完成: {exc}") from exc

    def cancel_strategy_pair_orders(self, active_orders: list | None = None) -> int:
        # BTC/ETH-FDUSD are reserved exclusively for this Grid strategy.  This
        # intentionally includes connector-restored orders absent from the
        # latest runtime-state write (for example, an abrupt kill mid-tick).
        orders = self._reconcile_order_ownership(active_orders)
        attempts = getattr(self, "shutdown_cancel_attempts", {})
        now = self.current_timestamp
        for order in orders:
            if str(order.client_order_id) not in self._owned_order_ids():
                continue
            last_attempt = attempts.get(order.client_order_id)
            if last_attempt is not None and now - float(last_attempt) < 5:
                continue
            self.cancel(
                self.config.exchange, order.trading_pair, order.client_order_id,
            )
            attempts[order.client_order_id] = now
        self.shutdown_cancel_attempts = attempts
        return len(orders)

    def _startup_order_reconciliation(self, active_orders: list) -> bool:
        if self.startup_reconcile_complete:
            return False
        now = self.current_timestamp
        if self.startup_reconcile_started_at is None:
            self.startup_reconcile_started_at = now
            self._record_runtime_event(
                "startup_order_reconciliation_started",
                wait_seconds=self.config.startup_order_reconcile_seconds,
            )
        orders = self._reconcile_order_ownership(active_orders)
        if orders:
            self.startup_reconcile_quiet_cycles = 0
            for order in orders:
                last_attempt = self.startup_reconcile_cancel_attempts.get(
                    order.client_order_id,
                )
                if last_attempt is not None and now - last_attempt < 5:
                    continue
                special = (set(self.flatten_order_ids.values())
                           | set(getattr(self, "reentry_order_ids", {}).values())
                           | set(self.inventory_exit_order_ids.values()))
                if str(order.client_order_id) not in self._owned_order_ids() or str(order.client_order_id) in special:
                    self._order_status(str(order.trading_pair))["reconciliation_error"] = (
                        "活动订单归属待核实或为保护订单，禁止自动撤销及重建"
                    )
                    continue
                self.cancel(
                    self.config.exchange, order.trading_pair, order.client_order_id,
                )
                self.startup_reconcile_cancel_attempts[order.client_order_id] = now
                self._order_status(str(order.trading_pair))["last_cancel_attempt_at"] = now
        else:
            try:
                for pair in self.config.trading_pairs:
                    self._require_exchange_pair_empty(pair)
            except OrderReconciliationPending as exc:
                self._wait_for_order_reconciliation(exc.pair, str(exc))
                self.startup_reconcile_quiet_cycles = 0
                return True
            self.startup_reconcile_quiet_cycles += 1
        elapsed = now - self.startup_reconcile_started_at
        if (
            elapsed >= self.config.startup_order_reconcile_seconds
            and self.startup_reconcile_quiet_cycles >= 3
        ):
            self.startup_reconcile_complete = True
            self.next_refresh = 0.0
            self._record_runtime_event(
                "startup_order_reconciliation_complete",
                elapsed_seconds=elapsed,
                cancelled_order_ids=sorted(self.startup_reconcile_cancel_attempts),
            )
            return False
        return True

    def _inventory_profit_floor_rate(self, pair: str) -> Decimal:
        take_profit = Decimal(str(self._pair_params(pair)["take_profit"]))
        started = self.excess_inventory_started_at.get(pair)
        if started is None:
            return take_profit
        age = max(0.0, self.current_timestamp - float(started))
        return (
            take_profit
            if age < self.config.profit_protection_seconds else Decimal("0")
        )

    def _process_inventory_exit_policy(
        self, prices: Dict[str, Decimal], active_orders: list,
    ) -> bool:
        """Maintain the 48h excess timer against the last completed inventory episode."""
        active_ids = {order.client_order_id for order in active_orders}
        owned = self._owned_active_orders(active_orders)
        action_pending = False
        for pair, ledger in self.ledgers.items():
            if self.pair_recovery[pair].get("phase") == REENTRY or self.portfolio_recovery.get("phase") == REENTRY:
                # Partial reentry fills belong to the new, as-yet unconfirmed baseline.
                continue
            was_pending = pair in self.pending_inventory_exit
            extra = max(ledger.inventory_delta(), Decimal("0"))
            if extra <= 0:
                getattr(self, "inventory_exit_dust", {}).pop(pair, None)
                self.excess_inventory_started_at[pair] = None
                self.pending_inventory_exit.discard(pair)
                order_id = self.inventory_exit_order_ids.get(pair)
                if order_id is not None and order_id not in active_ids:
                    self.inventory_exit_order_ids.pop(pair, None)
                    ledger.open_order_ids.discard(order_id)
                if was_pending:
                    self._record_runtime_event(
                        "position_protection_recovered", pair=pair,
                        reason="managed excess inventory cleared",
                    )
                continue
            if self.excess_inventory_started_at.get(pair) is None:
                self.excess_inventory_started_at[pair] = self.current_timestamp
            age = self.current_timestamp - float(self.excess_inventory_started_at[pair])
            if age < self.config.max_extra_inventory_hold_seconds:
                continue
            order_id = self.inventory_exit_order_ids.get(pair)
            if order_id is not None and order_id in active_ids:
                action_pending = True
                continue
            # Test tradability BEFORE touching ordinary orders. Dust must not
            # cancel the grid, block SELL budgets, or flood the event ring.
            price = prices[pair]
            step, minimum_amount = self._pair_amount_filters(pair)
            amount = min(extra, self._quantized_amount(pair, extra))
            if step > 0:
                amount = (amount // step) * step
            rules = getattr(self.connector, "trading_rules", {}) or {}
            rule = rules.get(pair)
            minimum_quote = Decimal(str(getattr(rule, "min_notional_size", None)
                                        or self.config.min_order_quote))
            if amount <= 0 or amount < minimum_amount or amount * price < minimum_quote:
                if not hasattr(self, "inventory_exit_dust"):
                    self.inventory_exit_dust = {}
                fingerprint = (str(extra), str(step), str(minimum_amount), str(minimum_quote))
                previous = self.inventory_exit_dust.get(pair, {})
                self.inventory_exit_dust[pair] = {
                    "phase": "DUST", "fingerprint": list(fingerprint),
                    "quantity": str(extra), "tradable_quantity": str(amount),
                    "estimated_quote": str(extra * price), "checked_at": self.current_timestamp,
                }
                self.pending_inventory_exit.discard(pair)
                if tuple(previous.get("fingerprint", ())) != fingerprint:
                    self._record_runtime_event(
                        "inventory_48h_exit_below_exchange_minimum", pair=pair,
                        excess_quote=str(extra * price), amount=str(amount),
                        minimum_quote=str(minimum_quote), reason="dust_no_order_no_grid_cancel",
                    )
                continue
            getattr(self, "inventory_exit_dust", {}).pop(pair, None)
            self.pending_inventory_exit.add(pair)
            if order_id is not None:
                self.inventory_exit_order_ids.pop(pair, None)
                ledger.open_order_ids.discard(order_id)
            pair_orders = [order for order in owned if order.trading_pair == pair]
            if pair_orders:
                for order in pair_orders:
                    self.cancel(self.config.exchange, pair, order.client_order_id)
                action_pending = True
                continue
            order_id = self.sell(self.config.exchange, pair, amount, OrderType.MARKET)
            ledger.open_order_ids.add(order_id)
            self.inventory_exit_order_ids[pair] = order_id
            self.sell_order_ids.add(order_id)
            self._record_runtime_event(
                "inventory_48h_excess_taker_exit",
                pair=pair, amount=str(amount), excess_quote=str(amount * price),
                reason="managed excess inventory exceeded maximum hold time",
            )
            action_pending = True
        return action_pending

    def _continuous_entry_allowed(self, pair: str) -> bool:
        if getattr(self, "_risk_checkpoint_pending", False):
            return False
        if getattr(self.config, "continuous_risk_mode", "off") != "enforce":
            return True
        view = getattr(self, "continuous_risk", {})
        return (view.get("portfolio", {}).get("ordinary_entry_allowed") is True
                and view.get("pairs", {}).get(pair, {}).get("ordinary_entry_allowed") is True)

    def _update_continuous_risk(self, prices: Dict[str, Decimal]) -> None:
        from scripts.continuous_risk_budget import evaluate_continuous_risk, policy_for
        mode = getattr(self.config, "continuous_risk_mode", "off")
        previous = getattr(self, "continuous_risk_states", {})
        if isinstance(previous, dict):
            saved_pairs = previous.get("pairs", {})
            present = (previous.get("portfolio") is not None or not isinstance(saved_pairs, dict)
                       or any(value is not None for value in saved_pairs.values()))
        else:
            present = previous is not None
        bootstrap = str(getattr(self.config, "continuous_risk_bootstrap_file", "") or "")
        if mode != "off" and not present and bootstrap and not getattr(self, "_continuous_bootstrap_attempted", False):
            self._continuous_bootstrap_attempted = True
            try:
                from scripts.continuous_risk_budget import load_continuous_bundle
                previous = load_continuous_bundle(
                    Path(bootstrap).read_bytes(), getattr(self.config, "continuous_risk_bootstrap_sha256", ""),
                    strategy="grid", owners={"portfolio": f"{self._SHARED_OWNER}:portfolio",
                                             "pairs": {pair: f"{self._SHARED_OWNER}:{pair}" for pair in self.config.trading_pairs}},
                )
                self.continuous_risk_states = previous
                self._persist_risk_checkpoint()
            except Exception as exc:
                self._continuous_bootstrap_error = type(exc).__name__
        if not isinstance(previous, dict):
            previous = {"portfolio": previous, "pairs": {}}
        pair_states = previous.get("pairs", {})
        if not isinstance(pair_states, dict):
            pair_states = {pair: pair_states for pair in self.config.trading_pairs}
        states, decisions = {}, {}
        for pair in self.config.trading_pairs:
            ledger = self.ledgers[pair]
            evidence = {"pair": pair, "quote_asset": self.config.quote_asset,
                        "quote": str(ledger.quote), "base": str(ledger.base), "mark": str(prices[pair]),
                        "observed_at": float(self.current_timestamp)}
            digest = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
            result = evaluate_continuous_risk(
                pair_states.get(pair), mode=mode, policy=policy_for("grid", "pair"),
                owner=f"{self._SHARED_OWNER}:{pair}", quote_asset=self.config.quote_asset,
                equity=ledger.equity(prices[pair]), observed_at=self.current_timestamp,
                observation_id=digest, evidence_sha256=digest,
            )
            states[pair], decisions[pair] = result["state"], result["decision"]
        equity = self.config.reserve_quote + sum(
            (ledger.equity(prices[pair]) for pair, ledger in self.ledgers.items()), Decimal("0"))
        evidence = {"reserve_quote": str(self.config.reserve_quote), "equity": str(equity),
                    "pairs": {pair: str(self.ledgers[pair].equity(prices[pair])) for pair in self.config.trading_pairs},
                    "observed_at": float(self.current_timestamp)}
        digest = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
        result = evaluate_continuous_risk(
            previous.get("portfolio"), mode=mode, policy=policy_for("grid", "portfolio"),
            owner=f"{self._SHARED_OWNER}:portfolio", quote_asset=self.config.quote_asset,
            equity=equity, observed_at=self.current_timestamp, observation_id=digest, evidence_sha256=digest,
        )
        self.continuous_risk_states = {"portfolio": result["state"], "pairs": states}
        self.continuous_risk = {"schema": "continuous-risk-view-v1", "mode": mode,
                                "portfolio": result["decision"], "pairs": decisions}
        if getattr(self, "_continuous_bootstrap_error", None):
            self.continuous_risk["bootstrap_error"] = self._continuous_bootstrap_error
        if result["decision"].get("protective_exit_required") is True:
            if not (self.portfolio_recovery.get("phase") in {EXITING, LATCHED}
                    and self.portfolio_recovery.get("latch_after_exit") is True):
                self._latch_integrity_failure(
                    "continuous portfolio risk budget breached", mechanism="cumulative_risk_budget",
                    decision_sha256=hashlib.sha256(json.dumps(result["decision"], sort_keys=True).encode()).hexdigest())
        for pair, decision in decisions.items():
            if decision.get("protective_exit_required") is not True or self.portfolio_recovery.get("phase") == EXITING:
                continue
            state = self.pair_recovery[pair]
            if state.get("phase") == LATCHED or state.get("latch_after_exit") is True:
                continue
            if state.get("phase") == EXITING:
                state["latch_after_exit"] = True
                state["escalation"] = {"mechanism": "cumulative_risk_budget", "observed_at": float(self.current_timestamp)}
            else:
                self.pair_recovery[pair] = trigger_state(
                    mechanism="cumulative_risk_budget", scope="strategy", now=self.current_timestamp,
                    trigger_value=decision.get("loss_quote"), signal_price=prices[pair],
                    reason="continuous pair risk budget breached", latch_after_exit=True)
            self.ledgers[pair].halted = True
            self.pending_flatten.add(pair)
            self.pair_recovery[pair]["cumulative_decision_sha256"] = hashlib.sha256(
                json.dumps(decision, sort_keys=True).encode()).hexdigest()
            self._commit_risk_events([("continuous_risk_breached", {"pair": pair, "decision": decision,
                                                                   "recovery": self.pair_recovery[pair]})])

    def _control_risk(self, prices: Dict[str, Decimal]) -> None:
        # Compatibility for restored schema-7 states and lightweight test
        # fixtures constructed without __init__.
        if not hasattr(self, "pair_recovery"):
            self.pair_recovery = {pair: active_state() for pair in self.config.trading_pairs}
        if not hasattr(self, "portfolio_recovery"):
            self.portfolio_recovery = active_state()
        if not hasattr(self, "reentry_order_ids"):
            self.reentry_order_ids = {}
        if not hasattr(self, "portfolio_episode_baseline"):
            self.portfolio_episode_baseline = self.config.capital_limit_quote
        self._update_continuous_risk(prices)
        total = self.config.reserve_quote
        for pair, ledger in self.ledgers.items():
            pair_equity = ledger.equity(prices[pair])
            total += pair_equity
            pair_baseline = (
                ledger.episode_equity_baseline
                if ledger.episode_equity_baseline > 0 else self.config.pair_budget_quote
            )
            pair_pnl = pair_equity - pair_baseline
            ledger.peak_equity = max(ledger.peak_equity, pair_equity)
            pair_drawdown = (
                (ledger.peak_equity - pair_equity) / ledger.peak_equity
                if ledger.peak_equity > 0
                else Decimal("0")
            )
            pair_loss_tripped = (
                self.config.pair_breakers_enabled
                and getattr(self.config, "pair_loss_breaker_enabled", True)
                and pair_pnl <= -self.config.pair_stop_loss_quote
            )
            pair_drawdown_tripped = (
                self.config.pair_breakers_enabled
                and getattr(self.config, "pair_drawdown_breaker_enabled", True)
                and pair_drawdown >= self.config.pair_drawdown_limit_pct
            )
            if not ledger.halted and (pair_loss_tripped or pair_drawdown_tripped):
                reason = (
                    f"pnl={pair_pnl:.2f} <= -{self.config.pair_stop_loss_quote:.2f}"
                    if pair_loss_tripped
                    else f"drawdown={pair_drawdown:.2%}"
                )
                ledger.halted = True
                self.pending_flatten.add(pair)
                self.pair_recovery[pair] = trigger_state(
                    mechanism=("strategy_loss_breaker" if pair_loss_tripped
                               else "strategy_drawdown_breaker"),
                    scope="strategy", now=self.current_timestamp,
                    trigger_value=(pair_pnl if pair_loss_tripped else pair_drawdown),
                    signal_price=prices[pair], reason=reason,
                )
                self._commit_risk_events([("risk_breaker_triggered", {"pair": pair,
                    "recovery": self.pair_recovery[pair]})])
                self.notify(
                    f"PAIR BREAKER {pair}: equity={pair_equity:.2f} "
                    f"peak={ledger.peak_equity:.2f} {reason}"
                )
        self.peak_equity = max(self.peak_equity, total)
        portfolio_pnl = total - self.portfolio_episode_baseline
        portfolio_drawdown = (
            (self.peak_equity - total) / self.peak_equity
            if self.peak_equity > 0
            else Decimal("0")
        )
        portfolio_loss_tripped = (
            getattr(self.config, "portfolio_loss_breaker_enabled", True)
            and portfolio_pnl <= -self.config.portfolio_stop_loss_quote
        )
        portfolio_drawdown_tripped = (
            getattr(self.config, "portfolio_drawdown_breaker_enabled", True)
            and
            portfolio_drawdown >= self.config.portfolio_drawdown_limit_pct
        )
        if self.config.portfolio_breakers_enabled and not self.portfolio_tripped and (
            portfolio_loss_tripped or portfolio_drawdown_tripped
        ):
            reason = (
                f"pnl={portfolio_pnl:.2f} <= -{self.config.portfolio_stop_loss_quote:.2f}"
                if portfolio_loss_tripped
                else f"drawdown={portfolio_drawdown:.2%}"
            )
            self.portfolio_tripped = True
            for ledger in self.ledgers.values():
                ledger.halted = True
            self.pending_flatten.update(self.config.trading_pairs)
            self.portfolio_recovery = trigger_state(
                mechanism=("portfolio_loss_breaker" if portfolio_loss_tripped
                           else "portfolio_drawdown_breaker"),
                scope="portfolio", now=self.current_timestamp,
                trigger_value=(portfolio_pnl if portfolio_loss_tripped else portfolio_drawdown),
                signal_price={pair: str(prices[pair]) for pair in self.config.trading_pairs},
                reason=reason,
            )
            self._commit_risk_events([("risk_breaker_triggered", {"pair": ",".join(self.config.trading_pairs),
                "recovery": self.portfolio_recovery})])
            self.notify(
                f"PORTFOLIO BREAKER: equity={total:.2f} "
                f"peak={self.peak_equity:.2f} {reason}"
            )

    def _flatten_episode_id(self, pair: str) -> str:
        def identity(state):
            return hashlib.sha256(json.dumps({
                "pair": pair, **{key: state.get(key) for key in ("triggered_at", "mechanism", "scope")},
            }, sort_keys=True, default=str).encode()).hexdigest()
        local = self.pair_recovery[pair]
        intent = getattr(self, "flatten_intents", {}).get(pair)
        if local.get("phase") == EXITING and intent and intent.get("episode_id") == identity(local):
            return intent["episode_id"]  # A wider fault must not replace an in-flight pair exit.
        return identity(self.portfolio_recovery if self.portfolio_recovery.get("phase") == EXITING else local)

    @staticmethod
    def _exit_fill_key(pair: str, order_id: str, trade_id: str) -> str:
        return hashlib.sha256(json.dumps({"pair": pair, "order_id": str(order_id),
                                          "trade_id": str(trade_id)}, sort_keys=True,
                                         separators=(",", ":")).encode()).hexdigest()

    def _commit_risk_events(self, events: list[tuple[str, dict]]) -> None:
        """Publish only after the accounting and phase checkpoint is durable."""
        rows = [{"timestamp": datetime.now(timezone.utc).isoformat(), "event": name, **deepcopy(details)}
                for name, details in events]
        self.runtime_events = (getattr(self, "runtime_events", []) + rows)[-100:]
        self._persist_risk_checkpoint()
        for row in rows:
            try:
                self._append_notification_event(row["event"], row["timestamp"],
                                               {key: value for key, value in row.items()
                                                if key not in {"event", "timestamp"}})
            except Exception as exc:
                self.logger().error("Grid risk notification could not be persisted: %s", type(exc).__name__)

    def _reconcile_flatten_intent(self, pair: str, intent: dict) -> bool:
        """Reconcile the original order before permitting another protective SELL."""
        if intent.get("legacy_checkpoint") is True:
            raise RuntimeError("Legacy flatten checkpoint requires verified fill accounting")
        order_id = str(intent.get("order_id") or "")
        if not order_id:
            raise RuntimeError("Flatten submission outcome is unknown; original order must be verified")
        database = self._runtime_database()
        if database is None:
            return False
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            order = db.execute('SELECT * FROM "Order" WHERE id=?', (order_id,)).fetchone()
            fills = [dict(row) for row in db.execute(
                "SELECT * FROM TradeFill WHERE order_id=? ORDER BY timestamp,rowid", (order_id,))]
        if order is None:
            return False
        order = dict(order)
        if (order.get("symbol") != pair or str(order.get("order_type")).upper() != "MARKET"
                or order.get("market") != self.config.exchange
                or order.get("strategy") != "walk_forward_portfolio_grid_live"
                or Path(str(order.get("config_file_path") or "")).name != database.with_suffix(".yml").name):
            raise RuntimeError("Flatten order identity mismatch")
        status = str(order.get("last_status") or "").upper()
        terminal = status in {"SELLORDERCOMPLETED", "ORDERCANCELLED", "ORDEREXPIRED"}
        if "FAIL" in status or "UNKNOWN" in status:
            intent["state"] = "UNKNOWN"
            self._persist_risk_checkpoint()
            raise RuntimeError("Flatten economic outcome requires original-order verification")
        amount = Decimal(str(order["amount"])) / Decimal("1000000")
        requested = Decimal(str(intent["requested_amount"]))
        if (not amount.is_finite() or not requested.is_finite() or amount <= 0 or amount > requested
                or ("COMPLETED" in status and status != "SELLORDERCOMPLETED")):
            raise RuntimeError("Flatten original order quantity or side is invalid")
        saved = {key: row for key, row in getattr(self, "exit_fill_receipts", {}).items()
                 if row.get("order_id") == order_id}
        if (any(row.get("pair") != pair or row.get("side") != "SELL" or not row.get("trade_id")
                or key != self._exit_fill_key(pair, order_id, row["trade_id"]) for key, row in saved.items())
                or {row["trade_id"] for row in saved.values()} != set(intent.get("applied_trade_ids", []))
                or sum((Decimal(str(row["amount"])) for row in saved.values()), Decimal("0"))
                != Decimal(str(intent.get("applied_amount", "0")))):
            raise RuntimeError("Flatten durable fill cursor does not match its accounting receipts")
        decoded, seen = [], set()
        for row in fills:
            trade_id = str(row.get("exchange_trade_id") or "")
            if (not trade_id or trade_id in seen or row.get("symbol") != pair or row.get("trade_type") != "SELL"
                    or row.get("order_type") != "MARKET"):
                raise RuntimeError("Flatten fill identity is missing or duplicated")
            if any(row.get(key) != order.get(key) for key in ("market", "strategy", "config_file_path")):
                raise RuntimeError("Flatten fill source identity mismatch")
            seen.add(trade_id)
            fee_doc = json.loads(row["trade_fee"]) if isinstance(row["trade_fee"], str) else row["trade_fee"]
            if not isinstance(fee_doc, dict) or Decimal(str(fee_doc.get("percent", 0))) != 0:
                raise RuntimeError("Flatten fee requires independent verification")
            fee_items = fee_doc.get("flat_fees", [])
            if not isinstance(fee_items, list) or any(
                not isinstance(item, dict) or item.get("token") != self.config.quote_asset for item in fee_items
            ):
                raise RuntimeError("Flatten non-quote fee requires independent verification")
            components = [Decimal(str(item["amount"])) for item in fee_items]
            if any(not value.is_finite() or value < 0 for value in components):
                raise RuntimeError("Flatten fee economics are invalid")
            fee = sum(components, Decimal("0"))
            reported_fee = Decimal(str(row.get("trade_fee_in_quote"))) / Decimal("1000000")
            if not reported_fee.is_finite() or abs(reported_fee - fee) >= Decimal("0.000001"):
                raise RuntimeError("Flatten quote fee evidence disagrees")
            price = Decimal(str(row["price"])) / Decimal("1000000")
            quantity = Decimal(str(row["amount"])) / Decimal("1000000")
            if not all(value.is_finite() for value in (fee, price, quantity)) or fee < 0 or price <= 0 or quantity <= 0:
                raise RuntimeError("Flatten fill economics are invalid")
            decoded.append(SimpleNamespace(
                trading_pair=pair, order_id=order_id, exchange_trade_id=trade_id,
                price=price, amount=quantity, trade_type=TradeType.SELL, order_type=OrderType.MARKET,
                trade_fee=SimpleNamespace(fee_amount_in_token=lambda *args, value=fee: value,
                                          flat_fees=[], percent=Decimal("0")),
            ))
        if sum((event.amount for event in decoded), Decimal("0")) > amount:
            raise RuntimeError("Flatten fills exceed the original order")
        for event in decoded:
            self.did_fill_order(event)
        if not set(intent.get("applied_trade_ids", [])) <= seen:
            return False  # Callback checkpoint can precede Hummingbot's TradeFill commit.
        full = sum((event.amount for event in decoded), Decimal("0")) == amount
        if "COMPLETED" in status and not full:
            return False
        if not terminal:
            return False
        if not order.get("exchange_order_id"):
            return False
        terminal_at = float(order["last_update_timestamp"]) / 1000
        if (not math.isfinite(terminal_at) or terminal_at <= 0
                or terminal_at + 1 < float(intent["submitted_at"])
                or terminal_at > float(self.current_timestamp) + 5):
            raise RuntimeError("Flatten terminal observation time is invalid")
        intent.update(state="COMPLETED" if full else "PARTIAL_TERMINAL",
                      exchange_order_id=order.get("exchange_order_id"),
                      terminal_observed_at=terminal_at,
                      reconciled_at=float(self.current_timestamp))
        self._persist_risk_checkpoint()
        self.ledgers[pair].open_order_ids.discard(order_id)
        return True

    def _restore_inventory(self, prices: Dict[str, Decimal]) -> None:
        if getattr(self, "_risk_checkpoint_pending", False):
            self._persist_risk_checkpoint()
        if not hasattr(self, "flatten_intents"):
            self.flatten_intents = {}
        portfolio_exit = self.portfolio_recovery.get("phase") == EXITING
        completed, events = set(), []
        for pair in sorted(self.pending_flatten):
            ledger = self.ledgers[pair]
            previous = self.flatten_order_ids.get(pair)
            intent = self.flatten_intents.get(pair)
            if previous and intent is None:
                intent = {"schema": "grid-flatten-intent-v1", "pair": pair, "state": "UNKNOWN",
                          "episode_id": self._flatten_episode_id(pair), "order_id": previous,
                          "legacy_checkpoint": True, "applied_trade_ids": [], "applied_amount": "0"}
                self.flatten_intents[pair] = intent
                self._persist_risk_checkpoint()
            if intent and intent.get("episode_id") == self._flatten_episode_id(pair):
                if not self._reconcile_flatten_intent(pair, intent):
                    continue
                if previous:
                    ledger.open_order_ids.discard(previous)
            elif previous or (intent and intent.get("state") not in {"COMPLETED", "PARTIAL_TERMINAL"}):
                raise RuntimeError("Unresolved flatten intent belongs to another recovery episode")
            delta = max(ledger.base, Decimal("0"))
            if delta * prices[pair] < self.config.min_order_quote:
                completed.add(pair)
                continue
            state = self.portfolio_recovery if portfolio_exit else self.pair_recovery[pair]
            if state.get("phase") != EXITING:
                raise RuntimeError("Protective exit lacks a current EXITING risk intent")
            state["first_exit_order_at"] = state.get("first_exit_order_at") or self.current_timestamp
            state["exit_attempts"] = int(state.get("exit_attempts", 0)) + 1
            intent = {"schema": "grid-flatten-intent-v1", "pair": pair,
                      "episode_id": self._flatten_episode_id(pair), "legacy_checkpoint": False,
                      "state": "SUBMITTING", "requested_amount": str(delta),
                      "submitted_at": float(self.current_timestamp), "order_id": None,
                      "exchange_order_id": None, "applied_trade_ids": [], "applied_amount": "0",
                      "terminal_observed_at": None, "reconciled_at": None}
            self.flatten_intents[pair] = intent
            self._persist_risk_checkpoint()
            self._flatten_submission_pair = pair
            try:
                order_id = self.sell(self.config.exchange, pair, delta, OrderType.MARKET)
                if not order_id:
                    raise RuntimeError("Protective SELL returned no client order identity")
            except Exception:
                intent["state"] = "SUBMISSION_UNKNOWN"
                self._persist_risk_checkpoint()
                raise
            finally:
                self._flatten_submission_pair = None
            order_id = str(order_id)
            intent.update(order_id=order_id, state="SUBMITTED")
            ledger.open_order_ids.add(order_id)
            self.flatten_order_ids[pair] = order_id
            self._persist_risk_checkpoint()
            for buffered in getattr(self, "_pending_flatten_fill_events", {}).pop(pair, []):
                if str(buffered.order_id) == order_id:
                    self.did_fill_order(buffered)
            for terminal, unknown in getattr(self, "_pending_flatten_terminal_events", {}).pop(pair, []):
                self._mark_flatten_terminal(terminal, unknown=unknown)
        if portfolio_exit:
            if set(self.config.trading_pairs) <= completed:
                remaining = {pair: max(self.ledgers[pair].base, Decimal("0")) for pair in self.config.trading_pairs}
                for pair in self.config.trading_pairs:
                    if self.pair_recovery[pair].get("phase") == EXITING:
                        self.pair_recovery[pair] = mark_exit_complete(
                            self.pair_recovery[pair], now=self.current_timestamp,
                            remaining_base={pair: remaining[pair]},
                            execution={"target": "quote_only", "order_id": self.flatten_order_ids.get(pair, "dust")})
                self.portfolio_recovery = mark_exit_complete(
                    self.portfolio_recovery, now=self.current_timestamp, remaining_base=remaining,
                    execution={"target": "quote_only", "order_ids": dict(self.flatten_order_ids),
                               "attempts": int(self.portfolio_recovery.get("exit_attempts", 0)),
                               "last_fill": self.portfolio_recovery.get("last_exit_fill", {})})
                events.append(("risk_exit_complete", {"pair": ",".join(self.config.trading_pairs),
                                                       "recovery": self.portfolio_recovery,
                                                       "quote_asset": self.config.quote_asset}))
            else:
                completed.clear()  # Keep the whole portfolio exit pending until every member is proved complete.
        else:
            for pair in sorted(completed):
                state = self.pair_recovery[pair]
                if state.get("phase") != EXITING:
                    raise RuntimeError("Pair exit completion lacks an EXITING risk intent")
                self.pair_recovery[pair] = mark_exit_complete(
                    state, now=self.current_timestamp, remaining_base={pair: self.ledgers[pair].base},
                    execution={"target": "quote_only", "order_id": self.flatten_order_ids.get(pair, "dust"),
                               "attempts": int(state.get("exit_attempts", 0)), "last_fill": state.get("last_exit_fill", {})})
                events.append(("risk_exit_complete", {"pair": pair, "recovery": self.pair_recovery[pair],
                                                       "quote_asset": self.config.quote_asset}))
        for pair in completed:
            previous = self.flatten_order_ids.pop(pair, None)
            if previous:
                self.ledgers[pair].open_order_ids.discard(previous)
        self.pending_flatten.difference_update(completed)
        if events or completed:
            self._commit_risk_events(events)

    def _advance_risk_recovery(self, prices: Dict[str, Decimal], active_orders: list) -> bool:
        """Advance breakers; block all grids only for a portfolio recovery.

        Pair-local recovery is isolated: the affected ledger remains halted,
        while another healthy pair may keep its own grid.  Exchange orders are
        checked per pair so an active ETH grid cannot prevent BTC recovery (or
        vice versa).
        """
        active_owned_orders = self._owned_active_orders(active_orders)
        active_owned_pairs = {order.trading_pair for order in active_owned_orders}
        gates_healthy = bool(
            self.macro_gate_healthy
            and all(self.technical_gate_healthy_by_pair.values())
        )
        for pair in self.config.trading_pairs:
            state = self.pair_recovery[pair]
            if state.get("phase") == ACTIVE:
                continue
            gates_allow = bool(
                self.portfolio_recovery.get("phase") == ACTIVE
                and not self.macro_paused
                and self.technical_buy_enabled_by_pair.get(pair, False)
                and self._continuous_entry_allowed(pair)
                and getattr(self.config, "risk_auto_reentry_enabled", False)
            )
            previous_phase = state.get("phase")
            state = advance_recovery(
                state, now=self.current_timestamp,
                healthy=gates_healthy and pair not in active_owned_pairs,
                gates_allow_reentry=gates_allow,
            )
            self.pair_recovery[pair] = state
            if state.get("phase") != previous_phase:
                self._record_runtime_event(
                    "risk_phase_transition", pair=pair,
                    phase_from=previous_phase, recovery=state,
                )
            if state.get("reentry_allowed"):
                if self._reenter_pair(pair, prices[pair]):
                    self._reset_pair_reentry_baselines(pair, prices[pair])
                    self.pair_recovery[pair] = mark_reentry_complete(
                        state, now=self.current_timestamp,
                        baseline={"equity": self.ledgers[pair].equity(prices[pair]),
                                  "base": self.ledgers[pair].episode_base_baseline},
                    )
                    self._commit_risk_events([("risk_reentry_complete", {
                        "pair": pair, "recovery": self.pair_recovery[pair],
                    })])
        portfolio = self.portfolio_recovery
        portfolio_blocked = portfolio.get("phase") != ACTIVE
        if portfolio.get("phase") != ACTIVE:
            gates_allow = bool(
                not self.macro_paused
                and all(self.technical_buy_enabled_by_pair.values())
                and all(self._continuous_entry_allowed(pair) for pair in self.config.trading_pairs)
                and all(state.get("phase") != LATCHED for state in self.pair_recovery.values())
                and getattr(self.config, "risk_auto_reentry_enabled", False)
            )
            previous_phase = portfolio.get("phase")
            portfolio = advance_recovery(
                portfolio, now=self.current_timestamp,
                healthy=gates_healthy and not active_owned_orders,
                gates_allow_reentry=gates_allow,
            )
            self.portfolio_recovery = portfolio
            if portfolio.get("phase") != previous_phase:
                self._record_runtime_event(
                    "risk_phase_transition", pair=",".join(self.config.trading_pairs),
                    phase_from=previous_phase, recovery=portfolio,
                )
            if portfolio.get("reentry_allowed"):
                completed = all(self._reenter_pair(pair, prices[pair]) for pair in self.config.trading_pairs)
                if completed:
                    equity = self.config.reserve_quote + sum(
                        ledger.equity(prices[pair]) for pair, ledger in self.ledgers.items()
                    )
                    for pair in self.config.trading_pairs:
                        self._reset_pair_reentry_baselines(pair, prices[pair])
                        self.pair_recovery[pair] = active_state()
                    self.portfolio_recovery = mark_reentry_complete(
                        portfolio, now=self.current_timestamp, baseline={"equity": equity},
                    )
                    self.portfolio_tripped = False
                    self.peak_equity = equity
                    self.portfolio_episode_baseline = equity
                    self._commit_risk_events([("risk_reentry_complete", {
                        "pair": ",".join(self.config.trading_pairs), "recovery": self.portfolio_recovery,
                    })])
        return portfolio_blocked

    def _reset_pair_reentry_baselines(self, pair: str, price: Decimal) -> None:
        ledger = self.ledgers[pair]
        ledger.halted = False
        ledger.peak_equity = ledger.episode_equity_baseline = ledger.equity(price)
        intent = getattr(self, "reentry_intents", {}).get(pair, {})
        recovery = self.pair_recovery[pair]
        if recovery.get("phase") == ACTIVE:
            recovery = self.portfolio_recovery
        residual = recovery.get("remaining_base", {}).get(pair)
        verified_buy = (intent.get("episode_id") == self._reentry_episode_id(pair)
                        and intent.get("state") in {"COMPLETED", "PARTIAL_TERMINAL"}
                        and Decimal(str(intent.get("applied_amount", "0"))) > 0)
        # A legacy no-order reentry may already hold more than the target.
        # Only an evidenced buy or the unchanged, verified exit residual can rebase it.
        if verified_buy or (recovery.get("exit_completed_at") is not None and residual is not None
                            and Decimal(str(residual)) == ledger.base):
            ledger.episode_base_baseline = ledger.base
            self.excess_inventory_started_at[pair] = None
        self._request_pair_order_refresh(pair, reason="risk_reentry_complete")

    def _reenter_pair(self, pair: str, price: Decimal) -> bool:
        if not self._continuous_entry_allowed(pair):
            return False
        if not hasattr(self, "reentry_intents"):
            self.reentry_intents = {}
        if not hasattr(self, "reentry_order_ids"):
            self.reentry_order_ids = {}
        if not hasattr(self, "_pending_reentry_fill_events"):
            self._pending_reentry_fill_events = {}
        if not hasattr(self, "_pending_reentry_terminal_events"):
            self._pending_reentry_terminal_events = {}
        if not hasattr(self, "_reentry_submission_pair"):
            self._reentry_submission_pair = None
        ledger = self.ledgers[pair]
        # Rebuild the configured quote-sized base inventory at the current
        # market price. The actual fill becomes the new owned risk baseline;
        # cumulative realised PnL is deliberately not reset.
        target = self.config.side_budget_quote / price
        missing = max(target - ledger.base, Decimal("0"))
        episode_id = self._reentry_episode_id(pair)
        intent = self.reentry_intents.get(pair)
        if intent and intent.get("episode_id") == episode_id:
            outcome = self._reconcile_reentry_intent(pair, intent)
            if outcome == "pending":
                return False
            if outcome == "complete":
                missing = max(target - ledger.base, Decimal("0"))
                if missing * price < self.config.min_order_quote:
                    ledger.peak_equity = ledger.equity(price)
                    return True
            sequence = int(intent.get("sequence", 0)) + 1
        else:
            sequence = 1
        if missing * price < self.config.min_order_quote:
            ledger.peak_equity = ledger.equity(price)
            return True
        intent = {
            "episode_id": episode_id,
            "sequence": sequence,
            "pair": pair,
            "state": "SUBMITTING",
            "requested_amount": str(missing),
            "submitted_at": float(self.current_timestamp),
            "order_id": None,
            "exchange_order_id": None,
            "applied_trade_ids": [],
            "applied_fill_fingerprints": [],
            "applied_gross_amount": "0",
            "applied_amount": "0",
        }
        self.reentry_intents[pair] = intent
        # Persist the economic intent before submitting the market order.  If
        # the process dies between submission and receipt of the client order
        # id, the restored UNKNOWN intent remains fail-closed instead of
        # blindly issuing a second market BUY.
        self._persist_reentry_intent_checkpoint()
        self._reentry_submission_pair = pair
        try:
            order_id = self.buy(self.config.exchange, pair, missing, OrderType.MARKET)
        except Exception as exc:
            # A synchronous exception does not prove that Binance rejected the
            # economic order.  Without a client order id it cannot be queried,
            # so remain fail-closed instead of risking a duplicate BUY.
            intent["state"] = "SUBMISSION_UNKNOWN"
            intent["submission_error"] = repr(exc)
            intent["terminal_observed_at"] = float(self.current_timestamp)
            self._persist_reentry_intent_checkpoint()
            raise
        finally:
            self._reentry_submission_pair = None
        if not order_id:
            intent["state"] = "SUBMISSION_UNKNOWN"
            intent["submission_error"] = "buy() returned an empty client order id"
            self._persist_reentry_intent_checkpoint()
            raise RuntimeError("market reentry did not return a client order id")
        ledger.open_order_ids.add(order_id)
        self.reentry_order_ids[pair] = order_id
        intent["order_id"] = order_id
        intent["state"] = "SUBMITTED"
        self._persist_reentry_intent_checkpoint()
        self.buy_order_ids.add(order_id)
        for buffered in self._pending_reentry_fill_events.pop(pair, []):
            if str(buffered.order_id) == str(order_id):
                self.did_fill_order(buffered)
        for buffered in self._pending_reentry_terminal_events.pop(pair, []):
            if str(buffered.order_id) == str(order_id):
                self.did_complete_buy_order(buffered)
        # Synchronous connector callbacks can arrive inside buy(), before the
        # client order id is returned. Persist their ledger and intent effects
        # immediately after binding; a crash must not lose an already-accounted
        # fill while retaining its idempotency keys.
        self._persist_reentry_intent_checkpoint()
        self._record_runtime_event(
            "risk_reentry_market_buy", pair=pair, amount=str(missing), target_quote=str(self.config.side_budget_quote),
        )
        return False

    def _reentry_episode_id(self, pair: str) -> str:
        pair_state = self.pair_recovery.get(pair, {})
        portfolio_state = self.portfolio_recovery
        state = pair_state if pair_state.get("phase") != ACTIVE else portfolio_state
        return hashlib.sha256(json.dumps({
            "pair": pair,
            "triggered_at": state.get("triggered_at"),
            "mechanism": state.get("mechanism"),
            "scope": state.get("scope"),
        }, sort_keys=True, default=str).encode()).hexdigest()

    def _runtime_database(self) -> Optional[Path]:
        configured = str(getattr(self.config, "runtime_state_file", "") or "").strip()
        if not configured:
            return None
        runtime_path = Path(configured)
        if not runtime_path.parent.exists():
            return None
        candidates = sorted(
            path for path in runtime_path.parent.glob("*.sqlite")
            if ".before_" not in path.name and not path.name.endswith(".backup.sqlite")
        )
        if not candidates:
            return None
        # Hummingbot keeps one active strategy database beside the runtime
        # state; historical safety copies may also have a .sqlite suffix.
        # Prefer the exact current strategy name, otherwise require a single
        # non-backup candidate rather than guessing.
        expected = runtime_path.parent / "walk_forward_portfolio_grid_live_fdusd_400.sqlite"
        if expected in candidates:
            return expected
        return candidates[0] if len(candidates) == 1 else None

    def _persist_reentry_intent_checkpoint(self) -> None:
        self._persist_risk_checkpoint()

    def _persist_risk_checkpoint(self) -> None:
        configured = str(getattr(self.config, "runtime_state_file", "") or "").strip()
        if not configured:
            return
        self._risk_checkpoint_pending = True
        target = Path(configured)
        if not target.exists():
            # The regular end-of-cycle persistence creates the initial state.
            # Reentry cannot safely be recovered without that baseline, so a
            # live runtime always reaches this path with an existing file.
            raise RuntimeError("runtime state must exist before market reentry")
        state = json.loads(target.read_text(encoding="utf-8"))
        if set(state.get("ledgers", {})) != set(self.config.trading_pairs):
            raise RuntimeError("runtime ledger mismatch before market reentry")
        state["schema_version"] = RUNTIME_STATE_SCHEMA_VERSION
        for field in (
            "reentry_intents", "reentry_order_ids", "flatten_intents", "flatten_order_ids",
            "pair_recovery", "portfolio_recovery", "portfolio_tripped", "exit_fill_receipts",
            "continuous_risk_states", "continuous_risk", "runtime_events",
            "excess_inventory_started_at", "order_build_status",
        ):
            if hasattr(self, field):
                state[field] = getattr(self, field)
        for field in ("buy_order_ids", "sell_order_ids", "pending_flatten"):
            if hasattr(self, field):
                state[field] = sorted(getattr(self, field))
        for field in ("peak_equity", "portfolio_episode_baseline"):
            if hasattr(self, field):
                state[field] = str(getattr(self, field))
        state["ledgers"] = {
            pair: {
                **{
                    key: str(value) if isinstance(value, Decimal) else value
                    for key, value in asdict(ledger).items()
                    if key != "open_order_ids"
                },
                "open_order_ids": sorted(ledger.open_order_ids),
            }
            for pair, ledger in self.ledgers.items()
        }
        state["updated_at"] = float(self.current_timestamp)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._write_risk_checkpoint(target, state)

    def _write_risk_checkpoint(self, target: Path, state: dict) -> None:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False) as output:
                temporary = Path(output.name)
                json.dump(state, output, indent=2, ensure_ascii=True)
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(target)
            temporary = None
            self._risk_checkpoint_pending = False
        except Exception:
            self._risk_checkpoint_pending = True
            raise
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _reconcile_reentry_intent(self, pair: str, intent: Dict[str, Any]) -> str:
        state = str(intent.get("state", "UNKNOWN")).upper()
        if state in {
            "SUBMITTING", "SUBMITTED", "PARTIALLY_FILLED", "UNKNOWN",
            "SUBMISSION_UNKNOWN", "TERMINAL_PENDING_RECONCILIATION", "COMPLETED", "PARTIAL_TERMINAL",
        }:
            order_id = str(intent.get("order_id") or "")
            if order_id and order_id in self._owned_order_ids():
                return "pending"
            database = self._runtime_database()
            if not order_id or database is None:
                intent["state"] = "UNKNOWN"
                return "pending"
            connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=5)
            try:
                connection.execute("BEGIN")
                rows = connection.execute(
                    "SELECT price, amount, trade_fee_in_quote, trade_fee, "
                    "exchange_trade_id FROM TradeFill WHERE order_id=? "
                    "ORDER BY timestamp, rowid", (order_id,),
                ).fetchall()
                order = connection.execute(
                    'SELECT last_status, exchange_order_id, amount FROM "Order" WHERE id=?',
                    (order_id,),
                ).fetchone()
            finally:
                connection.close()
            scale = Decimal("1000000")
            fill_ids = {str(row[4]) for row in rows if row[4] is not None and str(row[4]).strip()}
            if len(fill_ids) != len(rows):
                raise RuntimeError("reentry fills need distinct exchange trade identities")
            applied = set(str(value) for value in intent.get("applied_trade_ids", []))
            applied_fingerprints = list(
                str(value) for value in intent.get("applied_fill_fingerprints", [])
            )
            ledger = self.ledgers[pair]
            for raw_price, raw_amount, raw_fee, raw_trade_fee, trade_id in rows:
                trade_key = str(trade_id)
                if trade_key in applied:
                    continue
                fill_price = Decimal(raw_price) / scale
                fill_amount = Decimal(raw_amount) / scale
                fee_quote = Decimal(raw_fee or 0) / scale
                fingerprint = f"{fill_price}:{fill_amount}"
                if fingerprint in applied_fingerprints:
                    applied_fingerprints.remove(fingerprint)
                    applied.add(trade_key)
                    continue
                base_fee = Decimal("0")
                try:
                    fee_doc = json.loads(raw_trade_fee) if isinstance(raw_trade_fee, str) else raw_trade_fee
                    for item in (fee_doc or {}).get("flat_fees", []):
                        if str(item.get("token", "")).upper() == pair.split("-")[0]:
                            base_fee += Decimal(str(item.get("amount", "0")))
                except (TypeError, ValueError, json.JSONDecodeError):
                    pass
                base_fee_quote = min(fee_quote, base_fee * fill_price)
                ledger.apply_fill("BUY", fill_price, fill_amount, max(fee_quote - base_fee_quote, Decimal("0")))
                if base_fee > 0:
                    ledger.base -= base_fee
                    ledger.fees_quote += base_fee_quote
                applied.add(trade_key)
                intent["applied_amount"] = str(
                    Decimal(str(intent.get("applied_amount", "0"))) + fill_amount - base_fee
                )
                intent["applied_gross_amount"] = str(
                    Decimal(str(intent.get("applied_gross_amount", "0"))) + fill_amount
                )
            intent["applied_trade_ids"] = sorted(applied)
            if order:
                intent["exchange_order_id"] = order[1]
                status = str(order[0]).upper()
                # OrderFilled is also emitted for individual partial fills.
                # Advance only on a terminal order with its recorded executions.
                completed = status in {"BUYORDERCOMPLETED", "COMPLETED", "FILLED"}
                stopped = status in {"FAILED", "ORDERFAILURE", "REJECTED", "CANCELED", "CANCELLED",
                                     "ORDERCANCELED", "ORDERCANCELLED", "EXPIRED", "ORDEREXPIRED", "EXPIRED_IN_MATCH"}
                if completed or (stopped and (rows or applied)):
                    ordered = Decimal(str(order[2])) / scale
                    filled = sum((Decimal(row[1]) / scale for row in rows), Decimal("0"))
                    if (not order[1] or not 0 < filled <= ordered <= Decimal(str(intent["requested_amount"]))
                            or (completed and filled != ordered)
                            or filled != Decimal(str(intent.get("applied_gross_amount", "0")))):
                        intent["state"] = "TERMINAL_PENDING_RECONCILIATION"
                        self._persist_reentry_intent_checkpoint()
                        return "pending"
                    intent["state"] = "COMPLETED" if completed else "PARTIAL_TERMINAL"
                    intent["reconciled_at"] = float(self.current_timestamp)
                    self._persist_reentry_intent_checkpoint()
                    return "complete"
                if stopped:
                    intent["state"] = "FAILED"
                    self._persist_reentry_intent_checkpoint()
                    return "failed"
            intent["state"] = "PARTIALLY_FILLED" if rows else "UNKNOWN"
            self._persist_reentry_intent_checkpoint()
            return "pending"
        return "failed"

    def cancel_owned_orders(
        self, exclude: set[str] | None = None, pairs: set[str] | None = None,
        active: list | None = None,
    ) -> int:
        exclude = exclude or set()
        cancelled = 0
        for order in self._owned_active_orders(active=active, exclude=exclude):
            if pairs is not None and order.trading_pair not in pairs:
                continue
            if order.client_order_id not in exclude:
                self.cancel(self.config.exchange, order.trading_pair, order.client_order_id)
                self._order_status(str(order.trading_pair))["last_cancel_attempt_at"] = float(self.current_timestamp)
                cancelled += 1
        return cancelled

    def cancel_owned_buy_orders(self, pair: str | None = None) -> bool:
        active = [
            order for order in self._owned_active_orders()
            if pair is None or order.trading_pair == pair
        ]
        # Old runtime-state schemas did not persist order sides. Cancelling all
        # owned orders once is safer than leaving an unknown BUY live; SELL is
        # rebuilt immediately at the next refresh.
        unknown_side_state = bool(active) and not self.buy_order_ids and not self.sell_order_ids
        for order in active:
            if unknown_side_state or order.client_order_id in self.buy_order_ids:
                self.cancel(self.config.exchange, order.trading_pair, order.client_order_id)
        return unknown_side_state

    def _cancel_v23_blocked_buys(self, pair: str) -> bool:
        """Cancel only this pair's ordinary bids and unclassified owned orders."""
        special = {
            self.flatten_order_ids.get(pair), self.inventory_exit_order_ids.get(pair),
            getattr(self, "reentry_order_ids", {}).get(pair),
        }
        cancelled = False
        for order in self._pair_owned_active_orders(pair, self.get_active_orders(self.config.exchange)):
            order_id = str(order.client_order_id)
            if order_id in special or order_id in self.sell_order_ids:
                continue
            if order_id not in self.buy_order_ids and getattr(order, "is_buy", None) is False:
                continue
            self.cancel(self.config.exchange, pair, order_id)
            self._order_status(pair)["last_cancel_attempt_at"] = float(self.current_timestamp)
            cancelled = True
        return cancelled

    def _record_runtime_event(self, event: str, **details: Any) -> None:
        occurred_at = datetime.now(timezone.utc).isoformat()
        self.runtime_events.append({
            "timestamp": occurred_at,
            "event": event,
            **details,
        })
        self.runtime_events = self.runtime_events[-100:]
        # Notifications are an observability side channel. A read-only mount,
        # full disk, or malformed notification must never interrupt the risk
        # cycle that cancels orders and exits managed inventory.
        try:
            self._append_notification_event(event, occurred_at, details)
        except Exception as exc:
            self.logger().error(
                "Grid notification event could not be persisted for %s: %s",
                event,
                exc,
            )

    def _append_notification_event(
        self, runtime_event: str, occurred_at: str, details: Mapping[str, Any],
    ) -> None:
        if runtime_event in {
            "grid_order_set_missing", "grid_order_rebuild_failed", "grid_order_set_recovered",
            "grid_parameter_pair_restricted", "grid_parameter_pair_recovered",
        }:
            return  # Guard is the single persistent execution-fault notifier.
        recovery = details.get("recovery") if isinstance(details.get("recovery"), Mapping) else {}
        mapping = {
            "risk_breaker_triggered": (str(recovery.get("mechanism", "")), ["TRIGGERED", "EXITING"], "warning"),
            "risk_exit_complete": (str(recovery.get("mechanism", "")), ["EXIT_COMPLETE", str(recovery.get("phase", ""))], "info"),
            "risk_phase_transition": (str(recovery.get("mechanism", "")), str(recovery.get("phase", "")), "info"),
            "risk_reentry_complete": (str(recovery.get("previous_mechanism", "")), "RECOVERED", "info"),
            "inventory_48h_excess_taker_exit": ("position_protection", "TRIGGERED", "warning"),
            "position_protection_recovered": ("position_protection", "RECOVERED", "info"),
            # The producer Guard already emits the v22/integrity trigger.  The
            # strategy owns execution lifecycle notifications from EXITING on.
            "v22_forced_exit_triggered": ("v22_weekly_buy_gate", "EXITING", "warning"),
            "btc_v23_exit_triggered": ("btc_v23_owned_exit", ["TRIGGERED", "EXITING"], "warning"),
            "xgboost_buy_gate_recovered_immediate_refresh": ("v22_weekly_buy_gate", "RECOVERED", "info"),
            "fomc_gate_transition": ("fomc_gate", "TRIGGERED" if details.get("paused") else "RECOVERED", "warning" if details.get("paused") else "info"),
            "integrity_failure_latched": ("infrastructure_integrity_breaker", "EXITING", "critical"),
            "continuous_risk_breached": ("cumulative_risk_budget", ["TRIGGERED", "EXITING"], "critical"),
            "grid_order_set_missing": ("runtime_error", "ERROR_OCCURRED", "warning"),
            "grid_order_rebuild_failed": ("runtime_error", "ERROR_OCCURRED", "critical"),
            "grid_order_set_recovered": ("runtime_error", "ERROR_RECOVERED", "info"),
            "grid_maker_layer_deferred": ("runtime_error", "ERROR_OCCURRED", "warning"),
            "grid_maker_layer_retry_delayed": ("runtime_error", "ERROR_OCCURRED", "warning"),
            "grid_maker_layer_recovered": ("runtime_error", "ERROR_RECOVERED", "info"),
            "grid_maker_topology_refreshed": ("runtime_error", "ERROR_OCCURRED", "warning"),
        }
        mapped = mapping.get(runtime_event)
        if not mapped or not mapped[0]:
            return
        mechanism, transitions, severity = mapped
        if isinstance(transitions, str):
            transitions = [transitions]
        pair = str(details.get("pair") or ",".join(self.config.trading_pairs))
        reason = str(details.get("reason") or recovery.get("reason") or runtime_event)
        signal = self.technical_signal_by_pair.get(pair, {}) if pair in self.technical_signal_by_pair else {}
        correlation = str(
            details.get("event_id") or signal.get("event_id") or recovery.get("triggered_at")
            or (
                f"{details.get('episode_id')}:{runtime_event}"
                if details.get("episode_id") and runtime_event.startswith("grid_maker_")
                else details.get("episode_id")
            )
            or f"{runtime_event}:{pair}:{reason}"
        )
        target = Path(self.config.runtime_state_file).parent / "telegram_events.jsonl"
        for transition in dict.fromkeys(value for value in transitions if value):
            manual_action = mechanism == "cumulative_risk_budget" or transition == "LATCHED" or (
                transition == "REENTRY"
                and not bool(getattr(self.config, "risk_auto_reentry_enabled", False))
            )
            event_details = dict(details)
            event_details["runtime_event"] = runtime_event
            if recovery:
                event_details.update({
                    "quote_asset": self.config.quote_asset,
                    "cooldown_until": recovery.get("cooldown_until"),
                    "exit_completed_at": recovery.get("exit_completed_at"),
                    "remaining_base": recovery.get("remaining_base", {}),
                    "auto_reentry_enabled": bool(getattr(
                        self.config, "risk_auto_reentry_enabled", False,
                    )),
                    "healthy_cycles_required": REQUIRED_HEALTHY_CYCLES,
                    "auto_reentry_conditions": [
                        "exit_complete_and_no_active_orders",
                        "market_and_filters_fresh",
                        "v22_fomc_and_other_enabled_gates_allow",
                        f"{REQUIRED_HEALTHY_CYCLES}_consecutive_healthy_cycles",
                        "base_inventory_rebuild_succeeds",
                    ],
                })
            if mechanism == "runtime_error":
                maker_layer_event = runtime_event.startswith("grid_maker_")
                event_details.update({
                    "component": f"grid_order_execution:{pair}",
                    "error_summary": str(
                        details.get("error_summary") or reason
                    ),
                    "trading_impact": (
                        "仅原价穿过安全盘口的Maker层暂缓并单层重试；"
                        "其余已挂订单继续交易，不清仓、不锁存，也不影响其他门控。"
                        if maker_layer_event else
                        "仅该交易对自动重建挂单；不清仓、不锁存，"
                        "不影响另一个交易对或既有风控门"
                    ),
                    "trading_status": (
                        (
                            "单层已恢复，其他普通Maker订单始终保留"
                            if runtime_event == "grid_maker_layer_recovered" else
                            "正常交易（部分Maker层等待安全盘口）"
                        )
                        if maker_layer_event else
                        f"已恢复 B{details.get('actual_buy_layers', 0)} / "
                        f"S{details.get('actual_sell_layers', 0)} 个挂单"
                    ),
                })
            if mechanism == "fomc_gate" and details.get("paused") is not None:
                event_details.update({
                    "buy_enabled": not bool(details.get("paused")),
                    "sell_enabled": not bool(details.get("paused")),
                })
            notification = build_event(
                source="grid-live-strategy", strategy="grid",
                bot="walk-forward-portfolio-grid-fdusd", pair=pair,
                mechanism=mechanism, transition=transition, reason=reason,
                severity=severity,
                phase_from=str(details.get("phase_from") or ("ACTIVE" if transition == "TRIGGERED" else "")),
                phase_to=str(recovery.get("phase") or transition),
                action="cancel_orders_and_flatten" if transition in {"TRIGGERED", "EXITING", "LATCHED"} else runtime_event,
                trigger_value=recovery.get("trigger_value") or details.get("excess_quote"),
                threshold=self._notification_threshold(mechanism),
                model_sha256=str(
                    signal.get("model_sha256")
                    or getattr(self.config, "technical_model_sha256", "")
                ),
                parameter_sha256=str(
                    details.get("parameter_sha256") or self.active_parameter_sha256
                ),
                requires_manual_action=manual_action,
                occurred_at=occurred_at, correlation_id=correlation,
                details=event_details,
            )
            append_event(target, notification)

    def _notification_threshold(self, mechanism: str) -> Any:
        return {
            "strategy_loss_breaker": self.config.pair_stop_loss_quote,
            "strategy_drawdown_breaker": self.config.pair_drawdown_limit_pct,
            "portfolio_loss_breaker": self.config.portfolio_stop_loss_quote,
            "portfolio_drawdown_breaker": self.config.portfolio_drawdown_limit_pct,
            "position_protection": getattr(
                self.config, "max_extra_inventory_hold_seconds", None,
            ),
        }.get(mechanism)

    def _owned_order_ids(self) -> set[str]:
        return set().union(*(ledger.open_order_ids for ledger in self.ledgers.values()))

    def _owned_active_orders(self, active=None, exclude: set[str] | None = None) -> list:
        active = self.get_active_orders(self.config.exchange) if active is None else active
        owned = self._owned_order_ids()
        excluded = exclude or set()
        return [
            order for order in active
            if order.client_order_id in owned and order.client_order_id not in excluded
        ]

    def _prune_inactive_order_ownership(self, active: list) -> None:
        """Drop persisted IDs only after the connector confirms inactivity."""
        active_ids = {
            str(order.client_order_id)
            for order in self._strategy_pair_active_orders(active)
            if getattr(order, "client_order_id", None)
        }
        self.buy_order_ids.intersection_update(active_ids)
        self.sell_order_ids.intersection_update(active_ids)
        for ledger in self.ledgers.values():
            ledger.open_order_ids.intersection_update(active_ids)

    def _flatten_target_pairs(self) -> set[str]:
        """Return the exact order-cancellation scope for the active exit.

        A portfolio exit owns both pairs.  Independent pair exits own only the
        pairs currently awaiting flattening, so an ETH breaker cannot create a
        BTC order gap (and vice versa).
        """
        if self.portfolio_recovery.get("phase") == EXITING:
            return set(self.config.trading_pairs)
        return set(self.pending_flatten)

    def _partition_flatten_orders(
        self, active, pairs: set[str] | None = None,
    ) -> tuple[set[str], set[str]]:
        active_ids = {
            order.client_order_id
            for order in self._owned_active_orders(active)
            if pairs is None or order.trading_pair in pairs
        }
        flatten_ids = set(self.flatten_order_ids.values())
        return active_ids - flatten_ids, active_ids & flatten_ids

    def _cycle_failure_requires_trip(self, now: float) -> bool:
        if self.first_cycle_failure_at is None:
            self.first_cycle_failure_at = now
        return now - self.first_cycle_failure_at >= self.config.fail_closed_seconds

    def _forget_order(self, order_id: str) -> None:
        if getattr(self.config, "shared_account_protocol_enabled", False):
            shared = self._shared_funding()
            shared.mark_owned_order_terminal(self._SHARED_OWNER, str(order_id))
            reservation = shared.reservation_for_order(self._SHARED_OWNER, str(order_id))
            if reservation:
                shared.mark_reservation_terminal(self._SHARED_OWNER, reservation["intent_id"])
        if hasattr(self, "ordinary_order_intents"):
            self.ordinary_order_intents.pop(str(order_id), None)
        self.buy_order_ids.discard(order_id)
        self.sell_order_ids.discard(order_id)
        for pair, value in list(self.inventory_exit_order_ids.items()):
            if value == order_id:
                self.inventory_exit_order_ids.pop(pair, None)
        for ledger in self.ledgers.values():
            ledger.open_order_ids.discard(order_id)

    def did_fill_order(self, event: OrderFilledEvent):
        ledger = self.ledgers.get(event.trading_pair)
        if ledger is None:
            return
        trade_id = str(getattr(event, "exchange_trade_id", "") or "")
        reentry = getattr(self, "reentry_intents", {}).get(event.trading_pair, {})
        if (getattr(self, "reentry_order_ids", {}).get(event.trading_pair) == event.order_id
                and trade_id and trade_id in reentry.get("applied_trade_ids", [])):
            if getattr(self, "_risk_checkpoint_pending", False):
                self._persist_risk_checkpoint()
            return
        receipts = getattr(self, "exit_fill_receipts", {})
        receipt_key = self._exit_fill_key(event.trading_pair, str(event.order_id), trade_id) if trade_id else None
        recorded = receipts.get(receipt_key) if receipt_key else None
        if recorded is not None:
            if (Decimal(recorded["price"]) != event.price or Decimal(recorded["amount"]) != event.amount
                    or recorded["side"] != event.trade_type.name):
                raise RuntimeError("Duplicate flatten trade has conflicting economic evidence")
            fee = event.trade_fee.fee_amount_in_token(
                event.trading_pair, event.price, event.amount, self.config.quote_asset)
            if not fee.is_finite() or Decimal(recorded["fee_quote"]) != fee:
                raise RuntimeError("Duplicate flatten trade has conflicting fee evidence")
            if getattr(self, "_risk_checkpoint_pending", False):
                self._persist_risk_checkpoint()
            return
        if getattr(self, "_flatten_submission_pair", None) == event.trading_pair:
            self._pending_flatten_fill_events = getattr(self, "_pending_flatten_fill_events", {})
            self._pending_flatten_fill_events.setdefault(event.trading_pair, []).append(event)
            return
        flatten_pair = next((pair for pair, order_id in getattr(self, "flatten_order_ids", {}).items()
                             if str(order_id) == str(event.order_id)), None)
        if flatten_pair is not None:
            if flatten_pair != event.trading_pair:
                raise RuntimeError("Flatten callback trading pair differs from its durable intent")
            intent = getattr(self, "flatten_intents", {}).get(flatten_pair)
            if not intent or intent.get("legacy_checkpoint") is True:
                raise RuntimeError("Flatten callback lacks a verified durable intent")
            if not trade_id:
                intent["state"] = "UNKNOWN"
                self._persist_risk_checkpoint()
                raise RuntimeError("Flatten callback lacks an exchange trade identity")
            if (event.trade_type != TradeType.SELL or not event.amount.is_finite() or event.amount <= 0
                    or not event.price.is_finite() or event.price <= 0 or event.amount > ledger.base
                    or Decimal(str(intent.get("applied_amount", "0"))) + event.amount
                    > Decimal(str(intent["requested_amount"]))):
                raise RuntimeError("Flatten callback exceeds proved owned inventory or order quantity")
        shared_terminal_fill = False
        if getattr(self.config, "shared_account_protocol_enabled", False):
            shared = self._shared_funding()
            known = shared.known_order(self._SHARED_OWNER, str(event.order_id))
            if known and known["pair"] == event.trading_pair:
                ledger.open_order_ids.add(event.order_id)
                shared_terminal_fill = bool(known["terminal"])
        if event.order_id not in ledger.open_order_ids:
            # A fill can race the next tick after an ID was lost. Verify durable
            # ownership before processing it; never lose the fill or book a foreign order.
            from types import SimpleNamespace
            self._reconcile_order_ownership([SimpleNamespace(
                client_order_id=event.order_id, trading_pair=event.trading_pair,
                is_buy=event.trade_type == TradeType.BUY,
            )])
        if event.order_id not in ledger.open_order_ids:
            if getattr(self, "_reentry_submission_pair", None) == event.trading_pair:
                if not hasattr(self, "_pending_reentry_fill_events"):
                    self._pending_reentry_fill_events = {}
                self._pending_reentry_fill_events.setdefault(event.trading_pair, []).append(event)
            return
        verified_fee = True
        try:
            fee = event.trade_fee.fee_amount_in_token(
                event.trading_pair, event.price, event.amount, self.config.quote_asset
            )
        except Exception as exc:
            verified_fee = False
            order_type = str(getattr(event.order_type, "name", event.order_type)).upper()
            fallback_rate = (
                self.config.taker_fee_rate
                if order_type == "MARKET"
                else self.config.fee_rate
            )
            fee = event.price * event.amount * fallback_rate
            self._record_runtime_event(
                "quote_fee_fallback_applied",
                pair=event.trading_pair,
                order_id=event.order_id,
                order_type=order_type,
                fee_rate=str(fallback_rate),
                fee_quote=str(fee),
                reason=repr(exc),
            )
        side = event.trade_type.name
        base_fee = Decimal("0")
        if side.upper() == "BUY":
            base_asset = event.trading_pair.split("-")[0]
            base_fee = sum(
                (
                    Decimal(str(flat_fee.amount))
                    for flat_fee in getattr(event.trade_fee, "flat_fees", ())
                    if str(flat_fee.token).upper() == base_asset
                ),
                Decimal("0"),
            )
            percent = Decimal(str(getattr(event.trade_fee, "percent", "0")))
            percent_token = getattr(event.trade_fee, "percent_token", None)
            percent_is_base = (
                percent > 0
                and (
                    str(percent_token or "").upper() == base_asset
                    or (
                        percent_token is None
                        and isinstance(event.trade_fee, DeductedFromReturnsTradeFee)
                    )
                )
            )
            if percent_is_base:
                base_fee += event.amount * percent
        base_fee_quote = min(fee, base_fee * event.price)
        accounting_quote_fee = max(fee - base_fee_quote, Decimal("0"))
        if flatten_pair is not None and (
            not verified_fee or not fee.is_finite() or fee < 0
            or Decimal(str(getattr(event.trade_fee, "percent", "0"))) != 0
            or any(str(item.token) != self.config.quote_asset for item in getattr(event.trade_fee, "flat_fees", ()))
        ):
            intent["state"] = "UNKNOWN"
            self._persist_risk_checkpoint()
            raise RuntimeError("Flatten callback fee requires original TradeFill verification")
        if getattr(self.config, "shared_account_protocol_enabled", False):
            shared = self._shared_funding()
            reservation = shared.reservation_for_order(self._SHARED_OWNER, str(event.order_id))
            pending = getattr(self, "_shared_pending_buy_intent", None)
            intent_id = reservation.get("intent_id") or (
                pending[1] if pending and pending[0] == event.trading_pair else "sell:" + str(event.order_id)
            )
            trade_id = str(getattr(event, "exchange_trade_id", "") or "")
            if not trade_id:
                raise RuntimeError("shared funding requires exchange trade identity")
            quote_delta = event.price * event.amount * (Decimal("-1") if side.upper() == "BUY" else Decimal("1")) - accounting_quote_fee
            if not shared.settle_fill(
                self._SHARED_OWNER, intent_id, event.trading_pair + ":" + trade_id,
                quote_delta, accounting_quote_fee,
            ):
                if flatten_pair is not None:
                    intent["state"] = "UNKNOWN"
                    self._persist_risk_checkpoint()
                    raise RuntimeError("Shared exit cursor is ahead of the local accounting checkpoint")
                if shared_terminal_fill:
                    ledger.open_order_ids.discard(event.order_id)
                return  # Already accounted by the shared durable trade cursor.
        ledger.apply_fill(side, event.price, event.amount, accounting_quote_fee)
        if base_fee_quote > 0:
            # A BUY fee deducted from returns reduces received base, not the
            # quote balance.  Keep its quote equivalent in fee reporting while
            # assigning only the actually received inventory to this robot.
            ledger.base -= base_fee
            ledger.fees_quote += base_fee_quote
        if getattr(self, "reentry_order_ids", {}).get(event.trading_pair) == event.order_id:
            intent = getattr(self, "reentry_intents", {}).get(event.trading_pair, {})
            trade_key = str(getattr(event, "exchange_trade_id", "") or (
                f"event:{event.order_id}:{event.price}:{event.amount}"
            ))
            applied = set(str(value) for value in intent.get("applied_trade_ids", []))
            applied.add(trade_key)
            intent["applied_trade_ids"] = sorted(applied)
            intent.setdefault("applied_fill_fingerprints", []).append(
                f"{event.price}:{event.amount}"
            )
            intent["applied_gross_amount"] = str(
                Decimal(str(intent.get("applied_gross_amount", "0"))) + event.amount
            )
            intent["applied_amount"] = str(
                Decimal(str(intent.get("applied_amount", "0"))) + event.amount - base_fee
            )
            intent["state"] = "PARTIALLY_FILLED"
            self._persist_reentry_intent_checkpoint()
        if flatten_pair is not None:
            state = (
                self.portfolio_recovery
                if self.portfolio_recovery.get("phase") == EXITING
                else self.pair_recovery[flatten_pair]
            )
            try:
                signal_price = Decimal(str(state.get("signal_price", event.price)))
            except Exception:
                signal_price = event.price
            slippage_bps = (
                (signal_price - event.price) / signal_price * Decimal("10000")
                if signal_price > 0 and event.trade_type == TradeType.SELL else Decimal("0")
            )
            state["last_exit_fill"] = {
                "filled_at": self.current_timestamp, "price": str(event.price),
                "amount": str(event.amount), "fee_quote": str(fee),
                "slippage_bps": str(slippage_bps),
                "signal_to_fill_seconds": self.current_timestamp - float(state.get("triggered_at") or self.current_timestamp),
            }
            if not hasattr(self, "exit_fill_receipts"):
                self.exit_fill_receipts = {}
            self.exit_fill_receipts[receipt_key] = {
                "pair": flatten_pair, "order_id": str(event.order_id), "trade_id": trade_id,
                "side": "SELL", "price": str(event.price), "amount": str(event.amount),
                "fee_quote": str(accounting_quote_fee), "recorded_at": float(self.current_timestamp),
            }
            intent["applied_trade_ids"] = sorted(set(intent.get("applied_trade_ids", [])) | {trade_id})
            intent["applied_amount"] = str(Decimal(str(intent.get("applied_amount", "0"))) + event.amount)
            intent["state"] = "PARTIALLY_FILLED"
            self._persist_risk_checkpoint()
        self.notify(f"{event.trade_type.name} {event.amount:.8f} {event.trading_pair} at {event.price:.8f}")
        if shared_terminal_fill:
            ledger.open_order_ids.discard(event.order_id)

    def did_cancel_order(self, event: OrderCancelledEvent):
        self._mark_flatten_terminal(event.order_id)
        self._mark_reentry_terminal(event.order_id, "CANCELLED")
        self._forget_order(event.order_id)

    def did_expire_order(self, event: OrderExpiredEvent):
        self._mark_flatten_terminal(event.order_id)
        self._mark_reentry_terminal(event.order_id, "EXPIRED")
        self._forget_order(event.order_id)

    def did_fail_order(self, event: MarketOrderFailureEvent):
        self._mark_flatten_terminal(event.order_id, unknown=True)
        self._mark_reentry_terminal(event.order_id, "FAILED")
        # Failure events do not expose a trading_pair. Resolve ownership and
        # capture the process-local intent before forgetting the order.
        ordinary = self._is_ordinary_grid_order(event.order_id)
        pair = self._owned_order_pair(event.order_id) if ordinary else None
        intent = dict(getattr(self, "ordinary_order_intents", {}).get(
            str(event.order_id), {}
        ))
        if pair is not None:
            error_message = str(getattr(event, "error_message", "") or "")
            reason = (
                "limit_maker_would_take"
                if "immediately match and take" in error_message.lower()
                else "ordinary_grid_order_failed"
            )
            status = self._order_status(pair)
            status.update({
                "last_failed_order_id": str(event.order_id),
                "last_failed_order_at": float(self.current_timestamp),
                "last_failed_order_reason": reason,
            })
            if reason == "limit_maker_would_take" and intent:
                current_generation = int(status.get("refresh_generation") or 0)
                if (
                    int(intent.get("refresh_generation") or -1) == current_generation
                    and str(intent.get("parameter_sha256") or "")
                    == self.active_parameter_sha256
                ):
                    self._defer_maker_layer(
                        pair, str(intent["side"]),
                        Decimal(str(intent["original_price"])),
                        Decimal(str(intent["amount"])),
                        generation=current_generation, reason=reason,
                        first_deferred_at=intent.get("first_deferred_at"),
                        episode_id=intent.get("episode_id"),
                        already_notified=bool(intent.get("already_notified")),
                    )
                    expected_key = (
                        "expected_buy_layers" if intent["side"] == "BUY"
                        else "expected_sell_layers"
                    )
                    actual_key = (
                        "actual_buy_layers" if intent["side"] == "BUY"
                        else "actual_sell_layers"
                    )
                    if not bool(intent.get("already_notified")):
                        status[expected_key] = max(
                            0, int(status.get(expected_key, 0)) - 1
                        )
                        status[actual_key] = max(
                            0, int(status.get(actual_key, 0)) - 1
                        )
                    sibling_count = (
                        int(status.get("actual_buy_layers", 0))
                        + int(status.get("actual_sell_layers", 0))
                    )
                    status.update({
                        "state": "HEALTHY_DEFERRED" if sibling_count else "MAKER_WAIT",
                        "reason": "maker_layers_waiting_for_safe_book",
                    })
                else:
                    # A stale callback from an obsolete generation must never
                    # resurrect that layer or disturb the current topology.
                    self._record_runtime_event(
                        "grid_maker_stale_rejection_ignored", pair=pair,
                        order_id=str(event.order_id), reason=reason,
                        intent_generation=intent.get("refresh_generation"),
                        current_generation=current_generation,
                    )
            else:
                # Unknown failures retain the established targeted full-pair
                # recovery because the economic state cannot be reconstructed.
                self._request_pair_order_refresh(pair, reason=reason)
        self._forget_order(event.order_id)

    def _mark_reentry_terminal(self, order_id: str, state: str) -> None:
        for pair, intent in getattr(self, "reentry_intents", {}).items():
            if str(intent.get("order_id") or "") != str(order_id):
                continue
            intent["state"] = (
                "PARTIAL_TERMINAL"
                if Decimal(str(intent.get("applied_amount", "0"))) > 0
                else state
            )
            intent["reconciled_at"] = float(self.current_timestamp)
            self._persist_reentry_intent_checkpoint()
            return

    def _mark_flatten_terminal(self, order_id: str, *, unknown: bool = False) -> None:
        submission = getattr(self, "_flatten_submission_pair", None)
        if submission is not None:
            self._pending_flatten_terminal_events = getattr(self, "_pending_flatten_terminal_events", {})
            self._pending_flatten_terminal_events.setdefault(submission, []).append((str(order_id), unknown))
            return
        for intent in getattr(self, "flatten_intents", {}).values():
            if str(intent.get("order_id") or "") == str(order_id):
                if intent.get("state") == "COMPLETED":
                    return
                intent.update(state="UNKNOWN" if unknown else "TERMINAL_PENDING_RECONCILIATION",
                              terminal_observed_at=float(self.current_timestamp))
                self._persist_risk_checkpoint()
                return

    def _owned_order_pair(self, order_id: str) -> str | None:
        pairs = [
            pair for pair, ledger in self.ledgers.items()
            if str(order_id) in ledger.open_order_ids
        ]
        return pairs[0] if len(pairs) == 1 else None

    def did_complete_buy_order(self, event: BuyOrderCompletedEvent):
        pair = self._completed_order_pair(event)
        submission_pair = getattr(self, "_reentry_submission_pair", None)
        if submission_pair is not None and (
            pair is None or (
                pair == submission_pair
                and str(event.order_id) not in getattr(self, "reentry_order_ids", {}).values()
            )
        ):
            pair = submission_pair
            if not hasattr(self, "_pending_reentry_terminal_events"):
                self._pending_reentry_terminal_events = {}
            self._pending_reentry_terminal_events.setdefault(pair, []).append(event)
            return
        if pair is not None and getattr(self, "reentry_order_ids", {}).get(pair) == event.order_id:
            intent = getattr(self, "reentry_intents", {}).get(pair)
            if intent is not None:
                # Completion callbacks are transport observations, not final
                # accounting evidence.  Keep the intent closed to resubmission
                # until TradeFill + Order persistence has been reconciled.
                intent["state"] = "TERMINAL_PENDING_RECONCILIATION"
                intent["terminal_observed_at"] = float(self.current_timestamp)
                self._persist_reentry_intent_checkpoint()
        if self._is_ordinary_grid_order(event.order_id):
            if pair is not None:
                self._request_pair_order_refresh(
                    pair, reason="expected_fill_refresh",
                    completed_order_id=event.order_id,
                )
            else:
                self._record_runtime_event(
                    "grid_completed_order_pair_unresolved",
                    order_id=str(event.order_id), side="BUY",
                    reason="completed_order_pair_could_not_be_resolved",
                )
        self._forget_order(event.order_id)

    def did_complete_sell_order(self, event: SellOrderCompletedEvent):
        self._mark_flatten_terminal(event.order_id)
        if self._is_ordinary_grid_order(event.order_id):
            pair = self._completed_order_pair(event)
            if pair is not None:
                self._request_pair_order_refresh(
                    pair, reason="expected_fill_refresh",
                    completed_order_id=event.order_id,
                )
            else:
                self._record_runtime_event(
                    "grid_completed_order_pair_unresolved",
                    order_id=str(event.order_id), side="SELL",
                    reason="completed_order_pair_could_not_be_resolved",
                )
        self._forget_order(event.order_id)

    def _completed_order_pair(
        self, event: BuyOrderCompletedEvent | SellOrderCompletedEvent,
    ) -> str | None:
        """Resolve a completed order without assuming a trading_pair field.

        Hummingbot completion events expose base_asset and quote_asset, while
        fill events expose trading_pair. Prefer the strategy ledger because it
        is the authoritative ownership record, then accept either event shape.
        """
        order_id = str(event.order_id)
        owned_pair = self._owned_order_pair(order_id)
        if owned_pair is not None:
            return owned_pair

        event_pair = str(getattr(event, "trading_pair", "") or "")
        if event_pair in self.config.trading_pairs:
            return event_pair

        base_asset = str(getattr(event, "base_asset", "") or "")
        quote_asset = str(getattr(event, "quote_asset", "") or "")
        derived_pair = f"{base_asset}-{quote_asset}" if base_asset and quote_asset else ""
        return derived_pair if derived_pair in self.config.trading_pairs else None

    def _is_ordinary_grid_order(self, order_id: str) -> bool:
        special = (
            set(getattr(self, "flatten_order_ids", {}).values())
            | set(getattr(self, "reentry_order_ids", {}).values())
            | set(getattr(self, "inventory_exit_order_ids", {}).values())
        )
        return order_id in (self.buy_order_ids | self.sell_order_ids) and order_id not in special

    def reference_price(self, pair: str) -> Decimal:
        price = self.connector.get_price_by_type(pair, PriceType.LastTrade)
        if price is None or price.is_nan() or price <= 0:
            price = self.connector.get_price_by_type(pair, PriceType.MidPrice)
        return price if price is not None and not price.is_nan() else Decimal("0")

    def _new_grid(self, pair: str, center: Decimal, moves: int = 0) -> GridState:
        params = self._pair_params(pair)
        grid_range = Decimal(str(params["grid_range"]))
        grid_levels = int(params["grid_levels"])
        if grid_range <= 0 or grid_levels < 4 or grid_levels % 2:
            raise ParameterBuildError(pair, "invalid range or Grid level count")
        lower = center * (Decimal("1") - grid_range / Decimal("2"))
        upper = center * (Decimal("1") + grid_range / Decimal("2"))
        step = (upper - lower) / Decimal(grid_levels - 1)
        levels = [lower + step * Decimal(index) for index in range(grid_levels)]
        return GridState(lower, upper, levels, moves, self.current_timestamp)

    def _restore_state(self) -> None:
        target = Path(self.config.runtime_state_file)
        if not target.exists():
            return
        try:
            state = json.loads(target.read_text(encoding="utf-8"))
            schema_version = int(state.get("schema_version", -1))
            if schema_version not in SUPPORTED_RUNTIME_STATE_SCHEMA_VERSIONS:
                raise ValueError("runtime state schema version mismatch")
            if tuple(state.get("trading_pairs", ())) != tuple(self.config.trading_pairs):
                raise ValueError("runtime state trading pairs mismatch")
            ledgers_payload = state.get("ledgers", {})
            if set(ledgers_payload) != set(self.config.trading_pairs):
                raise ValueError("runtime state ledgers do not match configured pairs")
            restored = {
                pair: PairLedger.from_mapping(ledgers_payload[pair])
                for pair in self.config.trading_pairs
            }
            for pair, ledger in restored.items():
                configured_base = Decimal(str(self.config.reserved_base_by_pair[pair]))
                if ledger.initial_base != configured_base:
                    raise ValueError(f"runtime inventory baseline mismatch for {pair}")
                if ledger.initial_quote != self.config.side_budget_quote:
                    raise ValueError(f"runtime quote baseline mismatch for {pair}")
            grid_states: Dict[str, GridState] = {}
            for pair, raw in state.get("grid_states", {}).items():
                if pair not in restored:
                    raise ValueError(f"unexpected grid state for {pair}")
                grid_states[pair] = GridState(
                    lower=Decimal(str(raw["lower"])),
                    upper=Decimal(str(raw["upper"])),
                    levels=[Decimal(str(value)) for value in raw["levels"]],
                    moves=int(raw.get("moves", 0)),
                    last_move_ts=float(raw.get("last_move_ts", 0)),
                )
            self.ledgers = restored
            self.grid_states = grid_states
            self.portfolio_tripped = bool(state.get("portfolio_tripped", False))
            self.pair_recovery = {
                pair: normalize_state(state.get("pair_recovery", {}).get(pair))
                for pair in restored
            }
            self.portfolio_recovery = normalize_state(state.get("portfolio_recovery"))
            self.pending_flatten = {
                pair for pair in state.get("pending_flatten", []) if pair in restored
            }
            self.flatten_order_ids = {
                pair: str(order_id)
                for pair, order_id in state.get("flatten_order_ids", {}).items()
                if pair in restored
            }
            self.flatten_intents = deepcopy(state.get("flatten_intents", {}))
            self.exit_fill_receipts = deepcopy(state.get("exit_fill_receipts", {}))
            self.continuous_risk_states = deepcopy(state.get("continuous_risk_states", {}))
            self.continuous_risk = deepcopy(state.get("continuous_risk", {}))
            if not all(isinstance(value, dict) for value in (self.flatten_intents, self.exit_fill_receipts)):
                raise ValueError("invalid persisted risk checkpoint metadata")
            self.reentry_order_ids = {
                pair: str(order_id)
                for pair, order_id in state.get("reentry_order_ids", {}).items()
                if pair in restored
            }
            self.reentry_intents = {
                pair: dict(intent)
                for pair, intent in state.get("reentry_intents", {}).items()
                if pair in restored and isinstance(intent, Mapping)
            }
            self.pending_inventory_exit = {
                pair for pair in state.get("pending_inventory_exit", []) if pair in restored
            }
            self.inventory_exit_order_ids = {
                pair: str(order_id)
                for pair, order_id in state.get("inventory_exit_order_ids", {}).items()
                if pair in restored
            }
            self.inventory_exit_dust = {
                pair: dict(value) for pair, value in state.get("inventory_exit_dust", {}).items()
                if pair in restored and isinstance(value, dict)
            }
            saved_timers = state.get("excess_inventory_started_at", {})
            self.excess_inventory_started_at = {
                pair: (
                    float(saved_timers[pair]) if saved_timers.get(pair) is not None else None
                ) for pair in restored
            }
            self.buy_order_ids = {str(value) for value in state.get("buy_order_ids", [])}
            self.sell_order_ids = {str(value) for value in state.get("sell_order_ids", [])}
            self.peak_equity = Decimal(
                str(state.get("peak_equity", self.config.capital_limit_quote))
            )
            self.portfolio_episode_baseline = Decimal(str(
                state.get("portfolio_episode_baseline", self.config.capital_limit_quote)
            ))
            self.active_parameter_version = str(
                state.get("active_parameter_version", self.active_parameter_version)
            )
            self.active_parameter_sha256 = str(state.get("active_parameter_sha256", ""))
            self.parameter_blocked_pairs = {
                pair: str(reason)
                for pair, reason in state.get("parameter_blocked_pairs", {}).items()
                if pair in restored
            }
            saved_order_status = state.get("order_build_status", {})
            if schema_version >= 10 and isinstance(saved_order_status, dict):
                normalized_status: Dict[str, Dict[str, Any]] = {}
                for pair in restored:
                    defaults = self._empty_order_build_status()
                    raw = saved_order_status.get(pair, {})
                    if isinstance(raw, dict):
                        defaults.update({
                            key: value for key, value in raw.items() if key in defaults
                        })
                    # Deferred Maker layers are persisted for audit/reporting,
                    # but never replayed blindly after a process restart.  The
                    # startup exchange reconciliation rebuilds them from the
                    # current book and the current parameter generation.
                    if defaults.get("maker_deferred_layers"):
                        defaults["maker_deferred_layers"] = []
                        defaults["state"] = "UNKNOWN"
                        defaults["reason"] = "restart_requires_current_book_rebuild"
                    normalized_status[pair] = defaults
                self.order_build_status = normalized_status
            self.runtime_events = [
                value for value in state.get("runtime_events", [])
                if isinstance(value, dict)
            ][-100:]
            saved_integrity_grace = state.get("integrity_failure_grace", {})
            if isinstance(saved_integrity_grace, dict):
                self.integrity_failure_grace = {
                    str(key): dict(value)
                    for key, value in saved_integrity_grace.items()
                    if isinstance(value, dict)
                }
            saved_gate = state.get("technical_buy_gate", {})
            saved_pairs = saved_gate.get("pairs", {}) if isinstance(saved_gate, dict) else {}
            if schema_version >= 8 and set(saved_pairs) == set(restored):
                for pair in restored:
                    raw = saved_pairs[pair]
                    self.technical_buy_enabled_by_pair[pair] = bool(raw.get("buy_enabled", False))
                    self.technical_gate_healthy_by_pair[pair] = bool(raw.get("healthy", False))
                    self.technical_reason_by_pair[pair] = str(raw.get("reason", "restored_fail_closed"))
                    self.technical_signal_by_pair[pair] = dict(raw.get("signal", {}))
                self.technical_buy_enabled = all(self.technical_buy_enabled_by_pair.values())
                self.technical_gate_healthy = all(self.technical_gate_healthy_by_pair.values())
            saved_pair_parameters = state.get("active_pair_parameters", {})
            if schema_version >= 9 and set(saved_pair_parameters) == set(restored):
                converted: Dict[str, Dict[str, Any]] = {}
                for pair, values in saved_pair_parameters.items():
                    converted[pair] = {
                        "profile": str(values.get("profile", "restored")),
                        "grid_range": Decimal(str(values["grid_range"])),
                        "grid_levels": int(values["grid_levels"]),
                        "take_profit": Decimal(str(values["take_profit"])),
                        "minimum_order_quote": Decimal(str(values["minimum_order_quote"])),
                        "move_threshold": Decimal(str(values["move_threshold"])),
                        "min_grid_move_seconds": int(values["min_grid_move_seconds"]),
                        "order_refresh_seconds": int(values["order_refresh_seconds"]),
                    }
                self.pair_parameters = converted
            saved_parameters = state.get("active_parameters", {})
            if schema_version < 9 and saved_parameters:
                self.config.grid_range = Decimal(str(saved_parameters["grid_range"]))
                self.config.grid_levels = int(saved_parameters["grid_levels"])
                self.config.take_profit = Decimal(str(saved_parameters["take_profit"]))
                self.config.move_threshold = Decimal(str(saved_parameters["move_threshold"]))
                self.config.min_grid_move_seconds = int(saved_parameters["min_grid_move_seconds"])
                self.pair_parameters = {
                    pair: {
                        "profile": "legacy_shared",
                        "grid_range": self.config.grid_range,
                        "grid_levels": self.config.grid_levels,
                        "take_profit": self.config.take_profit,
                        "minimum_order_quote": self.config.min_order_quote,
                        "move_threshold": self.config.move_threshold,
                        "min_grid_move_seconds": self.config.min_grid_move_seconds,
                        "order_refresh_seconds": self.config.order_refresh_time,
                    }
                    for pair in restored
                }
        except Exception as exc:
            self.state_invalid_reason = str(exc)

    def _persist(self, prices: Dict[str, Decimal]) -> None:
        state = {
            "schema_version": RUNTIME_STATE_SCHEMA_VERSION,
            "trading_pairs": list(self.config.trading_pairs),
            "updated_at": self.current_timestamp,
            "portfolio_tripped": self.portfolio_tripped,
            "pair_recovery": self.pair_recovery,
            "portfolio_recovery": self.portfolio_recovery,
            "pending_flatten": sorted(self.pending_flatten),
            "flatten_order_ids": self.flatten_order_ids,
            "flatten_intents": getattr(self, "flatten_intents", {}),
            "exit_fill_receipts": getattr(self, "exit_fill_receipts", {}),
            "continuous_risk_states": getattr(self, "continuous_risk_states", {}),
            "continuous_risk": getattr(self, "continuous_risk", {}),
            "reentry_order_ids": self.reentry_order_ids,
            "reentry_intents": self.reentry_intents,
            "pending_inventory_exit": sorted(self.pending_inventory_exit),
            "inventory_exit_order_ids": self.inventory_exit_order_ids,
            "inventory_exit_dust": getattr(self, "inventory_exit_dust", {}),
            "excess_inventory_started_at": self.excess_inventory_started_at,
            "buy_order_ids": sorted(self.buy_order_ids),
            "sell_order_ids": sorted(self.sell_order_ids),
            "peak_equity": str(self.peak_equity),
            "portfolio_episode_baseline": str(self.portfolio_episode_baseline),
            "active_parameter_version": self.active_parameter_version,
            "active_parameter_sha256": self.active_parameter_sha256,
            "parameter_blocked_pairs": self.parameter_blocked_pairs,
            "order_build_status": self.order_build_status,
            "loaded_source_sha256": self.loaded_source_sha256,
            "loaded_at": self.loaded_at,
            "disk_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "cost_floor_enabled": self.config.cost_floor_enabled,
            "pair_breakers_enabled": self.config.pair_breakers_enabled,
            "portfolio_breakers_enabled": self.config.portfolio_breakers_enabled,
            "inventory_exit_enabled": self.config.inventory_exit_enabled,
            "inventory_exit_policy": {
                "max_extra_inventory_quote": str(self.config.max_extra_inventory_quote),
                "profit_protection_seconds": self.config.profit_protection_seconds,
                "max_hold_seconds": self.config.max_extra_inventory_hold_seconds,
            },
            "runtime_events": self.runtime_events,
            "integrity_failure_grace": self.integrity_failure_grace,
            "macro_gate": {
                "enabled": self.config.macro_gate_enabled,
                "healthy": self.macro_gate_healthy,
                "paused": self.macro_paused,
                "reason": self.macro_reason,
                "active_lease_ids": self.macro_active_lease_ids,
            },
            "technical_buy_gate": {
                "enabled": self.config.technical_buy_gate_enabled,
                "healthy": self.technical_gate_healthy,
                "buy_enabled": self.technical_buy_enabled,
                "reason": self.technical_reason,
                "signal": self.technical_signal,
                "pairs": {
                    pair: {
                        "healthy": self.technical_gate_healthy_by_pair[pair],
                        "buy_enabled": self.technical_buy_enabled_by_pair[pair],
                        "reason": self.technical_reason_by_pair[pair],
                        "signal": self.technical_signal_by_pair[pair],
                    } for pair in self.config.trading_pairs
                },
            },
            "active_parameters": {
                "grid_range": str(self.config.grid_range),
                "grid_levels": self.config.grid_levels,
                "take_profit": str(self.config.take_profit),
                "move_threshold": str(self.config.move_threshold),
                "min_grid_move_seconds": self.config.min_grid_move_seconds,
            },
            "active_pair_parameters": {
                pair: {
                    key: str(value) if isinstance(value, Decimal) else value
                    for key, value in params.items()
                }
                for pair, params in self.pair_parameters.items()
            },
            "ledgers": {
                pair: {
                    **{key: str(value) if isinstance(value, Decimal) else value
                       for key, value in asdict(ledger).items() if key != "open_order_ids"},
                    "open_order_ids": sorted(ledger.open_order_ids),
                }
                for pair, ledger in self.ledgers.items()
            },
            "grid_states": {
                pair: {
                    "lower": str(grid.lower),
                    "upper": str(grid.upper),
                    "levels": [str(value) for value in grid.levels],
                    "moves": grid.moves,
                    "last_move_ts": grid.last_move_ts,
                }
                for pair, grid in self.grid_states.items()
            },
            "prices": {pair: str(price) for pair, price in prices.items()},
        }
        target = Path(self.config.runtime_state_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._write_risk_checkpoint(target, state)

    def notify(self, message: str):
        self.log_with_clock(logging.WARNING, message)
        self.notify_hb_app_with_timestamp(message)
