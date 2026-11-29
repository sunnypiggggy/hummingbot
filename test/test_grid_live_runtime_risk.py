import sys
import signal
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime
from unittest.mock import patch
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from types import SimpleNamespace

from hummingbot.core.data_type.common import OrderType, PriceType, TradeType
from hummingbot.core.data_type.trade_fee import DeductedFromReturnsTradeFee
from hummingbot.core.event.events import (
    BuyOrderCompletedEvent,
    MarketOrderFailureEvent,
    SellOrderCompletedEvent,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from grid_live_common import PairLedger  # noqa: E402
from walk_forward_portfolio_grid_live import (  # noqa: E402
    GridState,
    LivePortfolioGrid,
    ParameterBuildError,
    OrderReconciliationPending,
    SUPPORTED_RUNTIME_STATE_SCHEMA_VERSIONS,
)
from risk_recovery import ACTIVE, EXITING, REENTRY, active_state, mark_exit_complete, normalize_state, trigger_state  # noqa: E402
from scripts.btc_v23_buy_guard import DELAY, HOUR, SCHEMA, read_v23_buy_gate  # noqa: E402


class Order:
    def __init__(self, order_id: str, pair: str = "BTC-FDUSD"):
        self.client_order_id = order_id
        self.trading_pair = pair


class Connector:
    def __init__(self):
        self.limit_orders = []
        self.available = {
            "FDUSD": Decimal("1000"),
            "BTC": Decimal("1"),
            "ETH": Decimal("10"),
        }
        self.books = {
            "BTC-FDUSD": {
                PriceType.BestBid: Decimal("71499"),
                PriceType.BestAsk: Decimal("71501"),
                PriceType.MidPrice: Decimal("71500"),
            },
            "ETH-FDUSD": {
                PriceType.BestBid: Decimal("2099"),
                PriceType.BestAsk: Decimal("2101"),
                PriceType.MidPrice: Decimal("2100"),
            },
        }

    def get_available_balance(self, asset):
        return self.available.get(asset, Decimal("0"))

    def get_price_by_type(self, pair, price_type):
        return self.books[pair][price_type]


class GridLiveRuntimeRiskTest(unittest.TestCase):
    def test_runtime_schema_migration_accepts_every_persisted_version_through_v13(self):
        self.assertTrue(set(range(2, 14)).issubset(SUPPORTED_RUNTIME_STATE_SCHEMA_VERSIONS))

    def strategy(self):
        strategy = LivePortfolioGrid.__new__(LivePortfolioGrid)
        strategy.config = SimpleNamespace(
            exchange="binance",
            quote_asset="FDUSD",
            fail_closed_seconds=60,
            reserve_quote=Decimal("20"),
            pair_budget_quote=Decimal("200"),
            pair_stop_loss_quote=Decimal("6"),
            pair_drawdown_limit_pct=Decimal("0.03"),
            capital_limit_quote=Decimal("420"),
            portfolio_stop_loss_quote=Decimal("24"),
            portfolio_drawdown_limit_pct=Decimal("0.06"),
            trading_pairs=["BTC-FDUSD", "ETH-FDUSD"],
            pair_breakers_enabled=True,
            portfolio_breakers_enabled=True,
            cost_floor_enabled=True,
            inventory_exit_enabled=True,
            max_extra_inventory_quote=Decimal("10"),
            profit_protection_seconds=24 * 3600,
            max_extra_inventory_hold_seconds=48 * 3600,
            take_profit=Decimal("0.006"),
            min_order_quote=Decimal("5"),
            side_budget_quote=Decimal("100"),
            move_threshold=Decimal("0.015"),
            min_grid_move_seconds=1800,
            startup_order_reconcile_seconds=30,
            fee_rate=Decimal("0"),
            taker_fee_rate=Decimal("0.001"),
        )
        strategy.connectors = {"binance": Connector()}
        strategy.ledgers = {
            "BTC-FDUSD": PairLedger.create("BTC-FDUSD", Decimal("0.002")),
            "ETH-FDUSD": PairLedger.create("ETH-FDUSD", Decimal("0.05")),
        }
        strategy.flatten_order_ids = {}
        strategy.pending_inventory_exit = set()
        strategy.inventory_exit_order_ids = {}
        strategy.excess_inventory_started_at = {
            pair: None for pair in strategy.config.trading_pairs
        }
        strategy.buy_order_ids = set()
        strategy.sell_order_ids = set()
        strategy.ordinary_order_intents = {}
        strategy.first_cycle_failure_at = None
        strategy.pending_flatten = set()
        strategy.portfolio_tripped = False
        strategy.peak_equity = Decimal("420")
        strategy.notify = lambda message: None
        strategy._set_current_timestamp(1_000.0)
        strategy.next_refresh = 9_999.0
        strategy.next_macro_poll = 0.0
        strategy.next_technical_poll = 0.0
        strategy.macro_paused = False
        strategy.macro_gate_healthy = True
        strategy.macro_active_lease_ids = []
        strategy.macro_reason = "active"
        strategy.macro_transition_key = None
        strategy.technical_buy_enabled = True
        strategy.technical_gate_healthy = True
        strategy.technical_reason = "active"
        strategy.technical_signal = {}
        strategy.technical_buy_enabled_by_pair = {pair: True for pair in strategy.config.trading_pairs}
        strategy.technical_gate_healthy_by_pair = {pair: True for pair in strategy.config.trading_pairs}
        strategy.technical_reason_by_pair = {pair: "active" for pair in strategy.config.trading_pairs}
        strategy.technical_signal_by_pair = {pair: {} for pair in strategy.config.trading_pairs}
        strategy.technical_transition_key = None
        strategy.pair_parameters = {
            pair: {
                "profile": "legacy_shared",
                "grid_range": Decimal("0.06"),
                "grid_levels": 10,
                "take_profit": Decimal("0.006"),
                "minimum_order_quote": Decimal("5"),
                "move_threshold": Decimal("0.015"),
                "min_grid_move_seconds": 1800,
                "order_refresh_seconds": 7200,
            }
            for pair in strategy.config.trading_pairs
        }
        strategy.grid_states = {}
        strategy.pair_recovery = {
            pair: active_state() for pair in strategy.config.trading_pairs
        }
        strategy.portfolio_recovery = active_state()
        strategy.parameter_blocked_pairs = {}
        strategy.order_build_status = {
            pair: strategy._empty_order_build_status()
            for pair in strategy.config.trading_pairs
        }
        strategy.active_parameter_version = "test-legacy-shared"
        strategy.active_parameter_sha256 = "test"
        strategy.integrity_failure_grace = {}
        strategy.runtime_events = []
        strategy._append_notification_event = lambda *args, **kwargs: None
        return strategy

    def btc_minimum_buy_strategy(self):
        strategy = self.strategy()
        pair = "BTC-FDUSD"
        mid_price = Decimal("59830.125")
        limit_price = Decimal("59744.12")
        strategy.pair_parameters[pair]["minimum_order_quote"] = Decimal("10")
        strategy.ledgers[pair] = PairLedger.create(pair, Decimal("0.00166921"))
        strategy.connector.books[pair] = {
            PriceType.BestBid: Decimal("59830.12"),
            PriceType.BestAsk: Decimal("59830.13"),
            PriceType.MidPrice: mid_price,
        }
        strategy.connector.trading_rules = {
            name: SimpleNamespace(
                min_notional_size=Decimal("5"),
                min_base_amount_increment=Decimal("0.00001"),
                min_order_size=Decimal("0.00001"),
                min_price_increment=Decimal("0.01"),
            )
            for name in strategy.config.trading_pairs
        }
        strategy.connector.quantize_order_amount = lambda _, amount: (
            Decimal(amount).quantize(Decimal("0.00001"), rounding=ROUND_DOWN)
        )
        strategy.connector.quantize_order_price = lambda _, price: (
            Decimal(price).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
        )
        strategy.grid_states[pair] = GridState(
            lower=Decimal("58000"), upper=Decimal("62000"),
            levels=[Decimal("58000"), limit_price, Decimal("61000"), Decimal("62000")],
            last_move_ts=1_000.0,
        )
        return strategy, pair, mid_price, limit_price

    def test_btc_minimum_buy_uses_real_filters_and_preserves_sell_layers(self):
        strategy, pair, mid_price, limit_price = self.btc_minimum_buy_strategy()
        submitted_buys = []
        submitted_sells = []
        strategy.buy = lambda exchange, pair, amount, order_type, price: (
            submitted_buys.append((pair, amount, order_type, price)) or "minimum-buy"
        )
        strategy.sell = lambda exchange, pair, amount, order_type, price: (
            submitted_sells.append((pair, amount, order_type, price)) or f"sell-{price}"
        )

        remaining = strategy._place_pair_grid(pair, mid_price, Decimal("100"))

        amount = Decimal("0.00016")
        self.assertEqual([(pair, amount, OrderType.LIMIT_MAKER, limit_price)], submitted_buys)
        self.assertEqual(Decimal("100") - limit_price * amount, remaining)
        self.assertLessEqual(mid_price * amount, Decimal("10"))
        self.assertGreaterEqual(limit_price * amount, Decimal("5"))
        self.assertLess(limit_price * amount, Decimal("10"))
        self.assertTrue(submitted_sells)
        self.assertTrue(all(kind == OrderType.LIMIT_MAKER and price * qty >= Decimal("10")
                            for _, qty, kind, price in submitted_sells))
        self.assertLessEqual(sum(qty for _, qty, _, _ in submitted_sells), strategy.ledgers[pair].base)
        status = strategy.order_build_status[pair]
        self.assertEqual("HEALTHY", status["state"])
        self.assertEqual(1, status["expected_buy_layers"])
        self.assertEqual(1, status["actual_buy_layers"])
        self.assertEqual(len(submitted_sells), status["actual_sell_layers"])

    def test_btc_minimum_buy_preserves_live_gates_and_free_quote_cap(self):
        for blocked in ("model", "cumulative_risk", "available_quote"):
            with self.subTest(blocked=blocked):
                strategy, pair, mid_price, _ = self.btc_minimum_buy_strategy()
                strategy.buy = lambda *args: self.fail(f"submitted BUY despite {blocked}")
                strategy.sell = lambda *args: f"sell-{args[-1]}"
                if blocked == "model":
                    strategy.technical_buy_enabled_by_pair[pair] = False
                elif blocked == "cumulative_risk":
                    strategy.config.continuous_risk_mode = "enforce"
                    strategy.continuous_risk = {
                        "portfolio": {"ordinary_entry_allowed": False},
                        "pairs": {pair: {"ordinary_entry_allowed": True}},
                    }
                else:
                    strategy.connector.available["FDUSD"] = Decimal("9.99")

                available = strategy.connector.available["FDUSD"]
                self.assertEqual(available, strategy._place_pair_grid(pair, mid_price, available))
                self.assertEqual(0, strategy.order_build_status[pair]["actual_buy_layers"])
                self.assertGreater(strategy.order_build_status[pair]["actual_sell_layers"], 0)

    def test_btc_minimum_buy_requires_current_exchange_filters_and_capped_exposure(self):
        for blocked in ("equal_exchange_minimum", "stricter_exchange_minimum", "missing_exchange_minimum", "minimum_quantity",
                        "invalid_tick", "reference_exposure"):
            with self.subTest(blocked=blocked):
                strategy, pair, mid_price, limit_price = self.btc_minimum_buy_strategy()
                rule = strategy.connector.trading_rules[pair]
                if blocked == "equal_exchange_minimum":
                    rule.min_notional_size = Decimal("10")
                elif blocked == "stricter_exchange_minimum":
                    rule.min_notional_size = Decimal("9.60")
                elif blocked == "missing_exchange_minimum":
                    rule.min_notional_size = Decimal("0")
                elif blocked == "minimum_quantity":
                    rule.min_order_size = Decimal("0.00017")
                elif blocked == "invalid_tick":
                    strategy.connector.quantize_order_price = lambda _, price: price + Decimal("0.005")
                elif blocked == "reference_exposure":
                    mid_price = Decimal("63000")

                self.assertEqual([], strategy._build_buy_orders(
                    pair, [limit_price], Decimal("10"), reference_price=mid_price,
                ))

    def test_btc_minimum_buy_exception_never_applies_to_eth(self):
        strategy, _, _, _ = self.btc_minimum_buy_strategy()
        pair = "ETH-FDUSD"
        strategy.pair_parameters[pair]["minimum_order_quote"] = Decimal("10")

        self.assertEqual([], strategy._build_buy_orders(
            pair, [Decimal("2418.22")], Decimal("10"), reference_price=Decimal("2430.00"),
        ))

    def test_btc_minimum_buy_retry_revalidates_filters_exposure_and_existing_buys(self):
        for changed in ("none", "model", "real_time_exposure", "exchange_minimum", "another_buy", "available_quote"):
            with self.subTest(changed=changed):
                strategy, pair, mid_price, limit_price = self.btc_minimum_buy_strategy()
                submitted = []
                strategy.buy = lambda exchange, pair, amount, order_type, price: (
                    submitted.append((amount, order_type, price)) or f"buy-{len(submitted)}"
                )
                strategy.sell = lambda *args: f"sell-{args[-1]}"
                strategy._place_pair_grid(pair, mid_price, Decimal("100"))
                strategy.did_fail_order(MarketOrderFailureEvent(
                    timestamp=strategy.current_timestamp, order_id="buy-1", order_type=OrderType.LIMIT_MAKER,
                    error_message="Order would immediately match and take.", error_type="-2010",
                ))
                status = strategy.order_build_status[pair]
                layer, = status["maker_deferred_layers"]
                strategy._set_current_timestamp(float(layer["next_retry_at"]))
                active = [Order(value, pair) for value in strategy.sell_order_ids]
                if changed == "model":
                    strategy.technical_buy_enabled_by_pair[pair] = False
                elif changed == "real_time_exposure":
                    strategy.connector.books[pair] = {
                        PriceType.BestBid: Decimal("62999.99"),
                        PriceType.BestAsk: Decimal("63000.01"),
                        PriceType.MidPrice: Decimal("63000"),
                    }
                elif changed == "exchange_minimum":
                    strategy.connector.trading_rules[pair].min_notional_size = Decimal("10")
                elif changed == "another_buy":
                    strategy.buy_order_ids.add("other-buy")
                    strategy.ledgers[pair].open_order_ids.add("other-buy")
                    active.append(Order("other-buy", pair))
                elif changed == "available_quote":
                    strategy.connector.available["FDUSD"] = Decimal("9.99")

                strategy._advance_maker_deferred_layers(active)

                expected = (Decimal("0.00016"), OrderType.LIMIT_MAKER, limit_price)
                self.assertEqual([expected] * (2 if changed == "none" else 1), submitted)
                if changed == "none":
                    self.assertEqual("buy-2", layer["pending_order_id"])
                    strategy._set_current_timestamp(strategy.current_timestamp + 1)
                    strategy._advance_maker_deferred_layers([*active, Order("buy-2", pair)])
                    self.assertEqual([], status["maker_deferred_layers"])
                    self.assertEqual(1, status["actual_buy_layers"])

    def test_btc_incident_builds_executable_buy_orders_with_exact_budget(self):
        strategy = self.strategy()
        strategy.pair_parameters["BTC-FDUSD"].update({
            "profile": "medium_sideways",
            "grid_range": Decimal("0.12698379475402316"),
            "grid_levels": 18,
            "minimum_order_quote": Decimal("10"),
        })
        strategy.connector.trading_rules = {
            "BTC-FDUSD": SimpleNamespace(
                min_notional_size=Decimal("10"),
                min_base_amount_increment=Decimal("0.00001"),
                min_order_size=Decimal("0.00001"),
            )
        }
        strategy.connector.quantize_order_amount = lambda pair, amount: (
            (Decimal(amount) / Decimal("0.00001")).to_integral_value(
                rounding=ROUND_DOWN
            ) * Decimal("0.00001")
        )
        strategy.connector.quantize_order_price = lambda pair, order_price: (
            Decimal(order_price).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
        )
        price = Decimal("71532")
        strategy.grid_states["BTC-FDUSD"] = strategy._new_grid("BTC-FDUSD", price)
        strategy.connector.available["FDUSD"] = Decimal("100")
        strategy.connector.available["BTC"] = Decimal("0")
        # Reproduce the live inventory deficit that makes the full 100 FDUSD
        # BUY-side budget available (rather than the 10 FDUSD extra-inventory cap).
        strategy.ledgers["BTC-FDUSD"].base = Decimal("0")
        strategy.ledgers["BTC-FDUSD"].base_cost_quote = Decimal("0")
        submitted = []
        strategy.buy = lambda exchange, pair, amount, order_type, order_price: (
            submitted.append((pair, amount, order_price)) or f"buy-{len(submitted)}"
        )
        strategy.sell = lambda *args, **kwargs: self.fail("unexpected sell")

        remaining = strategy._place_pair_grid("BTC-FDUSD", price, Decimal("100"))

        self.assertTrue(submitted)
        self.assertTrue(all(amount * order_price >= Decimal("10")
                            for _, amount, order_price in submitted))
        total = sum((amount * order_price for _, amount, order_price in submitted), Decimal("0"))
        self.assertLessEqual(total, Decimal("100"))
        self.assertEqual(Decimal("100") - total, remaining)
        self.assertEqual("HEALTHY", strategy.order_build_status["BTC-FDUSD"]["state"])

    def test_eth_single_layer_incident_builds_without_exceeding_budget(self):
        strategy = self.strategy()
        strategy.pair_parameters["ETH-FDUSD"].update({
            "profile": "long_volatility",
            "minimum_order_quote": Decimal("10"),
        })
        strategy.connector.trading_rules = {
            "ETH-FDUSD": SimpleNamespace(
                min_notional_size=Decimal("10"),
                min_base_amount_increment=Decimal("0.0001"),
                min_order_size=Decimal("0.0001"),
            )
        }
        strategy.connector.quantize_order_amount = lambda pair, amount: (
            (Decimal(amount) / Decimal("0.0001")).to_integral_value(
                rounding=ROUND_DOWN
            ) * Decimal("0.0001")
        )
        strategy.connector.quantize_order_price = lambda pair, order_price: (
            Decimal(order_price).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
        )

        budget = Decimal("11.223135676")
        orders = strategy._build_buy_orders(
            "ETH-FDUSD", [Decimal("2418.22")], budget,
        )

        self.assertEqual(1, len(orders))
        self.assertGreaterEqual(orders[0][0] * orders[0][1], Decimal("10"))
        self.assertLessEqual(orders[0][0] * orders[0][1], budget)

    def test_buy_build_failure_preserves_safe_sell_side_and_remains_degraded(self):
        strategy = self.strategy()
        pair = "ETH-FDUSD"
        price = Decimal("2418.22")
        strategy.connector.books[pair] = {
            PriceType.BestBid: Decimal("2418.21"),
            PriceType.BestAsk: Decimal("2418.23"),
            PriceType.MidPrice: price,
        }
        strategy.grid_states[pair] = strategy._new_grid(pair, price)
        strategy._build_buy_orders = lambda *args, **kwargs: []
        strategy._build_sell_orders = lambda *args, **kwargs: [
            (Decimal("2500"), Decimal("0.004")),
        ]
        submitted_sells = []
        strategy.buy = lambda *args, **kwargs: self.fail("unexpected buy")
        strategy.sell = lambda exchange, trading_pair, amount, order_type, order_price: (
            submitted_sells.append((trading_pair, amount, order_price)) or "sell-safe"
        )

        with self.assertRaisesRegex(ParameterBuildError, "BUY build produced no executable"):
            strategy._place_pair_grid(pair, price, Decimal("100"))

        self.assertEqual([(pair, Decimal("0.004"), Decimal("2500"))], submitted_sells)
        status = strategy.order_build_status[pair]
        self.assertGreaterEqual(status["expected_buy_layers"], 1)
        self.assertEqual(1, status["expected_sell_layers"])
        self.assertEqual(0, status["actual_buy_layers"])
        self.assertEqual(1, status["actual_sell_layers"])

        status.update({
            "state": "RETRYING", "consecutive_empty_cycles": 3,
            "first_empty_at": 900.0, "first_failure_at": 900.0,
            "next_retry_at": 999.0, "retry_count": 1,
        })
        rebuilt = []
        strategy._place_pair_grid = lambda *args: rebuilt.append(args) or Decimal("0")
        strategy._check_order_liveness_and_rebuild(
            {"BTC-FDUSD": Decimal("71532"), pair: price},
            [Order("sell-safe", pair)],
        )
        self.assertEqual([], rebuilt)
        self.assertEqual("REFRESH_REQUESTED", status["state"])

    def test_targeted_btc_rebuild_does_not_touch_eth_orders(self):
        strategy = self.strategy()
        strategy.pair_recovery = {pair: active_state() for pair in strategy.config.trading_pairs}
        strategy.ledgers["BTC-FDUSD"].halted = False
        status = strategy.order_build_status["BTC-FDUSD"]
        status.update({
            "state": "RETRYING", "expected_buy_layers": 6,
            "expected_sell_layers": 0, "consecutive_empty_cycles": 3,
            "first_empty_at": 900.0, "first_failure_at": 900.0,
            "next_retry_at": 999.0, "retry_count": 1,
        })
        eth_order = Order("eth-live", "ETH-FDUSD")
        strategy.sell_order_ids.add("eth-live")
        strategy.ledgers["ETH-FDUSD"].open_order_ids.add("eth-live")
        rebuilt = []
        strategy._place_pair_grid = lambda pair, price, quote: (
            rebuilt.append((pair, price, quote)) or quote
        )

        changed = strategy._check_order_liveness_and_rebuild(
            {"BTC-FDUSD": Decimal("71532"), "ETH-FDUSD": Decimal("2100")},
            [eth_order],
        )

        self.assertTrue(changed)
        self.assertEqual([], rebuilt)
        self.assertEqual("REFRESH_REQUESTED", status["state"])
        self.assertIn("eth-live", strategy.ledgers["ETH-FDUSD"].open_order_ids)

    def test_expected_fill_refresh_cancels_only_filled_pair_before_single_rebuild(self):
        strategy = self.strategy()
        btc_filled = "btc-filled"
        btc_old = "btc-old"
        eth_old = "eth-old"
        strategy.sell_order_ids.update({btc_filled, btc_old, eth_old})
        strategy.ledgers["BTC-FDUSD"].open_order_ids.update({btc_filled, btc_old})
        strategy.ledgers["ETH-FDUSD"].open_order_ids.add(eth_old)
        cancelled = []
        strategy.cancel = lambda exchange, pair, order_id: cancelled.append((pair, order_id))
        rebuilt = []
        def rebuild(pair, price, quote):
            rebuilt.append((pair, price, quote))
            strategy._mark_order_build_healthy(
                pair, expected_buy=1, expected_sell=1,
                actual_buy=1, actual_sell=1,
            )
            return quote
        strategy._place_pair_grid = rebuild

        strategy.did_complete_sell_order(SimpleNamespace(
            order_id=btc_filled, trading_pair="BTC-FDUSD",
        ))
        self.assertEqual("REFRESH_REQUESTED", strategy.order_build_status["BTC-FDUSD"]["state"])
        self.assertFalse(any(event["event"] == "grid_order_set_missing" for event in strategy.runtime_events))

        prices = {"BTC-FDUSD": Decimal("71532"), "ETH-FDUSD": Decimal("2100")}
        active = [Order(btc_old, "BTC-FDUSD"), Order(eth_old, "ETH-FDUSD")]
        self.assertTrue(strategy._advance_pair_order_refreshes(prices, active))
        self.assertEqual([("BTC-FDUSD", btc_old)], cancelled)
        self.assertEqual([], rebuilt)
        self.assertIn(eth_old, strategy.ledgers["ETH-FDUSD"].open_order_ids)

        strategy._set_current_timestamp(1005.0)
        self.assertTrue(strategy._advance_pair_order_refreshes(
            prices, [Order(eth_old, "ETH-FDUSD")],
        ))
        self.assertEqual(["BTC-FDUSD"], [row[0] for row in rebuilt])
        self.assertIn(eth_old, strategy.ledgers["ETH-FDUSD"].open_order_ids)

        # The committed generation is not submitted twice on the next cycle.
        self.assertFalse(strategy._advance_pair_order_refreshes(
            prices, [Order(eth_old, "ETH-FDUSD")],
        ))
        self.assertEqual(1, len(rebuilt))

    def test_real_completed_events_resolve_pair_and_request_targeted_refresh(self):
        strategy = self.strategy()
        cases = (
            (
                "buy-completed", "BTC-FDUSD", strategy.buy_order_ids,
                BuyOrderCompletedEvent(
                    1_000.0, "buy-completed", "BTC", "FDUSD",
                    Decimal("0.00015"), Decimal("11.5"),
                    OrderType.LIMIT_MAKER,
                ),
            ),
            (
                "sell-completed", "ETH-FDUSD", strategy.sell_order_ids,
                SellOrderCompletedEvent(
                    1_000.0, "sell-completed", "ETH", "FDUSD",
                    Decimal("0.005"), Decimal("12.5"),
                    OrderType.LIMIT_MAKER,
                ),
            ),
        )
        for order_id, pair, side_ids, event in cases:
            with self.subTest(pair=pair):
                self.assertFalse(hasattr(event, "trading_pair"))
                side_ids.add(order_id)
                strategy.ledgers[pair].open_order_ids.add(order_id)
                if isinstance(event, BuyOrderCompletedEvent):
                    strategy.did_complete_buy_order(event)
                else:
                    strategy.did_complete_sell_order(event)
                status = strategy.order_build_status[pair]
                self.assertEqual("REFRESH_REQUESTED", status["state"])
                self.assertEqual("expected_fill_refresh", status["reason"])
                self.assertIn(order_id, status["completed_order_ids"])
                self.assertNotIn(order_id, side_ids)

    def test_completed_event_pair_falls_back_to_base_and_quote_assets(self):
        strategy = self.strategy()
        order_id = "buy-without-ledger-entry"
        strategy.buy_order_ids.add(order_id)
        event = BuyOrderCompletedEvent(
            1_000.0, order_id, "BTC", "FDUSD",
            Decimal("0.00015"), Decimal("11.5"), OrderType.LIMIT_MAKER,
        )

        strategy.did_complete_buy_order(event)

        status = strategy.order_build_status["BTC-FDUSD"]
        self.assertEqual("REFRESH_REQUESTED", status["state"])
        self.assertIn(order_id, status["completed_order_ids"])
        self.assertFalse(any(
            row["event"] == "grid_completed_order_pair_unresolved"
            for row in strategy.runtime_events
        ))

    def test_limit_maker_rejection_defers_only_failed_layer_and_preserves_siblings(self):
        strategy = self.strategy()
        order_id = "btc-maker-crossed-book"
        sibling_id = "btc-maker-safe-sibling"
        strategy.buy_order_ids.add(order_id)
        strategy.buy_order_ids.add(sibling_id)
        strategy.ledgers["BTC-FDUSD"].open_order_ids.update({order_id, sibling_id})
        status = strategy.order_build_status["BTC-FDUSD"]
        status.update({
            "state": "HEALTHY", "expected_buy_layers": 2,
            "actual_buy_layers": 2, "refresh_generation": 7,
        })
        strategy.ordinary_order_intents[order_id] = {
            "pair": "BTC-FDUSD", "side": "BUY",
            "original_price": "80563.87", "amount": "0.00013",
            "parameter_sha256": "test", "refresh_generation": 7,
            "first_deferred_at": None, "episode_id": None,
            "already_notified": False,
        }

        strategy.did_fail_order(MarketOrderFailureEvent(
            timestamp=1_000.0,
            order_id=order_id,
            order_type=OrderType.LIMIT_MAKER,
            error_message="Order would immediately match and take.",
            error_type="-2010",
        ))

        btc = strategy.order_build_status["BTC-FDUSD"]
        eth = strategy.order_build_status["ETH-FDUSD"]
        self.assertEqual("HEALTHY_DEFERRED", btc["state"])
        self.assertEqual("maker_layers_waiting_for_safe_book", btc["reason"])
        self.assertEqual(order_id, btc["last_failed_order_id"])
        self.assertEqual(1, len(btc["maker_deferred_layers"]))
        self.assertEqual("80563.87", btc["maker_deferred_layers"][0]["original_price"])
        self.assertEqual(1, btc["expected_buy_layers"])
        self.assertEqual("UNKNOWN", eth["state"])
        self.assertNotIn(order_id, strategy.buy_order_ids)
        self.assertNotIn(order_id, strategy.ledgers["BTC-FDUSD"].open_order_ids)
        self.assertIn(sibling_id, strategy.buy_order_ids)
        self.assertIn(sibling_id, strategy.ledgers["BTC-FDUSD"].open_order_ids)
        self.assertFalse(any(
            row["event"] == "grid_pair_refresh_delayed"
            for row in strategy.runtime_events
        ))

    def test_preflight_defers_crossed_layer_but_submits_other_maker_layers(self):
        strategy = self.strategy()
        pair = "BTC-FDUSD"
        strategy.connector.books[pair] = {
            PriceType.BestBid: Decimal("80563.86"),
            PriceType.BestAsk: Decimal("80563.87"),
            PriceType.MidPrice: Decimal("80563.865"),
        }
        strategy.grid_states[pair] = GridState(
            lower=Decimal("78000"), upper=Decimal("83000"),
            levels=[Decimal("79000"), Decimal("80000"), Decimal("80563.87"), Decimal("82000")],
            last_move_ts=1000.0,
        )
        strategy._build_buy_orders = lambda *args, **kwargs: [
            (Decimal("79000"), Decimal("0.00013")),
            (Decimal("80000"), Decimal("0.00013")),
            (Decimal("80563.87"), Decimal("0.00013")),
        ]
        strategy._build_sell_orders = lambda *args, **kwargs: []
        submitted = []
        strategy.buy = lambda exchange, trading_pair, amount, order_type, order_price: (
            submitted.append(order_price) or f"buy-{order_price}"
        )
        strategy.sell = lambda *args, **kwargs: self.fail("unexpected sell")

        strategy._place_pair_grid(pair, Decimal("80564"), Decimal("100"))

        self.assertEqual([Decimal("79000"), Decimal("80000")], submitted)
        status = strategy.order_build_status[pair]
        self.assertEqual("HEALTHY_DEFERRED", status["state"])
        self.assertEqual(1, len(status["maker_deferred_layers"]))
        self.assertEqual("80563.87", status["maker_deferred_layers"][0]["original_price"])
        self.assertEqual(2, status["actual_buy_layers"])

    def test_deferred_layer_retries_at_original_price_and_recovers_when_active(self):
        strategy = self.strategy()
        pair = "BTC-FDUSD"
        status = strategy.order_build_status[pair]
        status["refresh_generation"] = 3
        layer = strategy._defer_maker_layer(
            pair, "BUY", Decimal("80563.87"), Decimal("0.00013"),
            generation=3, reason="limit_maker_would_take",
        )
        strategy.connector.trading_rules = {
            pair: SimpleNamespace(
                min_notional_size=Decimal("10"),
                min_base_amount_increment=Decimal("0.00001"),
                min_order_size=Decimal("0.00001"),
            )
        }
        strategy.connector.quantize_order_amount = lambda _, amount: Decimal(amount)
        strategy.connector.quantize_order_price = lambda _, price: Decimal(price)
        strategy.connector.books[pair] = {
            PriceType.BestBid: Decimal("80560"),
            PriceType.BestAsk: Decimal("80570"),
            PriceType.MidPrice: Decimal("80565"),
        }
        submitted = []
        strategy.buy = lambda exchange, trading_pair, amount, order_type, order_price: (
            submitted.append((order_price, amount)) or "retry-original-layer"
        )
        strategy._set_current_timestamp(float(layer["next_retry_at"]))

        self.assertTrue(strategy._advance_maker_deferred_layers([]))
        self.assertEqual([(Decimal("80563.87"), Decimal("0.00013"))], submitted)
        self.assertEqual(
            "retry-original-layer",
            status["maker_deferred_layers"][0]["pending_order_id"],
        )

        strategy._set_current_timestamp(strategy.current_timestamp + 1)
        self.assertTrue(strategy._advance_maker_deferred_layers([
            Order("retry-original-layer", pair),
        ]))
        self.assertEqual([], status["maker_deferred_layers"])
        self.assertEqual("HEALTHY", status["state"])
        recovered = [
            row for row in strategy.runtime_events
            if row["event"] == "grid_maker_layer_recovered"
        ]
        self.assertEqual(1, len(recovered))
        self.assertLess(recovered[0]["duration_seconds"], 10)

    def test_deferred_layer_triggers_one_topology_refresh_after_thirty_seconds(self):
        strategy = self.strategy()
        pair = "BTC-FDUSD"
        status = strategy.order_build_status[pair]
        status["refresh_generation"] = 4
        layer = strategy._defer_maker_layer(
            pair, "BUY", Decimal("80563.87"), Decimal("0.00013"),
            generation=4, reason="limit_maker_would_take",
        )
        strategy._set_current_timestamp(
            float(layer["first_deferred_at"]) + 30.0
        )

        self.assertTrue(strategy._advance_maker_deferred_layers([]))
        self.assertEqual("REFRESH_REQUESTED", status["state"])
        self.assertEqual(1, status["maker_topology_refresh_count"])
        self.assertEqual([], status["maker_deferred_layers"])
        self.assertEqual(1, len([
            row for row in strategy.runtime_events
            if row["event"] == "grid_maker_topology_refreshed"
        ]))

    def test_incident_replay_four_async_rejections_keep_eight_sibling_orders(self):
        strategy = self.strategy()
        pair = "BTC-FDUSD"
        status = strategy.order_build_status[pair]
        status.update({
            "state": "HEALTHY", "expected_buy_layers": 9,
            "actual_buy_layers": 9, "refresh_generation": 8,
        })
        siblings = {f"btc-safe-{index}" for index in range(8)}
        rejected_id = "btc-cross-0"
        strategy.buy_order_ids.update(siblings | {rejected_id})
        strategy.ledgers[pair].open_order_ids.update(siblings | {rejected_id})
        strategy.ordinary_order_intents[rejected_id] = {
            "pair": pair, "side": "BUY", "original_price": "80563.87",
            "amount": "0.00013", "parameter_sha256": "test",
            "refresh_generation": 8, "first_deferred_at": None,
            "episode_id": None, "already_notified": False,
        }
        strategy.connector.trading_rules = {
            pair: SimpleNamespace(
                min_notional_size=Decimal("10"),
                min_base_amount_increment=Decimal("0.00001"),
                min_order_size=Decimal("0.00001"),
            )
        }
        strategy.connector.quantize_order_amount = lambda _, amount: Decimal(amount)
        strategy.connector.quantize_order_price = lambda _, price: Decimal(price)
        strategy.connector.books[pair] = {
            PriceType.BestBid: Decimal("80560"),
            PriceType.BestAsk: Decimal("80570"),
            PriceType.MidPrice: Decimal("80565"),
        }
        submitted_ids = iter(["btc-cross-1", "btc-cross-2", "btc-cross-3"])
        strategy.buy = lambda *args, **kwargs: next(submitted_ids)

        for attempt in range(4):
            strategy.did_fail_order(MarketOrderFailureEvent(
                timestamp=strategy.current_timestamp,
                order_id=rejected_id,
                order_type=OrderType.LIMIT_MAKER,
                error_message="Order would immediately match and take.",
                error_type="-2010",
            ))
            self.assertTrue(siblings.issubset(strategy.buy_order_ids))
            self.assertEqual(8, status["expected_buy_layers"])
            self.assertNotEqual("REFRESH_REQUESTED", status["state"])
            if attempt < 3:
                layer = status["maker_deferred_layers"][0]
                strategy._set_current_timestamp(float(layer["next_retry_at"]))
                strategy._advance_maker_deferred_layers([
                    Order(value, pair) for value in siblings
                ])
                rejected_id = str(status["maker_deferred_layers"][0]["pending_order_id"])

        self.assertEqual(1, len(status["maker_deferred_layers"]))
        self.assertEqual(1, len([
            row for row in strategy.runtime_events
            if row["event"] == "grid_maker_layer_deferred"
        ]))
        self.assertEqual(0, len([
            row for row in strategy.runtime_events
            if row["event"] == "grid_maker_topology_refreshed"
        ]))

    def test_missing_book_waits_and_retries_without_parameter_restriction(self):
        strategy = self.strategy()
        pair = "BTC-FDUSD"
        strategy.connector.get_price_by_type = lambda *_args: None

        remaining = strategy._place_pair_grid(
            pair, Decimal("71532"), Decimal("100"),
        )

        status = strategy.order_build_status[pair]
        self.assertEqual(Decimal("100"), remaining)
        self.assertEqual("MAKER_WAIT", status["state"])
        self.assertEqual("maker_book_unavailable", status["reason"])
        self.assertNotIn(pair, strategy.parameter_blocked_pairs)
        strategy._set_current_timestamp(float(status["maker_book_next_retry_at"]))
        self.assertTrue(strategy._advance_maker_deferred_layers([]))
        self.assertEqual(0.0, strategy.next_refresh)

    def test_risk_off_invalidates_all_deferred_layers_without_submitting(self):
        strategy = self.strategy()
        pair = "BTC-FDUSD"
        status = strategy.order_build_status[pair]
        status["refresh_generation"] = 5
        strategy._defer_maker_layer(
            pair, "SELL", Decimal("82000"), Decimal("0.00013"),
            generation=5, reason="limit_maker_would_take",
        )
        strategy.technical_buy_enabled_by_pair[pair] = False
        submitted = []
        strategy.sell = lambda *args, **kwargs: submitted.append(args)

        strategy._clear_ineligible_maker_deferred_layers()

        self.assertEqual([], status["maker_deferred_layers"])
        self.assertEqual([], submitted)

    def test_unexpected_gap_waits_fifteen_seconds_before_requesting_refresh(self):
        strategy = self.strategy()
        status = strategy.order_build_status["BTC-FDUSD"]
        status.update({"state": "HEALTHY", "expected_buy_layers": 2})
        prices = {"BTC-FDUSD": Decimal("71532"), "ETH-FDUSD": Decimal("2100")}
        for timestamp in (1000.0, 1005.0, 1014.9):
            strategy._set_current_timestamp(timestamp)
            strategy._check_order_liveness_and_rebuild(prices, [])
        self.assertEqual("HEALTHY", status["state"])
        self.assertFalse(strategy.runtime_events)
        strategy._set_current_timestamp(1015.0)
        strategy._check_order_liveness_and_rebuild(prices, [])
        self.assertEqual("REFRESH_REQUESTED", status["state"])
        self.assertEqual(1, len([
            event for event in strategy.runtime_events
            if event["event"] == "grid_order_set_missing"
        ]))

    def test_generation_rejects_duplicate_prices_and_sell_inventory_overflow(self):
        with self.assertRaisesRegex(ParameterBuildError, "duplicate normalized SELL"):
            LivePortfolioGrid._validate_order_generation(
                "ETH-FDUSD", [],
                [(Decimal("2100"), Decimal("0.01")),
                 (Decimal("2100"), Decimal("0.01"))],
                Decimal("0.02"),
            )
        with self.assertRaisesRegex(ParameterBuildError, "exceeds owned inventory"):
            LivePortfolioGrid._validate_order_generation(
                "ETH-FDUSD", [], [(Decimal("2100"), Decimal("0.021"))],
                Decimal("0.02"),
            )

    def test_risk_off_pair_does_not_trigger_zero_order_rebuild(self):
        strategy = self.strategy()
        strategy.order_build_status["BTC-FDUSD"].update({
            "state": "HEALTHY", "expected_buy_layers": 6,
            "expected_sell_layers": 0,
        })
        strategy.technical_gate_healthy_by_pair["BTC-FDUSD"] = False
        calls = []
        strategy._place_pair_grid = lambda *args: calls.append(args)
        strategy._check_order_liveness_and_rebuild(
            {"BTC-FDUSD": Decimal("71532"), "ETH-FDUSD": Decimal("2100")}, []
        )
        self.assertEqual([], calls)

    def test_market_fill_fee_conversion_failure_uses_taker_not_maker_rate(self):
        strategy = self.strategy()
        order_id = "market-reentry"
        ledger = strategy.ledgers["ETH-FDUSD"]
        ledger.open_order_ids.add(order_id)

        class MissingRateFee:
            @staticmethod
            def fee_amount_in_token(*_args, **_kwargs):
                raise ValueError("quote conversion unavailable")

        event = SimpleNamespace(
            trading_pair="ETH-FDUSD",
            order_id=order_id,
            price=Decimal("2000"),
            amount=Decimal("0.05"),
            order_type=SimpleNamespace(name="MARKET"),
            trade_type=SimpleNamespace(name="BUY"),
            trade_fee=MissingRateFee(),
        )

        strategy.did_fill_order(event)

        self.assertEqual(Decimal("0.1"), ledger.fees_quote)
        self.assertEqual("quote_fee_fallback_applied", strategy.runtime_events[-1]["event"])
        self.assertEqual("0.001", strategy.runtime_events[-1]["fee_rate"])

    def test_market_buy_fee_deducted_from_returns_owns_only_received_base(self):
        strategy = self.strategy()
        order_id = "market-reentry-base-fee"
        ledger = strategy.ledgers["ETH-FDUSD"]
        ledger.open_order_ids.add(order_id)
        initial_quote = ledger.quote
        initial_base = ledger.base
        initial_cost = ledger.base_cost_quote
        initial_fees = ledger.fees_quote

        event = SimpleNamespace(
            trading_pair="ETH-FDUSD",
            order_id=order_id,
            price=Decimal("2000"),
            amount=Decimal("0.05"),
            order_type=OrderType.MARKET,
            trade_type=TradeType.BUY,
            trade_fee=DeductedFromReturnsTradeFee(percent=Decimal("0.001")),
        )

        strategy.did_fill_order(event)

        self.assertEqual(initial_quote - Decimal("100"), ledger.quote)
        self.assertEqual(initial_base + Decimal("0.04995"), ledger.base)
        self.assertEqual(initial_cost + Decimal("100"), ledger.base_cost_quote)
        self.assertEqual(initial_fees + Decimal("0.1"), ledger.fees_quote)

    def test_shutdown_flag_blocks_new_orders_without_competing_cancellation(self):
        strategy = LivePortfolioGrid.__new__(LivePortfolioGrid)
        strategy._is_stop_triggered = True
        calls = []
        strategy.cancel_strategy_pair_orders = lambda: calls.append("cancel")
        strategy.on_tick()
        self.assertEqual([], calls)

    def test_btc_reentry_does_not_block_active_eth_grid(self):
        strategy = self.strategy()
        strategy.config.risk_auto_reentry_enabled = True
        strategy.config.side_budget_quote = Decimal("100")
        strategy.pair_recovery = {
            "BTC-FDUSD": normalize_state({
                **active_state(),
                "phase": REENTRY,
                "mechanism": "v22_weekly_buy_gate",
                "scope": "technical",
            }),
            "ETH-FDUSD": active_state(),
        }
        strategy.portfolio_recovery = active_state()
        strategy.reentry_order_ids = {}
        strategy.ledgers["BTC-FDUSD"].halted = True
        strategy.ledgers["ETH-FDUSD"].halted = False
        strategy.technical_buy_enabled_by_pair = {
            "BTC-FDUSD": False,
            "ETH-FDUSD": True,
        }
        strategy.grid_states = {
            "BTC-FDUSD": GridState(
                lower=Decimal("63000"), upper=Decimal("67000"),
                levels=[Decimal("63000"), Decimal("67000")],
            ),
            "ETH-FDUSD": GridState(
                lower=Decimal("1800"), upper=Decimal("2000"),
                levels=[Decimal("1800"), Decimal("2000")],
            ),
        }
        submitted = []
        strategy.buy = lambda exchange, pair, amount, order_type, price: (
            submitted.append(("BUY", pair)) or f"buy-{pair}"
        )
        strategy.sell = lambda exchange, pair, amount, order_type, price: (
            submitted.append(("SELL", pair)) or f"sell-{pair}"
        )

        blocks_all_grids = strategy._advance_risk_recovery(
            {"BTC-FDUSD": Decimal("65000"), "ETH-FDUSD": Decimal("1900")}, []
        )
        if not blocks_all_grids:
            strategy._place_grids(
                {"BTC-FDUSD": Decimal("65000"), "ETH-FDUSD": Decimal("1900")}
            )

        self.assertFalse(blocks_all_grids)
        self.assertEqual(REENTRY, strategy.pair_recovery["BTC-FDUSD"]["phase"])
        self.assertTrue(submitted)
        self.assertEqual({"ETH-FDUSD"}, {pair for _, pair in submitted})
        self.assertEqual(ACTIVE, strategy.pair_recovery["ETH-FDUSD"]["phase"])

    def test_completed_reentry_requests_only_its_pair_grid_immediately(self):
        strategy = self.strategy()
        strategy.config.risk_auto_reentry_enabled = True
        pair = "BTC-FDUSD"
        strategy.pair_recovery[pair] = normalize_state({
            **active_state(), "phase": REENTRY, "mechanism": "v22_weekly_buy_gate",
            "scope": "technical", "triggered_at": 900,
        })
        strategy.ledgers[pair].halted = True
        strategy._reenter_pair = lambda *_: True
        strategy._advance_risk_recovery(
            {pair: Decimal("80000"), "ETH-FDUSD": Decimal("2500")}, []
        )
        self.assertEqual(ACTIVE, strategy.pair_recovery[pair]["phase"])
        self.assertEqual("REFRESH_REQUESTED", strategy.order_build_status[pair]["state"])
        self.assertEqual("risk_reentry_complete", strategy.order_build_status[pair]["reason"])
        self.assertNotEqual("REFRESH_REQUESTED", strategy.order_build_status["ETH-FDUSD"]["state"])

    def test_legacy_completed_reentry_snapshot_rebuilds_without_buying_inventory(self):
        strategy = self.strategy()
        pair = "ETH-FDUSD"
        strategy.order_build_status[pair].update({
            "state": "EXPECTED_EMPTY", "reason": "v22_weekly_buy_gate:REENTRY",
        })
        strategy.buy = lambda *_: self.fail("reconciliation must not buy inventory")
        self.assertTrue(strategy._check_order_liveness_and_rebuild(
            {pair: Decimal("2500"), "BTC-FDUSD": Decimal("80000")}, []
        ))
        self.assertEqual("REFRESH_REQUESTED", strategy.order_build_status[pair]["state"])

    def test_legacy_empty_snapshot_does_not_rebuild_under_active_risk(self):
        strategy = self.strategy()
        pair = "ETH-FDUSD"
        strategy.order_build_status[pair].update({
            "state": "EXPECTED_EMPTY", "reason": "v22_weekly_buy_gate:REENTRY",
        })
        strategy.ledgers[pair].halted = True
        self.assertFalse(strategy._check_order_liveness_and_rebuild(
            {pair: Decimal("2500"), "BTC-FDUSD": Decimal("80000")}, []
        ))
        self.assertEqual("EXPECTED_EMPTY", strategy.order_build_status[pair]["state"])

    def test_portfolio_reentry_queues_both_pair_refreshes(self):
        strategy = self.strategy()
        strategy.config.risk_auto_reentry_enabled = True
        strategy.portfolio_recovery = normalize_state({
            **active_state(), "phase": REENTRY, "mechanism": "portfolio_drawdown_breaker",
            "scope": "portfolio", "triggered_at": 900,
        })
        strategy._reenter_pair = lambda *_: True
        strategy._advance_risk_recovery(
            {"BTC-FDUSD": Decimal("80000"), "ETH-FDUSD": Decimal("2500")}, []
        )
        self.assertEqual(ACTIVE, strategy.portfolio_recovery["phase"])
        self.assertTrue(all(s["state"] == "REFRESH_REQUESTED"
                            for s in strategy.order_build_status.values()))

    def test_synchronous_market_fill_before_order_registration_never_resubmits(self):
        strategy = self.strategy()
        pair = "ETH-FDUSD"
        strategy.config.side_budget_quote = Decimal("100")
        strategy.config.min_order_quote = Decimal("5")
        strategy.ledgers[pair].base = Decimal("0")
        strategy.ledgers[pair].base_cost_quote = Decimal("0")
        strategy.pair_recovery[pair] = normalize_state({
            **active_state(), "phase": REENTRY,
            "mechanism": "v22_weekly_buy_gate", "scope": "technical",
            "triggered_at": 900,
        })
        submitted = []

        def synchronous_buy(*_args):
            order_id = "sync-reentry"
            submitted.append(order_id)
            strategy.did_fill_order(SimpleNamespace(
                trading_pair=pair, order_id=order_id,
                exchange_trade_id="trade-sync", price=Decimal("2000"),
                amount=Decimal("0.05"), order_type=OrderType.MARKET,
                trade_type=TradeType.BUY,
                trade_fee=DeductedFromReturnsTradeFee(percent=Decimal("0.001")),
            ))
            strategy.did_complete_buy_order(BuyOrderCompletedEvent(
                1_000.0, order_id, "ETH", "FDUSD",
                Decimal("0.05"), Decimal("100"), OrderType.MARKET,
            ))
            return order_id

        strategy.buy = synchronous_buy
        self.assertFalse(strategy._reenter_pair(pair, Decimal("2000")))
        self.assertEqual(1, len(submitted))
        self.assertEqual(
            "TERMINAL_PENDING_RECONCILIATION",
            strategy.reentry_intents[pair]["state"],
        )
        # No database evidence is available yet.  The intent must stay closed
        # rather than treating an inactive order as permission to buy again.
        self.assertFalse(strategy._reenter_pair(pair, Decimal("2000")))
        self.assertEqual(1, len(submitted))
        self.assertEqual(Decimal("0.04995"), strategy.ledgers[pair].base)

    def test_market_submission_exception_is_unknown_and_never_blindly_retried(self):
        strategy = self.strategy()
        pair = "BTC-FDUSD"
        strategy.ledgers[pair].base = Decimal("0")
        strategy.ledgers[pair].base_cost_quote = Decimal("0")
        strategy.pair_recovery[pair] = normalize_state({
            **active_state(), "phase": REENTRY,
            "mechanism": "v22_weekly_buy_gate", "scope": "technical",
            "triggered_at": 900,
        })
        submissions = []

        def uncertain_buy(*_args):
            submissions.append("attempt")
            raise ConnectionError("response lost after submission boundary")

        strategy.buy = uncertain_buy
        with self.assertRaises(ConnectionError):
            strategy._reenter_pair(pair, Decimal("80000"))
        self.assertEqual("SUBMISSION_UNKNOWN", strategy.reentry_intents[pair]["state"])
        self.assertFalse(strategy._reenter_pair(pair, Decimal("80000")))
        self.assertEqual(["attempt"], submissions)

    def test_persisted_completed_reentry_is_reconciled_once_before_completion(self):
        strategy = self.strategy()
        pair = "BTC-FDUSD"
        price = Decimal("80000")
        strategy.config.side_budget_quote = Decimal("100")
        strategy.config.min_order_quote = Decimal("5")
        strategy.ledgers[pair].base = Decimal("0")
        strategy.ledgers[pair].base_cost_quote = Decimal("0")
        strategy.pair_recovery[pair] = normalize_state({
            **active_state(), "phase": REENTRY,
            "mechanism": "v22_weekly_buy_gate", "scope": "technical",
            "triggered_at": 900,
        })
        with tempfile.TemporaryDirectory() as directory:
            runtime_path = Path(directory) / "live_grid_runtime_state.json"
            strategy.config.runtime_state_file = str(runtime_path)
            runtime_path.write_text(json.dumps({
                "schema_version": 12,
                "trading_pairs": strategy.config.trading_pairs,
                "ledgers": {
                    key: {"base": str(value.base), "quote": str(value.quote)}
                    for key, value in strategy.ledgers.items()
                },
            }), encoding="utf-8")
            database = Path(directory) / "grid.sqlite"
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute(
                    'CREATE TABLE "Order" '
                    '(id TEXT, last_status TEXT, exchange_order_id TEXT, amount INTEGER)'
                )
                connection.execute(
                    "CREATE TABLE TradeFill "
                    "(order_id TEXT, price INTEGER, amount INTEGER, "
                    "trade_fee_in_quote INTEGER, trade_fee TEXT, "
                    "exchange_trade_id TEXT, timestamp INTEGER)"
                )
            submitted = []
            strategy.buy = lambda *_args: submitted.append("durable-reentry") or "durable-reentry"
            self.assertFalse(strategy._reenter_pair(pair, price))
            strategy._forget_order("durable-reentry")
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute(
                    'INSERT INTO "Order" VALUES(?,?,?,?)',
                    ("durable-reentry", "COMPLETED", "exchange-order", 1250),
                )
                connection.execute(
                    "INSERT INTO TradeFill VALUES(?,?,?,?,?,?,?)",
                    (
                        "durable-reentry", 80_000_000_000, 1_250,
                        100_000, json.dumps({"flat_fees": [
                            {"token": "BTC", "amount": "0.00000125"}
                        ]}), "exchange-trade", 1_000_000,
                    ),
                )
            self.assertTrue(strategy._reenter_pair(pair, price))
            self.assertEqual(["durable-reentry"], submitted)
            self.assertEqual(Decimal("0.00124875"), strategy.ledgers[pair].base)
            self.assertEqual(1, strategy.ledgers[pair].buys)
            # A further cycle observes a completed, sufficiently funded
            # inventory and cannot apply the same exchange trade twice.
            self.assertTrue(strategy._reenter_pair(pair, price))
            self.assertEqual(Decimal("0.00124875"), strategy.ledgers[pair].base)
            self.assertEqual(1, strategy.ledgers[pair].buys)

    def test_shutdown_pair_cancellation_is_rate_limited_but_retried(self):
        strategy = self.strategy()
        strategy.ledgers["ETH-FDUSD"].open_order_ids.add("old")
        strategy.connector.limit_orders = [Order("old", "ETH-FDUSD")]
        strategy._set_current_timestamp(1000)
        cancelled = []
        strategy.cancel = lambda exchange, pair, order_id: cancelled.append(order_id)

        self.assertEqual(1, strategy.cancel_strategy_pair_orders())
        self.assertEqual(1, strategy.cancel_strategy_pair_orders())
        self.assertEqual(["old"], cancelled)
        strategy._set_current_timestamp(1005)
        self.assertEqual(1, strategy.cancel_strategy_pair_orders())
        self.assertEqual(["old", "old"], cancelled)

    def test_shutdown_does_not_cancel_unproven_connector_order(self):
        strategy = self.strategy()
        strategy.connector.limit_orders = [Order("unknown", "ETH-FDUSD")]
        cancelled = []
        strategy.cancel = lambda *args: cancelled.append(args)
        strategy.cancel_strategy_pair_orders()
        self.assertFalse(cancelled)

    def test_sigterm_blocks_orders_and_schedules_only_one_graceful_shutdown(self):
        strategy = self.strategy()
        scheduled = []

        class Loop:
            @staticmethod
            def is_running():
                return True

            @staticmethod
            def create_task(coroutine):
                scheduled.append(coroutine)
                return "shutdown-task"

        strategy._termination_signal_received = None
        strategy._termination_loop = Loop()
        strategy._request_termination(signal.SIGTERM)
        strategy._request_termination(signal.SIGTERM)

        self.assertTrue(strategy._is_stop_triggered)
        self.assertEqual(signal.SIGTERM, strategy._termination_signal_received)
        self.assertEqual(1, len(scheduled))
        self.assertEqual("shutdown-task", strategy._termination_task)
        scheduled[0].close()

    def test_startup_reconciliation_cancels_restored_orders_before_new_grid(self):
        strategy = self.strategy()
        strategy.startup_reconcile_started_at = None
        strategy.startup_reconcile_quiet_cycles = 0
        strategy.startup_reconcile_cancel_attempts = {}
        strategy.startup_reconcile_complete = False
        strategy.ledgers["ETH-FDUSD"].open_order_ids.add("old-sell")
        restored = Order("old-sell", "ETH-FDUSD")
        strategy.connector.limit_orders = [restored]
        cancelled = []
        strategy.cancel = lambda exchange, pair, order_id: cancelled.append(order_id)

        self.assertTrue(strategy._startup_order_reconciliation([]))
        self.assertEqual(["old-sell"], cancelled)
        strategy.connector.limit_orders = []
        strategy._set_current_timestamp(1030)
        self.assertTrue(strategy._startup_order_reconciliation([]))
        strategy._set_current_timestamp(1031)
        self.assertTrue(strategy._startup_order_reconciliation([]))
        strategy._set_current_timestamp(1032)
        self.assertFalse(strategy._startup_order_reconciliation([]))
        self.assertTrue(strategy.startup_reconcile_complete)

    def test_confirmed_inactive_orders_are_pruned_before_new_generation(self):
        strategy = self.strategy()
        strategy.buy_order_ids = {"old-buy", "still-active"}
        strategy.sell_order_ids = {"old-sell"}
        strategy.ledgers["BTC-FDUSD"].open_order_ids.update(
            {"old-buy", "old-sell", "still-active"}
        )

        strategy._prune_inactive_order_ownership([Order("still-active")])

        self.assertEqual({"still-active"}, strategy.buy_order_ids)
        self.assertEqual(set(), strategy.sell_order_ids)
        self.assertEqual(
            {"still-active"}, strategy.ledgers["BTC-FDUSD"].open_order_ids,
        )

    def test_grid_orders_are_capped_by_exchange_available_balances(self):
        strategy = self.strategy()
        strategy.config.trading_pairs = ["ETH-FDUSD"]
        strategy.config.side_budget_quote = Decimal("100")
        strategy.ledgers = {"ETH-FDUSD": strategy.ledgers["ETH-FDUSD"]}
        strategy.grid_states = {"ETH-FDUSD": GridState(
            lower=Decimal("1900"), upper=Decimal("2100"),
            levels=[Decimal("1900"), Decimal("2100")],
        )}
        strategy.connector.books["ETH-FDUSD"] = {
            PriceType.BestBid: Decimal("1999"),
            PriceType.BestAsk: Decimal("2001"),
            PriceType.MidPrice: Decimal("2000"),
        }
        strategy.connector.available["FDUSD"] = Decimal("6")
        strategy.connector.available["ETH"] = Decimal("0.01")
        buys, sells = [], []
        strategy.buy = lambda exchange, pair, amount, order_type, price: (
            buys.append(amount * price) or "buy"
        )
        strategy.sell = lambda exchange, pair, amount, order_type, price: (
            sells.append(amount) or "sell"
        )

        strategy._place_grids({"ETH-FDUSD": Decimal("2000")})

        self.assertEqual([Decimal("6")], buys)
        self.assertEqual([Decimal("0.01")], sells)

    def test_notification_failure_does_not_interrupt_runtime_risk_event(self):
        strategy = self.strategy()
        strategy.logger = lambda: SimpleNamespace(error=lambda *args, **kwargs: None)
        strategy._append_notification_event = lambda *args, **kwargs: (_ for _ in ()).throw(
            OSError("notification volume is read-only")
        )

        strategy._record_runtime_event("risk_breaker_triggered", pair="BTC-FDUSD")

        self.assertEqual("risk_breaker_triggered", strategy.runtime_events[-1]["event"])

    def test_foreign_orders_do_not_block_or_get_cancelled(self):
        strategy = self.strategy()
        strategy.ledgers["BTC-FDUSD"].open_order_ids.add("owned")
        active = [Order("owned"), Order("foreign")]
        strategy.get_active_orders = lambda exchange: active
        cancelled = []
        strategy.cancel = lambda exchange, pair, order_id: cancelled.append(order_id)

        self.assertEqual(
            ["owned"],
            [order.client_order_id for order in strategy._owned_active_orders(active)],
        )
        strategy.cancel_owned_orders()
        self.assertEqual(["owned"], cancelled)

    def test_flatten_waits_for_grid_cancel_and_existing_flatten(self):
        strategy = self.strategy()
        ledger = strategy.ledgers["BTC-FDUSD"]
        ledger.open_order_ids.update({"grid", "flatten"})
        strategy.flatten_order_ids = {"BTC-FDUSD": "flatten"}

        grid, flatten = strategy._partition_flatten_orders(
            [Order("grid"), Order("flatten"), Order("foreign")]
        )
        self.assertEqual({"grid"}, grid)
        self.assertEqual({"flatten"}, flatten)
        self.assertEqual((set(), set()), strategy._partition_flatten_orders([]))

    def test_pair_exit_cancels_only_the_affected_pair_orders(self):
        strategy = self.strategy()
        strategy.pending_flatten = {"ETH-FDUSD"}
        strategy.portfolio_recovery = active_state()
        strategy.ledgers["BTC-FDUSD"].open_order_ids.add("btc-grid")
        strategy.ledgers["ETH-FDUSD"].open_order_ids.add("eth-grid")
        active = [Order("btc-grid", "BTC-FDUSD"), Order("eth-grid", "ETH-FDUSD")]
        strategy.get_active_orders = lambda exchange: active
        cancelled = []
        strategy.cancel = lambda exchange, pair, order_id: cancelled.append((pair, order_id))

        targets = strategy._flatten_target_pairs()
        grid, flatten = strategy._partition_flatten_orders(active, pairs=targets)
        strategy.cancel_owned_orders(pairs=targets)

        self.assertEqual({"ETH-FDUSD"}, targets)
        self.assertEqual({"eth-grid"}, grid)
        self.assertEqual(set(), flatten)
        self.assertEqual([("ETH-FDUSD", "eth-grid")], cancelled)

    def test_portfolio_exit_cancels_both_pair_order_sets(self):
        strategy = self.strategy()
        strategy.pending_flatten = {"ETH-FDUSD"}
        strategy.portfolio_recovery = trigger_state(
            mechanism="portfolio_drawdown_breaker", scope="portfolio", now=1000,
            trigger_value=Decimal("0.06"), signal_price={}, reason="portfolio drawdown",
        )
        for pair, order_id in (("BTC-FDUSD", "btc-grid"), ("ETH-FDUSD", "eth-grid")):
            strategy.ledgers[pair].open_order_ids.add(order_id)
        active = [Order("btc-grid", "BTC-FDUSD"), Order("eth-grid", "ETH-FDUSD")]
        strategy.get_active_orders = lambda exchange: active
        cancelled = []
        strategy.cancel = lambda exchange, pair, order_id: cancelled.append((pair, order_id))

        targets = strategy._flatten_target_pairs()
        strategy.cancel_owned_orders(pairs=targets)

        self.assertEqual(set(strategy.config.trading_pairs), targets)
        self.assertEqual(
            {("BTC-FDUSD", "btc-grid"), ("ETH-FDUSD", "eth-grid")},
            set(cancelled),
        )

    def test_breaker_exit_sells_all_managed_base_not_only_inventory_delta(self):
        strategy = self.strategy()
        pair = "BTC-FDUSD"
        strategy.config.trading_pairs = [pair]
        strategy.ledgers = {pair: strategy.ledgers[pair]}
        strategy.ledgers[pair].base += Decimal("0.0002")
        strategy.pending_flatten = {pair}
        strategy.pair_recovery = {pair: trigger_state(
            mechanism="strategy_loss_breaker", scope="strategy", now=1000,
            trigger_value=-6, signal_price=65000, reason="loss",
        )}
        strategy.portfolio_recovery = {"phase": "ACTIVE"}
        submitted = []
        strategy.sell = lambda exchange, trading_pair, amount, order_type: (
            submitted.append(amount) or "quote-only-exit"
        )
        strategy._restore_inventory({pair: Decimal("65000")})
        self.assertEqual([Decimal("0.0022")], submitted)
        self.assertEqual(EXITING, strategy.pair_recovery[pair]["phase"])

    def test_terminal_order_events_remove_owned_ids(self):
        strategy = self.strategy()
        strategy.ledgers["BTC-FDUSD"].open_order_ids.add("done")
        strategy.buy_order_ids.add("done")
        strategy._forget_order("done")
        self.assertNotIn("done", strategy.ledgers["BTC-FDUSD"].open_order_ids)
        self.assertNotIn("done", strategy.buy_order_ids)

    def test_grid_sell_price_respects_average_cost_floor(self):
        strategy = self.strategy()
        strategy.config.trading_pairs = ["BTC-FDUSD"]
        strategy.config.side_budget_quote = Decimal("100")
        strategy.config.take_profit = Decimal("0.006")
        strategy.config.min_order_quote = Decimal("5")
        strategy.config.move_threshold = Decimal("0.015")
        strategy.config.min_grid_move_seconds = 1800
        strategy.technical_buy_enabled_by_pair["BTC-FDUSD"] = False
        ledger = strategy.ledgers["BTC-FDUSD"]
        ledger.apply_fill("BUY", Decimal("40000"), Decimal("0.001"), Decimal("0"))
        strategy.ledgers = {"BTC-FDUSD": ledger}
        strategy.grid_states = {
            "BTC-FDUSD": GridState(
                lower=Decimal("39000"), upper=Decimal("41000"),
                levels=[Decimal("39000"), Decimal("41000")],
            )
        }
        strategy.connector.books["BTC-FDUSD"] = {
            PriceType.BestBid: Decimal("39999"),
            PriceType.BestAsk: Decimal("40001"),
            PriceType.MidPrice: Decimal("40000"),
        }
        strategy.buy = lambda *args, **kwargs: "buy"
        submitted = []
        strategy.sell = lambda exchange, pair, amount, order_type, price: (
            submitted.append((pair, amount, price)) or "sell"
        )

        strategy._place_grids({"BTC-FDUSD": Decimal("40000")})

        self.assertEqual(1, len(submitted))
        self.assertEqual(
            ledger.minimum_profitable_sell_price(Decimal("0.006")),
            submitted[0][2],
        )

    def test_grid_buy_budget_is_capped_at_ten_quote_above_baseline(self):
        strategy = self.strategy()
        strategy.config.trading_pairs = ["BTC-FDUSD"]
        strategy.config.side_budget_quote = Decimal("100")
        strategy.config.move_threshold = Decimal("0.015")
        strategy.config.min_grid_move_seconds = 1800
        strategy.ledgers = {"BTC-FDUSD": strategy.ledgers["BTC-FDUSD"]}
        strategy.grid_states = {"BTC-FDUSD": GridState(
            lower=Decimal("39000"), upper=Decimal("41000"),
            levels=[Decimal("39000"), Decimal("41000")],
        )}
        strategy.connector.books["BTC-FDUSD"] = {
            PriceType.BestBid: Decimal("39999"),
            PriceType.BestAsk: Decimal("40001"),
            PriceType.MidPrice: Decimal("40000"),
        }
        submitted = []
        strategy.buy = lambda exchange, pair, amount, order_type, price: (
            submitted.append(amount * price) or "buy"
        )
        strategy.sell = lambda *args, **kwargs: "sell"
        strategy._place_grids({"BTC-FDUSD": Decimal("40000")})
        self.assertEqual([Decimal("10")], submitted)

    def test_grid_inventory_cap_keeps_nearest_affordable_buy_level(self):
        strategy = self.strategy()
        strategy.config.trading_pairs = ["BTC-FDUSD"]
        strategy.config.side_budget_quote = Decimal("100")
        strategy.config.min_order_quote = Decimal("5.25")
        strategy.pair_parameters["BTC-FDUSD"]["minimum_order_quote"] = Decimal("5.25")
        strategy.ledgers = {"BTC-FDUSD": strategy.ledgers["BTC-FDUSD"]}
        strategy.grid_states = {"BTC-FDUSD": GridState(
            lower=Decimal("37000"), upper=Decimal("41000"),
            levels=[Decimal("37000"), Decimal("38000"), Decimal("39000"), Decimal("41000")],
        )}
        strategy.connector.books["BTC-FDUSD"] = {
            PriceType.BestBid: Decimal("39999"),
            PriceType.BestAsk: Decimal("40001"),
            PriceType.MidPrice: Decimal("40000"),
        }
        submitted = []
        strategy.buy = lambda exchange, pair, amount, order_type, price: (
            submitted.append((price, amount * price)) or "buy"
        )
        strategy.sell = lambda *args, **kwargs: "sell"

        strategy._place_grids({"BTC-FDUSD": Decimal("40000")})

        self.assertEqual([(Decimal("39000"), Decimal("10"))], submitted)

    def test_cost_floor_relaxes_to_break_even_after_24_hours(self):
        strategy = self.strategy()
        strategy.excess_inventory_started_at["BTC-FDUSD"] = (
            strategy.current_timestamp - 25 * 3600
        )
        self.assertEqual(Decimal("0"), strategy._inventory_profit_floor_rate("BTC-FDUSD"))

    def test_48_hour_exit_sells_only_inventory_above_baseline(self):
        strategy = self.strategy()
        pair = "BTC-FDUSD"
        ledger = strategy.ledgers[pair]
        extra = Decimal("0.0002")
        ledger.base += extra
        strategy.excess_inventory_started_at[pair] = strategy.current_timestamp - 48 * 3600
        submitted = []
        strategy.sell = lambda exchange, trading_pair, amount, order_type: (
            submitted.append((trading_pair, amount, order_type)) or "inventory-exit"
        )
        self.assertTrue(strategy._process_inventory_exit_policy(
            {"BTC-FDUSD": Decimal("60000"), "ETH-FDUSD": Decimal("3000")}, []
        ))
        self.assertEqual(extra, submitted[0][1])
        self.assertEqual("inventory-exit", strategy.inventory_exit_order_ids[pair])
        self.assertEqual(ledger.initial_base + extra, ledger.base)

    def test_lost_order_ids_real_database_cancel_delay_and_exchange_verification(self):
        """Replay the ETH incident with a real DB, two order views and delayed cancel."""
        with tempfile.TemporaryDirectory() as directory:
            strategy = self.strategy()
            root = Path(directory)
            strategy.config.runtime_state_file = str(root / "live_grid_runtime_state.json")
            database = root / "walk_forward_portfolio_grid_live_fdusd_400.sqlite"
            with closing(sqlite3.connect(database)) as conn, conn:
                conn.execute('CREATE TABLE "Order" (id TEXT PRIMARY KEY, config_file_path TEXT, '
                             'strategy TEXT, market TEXT, symbol TEXT, order_type TEXT, '
                             'last_status TEXT, exchange_order_id TEXT)')
                conn.execute('INSERT INTO "Order" VALUES (?,?,?,?,?,?,?,?)', (
                    "lost-eth", database.with_suffix('.yml').name,
                    "walk_forward_portfolio_grid_live", "binance", "ETH-FDUSD",
                    "LIMIT_MAKER", "SellOrderCreated", "16623107789",
                ))
                conn.execute('INSERT INTO "Order" VALUES (?,?,?,?,?,?,?,?)', (
                    "foreign", "foreign.yml", "foreign_strategy", "binance", "ETH-FDUSD",
                    "LIMIT_MAKER", "SellOrderCreated", "other",
                ))
            orphan = Order("lost-eth", "ETH-FDUSD")
            strategy.connector.limit_orders = [orphan]
            original_base = strategy.ledgers["ETH-FDUSD"].base
            strategy._reconcile_order_ownership([])
            self.assertIn("lost-eth", strategy.sell_order_ids)
            self.assertEqual(original_base, strategy.ledgers["ETH-FDUSD"].base)
            self.assertEqual(1, len(strategy.runtime_events))
            strategy._reconcile_order_ownership([])
            self.assertEqual(1, len(strategy.runtime_events))
            # A partial execution during cancellation is booked via the real
            # strategy event handler, not by tracking restoration.
            strategy.did_fill_order(SimpleNamespace(
                order_id="lost-eth", trading_pair="ETH-FDUSD", trade_type=TradeType.SELL,
                order_type=OrderType.LIMIT_MAKER, price=Decimal("2828.68"), amount=Decimal("0.003"),
                trade_fee=DeductedFromReturnsTradeFee(percent=Decimal("0")),
            ))
            self.assertEqual(original_base - Decimal("0.003"), strategy.ledgers["ETH-FDUSD"].base)
            strategy._prune_inactive_order_ownership([])
            self.assertIn("lost-eth", strategy.ledgers["ETH-FDUSD"].open_order_ids)
            cancelled, rebuilt = [], []
            strategy.cancel = lambda exchange, pair, oid: cancelled.append((pair, oid))
            def rebuild(pair, price, quote):
                strategy._require_exchange_pair_empty(pair)
                rebuilt.append(pair)
                strategy._mark_order_build_healthy(pair, expected_buy=0, expected_sell=1,
                                                  actual_buy=0, actual_sell=1)
                return quote
            strategy._place_pair_grid = rebuild
            strategy._request_pair_order_refresh("ETH-FDUSD", reason="lost_order_ids")
            prices = {"ETH-FDUSD": Decimal("2820"), "BTC-FDUSD": Decimal("70000")}
            for now in (1000, 1001, 1005):
                strategy._set_current_timestamp(now)
                strategy._advance_pair_order_refreshes(prices, [])
            self.assertEqual([("ETH-FDUSD", "lost-eth")] * 2, cancelled)
            self.assertFalse(rebuilt)
            # Connector cancellation alone is not enough: exchange still shows it.
            strategy.connector.limit_orders = []
            snapshot = root / "grid_exchange_order_snapshot.json"
            payload = {"schema": "grid-exchange-orders-v1", "account_fingerprint": "test",
                       "pairs": {"ETH-FDUSD": {"sampled_at": 1006, "orders": [{"clientOrderId": "lost-eth"}]}}}
            snapshot.write_text(json.dumps(payload), encoding="utf-8")
            strategy._set_current_timestamp(1006)
            strategy._advance_pair_order_refreshes(prices, [])
            self.assertFalse(rebuilt)
            # After confirmed terminal status + fill stream catch-up, build once.
            payload["pairs"]["ETH-FDUSD"].update(sampled_at=1011, orders=[])
            snapshot.write_text(json.dumps(payload), encoding="utf-8")
            strategy._set_current_timestamp(1011)
            strategy._request_pair_order_refresh("ETH-FDUSD", reason="retry")
            self.assertEqual(1005, strategy._order_status("ETH-FDUSD")["last_cancel_attempt_at"])
            strategy._advance_pair_order_refreshes(prices, [])
            self.assertEqual(["ETH-FDUSD"], rebuilt)
            strategy._advance_pair_order_refreshes(prices, [])
            self.assertEqual(1, len(rebuilt))
            strategy._reconcile_order_ownership([Order("foreign", "ETH-FDUSD")])
            self.assertNotIn("foreign", strategy._owned_order_ids())

    def test_dust_never_cancels_grid_or_floods_events_and_rechecks_filters(self):
        strategy = self.strategy()
        pair = "ETH-FDUSD"
        strategy.ledgers[pair].base += Decimal("0.00007630")
        strategy.excess_inventory_started_at[pair] = 1000 - 48 * 3600
        strategy.ledgers[pair].open_order_ids.add("ordinary")
        strategy.sell_order_ids.add("ordinary")
        strategy.pending_inventory_exit.add(pair)  # Migrate the old blocked state.
        strategy.connector.trading_rules = {pair: SimpleNamespace(
            min_base_amount_increment=Decimal("0.0001"), min_order_size=Decimal("0.0001"),
            min_notional_size=Decimal("5"),
        )}
        cancelled, sold = [], []
        strategy.cancel = lambda *args: cancelled.append(args)
        strategy.sell = lambda *args: sold.append(args) or "exit"
        for index in range(100):
            strategy._set_current_timestamp(1000 + index)
            self.assertFalse(strategy._process_inventory_exit_policy(
                {pair: Decimal("2800") + index}, [Order("ordinary", pair)],
            ))
        self.assertFalse(cancelled)
        self.assertFalse(sold)
        self.assertNotIn(pair, strategy.pending_inventory_exit)
        self.assertEqual(1, len(strategy.runtime_events))
        persisted = json.loads(json.dumps(strategy.inventory_exit_dust))
        strategy.inventory_exit_dust = persisted  # Restart retains classification.
        strategy._process_inventory_exit_policy({pair: Decimal("2900")}, [])
        self.assertEqual(1, len(strategy.runtime_events))
        strategy.ledgers[pair].base += Decimal("0.002")
        self.assertTrue(strategy._process_inventory_exit_policy(
            {pair: Decimal("2900")}, [Order("ordinary", pair)],
        ))
        self.assertEqual(1, len(cancelled))
        self.assertFalse(sold)
        strategy._process_inventory_exit_policy({pair: Decimal("2900")}, [])
        self.assertEqual(Decimal("0.0020"), sold[0][2])

    def test_timer_tick_cancels_pair_then_waits_for_post_cancel_exchange_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            strategy = self.strategy()
            root = Path(directory)
            pair = "ETH-FDUSD"
            strategy.config.trading_pairs = [pair]
            strategy.config.runtime_state_file = str(root / "state.json")
            strategy.config.trading_enabled = True
            strategy.config.bootstrap_from_quote = False
            strategy.config.inventory_exit_enabled = False
            strategy.config.order_refresh_time = 7200
            strategy.config.risk_state_persist_seconds = 5
            strategy.state_invalid_reason = None
            strategy.pending_parameters = None
            strategy.next_refresh = 0
            strategy._control_risk = lambda *args: None
            strategy.reference_price = lambda *args: Decimal("2800")
            for name in ("_poll_parameter_update", "_poll_technical_buy_gate", "_poll_macro_gate",
                         "_clear_ineligible_maker_deferred_layers", "_mark_expected_empty_for_active_gates",
                         "_persist"):
                setattr(strategy, name, lambda *args: None)
            for name in ("_advance_risk_recovery", "_startup_order_reconciliation",
                         "_advance_maker_deferred_layers", "_check_order_liveness_and_rebuild"):
                setattr(strategy, name, lambda *args: False)
            old = Order("old-eth", pair)
            strategy.connector.limit_orders = [old]
            strategy.get_active_orders = lambda *args: list(strategy.connector.limit_orders)
            strategy.sell_order_ids.add(old.client_order_id)
            strategy.ledgers[pair].open_order_ids.add(old.client_order_id)
            cancelled, builds = [], []
            strategy.cancel = lambda exchange, pair, oid: cancelled.append(oid)
            def build(pair, price, quote):
                strategy._require_exchange_pair_empty(pair)
                builds.append(pair)
                strategy._mark_order_build_healthy(pair, expected_buy=0, expected_sell=1,
                                                  actual_buy=0, actual_sell=1)
                return quote
            strategy._place_pair_grid = build
            target = root / "grid_exchange_order_snapshot.json"
            payload = {"schema": "grid-exchange-orders-v1", "account_fingerprint": "test",
                       "pairs": {pair: {"sampled_at": 999, "orders": []}}}
            target.write_text(json.dumps(payload), encoding="utf-8")
            strategy.on_tick()  # The real timer path, not a direct build call.
            self.assertEqual(["old-eth"], cancelled)
            self.assertEqual(8200, strategy.next_refresh)
            strategy.connector.limit_orders = []  # Cancel callback beats Guard's snapshot.
            for now in (1005, 1010, 1015):
                strategy._set_current_timestamp(now)
                strategy.on_tick()
            self.assertFalse(builds)
            self.assertFalse(strategy.parameter_blocked_pairs)
            self.assertFalse(strategy.runtime_events)
            payload["pairs"][pair]["sampled_at"] = 1016
            target.write_text(json.dumps(payload), encoding="utf-8")
            strategy._set_current_timestamp(1016)
            strategy.on_tick()
            self.assertEqual([pair], builds)
            self.assertFalse(strategy.portfolio_tripped)

    def test_scheduled_refresh_wait_preserves_parameters_then_builds_once(self):
        with tempfile.TemporaryDirectory() as directory:
            strategy = self.strategy()
            root = Path(directory)
            strategy.config.runtime_state_file = str(root / "live_grid_runtime_state.json")
            pair = "ETH-FDUSD"
            strategy.config.trading_pairs = [pair]
            original_grid = strategy._new_grid(pair, Decimal("2800"))
            strategy.grid_states[pair] = original_grid
            original_ledger = dict(vars(strategy.ledgers[pair]))
            strategy._order_status(pair)["last_cancel_attempt_at"] = 1000
            snapshot = root / "grid_exchange_order_snapshot.json"
            payload = {"schema": "grid-exchange-orders-v1", "account_fingerprint": "test",
                       "pairs": {pair: {"sampled_at": 999, "orders": []}}}
            snapshot.write_text(json.dumps(payload), encoding="utf-8")
            builds = []
            def build(pair, price, quote):
                strategy._require_exchange_pair_empty(pair)
                builds.append(pair)
                strategy._mark_order_build_healthy(pair, expected_buy=0, expected_sell=1,
                                                  actual_buy=0, actual_sell=1)
                return quote
            strategy._place_pair_grid = build
            prices = {pair: Decimal("2800")}
            strategy._place_grids(prices)
            for now in (1001, 1005, 1015):
                strategy._set_current_timestamp(now)
                strategy._advance_pair_order_refreshes(prices, [])
            self.assertFalse(builds)
            self.assertFalse(strategy.parameter_blocked_pairs)
            self.assertIs(original_grid, strategy.grid_states[pair])
            self.assertEqual(original_ledger, vars(strategy.ledgers[pair]))
            self.assertIsNone(strategy._order_status(pair)["first_failure_at"])
            self.assertFalse(strategy.runtime_events)
            payload["pairs"][pair].update(sampled_at=1016, orders=[])
            snapshot.write_text(json.dumps(payload), encoding="utf-8")
            strategy._set_current_timestamp(1016)
            strategy._advance_pair_order_refreshes(prices, [])
            strategy._advance_pair_order_refreshes(prices, [])
            self.assertEqual([pair], builds)
            self.assertEqual("HEALTHY", strategy._order_status(pair)["state"])
            self.assertEqual(original_ledger, vars(strategy.ledgers[pair]))

    def test_prolonged_exchange_wait_reports_execution_not_parameter_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            strategy = self.strategy()
            strategy.config.trading_pairs = ["ETH-FDUSD"]
            strategy.config.runtime_state_file = str(Path(directory) / "state.json")
            pair = "ETH-FDUSD"
            prices = {pair: Decimal("2800")}
            strategy._place_grids(prices)
            for now in (1010, 1030, 1035, 1050, 1090, 1150):
                strategy._set_current_timestamp(now)
                strategy._advance_pair_order_refreshes(prices, [])
            self.assertFalse(strategy.parameter_blocked_pairs)
            self.assertEqual("REBUILDING", strategy._order_status(pair)["state"])
            self.assertEqual(1000, strategy._order_status(pair)["refresh_requested_at"])
            self.assertEqual(1030, strategy._order_status(pair)["first_failure_at"])
            self.assertTrue(any(e["event"] == "grid_order_rebuild_failed" for e in strategy.runtime_events))
            self.assertFalse(any(e["event"].startswith("grid_parameter") for e in strategy.runtime_events))

    def test_execution_faults_never_emit_parameter_model_update_notifications(self):
        strategy = self.strategy()
        for event in ("grid_parameter_pair_restricted", "grid_parameter_pair_recovered"):
            LivePortfolioGrid._append_notification_event(strategy, event, "2026-10-02T00:00:00Z", {})

    def test_exchange_evidence_missing_stale_or_pre_cancel_cannot_build(self):
        with tempfile.TemporaryDirectory() as directory:
            strategy = self.strategy()
            root = Path(directory)
            strategy.config.runtime_state_file = str(root / "live_grid_runtime_state.json")
            pair = "ETH-FDUSD"
            with self.assertRaises(OrderReconciliationPending):
                strategy._require_exchange_pair_empty(pair)
            target = root / "grid_exchange_order_snapshot.json"
            payload = {"schema": "grid-exchange-orders-v1", "account_fingerprint": "test",
                       "pairs": {pair: {"sampled_at": 900, "orders": []}}}
            target.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ParameterBuildError):
                strategy._require_exchange_pair_empty(pair)
            payload["pairs"][pair]["sampled_at"] = 990
            strategy._order_status(pair)["last_cancel_attempt_at"] = 995
            target.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ParameterBuildError):
                strategy._require_exchange_pair_empty(pair)
            payload["pairs"][pair]["sampled_at"] = 1000
            target.write_text(json.dumps(payload), encoding="utf-8")
            strategy._require_exchange_pair_empty(pair)

    def test_startup_keeps_protective_and_unproven_orders_for_reconciliation(self):
        strategy = self.strategy()
        strategy.startup_reconcile_complete = False
        strategy.startup_reconcile_started_at = None
        strategy.startup_reconcile_quiet_cycles = 0
        strategy.startup_reconcile_cancel_attempts = {}
        strategy.inventory_exit_order_ids["ETH-FDUSD"] = "protective"
        strategy.ledgers["ETH-FDUSD"].open_order_ids.add("protective")
        strategy.connector.limit_orders = [Order("protective", "ETH-FDUSD"), Order("foreign", "ETH-FDUSD")]
        cancelled = []
        strategy.cancel = lambda *args: cancelled.append(args)
        self.assertTrue(strategy._startup_order_reconciliation([]))
        self.assertFalse(cancelled)
        self.assertFalse(strategy.startup_reconcile_complete)

    def test_technical_risk_off_cancels_buy_but_preserves_sell(self):
        strategy = self.strategy()
        strategy.ledgers["BTC-FDUSD"].open_order_ids.update({"buy", "sell"})
        strategy.buy_order_ids.add("buy")
        strategy.sell_order_ids.add("sell")
        active = [Order("buy"), Order("sell")]
        strategy.get_active_orders = lambda exchange: active
        cancelled = []
        strategy.cancel = lambda exchange, pair, order_id: cancelled.append(order_id)
        self.assertFalse(strategy.cancel_owned_buy_orders())
        self.assertEqual(["buy"], cancelled)

    def test_unknown_order_sides_cancel_all_and_report_rebuild_required(self):
        strategy = self.strategy()
        strategy.ledgers["BTC-FDUSD"].open_order_ids.update({"one", "two"})
        strategy.get_active_orders = lambda exchange: [Order("one"), Order("two")]
        cancelled = []
        strategy.cancel = lambda exchange, pair, order_id: cancelled.append(order_id)
        self.assertTrue(strategy.cancel_owned_buy_orders())
        self.assertEqual(["one", "two"], cancelled)

    def test_fomc_resume_forces_immediate_refresh(self):
        strategy = self.strategy()
        strategy.config.macro_gate_enabled = True
        strategy.config.macro_gate_poll_seconds = 5
        strategy.config.macro_gate_file = "unused"
        strategy.config.macro_gate_max_age_seconds = 150
        strategy.config.macro_fail_closed = True
        strategy.macro_paused = True
        with patch("walk_forward_portfolio_grid_live.load_runtime_macro_gate", return_value={
            "runtime_gate_healthy": True,
            "pause_new_orders": False,
            "active_lease_ids": [],
            "reason": "no_active_fomc_lease",
        }):
            strategy._poll_macro_gate()
        self.assertEqual(0.0, strategy.next_refresh)
        self.assertEqual(
            ["fomc_gate_resumed_immediate_refresh", "fomc_gate_transition"],
            [event["event"] for event in strategy.runtime_events[-2:]],
        )

    def test_unknown_sides_risk_off_forces_sell_only_refresh(self):
        strategy = self.strategy()
        strategy.config.technical_buy_gate_enabled = True
        strategy.config.technical_buy_gate_poll_seconds = 5
        strategy.config.technical_buy_gate_file = "unused"
        strategy.config.technical_buy_gate_max_age_seconds = 150
        strategy.config.technical_buy_fail_closed = True
        strategy.config.technical_model_sha256 = ""
        strategy.config.technical_feature_sha256 = ""
        strategy.cancel_owned_buy_orders = lambda pair=None: True
        with patch("walk_forward_portfolio_grid_live.load_runtime_xgboost_gate", return_value={
            "runtime_gate_healthy": True,
            "reason": "xgboost_gate_healthy",
            "pairs": {
                "BTC-FDUSD": {"buy_enabled": False, "reason": "channel_or_risk_off"},
                "ETH-FDUSD": {"buy_enabled": True, "reason": "all_channels_clear"},
            },
        }):
            strategy._poll_technical_buy_gate()
        self.assertEqual(0.0, strategy.next_refresh)
        self.assertFalse(strategy.technical_buy_enabled)
        self.assertEqual(
            "xgboost_risk_off_unknown_sides_sell_rebuild_scheduled",
            strategy.runtime_events[-1]["event"],
        )

    def test_transient_technical_failure_blocks_buys_without_immediate_latch(self):
        strategy = self.strategy()
        strategy.config.technical_buy_gate_enabled = True
        strategy.config.technical_buy_gate_poll_seconds = 5
        strategy.config.technical_buy_gate_file = "unused"
        strategy.config.technical_buy_gate_max_age_seconds = 150
        strategy.config.technical_buy_fail_closed = True
        strategy.config.technical_model_sha256 = ""
        strategy.config.technical_feature_sha256 = ""
        strategy.cancel_owned_buy_orders = lambda pair=None: False
        strategy._latch_integrity_failure = lambda reason: self.fail(reason)
        with patch("walk_forward_portfolio_grid_live.load_runtime_xgboost_gate", return_value={
            "runtime_gate_healthy": False,
            "reason": (
                "fail_closed:500 Server Error: Internal Server Error for url: "
                "https://api.binance.com/api/v3/time"
            ),
            "pairs": {},
        }):
            strategy._poll_technical_buy_gate()
        self.assertFalse(strategy.technical_buy_enabled)
        self.assertFalse(strategy.integrity_failure_grace["technical_contract"]["expired"])
        self.assertEqual(
            "technical_contract_transport_grace_started",
            strategy.runtime_events[-1]["event"],
        )

    def test_grid_handoff_keeps_orders_and_real_data_gap_repairs_only_btc(self):
        strategy = self.strategy()
        boundary = int(datetime.fromisoformat("2026-11-23T01:00:00+00:00").timestamp())
        release = "a" * 64
        native = {"buy_enabled": True, "reason": "long_risk_gate_clear"}
        v22 = {"runtime_gate_healthy": True, "execution_authorized": True,
               "pairs": {pair: native for pair in strategy.config.trading_pairs}}
        strategy.config.technical_buy_gate_enabled = True
        strategy.config.technical_buy_gate_poll_seconds = 5
        strategy.config.technical_buy_gate_max_age_seconds = 150
        strategy.config.technical_buy_fail_closed = True
        strategy.config.technical_model_sha256 = ""
        strategy.config.technical_feature_sha256 = ""
        strategy._append_notification_event = LivePortfolioGrid._append_notification_event.__get__(strategy)
        btc, eth = strategy.config.trading_pairs
        active = [Order(name, btc) for name in ("btc_bid", "btc_ask", "unknown", "protective", "foreign")]
        active.append(Order("eth_bid", eth))
        strategy.ledgers[btc].open_order_ids.update({"btc_bid", "btc_ask", "unknown", "protective"})
        strategy.ledgers[eth].open_order_ids.add("eth_bid")
        strategy.buy_order_ids.update({"btc_bid", "eth_bid"})
        strategy.sell_order_ids.add("btc_ask")
        strategy.inventory_exit_order_ids[btc] = "protective"
        strategy.get_active_orders = lambda exchange: active
        cancelled = []
        strategy.cancel = lambda exchange, pair, order_id: cancelled.append((pair, order_id))
        notices = []
        strategy.notify = notices.append
        timer = boundary + 3*HOUR
        strategy.next_refresh = timer

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            strategy.config.technical_buy_gate_file = str(root / "xgboost_risk_gate.json")
            strategy.config.runtime_state_file = str(root / "runtime.json")
            controls = root / "btc_v23"
            controls.mkdir()
            (controls / "activation.json").write_text(json.dumps({
                "schema": SCHEMA, "enabled": True, "release_sha256": release, "action": "liquidate_owned",
            }), encoding="utf-8")
            signal = controls / "signal.json"
            packet = {
                "schema": SCHEMA, "release_sha256": release, "source_pair": "BTC-FDUSD", "healthy": True,
                "signal_ts": boundary - HOUR, "effective_ts": boundary - HOUR + DELAY,
                "generated_at": boundary + DELAY - 6,
                "risk_off": {"grid": False, "dca": False}, "episode_start": {"grid": None, "dca": None},
            }
            staged = dict(packet, signal_ts=boundary, effective_ts=boundary + DELAY, prepared_at=boundary + 5)
            del staged["generated_at"]
            signal.write_text(json.dumps(dict(packet, next_signal=staged)), encoding="utf-8")

            def current_v23(*args):
                return read_v23_buy_gate(*args, now=strategy.current_timestamp)

            with (patch("walk_forward_portfolio_grid_live.load_runtime_xgboost_gate", return_value=v22),
                  patch("walk_forward_portfolio_grid_live.read_v23_buy_gate", side_effect=current_v23)):
                strategy._set_current_timestamp(boundary + DELAY - 6)
                strategy._poll_technical_buy_gate()
                notices.clear()
                strategy._set_current_timestamp(boundary + DELAY)
                strategy._poll_technical_buy_gate()
                strategy._set_current_timestamp(boundary + DELAY + 5)
                strategy._poll_technical_buy_gate()
                self.assertEqual([], cancelled)
                self.assertEqual([], notices)
                self.assertEqual(timer, strategy.next_refresh)
                self.assertTrue(all(strategy.technical_buy_enabled_by_pair.values()))
                self.assertTrue(all(strategy._order_status(p)["refresh_generation"] == 0 for p in (btc, eth)))
                self.assertFalse((root / "telegram_events.jsonl").exists())

                # The following closing hour was not prepared in time.
                boundary += HOUR
                packet.update(signal_ts=boundary-HOUR, effective_ts=boundary-HOUR+DELAY,
                              generated_at=boundary+DELAY-1)
                signal.write_text(json.dumps(packet), encoding="utf-8")
                strategy._set_current_timestamp(boundary + DELAY)
                strategy._poll_technical_buy_gate()
                self.assertFalse(strategy.technical_buy_enabled_by_pair["BTC-FDUSD"])
                self.assertEqual([], list(strategy.pending_flatten))
                self.assertEqual("v23_signal_unavailable", strategy.technical_reason_by_pair["BTC-FDUSD"])
                self.assertCountEqual([(btc, "btc_bid"), (btc, "unknown")], cancelled)
                self.assertTrue(strategy.technical_buy_enabled_by_pair[eth])
                self.assertEqual(timer, strategy.next_refresh)

                packet.update(signal_ts=boundary, effective_ts=boundary + DELAY, generated_at=boundary + DELAY + 7)
                signal.write_text(json.dumps(packet), encoding="utf-8")
                strategy._set_current_timestamp(boundary + DELAY + 7)
                strategy._poll_technical_buy_gate()

            self.assertFalse((root / "telegram_events.jsonl").exists())
            self.assertEqual("REFRESH_REQUESTED", strategy._order_status(btc)["state"])
            self.assertEqual(boundary + DELAY, strategy._order_status(btc)["last_cancel_attempt_at"])
            prices = {btc: Decimal("65000"), eth: Decimal("3000")}
            self.assertFalse(strategy._advance_pair_order_refreshes(prices, active))
            self.assertCountEqual([(btc, "btc_bid"), (btc, "unknown")], cancelled)
            active[:] = [order for order in active if order.client_order_id not in {"protective", "btc_bid", "unknown"}]
            self.assertTrue(strategy._advance_pair_order_refreshes(prices, active))
            self.assertEqual((btc, "btc_ask"), cancelled[-1])
            self.assertNotIn((eth, "eth_bid"), cancelled)
            active[:] = [order for order in active if order.client_order_id != "btc_ask"]
            self.assertTrue(strategy._advance_pair_order_refreshes(prices, active))
            self.assertEqual("REBUILDING", strategy._order_status(btc)["state"])
        self.assertTrue(strategy.technical_buy_enabled_by_pair["BTC-FDUSD"])
        self.assertEqual(ACTIVE, strategy.pair_recovery["BTC-FDUSD"]["phase"])
        self.assertEqual(0, strategy._order_status(eth)["refresh_generation"])
        self.assertEqual(timer, strategy.next_refresh)
        self.assertEqual([], notices)

    def test_model_exits_keep_their_real_identity_and_reentry_guards(self):
        for mechanism in ("btc_v23_owned_exit", "v22_weekly_buy_gate"):
            with self.subTest(mechanism=mechanism), tempfile.TemporaryDirectory() as directory:
                strategy = self.strategy()
                btc, eth = strategy.config.trading_pairs
                native_off = mechanism == "v22_weekly_buy_gate"
                native = {"runtime_gate_healthy": True, "execution_authorized": True,
                          "execution_policy_version": "v22-risk-off-forced-exit-v2",
                          "pairs": {btc: {"buy_enabled": not native_off, "force_exit": native_off},
                                    eth: {"buy_enabled": True, "force_exit": False}}}
                v23 = {"enabled": True, "healthy": not native_off, "buy_enabled": False,
                       "force_exit": not native_off, "reason": "v23_signal_unavailable" if native_off else "v23_btc_owned_exit",
                       "event_id": "v23-grid-episode"}
                strategy.config.technical_buy_gate_enabled = True
                strategy.config.technical_buy_gate_poll_seconds = 5
                strategy.config.technical_buy_gate_file = "unused"
                strategy.config.technical_buy_gate_max_age_seconds = 150
                strategy.config.technical_buy_fail_closed = True
                strategy.config.technical_model_sha256 = strategy.config.technical_feature_sha256 = ""
                strategy.config.risk_auto_reentry_enabled = True
                strategy.config.runtime_state_file = str(Path(directory) / "runtime.json")
                strategy._append_notification_event = LivePortfolioGrid._append_notification_event.__get__(strategy)
                strategy._persist_risk_checkpoint = lambda: None
                strategy.get_active_orders = lambda exchange: []
                cancellations = []
                strategy.cancel_owned_orders = lambda **kwargs: cancellations.append(kwargs.get("pairs"))
                reentries = []
                strategy._reenter_pair = lambda pair, price: reentries.append(pair) or True
                prices = {btc: Decimal("65000"), eth: Decimal("3000")}
                with (
                    patch("walk_forward_portfolio_grid_live.load_runtime_xgboost_gate", return_value=native),
                    patch("walk_forward_portfolio_grid_live.read_v23_buy_gate",
                          side_effect=lambda _, __, pair: dict(v23) if pair == btc else {"enabled": False}),
                ):
                    strategy._poll_technical_buy_gate()
                    self.assertEqual(mechanism, strategy.pair_recovery[btc]["mechanism"])
                    self.assertEqual(EXITING, strategy.pair_recovery[btc]["phase"])
                    self.assertEqual({btc}, strategy.pending_flatten)
                    self.assertEqual([None] if native_off else [{btc}], cancellations)
                    self.assertEqual(ACTIVE, strategy.pair_recovery[eth]["phase"])

                    strategy._set_current_timestamp(1005)
                    strategy._poll_technical_buy_gate()
                    self.assertEqual(1, len(cancellations))
                    strategy.pair_recovery[btc] = mark_exit_complete(
                        strategy.pair_recovery[btc], now=1005, remaining_base={btc: "0"}, execution={},
                    )
                    strategy.pending_flatten.clear()
                    for _ in range(3):
                        strategy._advance_risk_recovery(prices, [])
                    self.assertFalse(reentries)
                    native["pairs"][btc].update(buy_enabled=True, force_exit=False)
                    v23.update(healthy=True, buy_enabled=True, force_exit=False, reason="v23_btc_buy_open")
                    strategy._set_current_timestamp(1010)
                    strategy._poll_technical_buy_gate()
                    self.assertFalse(reentries)
                    self.assertEqual(0 if native_off else 9999, strategy.next_refresh)
                    strategy._advance_risk_recovery(prices, [])
                    strategy._advance_risk_recovery(prices, [])
                self.assertEqual([btc], reentries)
                self.assertEqual(ACTIVE, strategy.pair_recovery[btc]["phase"])
                self.assertEqual(0, strategy._order_status(eth)["refresh_generation"])
                records = [json.loads(line) for line in (Path(directory) / "telegram_events.jsonl").read_text(
                    encoding="utf-8").splitlines()]
                self.assertTrue(all(row["mechanism"] == mechanism for row in records))
                self.assertEqual(1, sum(row["transition"] == "EXITING" for row in records))
                self.assertEqual(1, sum(row["action"] == "risk_reentry_complete" for row in records))
                self.assertEqual(int(native_off), sum(row["action"] == "xgboost_buy_gate_recovered_immediate_refresh"
                                                     for row in records))

    def test_v23_fault_does_not_rebuild_sell_only_grid_when_no_bid_was_interrupted(self):
        strategy = self.strategy()
        btc, eth = strategy.config.trading_pairs
        strategy.config.technical_buy_gate_enabled = True
        strategy.config.technical_buy_gate_poll_seconds = 5
        strategy.config.technical_buy_gate_file = "unused"
        strategy.config.technical_buy_gate_max_age_seconds = 150
        strategy.config.technical_buy_fail_closed = True
        strategy.config.technical_model_sha256 = strategy.config.technical_feature_sha256 = ""
        strategy.ledgers[btc].open_order_ids.add("offer")
        strategy.sell_order_ids.add("offer")
        strategy.get_active_orders = lambda exchange: [Order("offer", btc)]
        strategy.cancel = lambda *args: self.fail(f"unexpected cancel {args}")
        native = {"runtime_gate_healthy": True, "pairs": {p: {"buy_enabled": True} for p in (btc, eth)}}
        v23 = {"enabled": True, "healthy": False, "buy_enabled": False, "reason": "v23_signal_unavailable"}
        with (
            patch("walk_forward_portfolio_grid_live.load_runtime_xgboost_gate", return_value=native),
            patch("walk_forward_portfolio_grid_live.read_v23_buy_gate",
                  side_effect=lambda _, __, pair: dict(v23) if pair == btc else {"enabled": False}),
        ):
            strategy._poll_technical_buy_gate()
            self.assertFalse(strategy.technical_buy_enabled_by_pair[btc])
            v23.update(healthy=True, buy_enabled=True, reason="v23_btc_buy_open")
            strategy._set_current_timestamp(1005)
            strategy._poll_technical_buy_gate()
        self.assertTrue(all(strategy.technical_buy_enabled_by_pair.values()))
        self.assertEqual(9999, strategy.next_refresh)
        self.assertTrue(all(strategy._order_status(p)["refresh_generation"] == 0 for p in (btc, eth)))
        self.assertFalse(strategy.runtime_events)

    def test_deterministic_technical_failure_still_latches_immediately(self):
        strategy = self.strategy()
        strategy.config.technical_buy_gate_enabled = True
        strategy.config.technical_buy_gate_poll_seconds = 5
        strategy.config.technical_buy_gate_file = "unused"
        strategy.config.technical_buy_gate_max_age_seconds = 150
        strategy.config.technical_buy_fail_closed = True
        strategy.config.technical_model_sha256 = ""
        strategy.config.technical_feature_sha256 = ""
        strategy.cancel_owned_buy_orders = lambda pair=None: False
        latched = []
        strategy._latch_integrity_failure = latched.append
        with patch("walk_forward_portfolio_grid_live.load_runtime_xgboost_gate", return_value={
            "runtime_gate_healthy": False,
            "reason": "fail_closed:model hash mismatch",
            "pairs": {},
        }):
            strategy._poll_technical_buy_gate()
        self.assertEqual(1, len(latched))
        self.assertIn("model hash mismatch", latched[0])

    def test_continuous_cycle_failure_trips_after_sixty_seconds(self):
        strategy = self.strategy()
        self.assertFalse(strategy._cycle_failure_requires_trip(100.0))
        self.assertFalse(strategy._cycle_failure_requires_trip(159.9))
        self.assertTrue(strategy._cycle_failure_requires_trip(160.0))

    def test_unknown_sides_cold_start_risk_off_also_forces_refresh(self):
        strategy = self.strategy()
        strategy.config.technical_buy_gate_enabled = True
        strategy.config.technical_buy_gate_poll_seconds = 5
        strategy.config.technical_buy_gate_file = "unused"
        strategy.config.technical_buy_gate_max_age_seconds = 150
        strategy.config.technical_buy_fail_closed = True
        strategy.config.technical_model_sha256 = ""
        strategy.config.technical_feature_sha256 = ""
        strategy.technical_buy_enabled = False
        strategy.cancel_owned_buy_orders = lambda pair=None: True
        with patch("walk_forward_portfolio_grid_live.load_runtime_xgboost_gate", return_value={
            "runtime_gate_healthy": True,
            "reason": "xgboost_gate_healthy",
            "pairs": {
                "BTC-FDUSD": {"buy_enabled": False, "reason": "channel_or_risk_off"},
                "ETH-FDUSD": {"buy_enabled": False, "reason": "channel_or_risk_off"},
            },
        }):
            strategy._poll_technical_buy_gate()
        self.assertEqual(0.0, strategy.next_refresh)

    def test_fixed_pair_loss_trips_even_before_drawdown_threshold(self):
        strategy = self.strategy()
        ledger = strategy.ledgers["BTC-FDUSD"]
        ledger.quote = Decimal("193.5")
        ledger.base = Decimal("0")
        ledger.initial_base = Decimal("0")
        ledger.peak_equity = Decimal("193.5")
        strategy._control_risk({
            "BTC-FDUSD": Decimal("65000"),
            "ETH-FDUSD": Decimal("3500"),
        })
        self.assertTrue(ledger.halted)
        self.assertIn("BTC-FDUSD", strategy.pending_flatten)

    def test_fixed_portfolio_loss_trips_all_pairs(self):
        strategy = self.strategy()
        for ledger in strategy.ledgers.values():
            ledger.quote = Decimal("187")
            ledger.base = Decimal("0")
            ledger.initial_base = Decimal("0")
            ledger.peak_equity = Decimal("200")
        strategy._control_risk({
            "BTC-FDUSD": Decimal("65000"),
            "ETH-FDUSD": Decimal("3500"),
        })
        self.assertTrue(strategy.portfolio_tripped)
        self.assertEqual(set(strategy.config.trading_pairs), strategy.pending_flatten)

    def test_fdusd_mechanisms_1_to_3_do_not_enable_portfolio_breaker(self):
        strategy = self.strategy()
        strategy.config.portfolio_breakers_enabled = False
        for ledger in strategy.ledgers.values():
            ledger.quote = Decimal("187")
            ledger.base = Decimal("0")
            ledger.initial_base = Decimal("0")
            ledger.peak_equity = Decimal("200")
        strategy._control_risk({
            "BTC-FDUSD": Decimal("65000"),
            "ETH-FDUSD": Decimal("3500"),
        })
        self.assertFalse(strategy.portfolio_tripped)
        # Pair-local breakers still act independently.
        self.assertEqual(set(strategy.config.trading_pairs), strategy.pending_flatten)

    def test_inventory_cap_is_absent_when_inventory_exit_mechanism_is_disabled(self):
        strategy = self.strategy()
        strategy.config.trading_pairs = ["BTC-FDUSD"]
        strategy.config.side_budget_quote = Decimal("100")
        strategy.config.move_threshold = Decimal("0.015")
        strategy.config.min_grid_move_seconds = 1800
        strategy.config.inventory_exit_enabled = False
        strategy.ledgers = {"BTC-FDUSD": strategy.ledgers["BTC-FDUSD"]}
        strategy.grid_states = {"BTC-FDUSD": GridState(
            lower=Decimal("39000"), upper=Decimal("41000"),
            levels=[Decimal("39000"), Decimal("41000")],
        )}
        strategy.connector.books["BTC-FDUSD"] = {
            PriceType.BestBid: Decimal("39999"),
            PriceType.BestAsk: Decimal("40001"),
            PriceType.MidPrice: Decimal("40000"),
        }
        submitted = []
        strategy.buy = lambda exchange, pair, amount, order_type, price: (
            submitted.append(amount * price) or "buy"
        )
        strategy.sell = lambda *args, **kwargs: "sell"
        strategy._place_grids({"BTC-FDUSD": Decimal("40000")})
        self.assertEqual([Decimal("100")], submitted)


if __name__ == "__main__":
    unittest.main()
