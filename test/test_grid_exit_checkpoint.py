"""Real checkpoint/SQLite regressions for native Grid protective exits."""
from copy import deepcopy
from contextlib import closing
from dataclasses import asdict
from decimal import Decimal
import json
import hashlib
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hummingbot.core.data_type.common import OrderType, TradeType
from test import test_grid_live_runtime_risk as fixtures
from scripts.risk_recovery import ACTIVE, COOLDOWN, EXITING, LATCHED, REENTRY, trigger_state


class GridExitCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "live_grid_runtime_state.json"
        self.database = self.root / "walk_forward_portfolio_grid_live_fdusd_400.sqlite"
        self.strategy = self.make_strategy()
        self.prices = {"BTC-FDUSD": Decimal("70000"), "ETH-FDUSD": Decimal("2000")}
        self.submitted = []
        self.strategy.sell = self.sell
        self.seed()

    def make_strategy(self):
        strategy = fixtures.GridLiveRuntimeRiskTest().strategy()
        strategy.config.runtime_state_file = str(self.path)
        strategy.config.reserved_base_by_pair = {pair: row.initial_base for pair, row in strategy.ledgers.items()}
        strategy.config.grid_range = Decimal(".06")
        strategy.config.grid_levels = 10
        strategy.config.technical_buy_gate_enabled = True
        strategy.config.macro_gate_enabled = True
        strategy.config.continuous_risk_mode = "off"
        strategy.state_invalid_reason = None
        strategy.get_active_orders = lambda *args: []
        return strategy

    def seed(self):
        s = self.strategy
        state = {"schema_version": 13, "trading_pairs": list(s.config.trading_pairs),
                 "ledgers": {pair: {**{key: str(value) if isinstance(value, Decimal) else value
                                       for key, value in asdict(row).items() if key != "open_order_ids"},
                                     "open_order_ids": sorted(row.open_order_ids)} for pair, row in s.ledgers.items()},
                 "portfolio_recovery": deepcopy(s.portfolio_recovery), "pair_recovery": deepcopy(s.pair_recovery),
                 "pending_flatten": sorted(s.pending_flatten), "flatten_order_ids": dict(s.flatten_order_ids),
                 "reentry_order_ids": {}, "reentry_intents": {}, "buy_order_ids": [], "sell_order_ids": [],
                 "portfolio_tripped": s.portfolio_tripped, "peak_equity": str(s.peak_equity),
                 "active_pair_parameters": {p: {k: str(v) if isinstance(v, Decimal) else v for k, v in row.items()}
                                            for p, row in s.pair_parameters.items()}, "runtime_events": []}
        self.path.write_text(json.dumps(state), encoding="utf-8")

    def exit(self, *, portfolio=False):
        s = self.strategy
        pairs = s.config.trading_pairs if portfolio else ["BTC-FDUSD"]
        recovery = trigger_state(mechanism="portfolio_drawdown_breaker" if portfolio else "strategy_loss_breaker",
                                 scope="portfolio" if portfolio else "strategy", now=990,
                                 trigger_value=".06", signal_price="70000", reason="test risk")
        if portfolio:
            s.portfolio_recovery = recovery
            s.portfolio_tripped = True
        else:
            s.pair_recovery[pairs[0]] = recovery
        s.pending_flatten = set(pairs)
        for pair in pairs:
            s.ledgers[pair].halted = True
        self.seed()

    def sell(self, exchange, pair, amount, kind):
        saved = json.loads(self.path.read_text())
        self.assertEqual("SUBMITTING", saved["flatten_intents"][pair]["state"])
        self.assertEqual(str(amount), saved["flatten_intents"][pair]["requested_amount"])
        self.submitted.append((pair, amount))
        return "native-" + pair

    def event(self, quantity=".001", trade_id="trade-1", fee=".01"):
        return SimpleNamespace(trading_pair="BTC-FDUSD", order_id="native-BTC-FDUSD", exchange_trade_id=trade_id,
                               amount=Decimal(quantity), price=Decimal("70000"), trade_type=TradeType.SELL,
                               order_type=OrderType.MARKET,
                               trade_fee=SimpleNamespace(fee_amount_in_token=lambda *args: Decimal(fee),
                                                         flat_fees=[], percent=Decimal("0")))

    def db_order(self, *, state="SellOrderCreated", fills=()):
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS "Order" (id TEXT,symbol TEXT,market TEXT,strategy TEXT,'
                       'config_file_path TEXT,order_type TEXT,amount INTEGER,last_status TEXT,exchange_order_id TEXT,last_update_timestamp INTEGER)')
            db.execute('CREATE TABLE IF NOT EXISTS TradeFill (order_id TEXT,symbol TEXT,market TEXT,strategy TEXT,'
                       'config_file_path TEXT,trade_type TEXT,price INTEGER,amount INTEGER,trade_fee TEXT,'
                       'exchange_trade_id TEXT,timestamp INTEGER,order_type TEXT,trade_fee_in_quote INTEGER)')
            db.execute('DELETE FROM "Order"')
            db.execute('DELETE FROM TradeFill')
            db.execute('INSERT INTO "Order" VALUES(?,?,?,?,?,?,?,?,?,?)',
                       ("native-BTC-FDUSD", "BTC-FDUSD", "binance", "walk_forward_portfolio_grid_live",
                        self.database.with_suffix(".yml").name, "MARKET", 2000, state, "123", 1000000))
            for trade_id, quantity in fills:
                db.execute('INSERT INTO TradeFill VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                           ("native-BTC-FDUSD", "BTC-FDUSD", "binance", "walk_forward_portfolio_grid_live",
                            self.database.with_suffix(".yml").name, "SELL", 70000000000,
                            int(Decimal(quantity) * 1000000), json.dumps({"percent": "0", "flat_fees": [{"token": "FDUSD", "amount": ".01"}]}),
                            trade_id, 1000000, "MARKET", 10000))

    def restart(self):
        self.strategy = self.make_strategy()
        self.strategy._restore_state()
        self.assertIsNone(self.strategy.state_invalid_reason)
        self.strategy.sell = lambda *args: self.fail("restart must reconcile the original order, never resell")

    def test_portfolio_two_dust_pairs_commits_once_before_notification(self):
        self.exit(portfolio=True)
        s = self.strategy
        for row in s.ledgers.values():
            row.base = Decimal("0")
        seen = []
        def notified(name, stamp, details):
            saved = json.loads(self.path.read_text())
            self.assertEqual(COOLDOWN, saved["portfolio_recovery"]["phase"])
            self.assertEqual([], saved["pending_flatten"])
            seen.append(name)
        s._append_notification_event = notified
        s._restore_inventory(self.prices)
        self.assertEqual(["risk_exit_complete"], seen)
        self.assertEqual(set(s.config.trading_pairs), set(s.portfolio_recovery["remaining_base"]))
        self.assertTrue(all(state["phase"] == ACTIVE for state in s.pair_recovery.values()))
        self.assertFalse(s.pending_flatten)
        self.assertFalse(self.submitted)

    def test_pair_exit_preserves_other_pair_and_all_peaks(self):
        self.exit()
        s = self.strategy
        s.ledgers["BTC-FDUSD"].base = Decimal("0")
        other = deepcopy(s.ledgers["ETH-FDUSD"])
        peak = s.peak_equity
        s._restore_inventory(self.prices)
        self.assertEqual(COOLDOWN, s.pair_recovery["BTC-FDUSD"]["phase"])
        self.assertEqual(other, s.ledgers["ETH-FDUSD"])
        self.assertEqual(peak, s.peak_equity)

    def test_intent_is_durable_before_market_submission_and_unknown_does_not_resell(self):
        self.exit()
        def unknown(*args):
            self.sell(*args)
            raise TimeoutError("accepted outcome unknown")
        self.strategy.sell = unknown
        with self.assertRaises(TimeoutError):
            self.strategy._restore_inventory(self.prices)
        self.assertEqual("SUBMISSION_UNKNOWN", json.loads(self.path.read_text())["flatten_intents"]["BTC-FDUSD"]["state"])
        self.restart()
        with self.assertRaisesRegex(RuntimeError, "outcome is unknown"):
            self.strategy._restore_inventory(self.prices)
        self.assertEqual(1, len(self.submitted))

    def test_partial_duplicate_and_identical_distinct_trades_book_exactly_once(self):
        self.exit()
        s = self.strategy
        s._restore_inventory(self.prices)
        initial = deepcopy(s.ledgers["BTC-FDUSD"])
        event = self.event()
        s.did_fill_order(event)
        first = deepcopy(s.ledgers["BTC-FDUSD"])
        s.did_fill_order(event)
        self.assertEqual(first, s.ledgers["BTC-FDUSD"])
        s.did_fill_order(self.event(trade_id="trade-2"))
        row = s.ledgers["BTC-FDUSD"]
        self.assertEqual(Decimal("0"), row.base)
        self.assertEqual(initial.quote + Decimal("139.98"), row.quote)
        self.assertEqual(initial.fees_quote + Decimal(".02"), row.fees_quote)
        self.assertEqual(initial.sells + 2, row.sells)
        saved = json.loads(self.path.read_text())
        self.assertEqual(2, len(saved["exit_fill_receipts"]))
        self.assertEqual(["trade-1", "trade-2"], saved["flatten_intents"]["BTC-FDUSD"]["applied_trade_ids"])
        self.assertEqual("trade-2", next(value["trade_id"] for value in saved["exit_fill_receipts"].values()
                                               if value["trade_id"] == "trade-2"))
        self.assertIn("last_exit_fill", saved["pair_recovery"]["BTC-FDUSD"])

    def test_restart_reconciles_missing_callback_from_real_sqlite_before_completion(self):
        self.exit()
        self.strategy._restore_inventory(self.prices)
        self.strategy.did_fill_order(self.event())
        self.db_order(fills=(("trade-1", ".001"),))
        self.restart()
        self.strategy._restore_inventory(self.prices)
        self.assertEqual(EXITING, self.strategy.pair_recovery["BTC-FDUSD"]["phase"])
        self.assertEqual(Decimal(".001"), self.strategy.ledgers["BTC-FDUSD"].base)
        self.db_order(state="SellOrderCompleted", fills=(("trade-1", ".001"), ("trade-2", ".001")))
        self.strategy._restore_inventory(self.prices)
        self.assertEqual(Decimal("0"), self.strategy.ledgers["BTC-FDUSD"].base)
        self.assertEqual(COOLDOWN, self.strategy.pair_recovery["BTC-FDUSD"]["phase"])
        self.assertFalse(self.strategy.pending_flatten)
        self.strategy.did_fill_order(self.event())  # Late callback after all IDs were closed.
        self.assertEqual(Decimal("0"), self.strategy.ledgers["BTC-FDUSD"].base)

    def test_failed_callback_checkpoint_retry_never_books_duplicate(self):
        self.exit()
        s = self.strategy
        s._restore_inventory(self.prices)
        before_disk = self.path.read_bytes()
        with patch.object(Path, "replace", side_effect=OSError("disk replacement failed")):
            with self.assertRaises(OSError):
                s.did_fill_order(self.event())
        self.assertEqual(before_disk, self.path.read_bytes())
        self.assertTrue(s._risk_checkpoint_pending)
        self.assertEqual(Decimal(".001"), s.ledgers["BTC-FDUSD"].base)
        s.did_fill_order(self.event())
        self.assertFalse(s._risk_checkpoint_pending)
        self.assertEqual("0.001", json.loads(self.path.read_text())["ledgers"]["BTC-FDUSD"]["base"])
        self.assertEqual(1, len(s.exit_fill_receipts))

    def test_missing_trade_identity_does_not_book_or_resubmit(self):
        self.exit()
        s = self.strategy
        s._restore_inventory(self.prices)
        before = deepcopy(s.ledgers["BTC-FDUSD"])
        with self.assertRaisesRegex(RuntimeError, "exchange trade identity"):
            s.did_fill_order(self.event(trade_id=""))
        self.assertEqual(before, s.ledgers["BTC-FDUSD"])
        self.db_order(state="SellOrderCompleted", fills=(("trade-1", ".001"), ("trade-2", ".001")))
        s._restore_inventory(self.prices)
        self.assertEqual(1, len(self.submitted))
        self.assertEqual(Decimal("0"), s.ledgers["BTC-FDUSD"].base)

    def test_legacy_unmarked_flatten_fails_closed_instead_of_guessing_or_reselling(self):
        self.exit()
        self.strategy.flatten_order_ids["BTC-FDUSD"] = "legacy"
        self.strategy.ledgers["BTC-FDUSD"].open_order_ids.add("legacy")
        with self.assertRaisesRegex(RuntimeError, "Legacy flatten"):
            self.strategy._restore_inventory(self.prices)
        intent = self.strategy.flatten_intents["BTC-FDUSD"]
        self.assertTrue(intent["legacy_checkpoint"])
        self.assertFalse(self.submitted)

    def test_continuous_unbootstrapped_enforce_blocks_entry_but_allows_exit(self):
        s = self.strategy
        s.config.continuous_risk_mode = "enforce"
        s._update_continuous_risk(self.prices)
        self.assertFalse(s._continuous_entry_allowed("BTC-FDUSD"))
        self.assertTrue(s.continuous_risk["portfolio"]["protection_allowed"])
        self.assertFalse(s.continuous_risk["portfolio"]["protective_exit_required"])
        s.buy = lambda *args: self.fail("no entry without a reviewed anchor")
        self.assertFalse(s._reenter_pair("BTC-FDUSD", self.prices["BTC-FDUSD"]))
        self.exit()
        s._restore_inventory(self.prices)
        self.assertEqual(1, len(self.submitted))

    def test_observe_mode_does_not_change_entry_and_persists_view(self):
        s = self.strategy
        s.config.continuous_risk_mode = "observe"
        s._update_continuous_risk(self.prices)
        self.assertTrue(all(s._continuous_entry_allowed(pair) for pair in s.config.trading_pairs))
        s._persist_risk_checkpoint()
        saved = json.loads(self.path.read_text())
        self.assertEqual("observe", saved["continuous_risk"]["mode"])
        self.assertIn("continuous_risk_states", saved)

    def approved_bundle(self):
        from scripts.continuous_risk_budget import build_continuous_bundle, policy_for
        from test.test_continuous_risk_budget import history, seed
        s = self.strategy
        owners = {"portfolio": f"{s._SHARED_OWNER}:portfolio",
                  "pairs": {pair: f"{s._SHARED_OWNER}:{pair}" for pair in s.config.trading_pairs}}
        states = {"pairs": {}}
        total = s.config.reserve_quote
        for pair, owner in owners["pairs"].items():
            equity = s.ledgers[pair].equity(self.prices[pair])
            total += equity
            policy = policy_for("grid", "pair")
            states["pairs"][pair] = seed(history(policy, owner, equity=str(equity), units=str(equity),
                                                initial_equity_quote=str(equity)), policy, owner)
        policy = policy_for("grid", "portfolio")
        owner = owners["portfolio"]
        states["portfolio"] = seed(history(policy, owner, equity=str(total), units=str(total),
                                            initial_equity_quote=str(total)), policy, owner)
        return build_continuous_bundle(states, strategy="grid", owners=owners)

    def enable_bundle(self):
        payload = json.dumps(self.approved_bundle(), indent=2).encode()
        path = self.root / "reviewed-budget.json"
        path.write_bytes(payload)
        self.strategy.config.continuous_risk_mode = "enforce"
        self.strategy.config.continuous_risk_bootstrap_file = str(path)
        self.strategy.config.continuous_risk_bootstrap_sha256 = hashlib.sha256(payload).hexdigest()
        return path

    def test_reviewed_bundle_loads_once_and_restart_never_replaces_progressed_state(self):
        path = self.enable_bundle()
        s = self.strategy
        s._update_continuous_risk(self.prices)
        self.assertTrue(s._continuous_entry_allowed("BTC-FDUSD"))
        self.assertEqual(Decimal("460"), Decimal(s.continuous_risk_states["portfolio"]["initial_equity_quote"]))
        self.assertEqual("20", str(s.config.reserve_quote))
        s.ledgers["BTC-FDUSD"].quote -= Decimal("1")
        s._set_current_timestamp(1001)
        s._update_continuous_risk(self.prices)
        s._persist_risk_checkpoint()
        progressed = deepcopy(s.continuous_risk_states)
        self.restart()
        s = self.strategy
        s.config.continuous_risk_mode = "enforce"
        s.config.continuous_risk_bootstrap_file = str(path)
        s.config.continuous_risk_bootstrap_sha256 = "0" * 64  # Invalid replacement must not be read.
        s._set_current_timestamp(1002)
        s._update_continuous_risk(self.prices)
        self.assertNotIn("bootstrap_error", s.continuous_risk)
        self.assertEqual(progressed["portfolio"]["bootstrap"], s.continuous_risk_states["portfolio"]["bootstrap"])
        self.assertEqual(Decimal("1"), Decimal(s.continuous_risk["portfolio"]["loss_quote"]))
        self.assertEqual(progressed["portfolio"]["high_water_nav"], s.continuous_risk_states["portfolio"]["high_water_nav"])

    def test_invalid_bundle_pin_or_existing_invalid_state_never_bootstraps_from_current_equity(self):
        path = self.enable_bundle()
        s = self.strategy
        s.config.continuous_risk_bootstrap_sha256 = "0" * 64
        s._update_continuous_risk(self.prices)
        self.assertEqual("DATA_UNAVAILABLE", s.continuous_risk["portfolio"]["status"])
        self.assertIsNone(s.continuous_risk_states["portfolio"])
        self.assertFalse(s.pending_flatten)
        s._continuous_bootstrap_attempted = False
        s.continuous_risk_states = {"portfolio": {"corrupted_existing_anchor": True}, "pairs": {}}
        s.config.continuous_risk_bootstrap_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        s._set_current_timestamp(1001)
        s._update_continuous_risk(self.prices)
        self.assertEqual({"corrupted_existing_anchor": True}, s.continuous_risk_states["portfolio"])
        self.assertFalse(s._continuous_entry_allowed("BTC-FDUSD"))

    def test_verified_cumulative_breach_latches_and_publishes_one_durable_episode(self):
        self.enable_bundle()
        s = self.strategy
        s._append_notification_event = type(s)._append_notification_event.__get__(s)
        s._update_continuous_risk(self.prices)
        s.ledgers["BTC-FDUSD"].quote -= Decimal("7")
        s._set_current_timestamp(1001)
        s._update_continuous_risk(self.prices)
        self.assertEqual("cumulative_risk_budget", s.pair_recovery["BTC-FDUSD"]["mechanism"])
        self.assertTrue(s.pair_recovery["BTC-FDUSD"]["latch_after_exit"])
        self.assertEqual(EXITING, s.pair_recovery["BTC-FDUSD"]["phase"])
        self.assertTrue(s._continuous_entry_allowed("ETH-FDUSD"))
        saved = json.loads(self.path.read_text())
        self.assertTrue(saved["continuous_risk_states"]["pairs"]["BTC-FDUSD"]["latched"])
        events = (self.root / "telegram_events.jsonl").read_text().splitlines()
        self.assertEqual(2, len(events))  # One TRIGGERED and one EXITING transition for the same episode.
        self.assertTrue(all(json.loads(row)["mechanism"] == "cumulative_risk_budget" for row in events))
        self.assertTrue(all(json.loads(row)["requires_manual_action"] for row in events))
        self.assertTrue(all(json.loads(row)["severity"] == "critical" for row in events))
        s._set_current_timestamp(1002)
        s._update_continuous_risk(self.prices)
        self.assertEqual(events, (self.root / "telegram_events.jsonl").read_text().splitlines())
        self.assertEqual(1, sum(row["event"] == "continuous_risk_breached" for row in s.runtime_events))

    def test_unavailable_budget_preserves_orders_and_deferred_buy_without_false_error(self):
        s = self.strategy
        s.config.continuous_risk_mode = "enforce"
        s.cancel_owned_buy_orders = lambda *args: self.fail("unavailable budget must not cancel existing orders")
        s.cancel_owned_orders = lambda *args, **kwargs: self.fail("unavailable budget must not cancel existing orders")
        s._update_continuous_risk(self.prices)
        status = s._order_status("BTC-FDUSD")
        layer = {"side": "BUY", "layer_id": "deferred-buy", "refresh_generation": 1,
                 "parameter_sha256": s.active_parameter_sha256, "first_deferred_at": 900,
                 "pending_order_id": None, "next_retry_at": 900}
        status.update(refresh_generation=1, maker_deferred_layers=[layer], expected_buy_layers=1,
                      expected_sell_layers=0)
        s._submit_ordinary_grid_order = lambda *args, **kwargs: self.fail("no new entry")
        self.assertFalse(s._advance_maker_deferred_layers([]))
        self.assertEqual(layer, status["maker_deferred_layers"][0])
        self.assertNotIn("escalation_notified", layer)
        self.assertFalse(s._check_order_liveness_and_rebuild(self.prices, []))
        self.assertFalse(s.pending_flatten)
        self.assertFalse(s.portfolio_tripped)
        self.assertEqual(ACTIVE, s.pair_recovery["BTC-FDUSD"]["phase"])

    def test_synchronous_fill_and_completion_wait_for_bound_durable_order_identity(self):
        self.exit()
        s = self.strategy
        def synchronous(*args):
            order_id = self.sell(*args)
            s.did_fill_order(self.event(quantity=".002"))
            s.did_complete_sell_order(SimpleNamespace(order_id=order_id))
            return order_id
        s.sell = synchronous
        s._restore_inventory(self.prices)
        self.assertEqual(Decimal("0"), s.ledgers["BTC-FDUSD"].base)
        self.assertEqual(1, len(s.exit_fill_receipts))
        self.assertEqual("TERMINAL_PENDING_RECONCILIATION", s.flatten_intents["BTC-FDUSD"]["state"])
        self.assertEqual(EXITING, s.pair_recovery["BTC-FDUSD"]["phase"])
        self.db_order(state="SellOrderCompleted", fills=(("trade-1", ".002"),))
        s._restore_inventory(self.prices)
        self.assertEqual(COOLDOWN, s.pair_recovery["BTC-FDUSD"]["phase"])
        self.assertEqual(1, len(self.submitted))

    def test_restart_after_failed_fill_write_rebuilds_exact_economics_from_sqlite(self):
        self.exit()
        s = self.strategy
        s._restore_inventory(self.prices)
        initial = deepcopy(s.ledgers["BTC-FDUSD"])
        with patch.object(Path, "replace", side_effect=OSError("crash before checkpoint replacement")):
            with self.assertRaises(OSError):
                s.did_fill_order(self.event(quantity=".002"))
        self.db_order(state="SellOrderCompleted", fills=(("trade-1", ".002"),))
        self.restart()
        s = self.strategy
        s._restore_inventory(self.prices)
        self.assertEqual(Decimal("0"), s.ledgers["BTC-FDUSD"].base)
        self.assertEqual(initial.quote + Decimal("139.99"), s.ledgers["BTC-FDUSD"].quote)
        self.assertEqual(initial.fees_quote + Decimal(".01"), s.ledgers["BTC-FDUSD"].fees_quote)
        self.assertEqual(initial.sells + 1, s.ledgers["BTC-FDUSD"].sells)
        self.assertEqual(COOLDOWN, s.pair_recovery["BTC-FDUSD"]["phase"])

    def test_wider_integrity_escalation_preserves_inflight_pair_exit_identity_and_latches(self):
        self.exit()
        s = self.strategy
        s._restore_inventory(self.prices)
        before = deepcopy(s.flatten_intents["BTC-FDUSD"])
        original = deepcopy(s.pair_recovery["BTC-FDUSD"])
        s._latch_integrity_failure("transport grace expired")
        self.assertEqual(before, s.flatten_intents["BTC-FDUSD"])
        self.assertEqual(before["episode_id"], s._flatten_episode_id("BTC-FDUSD"))
        self.assertEqual(original, s.pair_recovery["BTC-FDUSD"])
        s.ledgers["ETH-FDUSD"].base = Decimal("0")
        self.db_order(state="SellOrderCompleted", fills=(("trade-1", ".002"),))
        s._restore_inventory(self.prices)
        self.assertEqual(LATCHED, s.portfolio_recovery["phase"])
        self.assertEqual(COOLDOWN, s.pair_recovery["BTC-FDUSD"]["phase"])
        self.assertEqual(original["triggered_at"], s.pair_recovery["BTC-FDUSD"]["triggered_at"])
        self.assertEqual(1, len(self.submitted))

    def test_inflight_portfolio_escalation_keeps_same_orders_and_original_trigger(self):
        self.exit(portfolio=True)
        s = self.strategy
        s._restore_inventory(self.prices)
        before = deepcopy(s.flatten_intents)
        trigger = s.portfolio_recovery["triggered_at"]
        mechanism = s.portfolio_recovery["mechanism"]
        s._latch_integrity_failure("more severe integrity failure")
        self.assertEqual(before, s.flatten_intents)
        self.assertEqual(trigger, s.portfolio_recovery["triggered_at"])
        self.assertEqual(mechanism, s.portfolio_recovery["mechanism"])
        self.assertTrue(s.portfolio_recovery["latch_after_exit"])
        self.assertEqual(2, len(self.submitted))

    def test_conflicting_fee_and_external_fill_refuse_replay_without_economic_change(self):
        self.exit()
        s = self.strategy
        s._restore_inventory(self.prices)
        s.did_fill_order(self.event())
        before = deepcopy(s.ledgers["BTC-FDUSD"])
        with self.assertRaisesRegex(RuntimeError, "conflicting fee"):
            s.did_fill_order(self.event(fee=".02"))
        self.assertEqual(before, s.ledgers["BTC-FDUSD"])
        self.db_order(state="SellOrderCompleted", fills=(("trade-1", ".001"), ("trade-2", ".001")))
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("UPDATE TradeFill SET strategy='external' WHERE exchange_trade_id='trade-2'")
        with self.assertRaisesRegex(RuntimeError, "source identity mismatch"):
            s._restore_inventory(self.prices)
        self.assertEqual(before, s.ledgers["BTC-FDUSD"])
        self.assertEqual(1, len(self.submitted))

    def test_terminal_marker_without_matching_accounting_receipt_is_not_trusted(self):
        self.exit()
        s = self.strategy
        s._restore_inventory(self.prices)
        self.db_order(state="SellOrderCompleted", fills=(("trade-1", ".002"),))
        s.flatten_intents["BTC-FDUSD"].update(state="COMPLETED", applied_trade_ids=["trade-1"], applied_amount=".002")
        before = deepcopy(s.ledgers["BTC-FDUSD"])
        with self.assertRaisesRegex(RuntimeError, "durable fill cursor"):
            s._restore_inventory(self.prices)
        self.assertEqual(before, s.ledgers["BTC-FDUSD"])
        self.assertEqual(1, len(self.submitted))

    def test_episode_reentry_resets_only_cycle_peak_not_cumulative_anchor(self):
        self.enable_bundle()
        s = self.strategy
        s.config.risk_auto_reentry_enabled = True
        s._update_continuous_risk(self.prices)
        anchor = deepcopy(s.continuous_risk_states)
        s.portfolio_recovery = {**trigger_state(mechanism="portfolio_loss_breaker", scope="portfolio", now=900,
                                               trigger_value="24", signal_price="", reason="previous episode"),
                                "phase": REENTRY, "exit_completed_at": 901, "cooldown_until": 999,
                                "healthy_cycles": 3}
        s.portfolio_tripped = True
        for row in s.ledgers.values():
            row.halted = True
        s.buy = lambda *args: self.fail("existing owned base already covers the configured reentry target")
        s._advance_risk_recovery(self.prices, [])
        self.assertEqual(ACTIVE, s.portfolio_recovery["phase"])
        self.assertFalse(s.portfolio_tripped)
        self.assertEqual(anchor, s.continuous_risk_states)
        self.assertEqual(Decimal("460"), s.portfolio_episode_baseline)
        s._persist_risk_checkpoint()
        self.restart()
        self.assertEqual(anchor, self.strategy.continuous_risk_states)

    def test_pair_reentry_waits_for_broader_portfolio_recovery(self):
        s = self.strategy
        s.config.risk_auto_reentry_enabled = True
        for target, scope in ((s.pair_recovery["BTC-FDUSD"], "strategy"), (s.portfolio_recovery, "portfolio")):
            target.update(phase=COOLDOWN, mechanism="test_breaker", scope=scope,
                          triggered_at=100, exit_completed_at=101, cooldown_until=999, healthy_cycles=2)
        s.portfolio_recovery["cooldown_until"] = 2000
        s.portfolio_tripped = True
        s._reenter_pair = lambda *args: self.fail("pair cannot buy during portfolio cooldown")
        s._advance_risk_recovery(self.prices, [])
        self.assertEqual(REENTRY, s.pair_recovery["BTC-FDUSD"]["phase"])
        self.assertFalse(s.pair_recovery["BTC-FDUSD"]["reentry_allowed"])
        self.assertEqual(COOLDOWN, s.portfolio_recovery["phase"])

    def _complete_legacy_btc_reentry(self, price, amount_micros):
        pair = "BTC-FDUSD"
        s = self.strategy
        self.prices[pair] = price
        s.ledgers[pair].base = s.ledgers[pair].base_cost_quote = Decimal("0")
        s.ledgers[pair].quote = Decimal("200")
        s.ledgers[pair].halted = True
        s.pair_recovery[pair].update(phase=REENTRY, scope="technical", mechanism="v22_weekly_buy_gate",
                                     triggered_at=1, exit_completed_at=2)
        self.seed()
        legacy = json.loads(self.path.read_text())
        for row in legacy["ledgers"].values():
            del row["episode_base_baseline"]
        legacy["excess_inventory_started_at"] = {pair: 1}
        self.path.write_text(json.dumps(legacy))
        self.restart()
        s = self.strategy
        self.assertEqual(Decimal(".002"), s.ledgers[pair].episode_base_baseline)
        s.config.risk_auto_reentry_enabled = True
        submitted = []
        s.buy = lambda *args: submitted.append(args) or "reentry-btc"
        s._advance_risk_recovery(self.prices, [])
        self.assertEqual(1, len(submitted))
        self.assertEqual(OrderType.MARKET, submitted[0][3])
        self.assertEqual(REENTRY, s.pair_recovery[pair]["phase"])
        gross = Decimal(amount_micros) / 1_000_000
        base_fee = gross * Decimal(".001")
        def insert_fill(db, quantity, trade_id):
            fee = Decimal(quantity) / 1_000_000 * Decimal(".001")
            db.execute('INSERT INTO TradeFill VALUES (?, ?, ?, ?, ?, ?, ?)', (
                "reentry-btc", int(price * 1_000_000), quantity, int(fee * price * 1_000_000),
                json.dumps({"flat_fees": [{"token": "BTC", "amount": str(fee)}]}), trade_id, 1_000_000,
            ))
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute('CREATE TABLE "Order" (id TEXT, last_status TEXT, exchange_order_id TEXT, amount INTEGER)')
            db.execute('CREATE TABLE TradeFill (order_id TEXT, price INTEGER, amount INTEGER, '
                       'trade_fee_in_quote INTEGER, trade_fee TEXT, exchange_trade_id TEXT, timestamp INTEGER)')
            db.execute('INSERT INTO "Order" VALUES (?, ?, ?, ?)', ("reentry-btc", "OrderFilled", "sim-order", amount_micros))
            insert_fill(db, amount_micros - 100, "sim-first")
        s._forget_order("reentry-btc")
        s._advance_risk_recovery(self.prices, [])
        self.assertEqual(REENTRY, s.pair_recovery[pair]["phase"])
        self.assertEqual(Decimal(".002"), s.ledgers[pair].episode_base_baseline)
        self.assertFalse(s._process_inventory_exit_policy(self.prices, []))
        # Old processes could label an OrderFilled row as completed; recheck the original.
        s.reentry_intents[pair]["state"] = "COMPLETED"
        s._advance_risk_recovery(self.prices, [])
        self.assertEqual(REENTRY, s.pair_recovery[pair]["phase"])
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute('UPDATE "Order" SET last_status = ?', ("BuyOrderCompleted",))
        s._advance_risk_recovery(self.prices, [])
        self.assertEqual(REENTRY, s.pair_recovery[pair]["phase"])
        self.assertEqual("TERMINAL_PENDING_RECONCILIATION", s.reentry_intents[pair]["state"])
        self.restart()
        s = self.strategy
        s.config.risk_auto_reentry_enabled = True
        s.buy = lambda *args: self.fail("restart must reconcile the outstanding reentry")
        self.assertEqual(Decimal(".002"), s.ledgers[pair].episode_base_baseline)
        with closing(sqlite3.connect(self.database)) as db, db:
            insert_fill(db, 100, "sim-final")
        s._advance_risk_recovery(self.prices, [])
        expected = gross - base_fee
        self.assertEqual(ACTIVE, s.pair_recovery[pair]["phase"])
        self.assertEqual(expected, s.ledgers[pair].episode_base_baseline)
        self.assertEqual(expected, s.ledgers[pair].base)
        self.assertEqual(Decimal(".002"), s.ledgers[pair].initial_base)
        self.assertEqual(1, len(submitted))
        self.assertIsNone(s.excess_inventory_started_at[pair])
        # Crash immediately after reentry, before any ordinary end-of-tick persistence.
        self.restart()
        self.assertEqual(ACTIVE, self.strategy.pair_recovery[pair]["phase"])
        self.assertEqual(expected, self.strategy.ledgers[pair].episode_base_baseline)
        self.assertEqual(Decimal(".002"), self.strategy.ledgers[pair].initial_base)
        self.assertIsNone(self.strategy.excess_inventory_started_at[pair])
        return expected

    def test_price_drop_reentry_rebuilds_base_and_limits_only_later_excess(self):
        pair = "BTC-FDUSD"
        price = Decimal("35000")  # The signed initial .002 BTC was worth 100 at 50000.
        baseline = self._complete_legacy_btc_reentry(price, 2857)
        s = self.strategy
        s.connector.books[pair] = {fixtures.PriceType.BestBid: price-1, fixtures.PriceType.BestAsk: price+1,
                                   fixtures.PriceType.MidPrice: price}
        (self.root / "grid_exchange_order_snapshot.json").write_text(json.dumps({
            "schema": "grid-exchange-orders-v1", "account_fingerprint": "sim",
            "pairs": {pair: {"sampled_at": s.current_timestamp, "orders": []}},
        }))
        bids, asks = [], []
        s.buy = lambda _, __, amount, kind, level: bids.append(amount * level) or f"bid-{len(bids)}"
        s.sell = lambda _, __, amount, kind, level: asks.append(amount) or f"ask-{len(asks)}"
        s._place_pair_grid(pair, price, Decimal("200"))
        self.assertGreater(sum(bids), Decimal("9.99"))
        self.assertLessEqual(sum(bids), Decimal("10.000001"))
        self.assertAlmostEqual(baseline, sum(asks), places=10)
        s._set_current_timestamp(s.current_timestamp + 49*3600)
        self.assertFalse(s._process_inventory_exit_policy(self.prices, []))
        extra = Decimal(".0003")
        s.ledgers[pair].apply_fill("BUY", price, extra, Decimal("0"))
        self.assertFalse(s._process_inventory_exit_policy(self.prices, []))
        s._set_current_timestamp(s.current_timestamp + 48*3600)
        sold = []
        s.sell = lambda _, __, amount, kind: sold.append((amount, kind)) or "sim-exit"
        self.assertTrue(s._process_inventory_exit_policy(self.prices, []))
        self.assertEqual([(extra, OrderType.MARKET)], sold)

    def test_price_rise_reentry_does_not_treat_old_base_deficit_as_buy_capacity(self):
        baseline = self._complete_legacy_btc_reentry(Decimal("80000"), 1250)
        row = self.strategy.ledgers["BTC-FDUSD"]
        self.assertLess(baseline, row.initial_base)
        self.assertEqual(Decimal(0), row.inventory_delta())
        row.apply_fill("BUY", Decimal("80000"), Decimal(".000125"), Decimal(0))
        self.assertEqual(Decimal(10), row.inventory_delta() * Decimal("80000"))

    def test_portfolio_base_changes_only_after_every_leg_verifies_and_survives_restart(self):
        s = self.strategy
        s.config.risk_auto_reentry_enabled = True
        s.portfolio_recovery.update(phase=REENTRY, scope="portfolio", mechanism="portfolio_loss_breaker")
        s.portfolio_tripped = True
        s.reentry_intents = {}
        for row in s.ledgers.values():
            row.halted = True
            row.base = row.initial_base * 2
            s.excess_inventory_started_at[row.trading_pair] = s.current_timestamp - 49*3600
            s.reentry_intents[row.trading_pair] = {"episode_id": s._reentry_episode_id(row.trading_pair),
                                                   "state": "COMPLETED", "applied_amount": str(row.base)}
        s._reenter_pair = lambda pair, _: pair == "BTC-FDUSD"
        s._advance_risk_recovery(self.prices, [])
        self.assertEqual(REENTRY, s.portfolio_recovery["phase"])
        self.assertFalse(s._process_inventory_exit_policy(self.prices, []))
        self.assertTrue(all(row.initial_base == row.episode_base_baseline for row in s.ledgers.values()))
        s._reenter_pair = lambda *_: True
        s._advance_risk_recovery(self.prices, [])
        self.restart()
        self.assertEqual(ACTIVE, self.strategy.portfolio_recovery["phase"])
        for row in self.strategy.ledgers.values():
            self.assertEqual(row.initial_base * 2, row.episode_base_baseline)
            self.assertEqual(Decimal("0"), row.inventory_delta())
            self.assertIsNone(self.strategy.excess_inventory_started_at[row.trading_pair])

    def test_legacy_active_inventory_is_never_adopted_as_a_reentry(self):
        state = json.loads(self.path.read_text())
        for row in state["ledgers"].values():
            del row["episode_base_baseline"]
            row["base"] = str(Decimal(row["initial_base"]) * 2)
        self.path.write_text(json.dumps(state))
        self.restart()
        for row in self.strategy.ledgers.values():
            self.assertEqual(row.initial_base, row.episode_base_baseline)
            self.assertEqual(row.initial_base, row.inventory_delta())
        # An old REENTRY with no attributable buy or matching exit residual
        # cannot make unrelated surplus ordinary fills part of the baseline.
        s = self.strategy
        s.config.risk_auto_reentry_enabled = True
        s.pair_recovery["BTC-FDUSD"].update(phase=REENTRY, scope="technical", mechanism="v22_weekly_buy_gate")
        s.buy = lambda *args: self.fail("the old inventory already covers the target")
        s._advance_risk_recovery(self.prices, [])
        self.assertEqual(ACTIVE, s.pair_recovery["BTC-FDUSD"]["phase"])
        self.assertEqual(Decimal(".002"), s.ledgers["BTC-FDUSD"].episode_base_baseline)
        for invalid in ("NaN", "-0.01", "Infinity", None):
            with self.subTest(invalid=invalid):
                state["ledgers"]["BTC-FDUSD"]["episode_base_baseline"] = invalid
                self.path.write_text(json.dumps(state))
                restored = self.make_strategy()
                restored._restore_state()
                self.assertTrue(restored.state_invalid_reason)

    def test_partial_terminal_order_sells_only_remaining_owned_amount_after_full_reconciliation(self):
        self.exit()
        s = self.strategy
        s._restore_inventory(self.prices)
        s.did_fill_order(self.event())
        self.db_order(state="OrderCancelled", fills=(("trade-1", ".001"),))
        def residual(*args):
            self.sell(*args)
            return "native-residual"
        s.sell = residual
        s._restore_inventory(self.prices)
        self.assertEqual([("BTC-FDUSD", Decimal(".002")), ("BTC-FDUSD", Decimal(".001"))], self.submitted)
        self.assertEqual("native-residual", s.flatten_order_ids["BTC-FDUSD"])
        self.assertEqual("0.001", s.flatten_intents["BTC-FDUSD"]["requested_amount"])
        self.assertEqual(1, len(s.exit_fill_receipts))

    def test_order_failure_signal_does_not_authorize_reselling_unknown_economic_outcome(self):
        self.exit()
        s = self.strategy
        s._restore_inventory(self.prices)
        s._mark_flatten_terminal("native-BTC-FDUSD", unknown=True)
        self.db_order(state="OrderFailure")
        with self.assertRaisesRegex(RuntimeError, "economic outcome"):
            s._restore_inventory(self.prices)
        self.assertEqual("UNKNOWN", s.flatten_intents["BTC-FDUSD"]["state"])
        self.assertEqual(1, len(self.submitted))

    def test_nonquote_fee_is_not_guessed_or_applied(self):
        self.exit()
        s = self.strategy
        s._restore_inventory(self.prices)
        before = deepcopy(s.ledgers["BTC-FDUSD"])
        self.db_order(state="SellOrderCompleted", fills=(("trade-1", ".002"),))
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("UPDATE TradeFill SET trade_fee=?", (json.dumps({"percent": "0", "flat_fees": [{"token": "BNB", "amount": ".01"}]}),))
        with self.assertRaisesRegex(RuntimeError, "non-quote fee"):
            s._restore_inventory(self.prices)
        self.assertEqual(before, s.ledgers["BTC-FDUSD"])
        self.assertEqual(1, len(self.submitted))

    def test_callback_for_another_pair_cannot_book_against_the_native_exit_intent(self):
        self.exit()
        s = self.strategy
        s._restore_inventory(self.prices)
        before = deepcopy(s.ledgers)
        event = self.event()
        event.trading_pair = "ETH-FDUSD"
        with self.assertRaisesRegex(RuntimeError, "trading pair differs"):
            s.did_fill_order(event)
        self.assertEqual(before, s.ledgers)
        self.assertEqual({}, getattr(s, "exit_fill_receipts", {}))
        self.assertEqual(1, len(self.submitted))


if __name__ == "__main__":
    unittest.main()
