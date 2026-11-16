"""Real sealed budgets and a local archive drive the pending-only TG flow."""
from copy import deepcopy
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import hashlib
import json
import sqlite3
import tempfile
import unittest
import zlib

from management_bot import recovery_reviews as reviews
from management_bot.app import TradingManagementBot
from management_bot.clients import ContractReader
from management_bot.config import DEFAULT_BOTS
from management_bot.storage import BotStore
from scripts.continuous_risk_budget import (
    bootstrap_continuous_risk, canonical_sha256, evaluate_continuous_risk,
    policy_for, prepare_continuous_candidate,
)

NOW = 1000
SHA = "a" * 64


def budget(strategy, scope, owner, equity, observed=990):
    policy = policy_for(strategy, scope)
    capital = "420" if scope == "portfolio" and strategy == "grid" else "400" if scope == "portfolio" else "200"
    history = {"schema": "continuous-risk-history-v1", "owner": owner, "quote_asset": policy["quote_asset"],
        "policy_sha256": canonical_sha256(policy), "complete": True, "cashflows_complete": True, "gaps": [],
        "source_evidence": [{"kind": "audited_economic_history", "sha256": SHA}],
        "opening": {"observed_at": "100", "equity": capital, "units": capital, "high_water_nav": "1",
            "initial_equity_quote": capital, "net_external_cashflow_quote": "0", "historical_max_loss_quote": "0",
            "prior_budget_breached": False, "applied_cashflows": {}, "evidence_sha256": SHA, "verified": True}, "observations": []}
    candidate = prepare_continuous_candidate(history, policy=policy, owner=owner, quote_asset=policy["quote_asset"])
    approval = {"type": "explicit_risk_budget_review", "approved": True, **candidate["identity"],
        "candidate_sha256": candidate["candidate_sha256"], "history_sha256": candidate["history_sha256"],
        "equity": capital, "units": capital, "reviewer": "test-admin", "authorization_ref": "explicit-review",
        "authorization_sha256": SHA, "approved_at": "150"}
    state = bootstrap_continuous_risk(candidate, approval, now="150")
    # The breach predates the canonical completion; later observations only
    # update the heartbeat while preserving this same financial episode.
    result = evaluate_continuous_risk(state, mode="enforce", policy=policy, owner=owner, quote_asset=policy["quote_asset"],
        equity=equity, observed_at=880, observation_id="breach-880", evidence_sha256=SHA)
    return evaluate_continuous_risk(result["state"], mode="enforce", policy=policy, owner=owner, quote_asset=policy["quote_asset"],
        equity=equity, observed_at=observed, observation_id="observe-" + str(observed), evidence_sha256=SHA)


def event(strategy, bot, recovery, pair=None):
    identity = {"source": "grid-live-strategy" if strategy == "grid" else "dca-live-guard", "strategy": strategy,
        "bot": bot, "pair": pair, "mechanism": recovery["mechanism"], "transition": "LATCHED", "phase_from": "EXITING",
        "phase_to": "LATCHED", "correlation_id": str(recovery["triggered_at"]), "reason": "manual budget review"}
    return {"schema": "ethbtc-telegram-event-v1", **identity, "event_id": canonical_sha256(identity),
        "occurred_at": "1970-01-01T00:16:00+00:00", "requires_manual_action": True,
        "details": {"recovery": deepcopy(recovery)}}


def fixture(strategy="dca", observed=990):
    currency = "FDUSD" if strategy == "grid" else "USDT"
    pairs = ["BTC-" + currency, "ETH-" + currency]
    states, view = {"pairs": {}}, {"mode": "enforce", "pairs": {}}
    for scope in ["portfolio", *pairs]:
        owner = ("grid:" + reviews.GRID + ":" + scope if strategy == "grid" else
                 "dca:portfolio" if scope == "portfolio" else "dca:" + reviews.DCA[scope])
        equity = ("380" if strategy == "grid" else "380") if scope == "portfolio" else (
            "180" if strategy == "grid" or scope.startswith("BTC") else "200")
        result = budget(strategy, "portfolio" if scope == "portfolio" else "pair", owner, equity, observed)
        if scope == "portfolio":
            states[scope], view[scope] = result["state"], result["decision"]
        else:
            states["pairs"][scope], view["pairs"][scope] = result["state"], result["decision"]
    recovery = {"phase": "LATCHED", "latch_after_exit": True, "mechanism": "cumulative_risk_budget", "scope": "portfolio" if strategy == "grid" else "strategy",
        "triggered_at": 850, "exit_completed_at": 950,
        "exit_verification": {k: True for k in ("order_verified", "trade_verified", "balance_verified", "runtime_verified", "residual_below_exchange_minimum")}}
    guard = {"last_success_at": NOW, "bots": {}}
    inventory = {"generated_at": NOW, "sources_healthy": True, "account_fingerprint": "test-account", "assets": {},
        "open_order_counts": {p: 0 for p in pairs}, "runtime": {"robots": {}}}
    status, events = {"generated_at": NOW, "robots": []}, []
    grid = {"bot": reviews.GRID, "runtime_sha256": "c" * 64, "source_time": 990, "continuous_risk": view,
        "continuous_risk_states": states, "portfolio_recovery": deepcopy(recovery), "pair_recovery": {p: {"phase": "ACTIVE"} for p in pairs},
        "ledgers": {}, "pending_flatten": [], "flatten_order_ids": {}, "flatten_intents": {}, "exit_fill_receipts": {},
        "exchange_order_snapshot": {"schema": "grid-exchange-orders-v1", "account_fingerprint": "test-account",
            "pairs": {p: {"sampled_at": NOW, "orders": []} for p in pairs}}}
    for pair in pairs:
        name = reviews.GRID if strategy == "grid" else reviews.DCA[pair]
        counts = {k: 0 for k in ("active_buy_executors", "trading_buy_executors", "active_sell_executors", "trading_sell_executors", "open_orders")}
        latest = {"observed_at": NOW, "owned_base": "0", "reconciliation_status": "RECONCILED", "executor_counts": counts}
        state = guard["bots"].setdefault(name, {"latest": latest, "recovery": deepcopy(recovery)})
        owner = "grid:" + reviews.GRID if strategy == "grid" else "dca:" + name
        inventory["assets"][pair.split("-")[0]] = {"owners": {owner: "0"}, "ownership_deficit": "0"}
        inventory["runtime"]["robots"][name] = {"running": strategy != "grid"}
        gates = [{"mechanism": m, "enabled": True, "applicable": True, "health": "HEALTHY", "state": "ALLOW",
                  "buy_enabled": True, "sell_enabled": True} for m in (
            "v22_weekly_buy_gate", "fomc_gate", "infrastructure_integrity_breaker", "inventory_ownership_gate", "controller_application_gate")]
        status["robots"].append({"strategy": strategy, "bot": name, "pair": pair, "phase": "LATCHED", "gate_statuses": gates})
        events.append(event(strategy, name, recovery, None if strategy == "grid" else pair))
        if strategy == "grid":
            original = "native-" + pair
            intent = {"state": "COMPLETED", "legacy_checkpoint": False, "order_id": original, "exchange_order_id": "exchange-" + pair,
                "submitted_at": 890, "terminal_observed_at": 920, "reconciled_at": 930,
                "requested_amount": "0.04", "applied_amount": "0.04", "applied_trade_ids": ["fill-1"],
                "episode_id": hashlib.sha256(json.dumps({"pair": pair, **{k: recovery[k] for k in (
                    "triggered_at", "mechanism", "scope")}}, sort_keys=True, default=str).encode()).hexdigest()}
            grid["flatten_intents"][pair] = intent
            grid["exit_fill_receipts"][canonical_sha256({"pair": pair, "order_id": original, "trade_id": "fill-1"})] = {
                "pair": pair, "order_id": original, "trade_id": "fill-1", "side": "SELL", "amount": "0.04", "fee_quote": "0.08"}
            grid["ledgers"][pair] = {"halted": True, "base": "0", "open_order_ids": []}
            state["latest"].update(runtime_state_sha256=grid["runtime_sha256"], pairs={p: {"owned_base": "0"} for p in pairs},
                flatten_fill_reconciliation={"status": "unchanged", "raw_sha256": grid["runtime_sha256"], "pairs": {}})
    grid["portfolio_recovery"]["execution"] = {"target": "quote_only", "order_ids": {p: "native-" + p for p in pairs}}
    if strategy == "dca":
        guard.update(continuous_risk=view, continuous_risk_states=states)
    source = {strategy: guard, "inventory": inventory}
    if strategy == "grid":
        source["runtime_risk"] = {"schema": "runtime-risk-review-v1", "generated_at": NOW, "grid": grid}
    return {"sources": source, "errors": []}, status, events


def build(strategy, data):
    return reviews.build_review(strategy, reviews.GRID if strategy == "grid" else reviews.DCA["BTC-USDT"], *data, now=NOW)


class RiskReviewEvidenceTests(unittest.TestCase):
    def test_actual_producer_portfolio_event_and_minimal_completed_receipt(self):
        from live_guard.telegram_notifications import build_event
        data = fixture("grid")
        grid = data[0]["sources"]["runtime_risk"]["grid"]
        recovery = grid["portfolio_recovery"]
        # These are the actual producer's comma-pair event and the Guard's
        # unchanged receipt after pending_flatten has been emptied.
        real_event = build_event(source="grid-live-strategy", strategy="grid", bot="walk-forward-portfolio-grid-fdusd",
            pair="BTC-FDUSD,ETH-FDUSD", mechanism="cumulative_risk_budget", transition="LATCHED",
            phase_from="EXITING", phase_to="LATCHED", correlation_id="850", reason="manual budget review",
            requires_manual_action=True, occurred_at="1970-01-01T00:16:00+00:00", details={"recovery": recovery})
        data[2][:] = [real_event]
        data[0]["sources"]["grid"]["bots"][reviews.GRID]["latest"]["flatten_fill_reconciliation"] = {"status": "unchanged"}
        result = build("grid", data)
        self.assertTrue(result["ready"], result["missing"])
        for wrong_pair in ("BTC-FDUSD,OTHER", "BTC-FDUSD,BTC-FDUSD", "ETH-FDUSD", "BTC-FDUSD,ETH-FDUSD,OTHER"):
            changed = deepcopy(real_event)
            changed["pair"] = wrong_pair
            # A valid identity is insufficient if its pair scope is wrong.
            changed["event_id"] = canonical_sha256({k: changed.get(k) for k in reviews.EVENT_KEYS})
            self.assertFalse(build("grid", (data[0], data[1], [changed]))["ready"])

    def test_actual_pair_exit_identity_survives_later_portfolio_upgrade(self):
        from scripts.risk_recovery import trigger_state, mark_exit_complete
        data = fixture("grid")
        grid = data[0]["sources"]["runtime_risk"]["grid"]
        pair = "BTC-FDUSD"
        old = trigger_state(mechanism="v22_weekly_buy_gate", scope="technical", now=800,
                            trigger_value="0.2", signal_price="60000", reason="risk off")
        original = grid["flatten_intents"][pair]["order_id"]
        grid["pair_recovery"][pair] = mark_exit_complete(old, now=940,
            remaining_base={pair: "0"}, execution={"target": "quote_only", "order_id": original})
        grid["flatten_intents"][pair]["episode_id"] = hashlib.sha256(json.dumps({"pair": pair, **{
            k: old[k] for k in ("triggered_at", "mechanism", "scope")}}, sort_keys=True, default=str).encode()).hexdigest()
        self.assertTrue(build("grid", data)["ready"])
        grid["pair_recovery"][pair]["execution"]["order_id"] = "other"
        self.assertFalse(build("grid", data)["ready"])

    def test_unhealthy_signal_source_cannot_confirm_but_healthy_risk_off_can(self):
        for mechanism in ("v22_weekly_buy_gate", "fomc_gate", "inventory_ownership_gate"):
            for health in ("FAILED", "DEGRADED", "UNKNOWN"):
                data = fixture()
                gate = next(g for g in data[1]["robots"][0]["gate_statuses"] if g["mechanism"] == mechanism)
                gate.update(state="BLOCK", buy_enabled=False, health=health)
                self.assertFalse(build("dca", data)["ready"])
                gate["health"] = "HEALTHY"
                self.assertTrue(build("dca", data)["ready"])

    def test_both_strategies_use_real_sealed_anchors_and_completed_exit(self):
        for strategy in ("dca", "grid"):
            with self.subTest(strategy=strategy):
                data = fixture(strategy)
                before = deepcopy(data)
                result = build(strategy, data)
                self.assertTrue(result["ready"], result["missing"])
                self.assertEqual(data, before)
                self.assertFalse(result["content"]["execution_authorized"])
                self.assertIn("未恢复交易", reviews.render(result))

    def test_heartbeat_refresh_keeps_material_but_economics_change_invalidates(self):
        for strategy in ("grid", "dca"):
            before = build(strategy, fixture(strategy, 990))
            data = fixture(strategy, 995)
            data[0]["sources"][strategy]["last_success_at"] = 999
            data[1]["generated_at"] = 999
            after = build(strategy, data)
            self.assertTrue(after["ready"], after["missing"])
            self.assertEqual(before["sha256"], after["sha256"])
            self.assertNotEqual(before["observations"], after["observations"])
            data[1]["robots"][0]["gate_statuses"][0].update(state="RISK_OFF", buy_enabled=False)
            changed = build(strategy, data)
            self.assertTrue(changed["ready"])
            self.assertNotEqual(after["sha256"], changed["sha256"])

    def test_real_approved_cashflows_change_binding_even_when_nav_and_equity_match(self):
        from test.test_continuous_risk_budget import seed, history, observe, flow
        base = seed(history(high_water_nav="2", prior_budget_breached=True))
        a = observe(base, "400", 1003)
        deposit = observe(base, "300", 1001, flow=flow(base, "100", "200"))
        market = observe(deposit["state"], "600", 1002)
        b = observe(market["state"], "400", 1003, flow=flow(market["state"], "-200", "600", "withdrawal"))
        data_a, data_b = fixture("grid"), fixture("grid")
        for data, result in ((data_a, a), (data_b, b)):
            grid = data[0]["sources"]["runtime_risk"]["grid"]
            grid["continuous_risk_states"]["pairs"]["BTC-FDUSD"] = result["state"]
            grid["continuous_risk"]["pairs"]["BTC-FDUSD"] = result["decision"]
        ra, rb = build("grid", data_a), build("grid", data_b)
        self.assertTrue(ra["ready"], ra["missing"])
        self.assertTrue(rb["ready"], rb["missing"])
        ba, bb = ra["content"]["budgets"]["BTC-FDUSD"], rb["content"]["budgets"]["BTC-FDUSD"]
        for key in ("nav", "high_water_nav", "equity", "loss_quote", "historical_max_loss_quote", "bootstrap", "breach"):
            self.assertEqual(ba[key], bb[key])
        self.assertEqual((ba["net_external_cashflow_quote"], bb["net_external_cashflow_quote"]), ("0", "-100"))
        self.assertEqual((ba["cumulative_pnl_quote"], bb["cumulative_pnl_quote"]), ("200", "300"))
        self.assertNotEqual(ra["sha256"], rb["sha256"])
        self.assertIn("净划拨", reviews.render(rb))

    def test_missing_or_stale_evidence_fails_closed(self):
        for fault in ("anchor", "seal", "event", "event_hash", "episode", "clock", "future", "owned", "orders", "executor", "verification", "gate", "source"):
            with self.subTest(fault=fault):
                snap, status, events = fixture()
                source = snap["sources"]["dca"]
                current = source["bots"][reviews.DCA["BTC-USDT"]]
                if fault == "anchor": source["continuous_risk_states"]["pairs"]["BTC-USDT"].pop("bootstrap")
                elif fault == "seal": source["continuous_risk_states"]["pairs"]["BTC-USDT"]["equity"] = "999"
                elif fault == "event": events = []
                elif fault == "event_hash": events[0]["reason"] = "changed"
                elif fault == "episode": current["recovery"]["triggered_at"] = 851
                elif fault == "clock": current["latest"]["observed_at"] = 1
                elif fault == "future": snap["sources"]["inventory"]["generated_at"] = 1010
                elif fault == "owned": snap["sources"]["inventory"]["assets"]["BTC"]["owners"]["dca:" + reviews.DCA["BTC-USDT"]] = "0.001"
                elif fault == "orders": snap["sources"]["inventory"]["open_order_counts"]["BTC-USDT"] = True
                elif fault == "executor": current["latest"]["executor_counts"]["open_orders"] = 1
                elif fault == "verification": current["recovery"]["exit_verification"]["trade_verified"] = False
                elif fault == "gate": status["robots"][0]["gate_statuses"].pop()
                elif fault == "source": source["last_success_at"] = None
                self.assertFalse(build("dca", (snap, status, events))["ready"])

    def test_grid_native_and_exchange_negative_cases(self):
        for fault in ("raw", "live_clock", "exchange_clock", "exchange_order", "unknown", "receipt", "cursor", "original", "terminal"):
            with self.subTest(fault=fault):
                data = fixture("grid")
                sources = data[0]["sources"]
                grid = sources["runtime_risk"]["grid"]
                pair = "BTC-FDUSD"
                if fault == "raw": grid["runtime_sha256"] = "d" * 64
                elif fault == "live_clock":
                    grid["source_time"] = 1
                    sources["inventory"]["runtime"]["robots"][reviews.GRID]["running"] = True
                elif fault == "exchange_clock": grid["exchange_order_snapshot"]["pairs"][pair]["sampled_at"] = 900
                elif fault == "exchange_order": grid["exchange_order_snapshot"]["pairs"][pair]["orders"] = [{}]
                elif fault == "unknown": grid["flatten_intents"][pair]["state"] = "UNKNOWN"
                elif fault == "receipt": grid["exit_fill_receipts"] = {}
                elif fault == "cursor": grid["flatten_intents"][pair]["applied_trade_ids"] *= 2
                elif fault == "original": grid["portfolio_recovery"]["execution"]["order_ids"][pair] = "other"
                elif fault == "terminal": grid["flatten_intents"][pair]["terminal_observed_at"] = 980
                self.assertFalse(build("grid", data)["ready"])

    def test_frozen_stopped_grid_retains_original_source_time(self):
        data = fixture("grid")
        data[0]["sources"]["runtime_risk"]["grid"]["source_time"] = 1
        self.assertTrue(build("grid", data)["ready"])

    def test_archive_read_is_query_only_and_does_not_create_missing_database(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "risk_history.sqlite"
            self.assertEqual([], reviews.read_events(path, "dca"))
            self.assertFalse(path.exists())
            events = fixture()[2]
            with closing(sqlite3.connect(path)) as db:
                db.execute("CREATE TABLE events(bot TEXT,occurred REAL,mechanism TEXT,payload BLOB)")
                db.executemany("INSERT INTO events VALUES(?,?,?,?)", [(e["bot"], 960, e["mechanism"], zlib.compress(json.dumps(e).encode())) for e in events])
                db.executemany("INSERT INTO events VALUES(?,?,?,?)", [(events[0]["bot"], 990, "runtime_error", b"bad payload")] * 1000)
                db.commit()
            before = path.read_bytes()
            self.assertEqual(events, reviews.read_events(path, "dca"))
            self.assertEqual(before, path.read_bytes())


class ResumeSemanticTests(unittest.TestCase):
    def healthy(self, strategy="dca"):
        currency = "FDUSD" if strategy == "grid" else "USDT"
        row = {"source_valid": True, "status": "HEALTHY", "latched": False, "ordinary_entry_allowed": True}
        view = {"mode": "enforce", "portfolio": deepcopy(row), "pairs": {"BTC-" + currency: deepcopy(row), "ETH-" + currency: deepcopy(row)}}
        source = {"last_success_at": NOW, "bots": {}, "continuous_risk": view,
                  "history": [{"phase": "LATCHED", "reason": "fail_closed ownership_deficit"}]}
        snapshot = {"sources": {strategy: source, "inventory": {"generated_at": NOW, "sources_healthy": True,
            "assets": {"BTC": {"ownership_deficit": "0"}}}}}
        if strategy == "grid":
            snapshot["sources"]["runtime_risk"] = {"schema": "runtime-risk-review-v1", "generated_at": NOW, "grid": {"continuous_risk": view, "bot": reviews.GRID,
                "portfolio_recovery": {"phase": "ACTIVE"}, "pair_recovery": {p: {"phase": "ACTIVE"} for p in view["pairs"]},
                "runtime_sha256": SHA, "source_time": NOW, "ledgers": {p: {"base": "0"} for p in view["pairs"]}}}
            source["bots"][reviews.GRID] = {"latest": {"observed_at": NOW, "runtime_state_sha256": SHA,
                "pairs": {p: {"owned_base": "0"} for p in view["pairs"]}}}
            snapshot["sources"]["inventory"]["runtime"] = {"robots": {reviews.GRID: {"running": False}}}
            snapshot["sources"]["inventory"]["assets"] = {asset: {"ownership_deficit": "0", "owners": {"grid:" + reviews.GRID: "0"}} for asset in ("BTC", "ETH")}
        return snapshot

    @patch("management_bot.clients.time.time", return_value=NOW)
    def test_configured_export_cannot_be_missing_bad_stale_or_implicit_off(self, _):
        for fault in ("missing", "bad", "stale", "schema", "mode", "continuous", "pairs"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                healthy = self.healthy("grid")
                for name in ("grid", "dca", "inventory"):
                    payload = healthy["sources"].get(name, {"last_success_at": NOW})
                    if name == "inventory": payload["generated_at"] = NOW
                    (root / (name + ".json")).write_text(json.dumps(payload), encoding="utf-8")
                export = healthy["sources"]["runtime_risk"]
                if fault == "stale": export["generated_at"] = 1
                elif fault == "schema": export["schema"] = "unknown"
                elif fault == "mode": export["grid"]["continuous_risk"].pop("mode")
                elif fault == "continuous": export["grid"]["continuous_risk"] = None
                elif fault == "pairs": export["grid"]["pair_recovery"] = []
                path = root / "runtime.json"
                if fault != "missing": path.write_text("bad" if fault == "bad" else json.dumps(export), encoding="utf-8")
                reader = ContractReader(root / "grid.json", root / "dca.json", root / "inventory.json", path)
                snapshot = reader.snapshot()
                self.assertTrue(snapshot["runtime_risk_required"])
                self.assertTrue(ContractReader.errors_for_strategy(snapshot, "grid"))
                self.assertEqual([], ContractReader.errors_for_strategy(snapshot, "dca"))
                self.assertFalse(ContractReader.resume_allowed("grid", snapshot)[0])

    @patch("management_bot.clients.time.time", return_value=NOW)
    def test_false_latched_and_historical_latched_do_not_block(self, _):
        for strategy in ("grid", "dca"):
            self.assertTrue(ContractReader.resume_allowed(strategy, self.healthy(strategy))[0])

    @patch("management_bot.clients.time.time", return_value=NOW)
    def test_enforce_requires_exact_healthy_complete_scopes(self, _):
        for strategy in ("grid", "dca"):
            for fault in ("missing", "none", "list", "extra", "invalid", "latched", "source", "entry"):
                with self.subTest(strategy=strategy, fault=fault):
                    snapshot = self.healthy(strategy)
                    view = reviews.current_view(strategy, snapshot)
                    if fault == "missing": view["pairs"] = {}
                    elif fault == "none": view["pairs"] = None
                    elif fault == "list": view["pairs"] = []
                    elif fault == "extra": view["pairs"]["OTHER"] = {}
                    elif fault == "invalid": view["portfolio"] = None
                    elif fault == "latched": view["portfolio"]["latched"] = True
                    elif fault == "source": view["portfolio"]["source_valid"] = False
                    elif fault == "entry": view["portfolio"]["ordinary_entry_allowed"] = False
                    self.assertFalse(ContractReader.resume_allowed(strategy, snapshot)[0])

    @patch("management_bot.clients.time.time", return_value=NOW)
    def test_current_faults_and_malformed_contracts_block(self, _):
        for fault in ("tripped", "fail_closed", "EXITING", "COOLDOWN", "REENTRY", "bots", "recovery", "deficit", "old"):
            with self.subTest(fault=fault):
                snapshot = self.healthy()
                source = snapshot["sources"]["dca"]
                if fault in {"tripped", "fail_closed"}: source[fault] = True
                elif fault in {"EXITING", "COOLDOWN", "REENTRY"}: source["bots"] = {"bot": {"recovery": {"phase": fault}}}
                elif fault == "bots": source["bots"] = []
                elif fault == "recovery": source["recovery"] = None
                elif fault == "deficit": snapshot["sources"]["inventory"]["assets"]["BTC"]["ownership_deficit"] = ".001"
                elif fault == "old": source["last_success_at"] = 1
                self.assertFalse(ContractReader.resume_allowed("dca", snapshot)[0])


class RiskReviewCallbackTests(unittest.TestCase):
    def make_bot(self, root, strategy="dca"):
        bot = TradingManagementBot.__new__(TradingManagementBot)
        bot.settings = SimpleNamespace(admin_user_id=7, state_dir=root / "state", reports_root=root / "reports",
            bots=DEFAULT_BOTS, stocks_paper_paused=False, mutations_enabled=True)
        bot.store = BotStore(root / "state" / "bot.sqlite", 60)
        data = fixture(strategy)
        bot.contracts, bot.reports = Mock(), Mock()
        bot.contracts.snapshot.side_effect = lambda: deepcopy(data[0])
        bot.reports.status.side_effect = lambda: deepcopy(data[1])
        bot.telegram = Mock()
        bot.hummingbot = Mock(side_effect=AssertionError("no trading calls"))
        return bot, data

    def callback(self, data, **updates):
        value = {"id": "callback", "from": {"id": 7}, "data": data,
            "message": {"chat": {"id": 7, "type": "private"}, "message_id": 10}}
        value.update(updates)
        return value

    @patch("management_bot.app.time.time", return_value=NOW)
    def test_real_reader_grid_only_export_error_does_not_block_dca_pending_review(self, _):
        for fault in ("missing", "bad"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                bot, data = self.make_bot(root)
                sources = {**data[0]["sources"], "grid": {"last_success_at": NOW, "bots": {}}}
                for name in ("grid", "dca", "inventory"):
                    (root / (name + ".json")).write_text(json.dumps(sources[name]), encoding="utf-8")
                runtime = root / "runtime.json"
                if fault == "bad": runtime.write_text("bad", encoding="utf-8")
                reader = ContractReader(root / "grid.json", root / "dca.json", root / "inventory.json", runtime)
                bot.contracts = reader
                snapshot = reader.snapshot()
                self.assertFalse(ContractReader.resume_allowed("grid", snapshot)[0])
                self.assertTrue(ContractReader.errors_for_strategy(snapshot, "grid"))
                self.assertEqual([], ContractReader.errors_for_strategy(snapshot, "dca"))
                with patch.object(reviews, "read_events", return_value=data[2]):
                    self.assertTrue(bot._risk_review_material("dca_btc")["ready"])
                    bot._handle_callback(1, self.callback("rq:dca_btc"))
                    session = bot.store.active_session(7, 7)
                    self.assertIsNotNone(session)
                    bot._handle_callback(2, self.callback("rc:" + session["session_id"]))
                    files = list((bot.settings.state_dir / "risk_budget_reviews").glob("*.json"))
                    self.assertEqual(1, len(files))
                    self.assertEqual("PENDING_BACKEND_REVIEW", json.loads(files[0].read_text(encoding="utf-8"))["status"])
                    self.assertEqual([], bot.hummingbot.mock_calls)
                # Existing shared sources remain mandatory for DCA, even
                # though its new Grid-only export is an independent source.
                for name in ("grid", "dca", "inventory"):
                    path = root / (name + ".json")
                    before = path.read_bytes()
                    path.unlink()
                    broken = reader.snapshot()
                    self.assertTrue(ContractReader.errors_for_strategy(broken, "dca"))
                    self.assertFalse(build("dca", (broken, data[1], data[2]))["ready"])
                    path.write_bytes(before)
                for common in ({"errors": ["Grid运行风险导出缺失、过期或异常"]},
                               {"errors_by_source": {"unknown": ["Grid运行风险导出缺失、过期或异常"]}}):
                    broken = {**snapshot, **common}
                    self.assertTrue(ContractReader.errors_for_strategy(broken, "dca"))
                    self.assertFalse(build("dca", (broken, data[1], data[2]))["ready"])
                bot.store.close()

    @patch("management_bot.app.time.time", return_value=NOW)
    def test_real_configured_reader_missing_bad_stale_export_blocks_old_mc(self, _):
        for fault in ("missing", "bad", "stale", "schema", "mode", "continuous"):
            for action in ("start", "restart"):
                with self.subTest(fault=fault, action=action), tempfile.TemporaryDirectory() as raw:
                    root = Path(raw)
                    bot, data = self.make_bot(root, "grid")
                    snapshot = ResumeSemanticTests().healthy("grid")
                    for name in ("grid", "dca", "inventory"):
                        value = snapshot["sources"].get(name, {"last_success_at": NOW})
                        if name == "inventory": value["generated_at"] = NOW
                        (root / (name + ".json")).write_text(json.dumps(value), encoding="utf-8")
                    runtime = snapshot["sources"]["runtime_risk"]
                    runtime["grid"]["continuous_risk"] = {"mode": "off"}
                    if fault == "stale": runtime["generated_at"] = 1
                    elif fault == "schema": runtime["schema"] = "bad"
                    elif fault == "mode": runtime["grid"]["continuous_risk"] = {}
                    elif fault == "continuous": runtime["grid"]["continuous_risk"] = []
                    path = root / "runtime.json"
                    if fault != "missing": path.write_text("bad" if fault == "bad" else json.dumps(runtime), encoding="utf-8")
                    bot.contracts = ContractReader(root / "grid.json", root / "dca.json", root / "inventory.json", path)
                    session = bot.store.create_session(7, 7, "maintenance", 10)
                    bot.store.update_session(session["session_id"], step="confirm", payload={"key": "grid", "action": action})
                    bot._handle_callback(10, self.callback("mc:" + session["session_id"]))
                    self.assertEqual([], bot.hummingbot.mock_calls)
                    self.assertFalse((bot.settings.state_dir / "risk_budget_reviews").exists())
                    bot.store.close()

    @patch("management_bot.app.time.time", return_value=NOW)
    def test_restore_routes_to_pending_review_and_duplicate_cannot_start(self, _):
        for strategy, key in (("dca", "dca_btc"), ("grid", "grid")):
            with self.subTest(strategy=strategy), tempfile.TemporaryDirectory() as raw:
                bot, data = self.make_bot(Path(raw), strategy)
                with patch.object(reviews, "read_events", return_value=data[2]):
                    bot._handle_callback(1, self.callback("mt:" + key + ":start"))
                    rows = bot.telegram.edit.call_args.args[3]
                    self.assertTrue(any(c == "rq:" + key for row in rows for _, c in row))
                    self.assertFalse((bot.settings.state_dir / "risk_budget_reviews").exists())
                    bot._handle_callback(2, self.callback("rq:" + key))
                    session = bot.store.active_session(7, 7)
                    confirm = "rc:" + session["session_id"]
                    bot._handle_callback(3, self.callback(confirm))
                    bot._handle_callback(4, self.callback(confirm))
                    files = list((bot.settings.state_dir / "risk_budget_reviews").glob("*.json"))
                    self.assertEqual(1, len(files))
                    value = json.loads(files[0].read_text(encoding="utf-8"))
                    self.assertEqual("PENDING_BACKEND_REVIEW", value["status"])
                    self.assertFalse(value["execution_authorized"])
                    self.assertFalse(value["backend_available"])
                    self.assertEqual([], bot.hummingbot.mock_calls)
                bot.store.close()

    @patch("management_bot.app.time.time", return_value=NOW)
    def test_changed_data_owner_message_and_expired_confirmation_refuse(self, _):
        for fault in ("economics", "gate", "user", "chat", "message", "ttl", "missing"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as raw:
                bot, data = self.make_bot(Path(raw))
                with patch.object(reviews, "read_events", return_value=data[2]):
                    bot._handle_callback(1, self.callback("rq:dca_btc"))
                    session = bot.store.active_session(7, 7)
                    callback = self.callback("rc:" + session["session_id"])
                    if fault == "economics": data[0]["sources"]["inventory"]["assets"]["BTC"]["owners"]["dca:" + reviews.DCA["BTC-USDT"]] = "1"
                    elif fault == "gate": data[1]["robots"][0]["gate_statuses"][0]["buy_enabled"] = False
                    elif fault == "user": callback["from"]["id"] = 8
                    elif fault == "chat": callback["message"]["chat"]["id"] = 8
                    elif fault == "message": callback["message"]["message_id"] = 11
                    elif fault == "ttl":
                        bot.store.db.execute("UPDATE sessions SET expires_at=1"); bot.store.db.commit()
                    elif fault == "missing": data[0]["sources"]["dca"]["continuous_risk_states"] = {}
                    bot._handle_callback(2, callback)
                    self.assertFalse((bot.settings.state_dir / "risk_budget_reviews").exists())
                    self.assertEqual([], bot.hummingbot.mock_calls)
                bot.store.close()

    @patch("management_bot.app.time.time", return_value=NOW)
    def test_stale_maintenance_confirmation_cannot_bypass_budget(self, _):
        with tempfile.TemporaryDirectory() as raw:
            bot, data = self.make_bot(Path(raw))
            with patch.object(reviews, "read_events", return_value=data[2]):
                result, rows = bot._confirm_maintenance("dca_btc", "start", request_id="old")
                self.assertIn("未恢复交易", result)
                self.assertFalse(any(c.startswith("c:") for row in rows for _, c in row))
                self.assertEqual([], bot.hummingbot.mock_calls)
            bot.store.close()

    def test_immutable_request_idempotency_preserves_hwm_and_loss(self):
        with tempfile.TemporaryDirectory() as raw:
            review = build("dca", fixture())
            first = reviews.record_request(Path(raw), review, session_id="session", user_id=7, chat_id=7, message_id=10, now=NOW)
            second = reviews.record_request(Path(raw), review, session_id="session", user_id=7, chat_id=7, message_id=10, now=NOW+1)
            third = reviews.record_request(Path(raw), review, session_id="other-session", user_id=7, chat_id=7, message_id=11, now=NOW+2)
            self.assertEqual(first, second)
            self.assertEqual(first, third)
            self.assertEqual(review["content"]["budgets"], first["material"]["budgets"])
            self.assertIsNone(first["material"]["new_budget"])
            self.assertEqual(1, len(list(Path(raw).glob("*.json"))))
