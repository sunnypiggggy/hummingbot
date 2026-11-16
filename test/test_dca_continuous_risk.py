"""Actual DCA cycle/creation gates integrate cumulative budgets without forced exits on missing data."""
from contextlib import closing
from copy import deepcopy
import importlib
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

from decimal import Decimal
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "live_guard"), str(ROOT / "scripts")]
from dca_live_guard import Guard
from dca_live_common import LIVE_PAIRS, live_controller_config
from risk_recovery import active_state
from continuous_risk_budget import bootstrap_continuous_risk, canonical_sha256, policy_for, prepare_continuous_candidate

SHA = "a" * 64


def anchor(scope, owner, capital):
    policy = policy_for("dca", scope)
    history = {"schema": "continuous-risk-history-v1", "owner": owner, "quote_asset": "USDT",
        "policy_sha256": canonical_sha256(policy), "complete": True, "cashflows_complete": True, "gaps": [],
        "source_evidence": [{"kind": "synthetic_verified_ledger", "sha256": SHA}], "observations": [],
        "opening": {"verified": True, "evidence_sha256": SHA, "observed_at": "100", "equity": str(capital),
                    "units": str(capital), "initial_equity_quote": str(capital), "high_water_nav": "1",
                    "net_external_cashflow_quote": "0", "historical_max_loss_quote": "0",
                    "prior_budget_breached": False, "applied_cashflows": {}}}
    candidate = prepare_continuous_candidate(history, policy=policy, owner=owner, quote_asset="USDT")
    approval = {"type": "explicit_risk_budget_review", "approved": True, **candidate["identity"],
                "candidate_sha256": candidate["candidate_sha256"], "history_sha256": candidate["history_sha256"],
                "equity": str(capital), "units": str(capital), "reviewer": "test", "authorization_ref": "test-review",
                "authorization_sha256": SHA, "approved_at": "100"}
    return bootstrap_continuous_risk(candidate, approval, now=100)


class Cycle:
    def __init__(self, tmp, mode="enforce", anchored=True):
        self.now = 200.0
        self.equities = {p: Decimal("190") for p in LIVE_PAIRS}
        self.source_delay = 0
        self.invalid_source = None
        self.updates = []
        self.runtime_profiles = {}
        self.profiles = {}
        self.ack_supported = True
        self.guard = g = Guard.__new__(Guard)
        g.continuous_risk_mode = mode
        g.continuous_risk_bootstrap_path = ""
        g.continuous_risk_bootstrap_sha256 = ""
        g.state_path = tmp / "guard.json"
        g.state = {"bots": {}, "gate_aggregate": {}}
        self.inventory = tmp / "account_inventory.json"
        g.inventory_ledger = SimpleNamespace(status_path=self.inventory)
        g.auto_reentry_enabled = True
        g.mechanisms = {name: False for name in ("strategy_loss_breaker", "strategy_drawdown_breaker",
                                                "portfolio_loss_breaker", "portfolio_drawdown_breaker", "position_protection")}
        g.mechanisms.update(fomc_gate=True, v22_weekly_buy_gate=True)
        g.runtime_errors = Mock()
        g._observe_v22_contract = Mock()
        g._recover_pending_exit_fills = Mock()
        g._reconcile_account_inventory = lambda **kwargs: self.publish_inventory()
        g._record_read_retry_events = Mock()
        g._write_macro_telemetry = Mock()
        g._consume_position_stop_event = lambda *args: (None, False)
        g._executor_counts = lambda *args: {"active_buy_executors": 0, "open_orders": 0}
        g._clear_integrity_failure = Mock()
        g._macro_gate = lambda: {"healthy": True, "buy_enabled": True, "sell_enabled": True, "reason": "clear"}
        g._v21_gate = lambda: {"healthy": True, "schema": "test", "pairs": {
            p: {"buy_enabled": True, "execution_authorized": True, "force_exit": False,
                "source_pair": p.replace("USDT", "FDUSD"), "reason": "clear"} for p in LIVE_PAIRS}}
        g._quote_budget_status = lambda required, **kwargs: {"buy_ready": True, "reason": "ready", "free_quote": "1000", "required_quote": str(required)}
        g._audit = Mock()
        # The actual cycle, trigger, gate writer and cumulative engine run. The
        # original economic step is separately exercised by exit/reentry tests.
        g._process_recoverable_step = Mock()
        g.emergency_exchange = Mock()
        for name in ("market_order", "cancel_all_orders", "account_balances", "open_orders"):
            getattr(g.emergency_exchange, name).side_effect = AssertionError("no economic/network boundary in cycle harness")
        for pair, spec in LIVE_PAIRS.items():
            g.state["bots"][spec.bot_name] = {"pair": pair, "tripped": False,
                "equity_accounting_version": "owned-inventory-mtm-v1", "pnl_offset_quote": "-40", "recovery": active_state()}
            directory = tmp / spec.bot_name
            database = directory / "data" / "bot.sqlite"
            database.parent.mkdir(parents=True)
            profile = live_controller_config(pair)
            profile.update(continuous_entry_enabled=True, macro_decision_id="initial")
            profile_path = directory / "conf" / "controllers" / (profile["id"] + ".yml")
            profile_path.parent.mkdir(parents=True)
            profile_path.write_text(yaml.safe_dump(profile), encoding="utf-8")
            with closing(sqlite3.connect(database)) as conn, conn:
                conn.execute("CREATE TABLE Controllers (id TEXT,config TEXT,timestamp REAL)")
                conn.execute("INSERT INTO Controllers VALUES(?,?,?)", (profile["id"], json.dumps(profile), 1))
            self.profiles[spec.bot_name] = (database, profile_path)
            self.runtime_profiles[spec.bot_name] = deepcopy(profile)
        g._database = lambda bot: self.profiles[bot][0]
        g._snapshot = self.snapshot
        g.api = SimpleNamespace(status=self.status, update_controller=self.update)
        if anchored:
            g.state["continuous_risk_states"] = {"pairs": {
                p: anchor("pair", "dca:" + spec.bot_name, 190) for p, spec in LIVE_PAIRS.items()},
                "portfolio": anchor("portfolio", "dca:portfolio", 380)}

    def publish_inventory(self):
        assets = {pair.split("-")[0]: {"owners": {"dca:" + spec.bot_name: "1"}, "ownership_deficit": "0"}
                  for pair, spec in LIVE_PAIRS.items()}
        self.inventory.write_text(json.dumps({"generated_at": self.now, "sources_healthy": True,
                                             "evidence_sha256": SHA, "assets": assets}), encoding="utf-8")

    def snapshot(self, bot, pair):
        self.now += self.source_delay
        row = {"pair": pair, "database": str(self.profiles[bot][0]), "mark_price": "95", "owned_base": "1",
               "net_base": "0", "quote_balance": str(self.equities[pair] - 95),
               "owned_inventory_mtm_quote": "95", "pnl_quote": str(self.equities[pair] - 190),
               "observed_at": self.now, "database_event_at": self.now, "reconciliation_status": "RECONCILED"}
        if self.invalid_source == "stale": row["observed_at"] -= 91
        if self.invalid_source == "owner": row["owned_base"] = "2"
        if self.invalid_source == "nonfinite": row["observed_at"] = float("nan")
        return row

    def status(self):
        data = {}
        for bot, profile in self.runtime_profiles.items():
            custom = {k: profile[k] for k in ("macro_buy_enabled", "macro_sell_enabled", "macro_decision_id")}
            if self.ack_supported:
                custom.update(continuous_entry_enabled=profile["continuous_entry_enabled"], continuous_gate_observed_at=self.now)
            data[bot] = {"performance": {profile["id"]: {"custom_info": custom}}}
        return {"data": data}

    def update(self, bot, controller, profile):
        assert controller == self.runtime_profiles[bot]["id"]
        self.updates.append((bot, deepcopy(profile)))
        self.profiles[bot][1].write_text(yaml.safe_dump(profile), encoding="utf-8")
        return {"success": True}

    def consume(self):
        for bot, (_, path) in self.profiles.items():
            self.runtime_profiles[bot] = yaml.safe_load(path.read_text(encoding="utf-8"))

    def tick(self):
        with patch.object(importlib.import_module(Guard.__module__).time, "time", side_effect=lambda: self.now):
            self.guard.cycle()
        self.now += 1
        return self.guard.state["gate_aggregate"]["bots"]


@pytest.mark.parametrize("mode", ["off", "observe"])
def test_off_and_observe_leave_existing_controller_permissions_and_offsets_unchanged(tmp_path, mode):
    c = Cycle(tmp_path, mode)
    c.equities = {p: Decimal("100") for p in LIVE_PAIRS}
    states = deepcopy(c.guard.state.get("continuous_risk_states"))
    gates = c.tick()
    assert all(v["buy_enabled"] and v["sell_enabled"] for v in gates.values())
    assert not c.updates
    assert all(b["pnl_offset_quote"] == "-40" and b["recovery"]["phase"] == "ACTIVE" for b in c.guard.state["bots"].values())
    if mode == "off": assert c.guard.state["continuous_risk_states"] == states
    else: assert c.guard.state["continuous_risk"]["portfolio"]["latched"]


@pytest.mark.parametrize("bad", [None, [], "corrupt", {"pairs": "bad", "portfolio": None}])
def test_enforce_missing_or_malformed_anchor_disables_creation_without_forcing_existing_exit(tmp_path, bad):
    c = Cycle(tmp_path, anchored=False)
    if bad is not None: c.guard.state["continuous_risk_states"] = deepcopy(bad)
    gates = c.tick()
    assert all(not v["buy_enabled"] and not v["sell_enabled"] for v in gates.values())
    assert all(p["macro_buy_enabled"] and p["macro_sell_enabled"] and p["continuous_entry_enabled"] is False for _, p in c.updates)
    assert all(b["recovery"]["phase"] == "ACTIVE" for b in c.guard.state["bots"].values())
    assert all(not v["controller_applied"] for v in gates.values())  # YAML write is not runtime consumption.
    c.consume()
    gates = c.tick()
    assert all(v["controller_applied"] and v["controller_actual_buy_enabled"] and v["controller_actual_sell_enabled"] for v in gates.values())
    assert all(not v["buy_enabled"] and not v["sell_enabled"] for v in gates.values())
    if bad is not None: assert c.guard.state["continuous_risk_states"] == bad
    c.guard.emergency_exchange.market_order.assert_not_called()


@pytest.mark.parametrize("bad", [[], "bad", {"pairs": 4}])
def test_observe_corrupt_state_is_data_unavailable_without_guard_failure_or_trade_change(tmp_path, bad):
    c = Cycle(tmp_path, mode="observe")
    c.guard.state["continuous_risk_states"] = deepcopy(bad)
    gates = c.tick()
    assert all(v["buy_enabled"] and v["sell_enabled"] for v in gates.values())
    assert c.guard.state["continuous_risk_states"] == bad
    assert c.guard.state.get("last_monitor_error") is None
    assert not c.updates


@pytest.mark.parametrize("fault", ["stale", "owner", "nonfinite"])
def test_bad_current_economic_evidence_blocks_only_new_creation_without_liquidation(tmp_path, fault):
    c = Cycle(tmp_path)
    c.invalid_source = fault
    c.tick()
    assert all(row["status"] == "DATA_UNAVAILABLE" for row in c.guard.state["continuous_risk"]["pairs"].values())
    assert all(b["recovery"]["phase"] == "ACTIVE" for b in c.guard.state["bots"].values())
    c.guard.emergency_exchange.market_order.assert_not_called()


def test_cumulative_risk_uses_economic_equity_not_reset_episode_pnl_and_persists_latch(tmp_path):
    c = Cycle(tmp_path)
    for equity in (Decimal("184"), Decimal("180"), Decimal("174")):
        c.equities["BTC-USDT"] = equity
        c.tick()
        # Simulate legitimate recovery offsets and a process serialization cycle.
        c.guard.state = json.loads(c.guard.state_path.read_text(encoding="utf-8"))
        for bot in c.guard.state["bots"].values(): bot["pnl_offset_quote"] = "123"
    decision = c.guard.state["continuous_risk"]["pairs"]["BTC-USDT"]
    assert decision["loss_quote"] == "16" and decision["latched"]
    bot = c.guard.state["bots"][LIVE_PAIRS["BTC-USDT"].bot_name]
    assert bot["recovery"]["phase"] == "EXITING" and bot["recovery"]["latch_after_exit"] is True
    original = {key: bot["recovery"][key] for key in ("triggered_at", "mechanism", "scope")}
    c.equities["BTC-USDT"] = Decimal("220")
    c.tick()
    assert c.guard.state["continuous_risk"]["pairs"]["BTC-USDT"]["latched"]
    assert all(bot["recovery"][key] == value for key, value in original.items())
    assert not c.guard._continuous_gate_allowed("BTC-USDT")


def test_delayed_but_fresh_snapshot_is_measured_after_reads_not_frozen_cycle_start(tmp_path):
    c = Cycle(tmp_path)
    c.source_delay = 4
    c.tick()
    assert all(v["source_valid"] for v in c.guard.state["continuous_risk"]["pairs"].values())
    assert c.guard.state["continuous_risk"]["portfolio"]["source_valid"]


def test_old_controller_without_runtime_ack_is_never_claimed_applied(tmp_path):
    c = Cycle(tmp_path)
    c.ack_supported = False
    gates = c.tick()
    assert all(not v["controller_applied"] and v["continuous_controller_applied"] is False for v in gates.values())


def test_controller_creation_field_is_consumed_by_real_config_reload_and_does_not_early_stop(tmp_path):
    from hummingbot.core.data_type.common import TradeType
    from hummingbot.strategy.strategy_v2_base import StrategyV2Base, StrategyV2ConfigBase
    with patch.dict(sys.modules, {"pandas_ta": importlib.util.module_from_spec(importlib.machinery.ModuleSpec("pandas_ta", None))}):
        from controllers.market_making.dman_maker_v3_macro import DManMakerV3Macro, DManMakerV3MacroConfig
    profile = live_controller_config("BTC-USDT")
    config = DManMakerV3MacroConfig(**profile)
    controller = DManMakerV3Macro.__new__(DManMakerV3Macro)
    controller.config = config
    controller._sell_trend_blocked = False
    controller.executors_info = [SimpleNamespace(id="existing-buy", is_active=True, side=TradeType.BUY)]
    path = tmp_path / "controller.yml"
    profile["continuous_entry_enabled"] = False
    path.write_text(yaml.safe_dump(profile), encoding="utf-8")
    strategy = SimpleNamespace(config=StrategyV2ConfigBase(controllers_config=[str(path)]),
        _last_config_update_ts=0, config_update_interval=10, current_timestamp=11, controllers={config.id: controller})
    StrategyV2Base.update_controllers_configs(strategy)
    assert controller.config.continuous_entry_enabled is False
    assert not controller.creation_side_enabled(TradeType.BUY)
    assert not controller.creation_side_enabled(TradeType.SELL)
    assert controller.executors_to_early_stop() == []
    # An older macro writer omitting this field cannot reopen live creation.
    older_profile = {key: value for key, value in profile.items() if key != "continuous_entry_enabled"}
    controller.update_config(DManMakerV3MacroConfig(**older_profile))
    assert controller.config.continuous_entry_enabled is False
    assert not controller.creation_side_enabled(TradeType.BUY)
    assert controller.executors_to_early_stop() == []
    # An actual protective macro/risk gate retains its existing closing authority.
    profile["macro_buy_enabled"] = False
    path.write_text(yaml.safe_dump(profile), encoding="utf-8")
    strategy.current_timestamp = 22
    StrategyV2Base.update_controllers_configs(strategy)
    assert len(controller.executors_to_early_stop()) == 1
