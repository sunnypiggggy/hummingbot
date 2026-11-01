"""Economic and state-machine scenarios; no credentials or exchange connections."""
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pytest

from live_guard.account_inventory import UnifiedInventoryLedger
from sac_runtime.broker import HummingbotBroker, MockBroker
from sac_runtime.contracts import ExchangeRules, Fees, Market, OWNER, RECIPE, RuntimeConfig, dec, digest
from sac_runtime.control import submit_request
from sac_runtime.execution import ExecutionEngine, SharedBridge
from sac_runtime.ledger import Ledger
from sac_runtime.model import daily_features, market_features, sha256_file, validate_manifest, feature_code_sha256
from sac_runtime.service import RuntimeService, self_test, server_for, write_json


def run(coroutine):
    return asyncio.run(coroutine)


def rules():
    return ExchangeRules(dec(".01"), dec(".0001"), dec(".0001"), dec("1000"), dec("5"), dec("9000000"), ("EXPIRE_TAKER",))


def zero_fees(now):
    return Fees(0, 0, ".001", ".001", now, False)


class Harness:
    def __init__(self, directory):
        self.now = time.time()
        self.account = "scenario-owned-account"
        self.config = RuntimeConfig.from_mapping({"mode": "PAPER", "account_fingerprint": self.account})
        self.ledger = Ledger(directory / "sac", account_fingerprint=self.account)
        self.shared = UnifiedInventoryLedger(directory / "shared")
        self.shared.bind_account(self.account)
        self.shared.register_allocation(OWNER, "FDUSD", 200, "test-fund", self.account, account_free=200)
        self.ledger.set("funding_registered", True)
        self.broker = MockBroker()
        self.bridge = SharedBridge(self.shared, self.ledger, self.config)
        self.engine = ExecutionEngine(self.ledger, self.broker, rules(), config=self.config, shared=self.bridge)
        self.ledger.publish()
        self.bridge.flush()
        self.guard()

    def guard(self):
        wallet = self.ledger.available()
        self.shared.heartbeat_capability("guard", self.account, "test-guard")
        self.shared.heartbeat_capability("grid-fdusd", self.account, "a" * 64, proof={
            "protocol": "registered-owner-v1", "enabled": True, "process_identity": "mock-grid:1",
            "hook_sha256": "b" * 64, "loaded_source_sha256": "a" * 64})
        self.shared.reconcile(account_fingerprint=self.account, balances={
            "ETH": {"total": str(wallet["eth"]), "free": str(wallet["available_eth"]), "locked": str(wallet["eth"] - wallet["available_eth"])},
            "BTC": {"total": "0", "free": "0", "locked": "0"},
            "FDUSD": {"total": str(wallet["cash"]), "free": str(wallet["available_cash"]), "locked": str(wallet["cash"] - wallet["available_cash"])}},
            ownership={"ETH": {}, "BTC": {}}, open_order_counts={"ETHFDUSD": len(self.ledger.active_orders())},
            sources_healthy=True, evidence_sha256="isolated-source", now=time.time())

    def intent(self, *, quantity=".09", side="BUY", now=None):
        now = self.now if now is None else now
        day = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
        return self.ledger.create_intent(day=day, side=side, quantity=quantity,
                                         target_weight=".9", not_before=now - 1, expires=now + 86400, now=now)

    def tick(self, *, now=None, bid=2000, ask=2000, fees=True, enabled=True):
        now = self.now if now is None else now
        self.guard()
        return run(self.engine.tick(Market(bid, ask, now), zero_fees(now) if fees is True else fees, now,
                                    trading_enabled=enabled, protective_enabled=True))


@pytest.fixture
def harness(tmp_path):
    return Harness(tmp_path)


def owned_buy(ledger, *, quantity=".05", price="2000", fee="0", fee_asset="FDUSD", client="sac-hand"):
    ledger.reserve_order(client_id=client, intent_id="manual-test", side="BUY", kind="LIMIT_MAKER",
                         quantity=quantity, price=price, maximum_cost=dec(quantity) * dec(price) + dec(fee), now=time.time())
    fill = dict(trade_id=client + "-fill", client_id=client, side="BUY", quantity=quantity,
                quote=str(dec(quantity) * dec(price)), fee=fee, fee_asset=fee_asset, maker=True, timestamp=time.time())
    ledger.apply_fill(fill)
    return fill


@pytest.mark.parametrize("changes", [{"symbol": "ETHUSDT"}, {"pair": "ETC-FDUSD"}, {"initial_capital": "201"},
                                     {"cash_floor": ".01"}, {"reprice_seconds": 29}, {"public_api_base": "http://localhost"},
                                     {"allow_live": "false"}, {"allow_live": 1}])
def test_config_rejects_unapproved_scope(changes):
    with pytest.raises(ValueError):
        RuntimeConfig.from_mapping(changes)


def test_account_bootstrap_is_not_a_live_allocation(tmp_path):
    service = RuntimeService(RuntimeConfig(), tmp_path)
    state = service.status()
    assert state["mode"] == "STOPPED"
    assert not state["account_funded"] and state["ledger"]["cash"] == 200
    assert state["private_requests"] == state["economic_requests"] == 0
    assert not state["normal_orders_enabled"] and not state["protective_exit_authorized"]
    run(service.run_once())
    assert service.broker is None


def test_stopped_service_reads_only_verified_model_metadata(tmp_path, monkeypatch):
    path, manifest = manifest_at(tmp_path)
    def forbidden_constructor(*_args, **_kwargs):
        raise AssertionError("STOPPED metadata must not construct native inference or exchange clients")
    monkeypatch.setattr("sac_runtime.service.NativePolicy", forbidden_constructor)
    monkeypatch.setattr("sac_runtime.service.HummingbotBroker.from_secret", forbidden_constructor)
    service = RuntimeService(RuntimeConfig.from_mapping({"model_manifest": str(path)}), tmp_path / "state")
    state = service.status()
    assert state["model"]["model_sha256"] == manifest["model_sha256"]
    assert state["model"]["dataset_sha256"] == manifest["dataset_sha256"]
    assert state["model_verification"]["state"] == "VERIFIED_METADATA_ONLY"
    assert state["model_verification"]["valid"] and not state["model_verification"]["native_policy_loaded"]
    assert state["mode"] == "STOPPED" and state["private_requests"] == state["economic_requests"] == 0
    assert service.policy is None and service.broker is None


def test_stopped_service_reports_corrupt_bundle_as_invalid_not_present(tmp_path):
    path, manifest = manifest_at(tmp_path)
    (tmp_path / "model.zip").write_bytes(b"corrupt-model-bytes")
    service = RuntimeService(RuntimeConfig.from_mapping({"model_manifest": str(path)}), tmp_path / "state")
    state = service.status()
    assert state["model"] is None
    assert state["model_verification"]["state"] == "INVALID" and not state["model_verification"]["valid"]
    assert "Model bytes differ" in state["model_verification"]["reason"]
    assert "MODEL_BUNDLE_INVALID" in service.readiness_reasons()
    assert state["private_requests"] == state["economic_requests"] == 0


def test_read_only_http_has_no_mutating_control(tmp_path):
    service = RuntimeService(RuntimeConfig(), tmp_path)
    server = server_for(service, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    root = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(root + "/status") as response:
            state = json.load(response)
        assert state["mode"] == "STOPPED" and state["economic_requests"] == 0
        with pytest.raises(HTTPError) as error:
            urlopen(Request(root + "/status", data=b"{}", method="POST"))
        assert error.value.code == 405
    finally:
        server.shutdown()
        server.server_close()


def test_restart_cannot_rearm_saved_live_mode(tmp_path):
    ledger = Ledger(tmp_path)
    ledger.set("mode", "LIVE")
    service = RuntimeService(RuntimeConfig(), tmp_path)
    assert service.status()["mode"] == "STOPPED" and service.broker is None


def test_local_arm_requires_explicit_live_switches(tmp_path):
    with pytest.raises(ValueError):
        submit_request(tmp_path, "arm", config=RuntimeConfig(), acknowledge="ARM_ETH_FDUSD_200")
    assert not (tmp_path / "control_request.json").exists()
    with pytest.raises(RuntimeError):
        HummingbotBroker.from_secret("never-read", live_authorized=False)


def test_leftover_arm_request_is_not_consumed_on_restart(tmp_path):
    write_json(tmp_path / "control_request.json", {"request_id": "old", "created_at": time.time() - 10,
                                                 "command": "arm", "acknowledge": "ARM_ETH_FDUSD_200"})
    service = RuntimeService(RuntimeConfig(), tmp_path)
    run(service.run_once())
    assert service.broker is None and not (tmp_path / "control_receipt.json").exists()


def test_cash_eth_fees_and_duplicate_fill_are_exact(tmp_path):
    ledger = Ledger(tmp_path)
    fill = owned_buy(ledger, quantity=".05", price="2000", fee=".1")
    assert ledger.wallet()["cash"] == dec("99.9") and ledger.wallet()["eth"] == dec(".05")
    assert ledger.apply_fill(fill) is False
    fill["quantity"] = ".0500"
    assert ledger.apply_fill(fill) is False
    fill["quote"] = "100.01"
    with pytest.raises(RuntimeError):
        ledger.apply_fill(fill)
    assert ledger.wallet()["cash"] == dec("99.9")


def test_buy_fee_in_base_reduces_owned_eth(tmp_path):
    ledger = Ledger(tmp_path)
    owned_buy(ledger, quantity=".05", price="2000", fee=".00005", fee_asset="ETH")
    assert ledger.wallet()["eth"] == dec(".04995") and ledger.wallet()["cash"] == 100


def test_third_asset_fee_is_recorded_and_blocks_accounting(tmp_path):
    ledger = Ledger(tmp_path)
    owned_buy(ledger, fee=".0001", fee_asset="BNB")
    assert not ledger.wallet()["accounting_healthy"]
    assert ledger.status()["fees_by_asset"]["BNB"] == dec(".0001")


def test_no_borrowing_or_foreign_inventory_sale(tmp_path):
    ledger = Ledger(tmp_path)
    for side, quantity, cost in [("BUY", ".2", "400"), ("SELL", ".01", "0")]:
        with pytest.raises(ValueError):
            ledger.reserve_order(client_id="sac-invalid", intent_id="bad", side=side, kind="LIMIT_MAKER",
                                 quantity=quantity, price="2000", maximum_cost=cost, now=time.time())
    assert ledger.wallet()["cash"] == 200 and ledger.wallet()["eth"] == 0


def test_partial_fill_cancellation_retains_only_actual_inventory(harness):
    h = harness
    h.intent()
    assert h.tick() == "SUBMITTED"
    client_id = h.ledger.active_orders()[0]["client_id"]
    h.broker.fill(client_id, quantity=".04", price=2000)
    run(h.engine.reconcile(h.now + 1))
    assert h.ledger.wallet()["cash"] == 120 and h.ledger.wallet()["eth"] == dec(".04")
    assert h.ledger.available()["available_cash"] == 20
    run(h.engine.cancel_own_orders(h.now + 2))
    assert h.ledger.available()["available_cash"] == 120
    assert len(h.ledger.orders()) == 1 and h.ledger.status()["fill_count"] == 1


def test_unknown_submit_is_queried_without_second_submission(harness):
    h = harness
    h.intent()
    h.broker.uncertain_next_submit = True
    assert h.tick() == "ORDER_UNKNOWN"
    assert h.ledger.active_orders()[0]["status"] == "UNKNOWN"
    run(h.engine.reconcile(h.now + 1))
    assert h.ledger.active_orders()[0]["status"] == "NEW"
    h.tick(now=h.now + 2)
    assert h.broker.mock_requests == 1 and len(h.ledger.orders()) == 1


def test_changed_price_waits_30_seconds_then_confirms_cancel(harness):
    h = harness
    h.intent()
    h.tick()
    assert h.tick(now=h.now + 10, bid=1999, ask=1999) == "RESTING"
    assert h.tick(now=h.now + 31, bid=1999, ask=1999) == "REPRICE_CANCELED"
    assert not h.ledger.active_orders()
    assert h.tick(now=h.now + 32, bid=1999, ask=1999) == "SUBMITTED"
    assert len(h.ledger.orders()) == 2


def test_cancel_uncertainty_prevents_new_order(harness):
    h = harness
    h.intent()
    h.tick()
    h.broker.uncertain_next_cancel = True
    assert h.tick(now=h.now + 31, bid=1999, ask=1999) == "PAUSED"
    assert h.ledger.active_orders()[0]["status"] == "UNKNOWN"
    assert len(h.ledger.orders()) == 1


def test_fee_change_cancels_only_owned_order(harness):
    h = harness
    h.intent()
    h.tick()
    h.broker.foreign_orders = [{"client_id": "grid-maker", "side": "SELL", "price": "2100"}]
    bad_fees = Fees(".001", 0, ".001", ".001", h.now + 1, False)
    assert h.tick(now=h.now + 1, fees=bad_fees) == "PAUSED"
    assert not h.ledger.active_orders()
    assert h.broker.foreign_orders[0]["client_id"] == "grid-maker"


def test_stale_market_cancels_known_owned_orders(harness):
    h = harness
    h.intent()
    h.tick()
    h.guard()
    outcome = run(h.engine.tick(Market(2000, 2000, h.now - 30), zero_fees(h.now), h.now,
                                 trading_enabled=True, protective_enabled=True))
    assert outcome == "PAUSED" and not h.ledger.active_orders()


def test_daily_target_is_not_repeated_after_completion(harness):
    h = harness
    h.intent(quantity=".09")
    h.tick()
    order = h.ledger.active_orders()[0]
    h.broker.fill(order["client_id"], quantity=".09", price=2000)
    run(h.engine.reconcile(h.now + 1))
    assert h.tick(now=h.now + 2, bid=2500, ask=2500) == "WAITING_DAILY_SIGNAL_OR_BUY_HOUR"
    assert len(h.ledger.orders()) == 1


def test_minimum_notional_does_not_round_up_budget(harness):
    harness.intent(quantity=".00249")
    assert harness.tick() == "WAITING"
    assert not harness.ledger.active_orders() and harness.ledger.wallet()["cash"] == 200


def test_foreign_sac_prefix_does_not_bypass_stp(harness):
    h = harness
    h.intent()
    h.broker.foreign_orders = [{"client_id": "sac-other-owner", "side": "SELL", "price": "1999"}]
    assert h.tick() == "WAITING"
    assert h.engine.last_reasons == ["OTHER_OWNER_STP_CONFLICT"]
    assert not h.ledger.active_orders()


def test_other_guard_asset_lease_blocks_buy_submission(harness):
    h = harness
    h.intent()
    assert h.shared.acquire_lease("ETH", "grid-guard", ttl_seconds=30)
    assert h.tick() == "WAITING_ASSET_LEASE"
    assert not h.ledger.active_orders() and h.broker.mock_requests == 0


def test_actual_maker_fee_discrepancy_is_persistent(harness):
    h = harness
    h.intent()
    h.tick()
    order = h.ledger.active_orders()[0]
    h.broker.fill(order["client_id"], quantity=".01", price=2000, fee=".02")
    run(h.engine.reconcile(h.now + 1))
    assert h.ledger.get("maker_execution_violation") is True
    assert h.tick(now=h.now + 2) == "PAUSED"
    assert "ACTUAL_MAKER_EXECUTION_OR_FEE_VIOLATION" in h.engine.last_reasons
    assert h.ledger.wallet()["cash"] == dec("179.98")


def test_drawdown_lock_survives_restart_and_requires_flat_review(tmp_path):
    ledger = Ledger(tmp_path)
    owned_buy(ledger)
    ledger.mark(2000, 2000, ".001")
    result = ledger.mark(1000, 1000, ".001")
    assert result["risk_locked"] and result["drawdown"] > dec(".1")
    restarted = Ledger(tmp_path)
    assert restarted.wallet()["risk_locked"]
    with pytest.raises(RuntimeError):
        restarted.reset_risk(acknowledge="I_REVIEWED_SAC_ETH_FDUSD_RISK")


def test_full_real_shared_protocol_mock_proof(tmp_path):
    receipt = run(self_test(tmp_path))
    assert receipt["passed"] and receipt["private_requests"] == receipt["economic_requests"] == 0
    assert receipt["final_cash"] == "159.96" and receipt["risk_lock_persisted"]


def sample_hourly():
    index = pd.date_range("2025-01-01", periods=210 * 24, freq="h", tz="UTC")
    close = 2000 + np.arange(len(index)) * .015 + np.sin(np.arange(len(index)) / 31)
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                         "close": close, "volume": 100 + np.cos(np.arange(len(index)) / 17)}, index=index)


def test_features_ignore_all_future_rows():
    frame = sample_hourly()
    decision = frame.index[200 * 24]
    full = market_features(frame, decision)
    truncated = market_features(frame.loc[frame.index < decision], decision)
    np.testing.assert_array_equal(full, truncated)
    frame.loc[frame.index >= decision, "close"] = 999999
    np.testing.assert_array_equal(full, market_features(frame, decision))
    obs = daily_features(frame, decision, cash=200, eth=0, high_water=200)
    assert obs.dtype == np.float32 and obs.shape == (13,) and obs[-3:].tolist() == [0, 1, 0]


def test_features_reject_missing_hour_and_missing_volume():
    frame = sample_hourly()
    decision = frame.index[200 * 24]
    with pytest.raises(ValueError):
        market_features(frame.drop(frame.index[5]), decision)
    frame.iloc[100, frame.columns.get_loc("volume")] = np.nan
    with pytest.raises(ValueError):
        market_features(frame, decision)


def manifest_at(tmp_path):
    model = tmp_path / "model.zip"
    model.write_bytes(b"fixture-not-loaded-native")
    value = dict(schema="eth-fdusd-sac-model-v1", symbol="ETHFDUSD", quote="FDUSD",
                 trained_symbol="ETHFDUSD", source_dataset_symbol="ETHFDUSD", feature_inputs=["ETHFDUSD"],
                 algorithm="sac", observation_dim=13, action_dim=1, feature_version="eth-fdusd-daily13-v1",
                 deterministic=True, independent_account=True, timesteps=32768, seed=0, primary_candidate=True,
                 hyperparameters=RECIPE, capital_quote=200, training_costs={"fee": .001, "slippage": .0002},
                 model_file="model.zip", model_sha256=sha256_file(model), dataset_sha256="a" * 64,
                 feature_source_sha256="b" * 64, training_start="2024-02-21T00:00:00Z", training_end="2026-05-01T00:00:00Z",
                 runtime_feature_code_sha256=feature_code_sha256(),
                 validation_start="2026-05-01T00:00:00Z", validation_end="2026-08-01T00:00:00Z",
                 evaluation_start="2026-08-01T00:00:00Z", evaluation_end="2026-10-31T00:00:00Z")
    path = tmp_path / "manifest.json"
    write_json(path, value)
    return path, value


@pytest.mark.parametrize("changes", [{"symbol": "ETHUSDT"}, {"trained_symbol": "ETHUSDT"}, {"source_dataset_symbol": "ETHUSDT"},
                                     {"feature_inputs": ["ETHUSDT"]}, {"seed": 3}, {"model_file": "../outside.zip"},
                                     {"training_end": "2026-09-01T00:00:00Z"}])
def test_manifest_rejects_relabeling_overlap_and_seed_selection(tmp_path, changes):
    path, value = manifest_at(tmp_path)
    write_json(path, {**value, **changes})
    with pytest.raises(ValueError):
        validate_manifest(path)


def test_manifest_verifies_model_bytes(tmp_path):
    path, value = manifest_at(tmp_path)
    assert validate_manifest(path)["seed"] == 0
    (tmp_path / "model.zip").write_bytes(b"changed")
    with pytest.raises(ValueError):
        validate_manifest(path)


def test_commission_gate_includes_buyer_seller_tax_special_and_bnb():
    blank = {key: "0" for key in ("maker", "taker", "buyer", "seller")}
    response = {"symbol": "ETHFDUSD", "standardCommission": dict(blank),
                "taxCommission": dict(blank), "specialCommission": dict(blank)}
    now = time.time()
    assert Fees.from_account_commission(response, bnb_burn=False, observed_at=now).normal_allowed(now)
    response["taxCommission"]["seller"] = ".00001"
    assert not Fees.from_account_commission(response, bnb_burn=False, observed_at=now).normal_allowed(now)
    response["taxCommission"]["seller"] = "0"
    assert not Fees.from_account_commission(response, bnb_burn=True, observed_at=now).normal_allowed(now)
    assert not Fees.from_account_commission(response, bnb_burn=False, observed_at=now).normal_allowed(now + 301)


def test_native_adapter_refuses_foreign_cid_without_network():
    class NoNetwork:
        async def _api_delete(self, **_kwargs):
            raise AssertionError("Must not access network")
    broker = HummingbotBroker(NoNetwork(), api_key="scenario", api_secret="not-a-secret")
    with pytest.raises(ValueError):
        run(broker.cancel("grid-other"))
    with pytest.raises(ValueError):
        run(broker.query("sac-unowned-prefix"))
    assert broker.private_requests == broker.economic_requests == 0


class ArmMockBroker(MockBroker):
    def __init__(self, account, *, maker_rate="0"):
        super().__init__()
        self.account_fingerprint = account
        self.maker_rate = maker_rate
        self.closed = False
        self.initialized = False

    async def initialize(self):
        self.initialized = True
        return rules()

    async def fees(self):
        return Fees(self.maker_rate, self.maker_rate, ".001", ".001", time.time(), False)

    async def account_free(self):
        return dict(self.balances)

    async def close(self):
        self.closed = True

    async def market(self):
        return Market(1000, 1000, time.time())

    def register_existing_orders(self, _orders):
        pass


def arm_fixture(tmp_path, *, maker_rate="0"):
    h = Harness(tmp_path)
    path, manifest = manifest_at(tmp_path)
    config = RuntimeConfig.from_mapping({"mode": "LIVE", "allow_live": True,
                "account_fingerprint": h.account, "model_manifest": str(path),
                "secret_file": "scenario-secret-never-read", "shared_inventory_dir": str(tmp_path / "shared"),
                "expected_grid_generation": "a" * 64, "expected_grid_hook_sha256": "b" * 64})
    service = RuntimeService(config, tmp_path / "sac")
    broker = ArmMockBroker(h.account, maker_rate=maker_rate)
    publish = h.shared.publish_owner_evidence

    def guard_consume(payload):
        receipt = publish(payload)
        h.guard()
        return receipt

    h.shared.publish_owner_evidence = guard_consume
    request = {"command": "arm", "acknowledge": "ARM_ETH_FDUSD_200", "config_sha256": digest(asdict(config)),
               "account_fingerprint": h.account, "model_sha256": manifest["model_sha256"]}
    class Policy:
        def __init__(self, _path):
            self.manifest = manifest
        def predict(self, _obs):
            return 0.
    factories = dict(broker_factory=lambda _path, **_kwargs: broker, policy_factory=Policy,
                     shared_factory=lambda _path: h.shared)
    return h, service, broker, request, factories


def test_arm_mock_requires_all_gates_and_never_places_an_order(tmp_path):
    h, service, broker, request, factories = arm_fixture(tmp_path)
    run(service.arm(request, **factories))
    assert service.armed_session and service.ledger.get("mode") == "LIVE"
    assert broker.initialized and not broker.orders
    assert service.status()["requested_enabled"] and not service.status()["normal_orders_enabled"]
    assert service.status()["economic_requests"] == 0


@pytest.mark.parametrize("field,value", [("acknowledge", "yes"), ("config_sha256", "wrong"),
                                         ("account_fingerprint", "other"), ("model_sha256", "c" * 64)])
def test_arm_binding_mismatch_does_not_construct_or_call_broker(tmp_path, field, value):
    h, service, broker, request, factories = arm_fixture(tmp_path)
    with pytest.raises(ValueError):
        run(service.arm({**request, field: value}, **factories))
    assert not broker.initialized and not service.armed_session and service.ledger.get("mode") == "STOPPED"


def test_arm_nonzero_real_fee_preflight_rejected_with_no_orders(tmp_path):
    h, service, broker, request, factories = arm_fixture(tmp_path, maker_rate=".001")
    with pytest.raises(RuntimeError):
        run(service.arm(request, **factories))
    assert broker.initialized and broker.closed and not broker.orders
    assert not service.armed_session and service.ledger.get("mode") == "STOPPED"


def test_recovery_can_restore_only_exit_authority_without_clearing_risk(tmp_path):
    h, service, broker, request, factories = arm_fixture(tmp_path, maker_rate=".001")
    h.intent(quantity=".09")
    h.tick()
    buy = h.ledger.active_orders()[0]
    h.broker.fill(buy["client_id"], quantity=".09", price=2000)
    run(h.engine.reconcile(time.time()))
    h.ledger.mark(1000, 1000, ".001")
    h.ledger.publish()
    h.bridge.flush()
    h.guard()
    broker.balances = dict(h.broker.balances)
    broker.orders = dict(h.broker.orders)
    request.update(command="recover", acknowledge="RECOVER_SAC_ETH_FDUSD_OWN_ORDERS")
    run(service.arm(request, **factories))
    assert service.armed_session and service.ledger.get("mode") == "STOPPED"
    assert service.ledger.wallet()["risk_locked"]
    assert service.policy is None
    run(service.run_once())
    assert service.ledger.get("mode") == "STOPPED"
    assert any(row["kind"] == "MARKET" and row["side"] == "SELL" for row in broker.orders.values())
    assert not service.status()["normal_orders_enabled"]


def test_recovery_handles_owned_eth_locked_in_its_resting_sell(tmp_path):
    h, service, broker, request, factories = arm_fixture(tmp_path)
    h.intent(quantity=".09")
    h.tick()
    buy = h.ledger.active_orders()[0]
    h.broker.fill(buy["client_id"], quantity=".09", price=2000)
    run(h.engine.reconcile(time.time()))
    h.guard()
    run(h.engine._submit(intent_id="before-restart-own-sell", side="SELL", kind="LIMIT_MAKER",
                         quantity=dec(".04"), price=dec(2500), now=time.time()))
    resting = h.ledger.active_orders()[0]
    h.ledger.mark(1000, 1000, ".001")
    h.ledger.publish()
    h.bridge.flush()
    h.guard()
    broker.balances = dict(h.broker.balances)
    broker.orders = dict(h.broker.orders)
    async def free_with_owned_lock():
        return {"ETH": dec(".05"), "FDUSD": dec(20)}
    broker.account_free = free_with_owned_lock
    request.update(command="recover", acknowledge="RECOVER_SAC_ETH_FDUSD_OWN_ORDERS")
    run(service.arm(request, **factories))
    assert service.armed_session and service.ledger.wallet()["risk_locked"]
    run(service.run_once())
    assert broker.orders[resting["client_id"]]["status"] == "CANCELED"
    exits = [row for row in broker.orders.values() if row["kind"] == "MARKET"]
    assert len(exits) == 1 and dec(exits[0]["quantity"]) == dec(".09")
    assert service.ledger.get("mode") == "STOPPED"


def test_same_payload_heartbeat_keeps_revision_and_all_day_resting_order(harness, monkeypatch):
    h = harness
    h.intent()
    h.tick()
    revision = h.ledger.wallet()["revision"]
    current = [h.now]
    monkeypatch.setattr(time, "time", lambda: current[0])
    for elapsed in (5, 35, 65, 95):
        current[0] = h.now + elapsed
        h.bridge.heartbeat()
        assert h.ledger.wallet()["revision"] == revision
        assert h.tick(now=current[0]) == "RESTING"
    assert len(h.ledger.orders()) == 1 and h.broker.mock_requests == 1


def test_risk_first_cancels_own_buy_then_exits_when_grid_heartbeat_is_gone(harness):
    h = harness
    h.intent()
    h.tick()
    buy = h.ledger.active_orders()[0]
    h.broker.fill(buy["client_id"], quantity=".04", price=2000)
    run(h.engine.reconcile(time.time()))
    h.guard()
    with h.shared._connection() as connection:
        connection.execute("DELETE FROM shared_capabilities WHERE consumer='grid-fdusd'")
    now = time.time()
    outcome = run(h.engine.tick(Market(1000, 1000, now), zero_fees(now), now,
                                 trading_enabled=True, protective_enabled=True))
    assert h.broker.orders[buy["client_id"]]["status"] == "CANCELED"
    assert h.ledger.wallet()["risk_locked"]
    active = h.ledger.active_orders()
    assert len(active) == 1 and active[0]["kind"] == "MARKET"
    assert dec(active[0]["quantity"]) == dec(".04") and outcome == "EXIT_PENDING"


def test_trade_backfill_ahead_of_order_snapshot_requires_recovery(harness):
    h = harness
    h.intent(quantity=".09")
    h.tick()
    order = h.ledger.active_orders()[0]
    h.broker.fill(order["client_id"], quantity=".09", price=2000)
    response = run(h.broker.query(order["client_id"]))
    response.update(status="NEW", executed_qty="0")
    assert run(h.engine._apply_response(order, response, time.time())) is False
    assert h.ledger.active_orders()[0]["status"] == "UNKNOWN"
    assert h.ledger.wallet()["eth"] == dec(".09")
    run(h.engine.reconcile(time.time()))
    assert not h.ledger.active_orders() and h.ledger.status()["fill_count"] == 1


def test_full_maker_fill_fee_overrun_records_truth_and_still_allows_exit(harness):
    h = harness
    h.intent(quantity=".09")
    h.tick()
    order = h.ledger.active_orders()[0]
    h.broker.fill(order["client_id"], quantity=".09", price=2000, fee=".18")
    run(h.engine.reconcile(time.time()))
    assert h.ledger.wallet()["cash"] == dec("19.82")
    assert h.ledger.get("maker_execution_violation")
    h.guard()
    now = time.time()
    outcome = run(h.engine.tick(Market(1000, 1000, now), None, now,
                                 trading_enabled=False, protective_enabled=True))
    assert outcome == "EXIT_PENDING"
    assert h.ledger.active_orders()[0]["kind"] == "MARKET"
    assert dec(h.ledger.active_orders()[0]["quantity"]) == dec(".09")


def test_manifest_rejects_unbound_or_modified_runtime_features(tmp_path):
    path, value = manifest_at(tmp_path)
    write_json(path, {**value, "runtime_feature_code_sha256": "c" * 64})
    with pytest.raises(ValueError, match="actually loaded"):
        validate_manifest(path)


def test_native_query_backfill_and_cancel_are_scoped_to_exact_owned_id():
    class Connector:
        def __init__(self):
            self.calls = []
        async def _api_get(self, **kwargs):
            self.calls.append(("GET", kwargs))
            if kwargs["path_url"] == "/order":
                return {"symbol": "ETHFDUSD", "clientOrderId": "sac-known", "orderId": 7,
                        "executedQty": ".04", "status": "PARTIALLY_FILLED"}
            if kwargs["path_url"] == "/myTrades":
                return [{"symbol": "ETHFDUSD", "orderId": 7, "id": 11, "qty": ".04", "quoteQty": "80",
                         "commission": "0", "commissionAsset": "FDUSD", "isBuyer": True, "isMaker": True,
                         "time": int(time.time() * 1000)}]
            raise AssertionError("Unexpected endpoint")
        async def _api_delete(self, **kwargs):
            self.calls.append(("DELETE", kwargs))
            return {}
    connector = Connector()
    broker = HummingbotBroker(connector, api_key="scenario", api_secret="not-a-secret")
    broker.register_existing_orders([{"client_id": "sac-known"}])
    result = run(broker.query("sac-known"))
    assert result["fills"][0]["trade_id"] == "11"
    params = [kwargs["params"] for method, kwargs in connector.calls if kwargs["path_url"] == "/myTrades"][0]
    assert params == {"symbol": "ETHFDUSD", "orderId": 7, "limit": 1000, "fromId": 0}
    run(broker.cancel("sac-known"))
    deletes = [kwargs for method, kwargs in connector.calls if method == "DELETE"]
    assert deletes == [{"path_url": "/order", "params": {"symbol": "ETHFDUSD", "origClientOrderId": "sac-known"},
                        "is_auth_required": True}]
    assert broker.economic_requests == 1


def test_known_bnb_discount_blocks_exit_but_first_cancels_owned_buy(harness):
    h = harness
    h.intent()
    h.tick()
    buy = h.ledger.active_orders()[0]
    h.broker.fill(buy["client_id"], quantity=".04", price=2000)
    run(h.engine.reconcile(time.time()))
    h.guard()
    now = time.time()
    bad = Fees(0, 0, ".001", ".001", now, True)
    outcome = run(h.engine.tick(Market(1000, 1000, now), bad, now,
                                 trading_enabled=True, protective_enabled=True))
    assert outcome == "EXIT_PENDING" and "BNB_POLICY_BLOCKED" in h.engine.last_reasons
    assert h.broker.orders[buy["client_id"]]["status"] == "CANCELED"
    assert not h.ledger.active_orders()
    # An unavailable subsequent fee refresh cannot forget a known violation.
    run(h.engine.tick(Market(1000, 1000, now), None, now, trading_enabled=False, protective_enabled=True))
    assert "BNB_POLICY_BLOCKED" in h.engine.last_reasons and not h.ledger.active_orders()


def test_recovery_can_query_and_cancel_own_orders_with_grid_offline(tmp_path):
    h, service, broker, request, factories = arm_fixture(tmp_path)
    h.intent(quantity=".09")
    h.tick()
    buy = h.ledger.active_orders()[0]
    h.broker.fill(buy["client_id"], quantity=".04", price=2000)
    run(h.engine.reconcile(time.time()))
    h.guard()
    h.ledger.mark(1000, 1000, ".001")
    h.ledger.publish()
    h.bridge.flush()
    broker.balances = dict(h.broker.balances)
    broker.orders = dict(h.broker.orders)
    with h.shared._connection() as connection:
        connection.execute("DELETE FROM shared_capabilities WHERE consumer='grid-fdusd'")
    request.update(command="recover", acknowledge="RECOVER_SAC_ETH_FDUSD_OWN_ORDERS")
    run(service.arm(request, **factories))
    assert service.armed_session and service.ledger.get("mode") == "STOPPED"
    assert broker.orders[buy["client_id"]]["status"] == "CANCELED"
    assert service.ledger.wallet()["risk_locked"]


def test_hourly_model_high_water_uses_execution_time_not_late_receipt(tmp_path):
    ledger = Ledger(tmp_path)
    first = pd.Timestamp("2025-01-01T01:00:00Z").timestamp()
    second = first + 3600
    # Initial hourly marks were observed before a delayed fill backfill arrived.
    ledger.mark_model_hours([(first, 3000), (second, 1000)], known_before=second)
    assert ledger.wallet()["mtm_high_water"] == 200
    ledger.reserve_order(client_id="sac-late", intent_id="late-fill", side="BUY", kind="LIMIT_MAKER",
                         quantity=".05", price=2000, maximum_cost=100, now=second + 300)
    ledger.apply_fill({"trade_id": "late", "client_id": "sac-late", "side": "BUY",
                      "quantity": ".05", "quote": "100", "fee": "0", "fee_asset": "FDUSD", "maker": True,
                      "timestamp": first - 1800}, now=second + 300)
    with ledger.transaction() as db:
        timing = dict(db.execute("SELECT executed_at,received_at FROM fills").fetchone())
    assert timing == {"executed_at": first - 1800, "received_at": second + 300}
    # A live intrahour peak belongs to hard risk, never to observation13.
    ledger.mark(4000, 4000, ".001", now=second + 301)
    assert ledger.wallet()["mtm_high_water"] == 200
    assert ledger.wallet()["high_water"] > 299
    assert ledger.mark_model_hours([(first, 3000), (second, 1000)], known_before=second) == 250
    assert ledger.wallet()["mtm_high_water"] == 250
    with pytest.raises(ValueError):
        ledger.mark_model_hours([(second + 3600, 4000)], known_before=second)


def test_cash_target_forces_small_profitable_residual_exit_below_band(tmp_path):
    ledger = Ledger(tmp_path)
    owned_buy(ledger, quantity=".095", price=2000)
    now = time.time()
    ledger.reserve_order(client_id="sac-profit", intent_id="profit", side="SELL", kind="MARKET",
                         quantity=".094", price=20000, maximum_cost=0, now=now)
    ledger.apply_fill({"trade_id": "profit", "client_id": "sac-profit", "side": "SELL", "quantity": ".094",
                      "quote": "1880", "fee": "0", "fee_asset": "FDUSD", "maker": False, "timestamp": now})
    assert ledger.wallet()["cash"] == 1890 and ledger.wallet()["eth"] == dec(".001")
    engine = ExecutionEngine(ledger, MockBroker(), rules())
    intent = engine.plan_daily(0, Market(20000, 20000, now), now)
    assert intent["side"] == "SELL" and dec(intent["quantity"]) == dec(".001")
