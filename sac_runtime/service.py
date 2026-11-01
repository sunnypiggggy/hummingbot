"""Default-stopped service with a read-only HTTP surface and local control inbox."""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time

from .broker import HummingbotBroker, MockBroker
from .contracts import ExchangeRules, Fees, Market, OWNER, RuntimeConfig, canonical, dec, digest
from .execution import ExecutionEngine, SharedBridge
from .ledger import Ledger
from .model import NativePolicy, daily_features, market_features, validate_manifest


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class RuntimeService:
    def __init__(self, config, state_dir):
        self.config, self.state_dir = config, Path(state_dir)
        self.started_at = time.time()
        self.ledger = Ledger(state_dir, account_fingerprint=config.account_fingerprint or "UNBOUND")
        # Neither a saved LIVE value nor a leftover arm request can start orders.
        self.ledger.set("mode", "STOPPED")
        self.broker = self.engine = self.policy = self.bridge = None
        self.armed_session = False
        self.last_error = None
        self.last_fees = None
        self.last_market = None
        self._last_heartbeat = 0
        self._last_fee_read = 0
        self._last_control = self.ledger.get("last_control_id")
        self.model_metadata = None
        self.model_metadata_error = None
        self.model_verification = {
            "state": "MISSING", "valid": False, "checked_at": time.time(),
            "reason": "MODEL_MANIFEST_NOT_CONFIGURED" if not config.model_manifest else "MODEL_MANIFEST_NOT_FOUND",
            "native_policy_loaded": False,
        }
        if config.model_manifest and Path(config.model_manifest).is_file():
            try:
                self.model_metadata = validate_manifest(config.model_manifest)
                self.model_verification.update(state="VERIFIED_METADATA_ONLY", valid=True, reason="",
                                               model_sha256=self.model_metadata["model_sha256"],
                                               dataset_sha256=self.model_metadata["dataset_sha256"])
            except Exception as error:
                self.model_metadata_error = type(error).__name__
                self.model_verification.update(state="INVALID", reason=str(error)[:240],
                                               error_type=self.model_metadata_error)

    def readiness_reasons(self):
        reasons = []
        if not self.config.allow_live or self.config.mode != "LIVE":
            reasons.append("LIVE_NOT_ENABLED_IN_CONFIG")
        if not self.config.account_fingerprint or not self.config.secret_file:
            reasons.append("LIVE_ACCOUNT_NOT_CONFIGURED")
        if not self.config.shared_inventory_dir:
            reasons.append("SHARED_INVENTORY_NOT_CONFIGURED")
        if not self.config.model_manifest or not Path(self.config.model_manifest).is_file():
            reasons.append("MODEL_NOT_AVAILABLE")
        elif self.model_metadata_error:
            reasons.append("MODEL_BUNDLE_INVALID")
        if self.ledger.wallet()["risk_locked"]:
            reasons.append("RISK_LOCKED")
        if any(row["status"] in {"UNKNOWN", "SUBMITTING", "CANCEL_PENDING"} for row in self.ledger.active_orders()):
            reasons.append("UNRESOLVED_ORDER")
        if not self.ledger.wallet()["accounting_healthy"]:
            reasons.append("ACCOUNTING_RECONCILIATION_REQUIRED")
        if self.ledger.get("maker_execution_violation", False):
            reasons.append("ACTUAL_MAKER_EXECUTION_OR_FEE_VIOLATION")
        if not all(re.fullmatch("[0-9a-f]{64}", value or "") for value in (
                self.config.expected_grid_generation, self.config.expected_grid_hook_sha256)):
            reasons.append("GRID_LOADED_GENERATION_NOT_PINNED")
        return reasons

    def status(self):
        state = self.ledger.status()
        reasons = self.engine.last_reasons if self.engine else self.readiness_reasons()
        if not self.armed_session:
            reasons = list(dict.fromkeys(["STOPPED"] + reasons))
        market = asdict(self.last_market) if self.last_market else None
        manifest = self.policy.manifest if self.policy else self.model_metadata
        now = time.time()
        shared_reasons = []
        if self.bridge:
            try:
                shared_reasons = self.bridge.reasons(now)
            except Exception:
                shared_reasons = ["SHARED_STATUS_UNAVAILABLE"]
        else:
            shared_reasons = ["SHARED_INVENTORY_NOT_CONNECTED"]
        try:
            protective_reasons = self.bridge.protective_reasons(now) if self.bridge else ["SHARED_INVENTORY_NOT_CONNECTED"]
        except Exception:
            protective_reasons = ["SHARED_STATUS_UNAVAILABLE"]
        if self.ledger.get("last_verified_bnb_status", {}).get("enabled") is True:
            protective_reasons.append("BNB_POLICY_BLOCKED")
        unresolved = any(row["status"] in {"UNKNOWN", "SUBMITTING", "CANCEL_PENDING"} for row in state["orders"])
        fresh_market = self.last_market is not None and 0 <= now - self.last_market.observed_at <= self.config.market_max_age
        requested = bool(self.armed_session and self.ledger.get("mode") == "LIVE")
        normal_allowed = bool(requested and not state["risk_locked"] and state["accounting_healthy"]
                              and not shared_reasons and not unresolved and fresh_market
                              and self.last_fees and self.last_fees.normal_allowed(now, self.config.fee_max_age)
                              and not self.ledger.get("maker_execution_violation", False)
                              and self.engine and not self.engine.last_reasons)
        protective_allowed = bool(self.armed_session and not protective_reasons and not unresolved
                                  and fresh_market and state["accounting_healthy"])
        return {"schema": "eth-fdusd-sac-status-v1", "generated_at": time.time(),
                "started_at": self.started_at, "mode": self.ledger.get("mode"),
                "requested_enabled": requested, "normal_orders_enabled": normal_allowed,
                "protective_exit_authorized": self.armed_session,
                "protective_exit_enabled": protective_allowed,
                "private_requests": self.broker.private_requests if self.broker else 0,
                "economic_requests": self.broker.economic_requests if self.broker else 0,
                "account_funded": state["funding_registered"], "ledger": state,
                "blocking_reasons": reasons, "last_error": self.last_error,
                "normal_shared_blocking_reasons": shared_reasons,
                "protective_blocking_reasons": protective_reasons,
                "execution_state": self.engine.last_result if self.engine else "STOPPED",
                "market": market, "verified_fees": asdict(self.last_fees) if self.last_fees else None,
                "model_verification": {**self.model_verification, "native_policy_loaded": self.policy is not None},
                "model": manifest, "daily_intent": self.ledger.intent(datetime.now(timezone.utc).date().isoformat()),
                "risk_trigger_is_not_loss_cap": True}

    async def arm(self, request, *, broker_factory=None, policy_factory=None, shared_factory=None):
        """Only invoked by a fresh, explicit local control request; never on boot."""
        if self.armed_session:
            raise RuntimeError("Session is already armed")
        protective_only = request.get("command") == "recover"
        expected_ack = "RECOVER_SAC_ETH_FDUSD_OWN_ORDERS" if protective_only else "ARM_ETH_FDUSD_200"
        if request.get("acknowledge") != expected_ack:
            raise ValueError("Explicit ETH-FDUSD 200 FDUSD local acknowledgement required")
        if request.get("config_sha256") != digest(asdict(self.config)):
            raise ValueError("Control request is bound to a different configuration")
        if request.get("account_fingerprint") != self.config.account_fingerprint:
            raise ValueError("Control request is bound to a different account")
        reasons = self.readiness_reasons()
        if protective_only:
            reasons = [item for item in reasons if item not in {"RISK_LOCKED", "UNRESOLVED_ORDER", "MODEL_NOT_AVAILABLE", "MODEL_BUNDLE_INVALID", "ACTUAL_MAKER_EXECUTION_OR_FEE_VIOLATION", "GRID_LOADED_GENERATION_NOT_PINNED", "ACCOUNTING_RECONCILIATION_REQUIRED"}]
        if reasons:
            raise RuntimeError("Cannot arm: " + ",".join(reasons))
        manifest = validate_manifest(self.config.model_manifest) if not protective_only else None
        if manifest and request.get("model_sha256") != manifest["model_sha256"]:
            raise ValueError("Control request is bound to different model bytes")
        if self.ledger.active_orders() and not protective_only:
            raise RuntimeError("Reconcile persisted orders using recovery mode before arming")
        from live_guard.account_inventory import UnifiedInventoryLedger
        shared = (shared_factory or UnifiedInventoryLedger)(self.config.shared_inventory_dir)
        caps = shared.shared_capabilities(require_grid=True,
                    expected_grid_generation=self.config.expected_grid_generation,
                    expected_grid_hook_sha256=self.config.expected_grid_hook_sha256)
        if ((not protective_only and not caps.get("ready"))
                or caps.get("account_fingerprint") != self.config.account_fingerprint):
            raise RuntimeError("Running Grid and Guard compatibility not established")
        policy = (policy_factory or NativePolicy)(self.config.model_manifest) if not protective_only else None
        broker = (broker_factory or HummingbotBroker.from_secret)(self.config.secret_file, live_authorized=True)
        self.broker = broker
        try:
            if broker.account_fingerprint != self.config.account_fingerprint:
                raise ValueError("Selected secret does not match the Guard account identity")
            rules = await broker.initialize()
            broker.register_existing_orders(self.ledger.orders())
            try:
                fees = await broker.fees()
            except Exception:
                if not protective_only:
                    raise
                fees = None
            if not protective_only and not fees.normal_allowed(time.time(), self.config.fee_max_age):
                raise RuntimeError("Effective zero maker commission / disabled BNB discount not verified")
            if fees:
                self.ledger.set("last_verified_bnb_status", {"enabled": fees.bnb_burn, "at": fees.observed_at})
            free = await broker.account_free()
            # The owner's resting SELL can legitimately lock its ETH. Recovery
            # first verifies total ownership, then queries/cancels that exact ID.
            exchange_eth_total = await broker.account_total("ETH")
            if not protective_only and exchange_eth_total < self.ledger.wallet()["eth"]:
                raise RuntimeError("Owned ETH is not available in the selected exchange account")
            if not self.ledger.get("funding_registered", False):
                if protective_only:
                    raise RuntimeError("Recovery cannot create a new funding allocation")
                shared.register_allocation(OWNER, "FDUSD", "200", "sac-eth-fdusd-200-initial-v1",
                                           self.config.account_fingerprint)
                self.ledger.set("funding_registered", True)
            self.ledger.publish()
            bridge = SharedBridge(shared, self.ledger, self.config)
            bridge.flush()
            engine = ExecutionEngine(self.ledger, broker, rules, config=self.config, shared=bridge)
            if protective_only:
                await engine.reconcile(time.time())
                await engine.cancel_own_orders(time.time())
            # Guard must subsequently consume precisely this owner snapshot.
            if not protective_only:
                deadline = time.time() + 25
                while time.time() < deadline:
                    ack = shared.acknowledgement(OWNER, self.ledger.wallet()["revision"])
                    if ack.get("accepted"):
                        break
                    await asyncio.sleep(.25)
                reasons = bridge.reasons(time.time())
            else:
                reasons = bridge.protective_reasons(time.time())
            if reasons and not protective_only:
                raise RuntimeError("Guard funding/owner acknowledgement failed: " + ",".join(reasons))
            self.bridge, self.policy = bridge, policy
            self.engine = engine
            self.last_fees, self._last_fee_read = fees, time.time()
            self._last_heartbeat = time.time()
            self.armed_session = True
            self.ledger.set("mode", "STOPPED" if protective_only else "LIVE")
            self.last_error = None
        except Exception:
            self.ledger.set("mode", "STOPPED")
            await broker.close()
            raise

    async def process_control(self):
        path = self.state_dir / "control_request.json"
        if not path.exists():
            return
        try:
            request = json.loads(path.read_text(encoding="utf-8"))
            request_id = request["request_id"]
            if request_id == self._last_control:
                return
            # A request left from a previous process is never an implicit arm.
            if not self.started_at <= float(request["created_at"]) <= time.time() + 2:
                return
            self._last_control = request_id
            self.ledger.set("last_control_id", request_id)
            command = request["command"]
            if command in {"arm", "recover"}:
                await self.arm(request)
            elif command == "pause":
                self.ledger.set("mode", "STOPPED")
                if self.engine and self.armed_session:
                    await self.engine.cancel_own_orders(time.time())
            elif command == "reset-risk":
                self.ledger.reset_risk(acknowledge=request.get("acknowledge"))
            else:
                raise ValueError("Unsupported local control command")
            receipt = {"request_id": request_id, "accepted": True, "command": command, "at": time.time()}
        except Exception as error:
            receipt = {"request_id": locals().get("request_id"), "accepted": False,
                       "error_type": type(error).__name__, "at": time.time()}
        write_json(self.state_dir / "control_receipt.json", receipt)

    async def run_once(self):
        await self.process_control()
        if not self.armed_session:
            return
        now = time.time()
        try:
            if now - self._last_heartbeat >= 30:
                self.bridge.heartbeat()
                self._last_heartbeat = now
            if now - self._last_fee_read >= 60:
                try:
                    self.last_fees = await self.broker.fees()
                except Exception:
                    self.last_fees = None
                self._last_fee_read = now
            self.last_market = await self.broker.market()
            now = time.time()
            day = datetime.fromtimestamp(now, timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
            if (self.ledger.get("mode") == "LIVE" and not self.ledger.wallet()["risk_locked"]
                    and self.ledger.intent(day.date().isoformat()) is None):
                # Old-day resting/unknown orders must be resolved before new inputs.
                if await self.engine.cancel_own_orders(now):
                    frame = await self.broker.hourly(end_time=day.timestamp())
                    market_features(frame, day)  # Validate completeness before persisting marks.
                    self.ledger.mark_model_hours(
                        [((stamp.timestamp() + 3600), str(price)) for stamp, price in frame["close"].items()],
                        known_before=day.timestamp())
                    wallet = self.ledger.wallet()
                    observation = daily_features(frame, day, cash=wallet["cash"], eth=wallet["eth"],
                                                 high_water=wallet["mtm_high_water"])
                    self.engine.plan_daily(self.policy.predict(observation), self.last_market, now)
            await self.engine.tick(self.last_market, self.last_fees, now,
                                   trading_enabled=self.ledger.get("mode") == "LIVE",
                                   protective_enabled=self.armed_session)
            self.last_error = None
        except Exception as error:
            self.last_error = type(error).__name__
            if self.engine:
                try:
                    await self.engine.cancel_own_orders(now)
                except Exception:
                    pass


def server_for(service, host, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?", 1)[0] not in {"/status", "/health"}:
                self.send_error(404)
                return
            value = service.status() if self.path.split("?", 1)[0] == "/status" else {
                "alive": True, "mode": service.ledger.get("mode"), "armed": service.armed_session,
                "ready_for_orders": service.status()["normal_orders_enabled"]}
            body = json.dumps(value, ensure_ascii=False, default=str, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.send_error(405, "Read-only interface")

        def do_PUT(self):
            self.send_error(405, "Read-only interface")

        def do_DELETE(self):
            self.send_error(405, "Read-only interface")

        def log_message(self, *_args):
            pass
    return ThreadingHTTPServer((host, port), Handler)


async def self_test(state_dir):
    """Isolated mock economics through the real shared-account protocol."""
    from live_guard.account_inventory import UnifiedInventoryLedger
    import tempfile
    with tempfile.TemporaryDirectory(prefix="sac-proof-", dir=state_dir) as temp:
        root = Path(temp)
        account = "scenario-same-account"
        config = RuntimeConfig.from_mapping({"mode": "PAPER", "account_fingerprint": account})
        ledger = Ledger(root / "sac", account_fingerprint=account)
        shared = UnifiedInventoryLedger(root / "shared")
        shared.bind_account(account)
        shared.register_allocation(OWNER, "FDUSD", 200, "scenario-only-funding", account, account_free=200)
        ledger.set("funding_registered", True)
        broker = MockBroker()
        rules = ExchangeRules(dec(".01"), dec(".0001"), dec(".0001"), dec("1000"), dec("5"), dec("9000000"), ("EXPIRE_TAKER",))
        bridge = SharedBridge(shared, ledger, config)
        engine = ExecutionEngine(ledger, broker, rules, config=config, shared=bridge)
        ledger.publish()
        bridge.flush()

        def guard_cycle():
            now = time.time()
            wallet = ledger.available()
            shared.heartbeat_capability("guard", account, "scenario-guard")
            generation = "0" * 64
            shared.heartbeat_capability("grid-fdusd", account, generation, proof={
                "protocol": "registered-owner-v1", "enabled": True, "process_identity": "isolated-mock-grid",
                "hook_sha256": "1" * 64, "loaded_source_sha256": generation})
            shared.reconcile(account_fingerprint=account, balances={
                "FDUSD": {"total": str(wallet["cash"]), "free": str(wallet["available_cash"]),
                          "locked": str(wallet["cash"] - wallet["available_cash"])},
                "ETH": {"total": str(wallet["eth"]), "free": str(wallet["available_eth"]),
                        "locked": str(wallet["eth"] - wallet["available_eth"])},
                "BTC": {"total": "0", "free": "0", "locked": "0"}},
                ownership={"ETH": {}, "BTC": {}}, evidence_sha256="scenario",
                open_order_counts={"ETHFDUSD": len(ledger.active_orders())}, sources_healthy=True, now=now)

        guard_cycle()
        now = time.time()
        day = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
        ledger.create_intent(day=day, side="BUY", quantity=".09", target_weight=".9",
                             not_before=now - 1, expires=now + 86400, now=now)
        fees = Fees(0, 0, ".001", ".001", now, False)
        first = await engine.tick(Market(2000, 2000, now), fees, now,
                                  trading_enabled=True, protective_enabled=True)
        if first != "SUBMITTED":
            raise AssertionError((first, engine.last_reasons))
        client_id = ledger.active_orders()[0]["client_id"]
        broker.fill(client_id, quantity=".04", price="2000", trade_id="scenario-partial")
        await engine.reconcile(time.time())
        guard_cycle()
        assert ledger.wallet()["cash"] == 120 and ledger.wallet()["eth"] == dec(".04")
        await engine.reconcile(time.time())
        assert ledger.status()["fill_count"] == 1
        guard_cycle()
        await engine.cancel_own_orders(time.time())
        guard_cycle()
        now = time.time()
        fees = Fees(0, 0, ".001", ".001", now, False)
        ledger.mark(2000, 2000, ".001", now=now)
        ledger.mark(1000, 1000, ".001", now=now)
        ledger.publish(now)
        bridge.flush()
        guard_cycle()
        outcome = await engine.tick(Market(1000, 1000, now), fees, now,
                                    trading_enabled=False, protective_enabled=True)
        assert ledger.wallet()["risk_locked"]
        if not ledger.active_orders():
            raise AssertionError((outcome, engine.last_reasons))
        exit_order = ledger.active_orders()[0]
        assert exit_order["kind"] == "MARKET" and dec(exit_order["quantity"]) == dec(".04")
        broker.fill(exit_order["client_id"], quantity=".04", price=1000, fee=".04",
                    maker=False, trade_id="scenario-protective")
        await engine.reconcile(time.time())
        guard_cycle()
        restarted = Ledger(root / "sac", account_fingerprint=account)
        assert restarted.wallet()["risk_locked"] and restarted.wallet()["eth"] == 0
        assert restarted.wallet()["cash"] == dec("159.96")
        assert broker.private_requests == broker.economic_requests == 0
        return {"passed": True, "scope": "mock-orders-real-local-shared-protocol",
                "initial_fund": "200 FDUSD", "final_cash": "159.96", "fills": 2,
                "risk_lock_persisted": True, "private_requests": 0, "economic_requests": 0,
                "mock_requests": broker.mock_requests, "protective_exit_state": outcome}


async def run(service, host, port):
    server = server_for(service, host, port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        while True:
            await service.run_once()
            await asyncio.sleep(1)
    finally:
        if service.broker:
            await service.broker.close()
        server.shutdown()
        server.server_close()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    Path(args.state_dir).mkdir(parents=True, exist_ok=True)
    if args.self_test:
        receipt = asyncio.run(self_test(args.state_dir))
        print(json.dumps(receipt, ensure_ascii=False, default=str))
        return 0
    supplied = json.loads(Path(args.config).read_text(encoding="utf-8-sig")) if args.config else {}
    service = RuntimeService(RuntimeConfig.from_mapping(supplied), args.state_dir)
    asyncio.run(run(service, args.host, args.port))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
