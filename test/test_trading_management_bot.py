import hashlib
import json
import sqlite3
import tempfile
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import yaml

from management_bot import parameter_display
from management_bot.approvals import ApprovalStore
from management_bot.btc_v23_approval import DECISION_SCHEMA, DELIVERY_SCHEMA, MODEL_TYPE, REQUEST_SCHEMA, STATE_SCHEMA
from management_bot.clients import ContractReader, OperationsReportReader, ServiceError
from management_bot.config import Settings
from management_bot.app import TradingManagementBot
from management_bot.storage import BotStore
from management_bot.telegram_api import TelegramAPI, TelegramError


ROOT = Path(__file__).resolve().parents[1]


class TradingManagementBotDeploymentTests(TestCase):
    def test_compose_has_dedicated_secret_scoped_bot_and_no_condor(self):
        compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
        services = compose["services"]
        self.assertNotIn("condor", services)
        service = services["sunnypiggy-trade-bot"]
        self.assertEqual("sunnypiggy-trade-bot", service["container_name"])
        self.assertEqual(["telegram_management_bot_token"], service["secrets"])
        volumes = service.get("volumes", [])
        self.assertFalse(any("docker.sock" in value for value in volumes))
        self.assertFalse(any("binance" in value.lower() and "credentials" in value.lower() for value in volumes))
        self.assertNotIn("telegram_notify_bot_token", service["secrets"])

    def test_management_image_has_no_condor_or_exchange_material(self):
        dockerfile = (ROOT / "Dockerfile.trading-management-bot").read_text(encoding="utf-8")
        self.assertIn("management_bot/", dockerfile)
        self.assertNotIn("condor", dockerfile.lower())
        self.assertNotIn("binance_stocks_credentials", dockerfile)


class BotStoreTests(TestCase):
    def test_update_and_action_idempotency_survive_reopen(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "bot.sqlite"
            store = BotStore(path)
            self.assertTrue(store.claim_update(42))
            self.assertFalse(store.claim_update(42))
            session = store.create_session(7, 7, "stock_order", 11)
            store.update_session(session["session_id"], step="side", payload={"symbol": "AAPL"})
            claimed, _ = store.claim_action("order-1")
            self.assertTrue(claimed)
            store.finish_action("order-1", "COMPLETE", {"order": "ok"})
            store.close()
            reopened = BotStore(path)
            self.assertEqual("AAPL", reopened.get_session(session["session_id"])["payload"]["symbol"])
            claimed, existing = reopened.claim_action("order-1")
            self.assertFalse(claimed)
            self.assertEqual("ok", existing["result"]["order"])
            reopened.close()


class ApprovalStoreTests(TestCase):
    def test_candidate_manifest_images_are_exposed_only_for_exact_production_model(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            requests, evidence, decisions = root / "requests", root / "evidence", root / "decisions"
            requests.mkdir(); evidence.mkdir(); decisions.mkdir()
            release, model = "a" * 64, "b" * 64
            request = {"release_sha256": release, "model_sha256": model,
                       "review_started_at": 1, "review_deadline": int(time.time()) + 3600}
            (requests / f"approval-request-{release}.json").write_text(json.dumps(request), encoding="utf-8")
            (requests / "automation_state.json").write_text(json.dumps({
                "phase": "AWAITING_APPROVAL", "candidate_release_sha256": release,
            }), encoding="utf-8")
            folder = evidence / "parameters" / "candidate"
            folder.mkdir(parents=True)
            image = folder / "grid_btcfdusd_360d.png"
            image.write_bytes(b"png")
            duplicate = evidence / "history" / "old" / image.name
            duplicate.parent.mkdir(parents=True)
            duplicate.write_bytes(b"old png with the same basename")
            (folder / "manifest.json").write_text(json.dumps({
                "release_sha256": release, "production_model_sha256": model,
                "evidence_model_sha256": "c" * 64,
                "images": [{"path": str(image), "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}],
            }), encoding="utf-8")
            store = ApprovalStore(requests, evidence, decisions)
            candidate = store.pending()[0]
            assert [item["name"] for item in store.evidence(candidate)["attachments"]] == [image.name]
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            manifest["production_model_sha256"] = "d" * 64
            (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            assert store.evidence(candidate)["attachments"] == []

    def test_hash_bound_decision_is_atomic_and_idempotent(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            requests = root / "weekly"
            evidence = root / "evidence"
            decisions = root / "decisions"
            requests.mkdir()
            evidence.mkdir()
            release = "a" * 64
            request = {
                "schema": "ethbtc-forced-exit-default-approval-request-v1",
                "release_sha256": release,
                "model_sha256": "b" * 64,
                "review_started_at": 1,
                "review_deadline": int(time.time()) + 3600,
                "checks": {"hashes": True},
            }
            (requests / f"approval-request-{release}.json").write_text(json.dumps(request), encoding="utf-8")
            (requests / "automation_state.json").write_text(json.dumps({
                "phase": "AWAITING_APPROVAL", "candidate_release_sha256": release,
            }), encoding="utf-8")
            store = ApprovalStore(requests, evidence, decisions)
            candidate = store.find(release[:16])
            self.assertEqual("PENDING", candidate["status"])
            result = store.decide(
                candidate, "approve", operator="telegram:7", reason="",
                telegram_user_id=7, telegram_chat_id=7, telegram_update_id=9,
                telegram_callback_query_id="callback-1",
            )
            self.assertEqual("approve", result["decision"])
            self.assertTrue((decisions / "review_decision.json").is_file())
            self.assertTrue((decisions / f"{release}.json").is_file())

    def test_reject_requires_reason(self):
        store = ApprovalStore(Path("missing"), Path("missing"), Path("missing"))
        with self.assertRaisesRegex(ValueError, "reason"):
            store.decide(
                {"candidate_id": "x", "model_type": "x", "release_sha256": "x", "model_sha256": "x",
                 "request_sha256": "x"},
                "reject", operator="telegram:7", reason="", telegram_user_id=7,
                telegram_chat_id=7, telegram_update_id=1, telegram_callback_query_id="x",
            )


class ContractReaderTests(TestCase):
    def test_latched_contract_blocks_resume(self):
        snapshot = {"sources": {"grid": {"phase": "LATCHED", "last_success_at": time.time()}}}
        allowed, reason = ContractReader.resume_allowed("grid", snapshot)
        self.assertFalse(allowed)
        self.assertIn("锁存", reason)


class OperationsReportReaderTests(TestCase):
    def test_reads_fresh_owned_mtm_snapshot_and_status(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            status = root / "trading_status.json"
            status.write_text(json.dumps({
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "robots": [{"strategy": "grid", "pair": "BTC-FDUSD", "trading_normal": True}],
            }), encoding="utf-8")
            database = root / "outbox.sqlite"
            connection = sqlite3.connect(database)
            connection.execute(
                "CREATE TABLE profit_snapshot(strategy TEXT,pair TEXT,observed_at REAL,"
                "mtm_quote REAL,equity REAL,drawdown_pct REAL,payload_json TEXT)"
            )
            connection.execute(
                "INSERT INTO profit_snapshot VALUES (?,?,?,?,?,?,?)",
                ("grid", "BTC-FDUSD", time.time(), 1.25, 201.25, 0.4,
                 json.dumps({"profit": {"all_time_mtm_quote": 1.25}})),
            )
            connection.commit()
            connection.close()
            reader = OperationsReportReader(status, database, 300)
            self.assertTrue(reader.status()["robots"][0]["trading_normal"])
            self.assertEqual(1.25, reader.profits()["robots"][0]["profit"]["all_time_mtm_quote"])

    def test_compact_snapshot_uses_scalar_history_for_all_profit_windows(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            status = root / "trading_status.json"
            status.write_text(json.dumps({
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "robots": [{"strategy": "grid", "pair": "BTC-FDUSD"}],
            }), encoding="utf-8")
            database = root / "outbox.sqlite"
            now = time.time()
            connection = sqlite3.connect(database)
            connection.execute(
                "CREATE TABLE profit_snapshot(strategy TEXT,pair TEXT,observed_at REAL,"
                "mtm_quote REAL,equity REAL,drawdown_pct REAL,payload_json TEXT)"
            )
            for hours, mtm in ((168, 1.0), (24, 2.0), (4, 3.0), (0, 5.0)):
                connection.execute(
                    "INSERT INTO profit_snapshot VALUES (?,?,?,?,?,?,?)",
                    ("grid", "BTC-FDUSD", now - hours * 3600, mtm, 200 + mtm, 0.4,
                     '{"schema":"telegram-profit-snapshot-v2"}'),
                )
            connection.commit()
            connection.close()
            row = OperationsReportReader(status, database, 300).profits()["robots"][0]
            self.assertEqual(5.0, row["profit"]["all_time_mtm_quote"])
            self.assertEqual(2.0, row["profit"]["four_hour_mtm_quote"])
            self.assertEqual(3.0, row["profit"]["twenty_four_hour_mtm_quote"])
            self.assertEqual(4.0, row["profit"]["seven_day_mtm_quote"])
            self.assertTrue(all(row["window_complete"].values()))


class FakeTelegram:
    def __init__(self):
        self.sent = []
        self.edited = []
        self.answers = []
        self.commands = []
        self.chat_commands = {}
        self.command_menu_chat_id = None

    def set_commands(self, commands, *, chat_id=None):
        if chat_id is None:
            self.commands = list(commands)
        else:
            self.chat_commands[chat_id] = list(commands)
        return True

    def set_commands_menu(self, chat_id):
        self.command_menu_chat_id = chat_id
        return True

    def send(self, chat_id, text, rows=None):
        self.sent.append((chat_id, text, rows))
        return {"message_id": 1}

    def edit(self, chat_id, message_id, text, rows=None):
        self.edited.append((chat_id, message_id, text, rows))
        return {"message_id": message_id}

    def answer_callback(self, callback_id, text="", alert=False):
        self.answers.append((callback_id, text, alert))

    def send_file(self, chat_id, path, caption=""):
        self.sent.append((chat_id, caption, path))
        return {"message_id": 2}


class FakeParameters:
    def catalog(self):
        return {
            "age_seconds": 2,
            "catalog_sha256": "f" * 64,
            "grid": {
                "application_state": "APPLIED", "configured_sha256": "1" * 64,
                "runtime_sha256": "2" * 64,
                "configured": {"pair_budget_quote": 200, "side_budget_quote": 100,
                               "grid_range": .06, "grid_levels": 10, "take_profit": .006,
                               "move_threshold": .015, "min_grid_move_seconds": 1800,
                               "order_refresh_time": 7200, "min_order_quote": 5.25,
                               "fee_rate": 0},
                "runtime": {"active_parameter_version": "fixed-v1"},
                "pairs": {"BTC-FDUSD": {"effective": {}}, "ETH-FDUSD": {"effective": {}}},
            },
            "dca": {
                "BTC-USDT": {"application_state": "APPLIED", "parameter_sha256": "3" * 64,
                             "effective": {"total_amount_quote": 190,
                                           "dca_spreads": [.01, .02, .04, .08],
                                           "dca_amounts": [.1, .2, .3, .4],
                                           "take_profit": .02, "stop_loss": .05,
                                           "executor_refresh_time": 18000,
                                           "time_limit": 18000, "cooldown_time": 15,
                                           "long_only_enabled": True}},
                "ETH-USDT": {"application_state": "APPLIED", "parameter_sha256": "4" * 64,
                             "effective": {}},
            },
            "risks": {"grid": {"parameters": {"strategy_loss_breaker": {
                "loss_limit_quote": "6", "cooldown_seconds": 21600,
            }}}, "dca": {"parameters": {}}, "current": {
                "grid:BTC-FDUSD": {"trading_normal": True,
                    "final_permissions": {"buy_enabled": True, "sell_enabled": True},
                    "gates": [{"mechanism": "strategy_loss_breaker",
                               "label": "策略亏损熔断", "enabled": True,
                               "state": "ALLOW", "buy_enabled": True, "sell_enabled": True}]},
            }},
            "models": {"active": {"release_sha256": "a" * 64,
                "runtime_generation": "b" * 64, "model_sha256": "c" * 64,
                "feature_schema_sha256": "d" * 64, "valid_until": "2026-08-23T00:00:00Z",
                "cutover_phase": "ACTIVE", "system_healthy": True, "model_week": 39,
                "week_start": 1786892400, "week_end": 1787497200,
                "exact_evidence_count": 0, "trading": {
                    "grid:BTC-FDUSD": {"trading_normal": True, "final_permissions": {"buy": True, "sell": True}},
                    "grid:ETH-FDUSD": {"trading_normal": True, "final_permissions": {"buy": True, "sell": True}},
                    "dca:BTC-USDT": {"trading_normal": True, "final_permissions": {"buy": True, "sell": True}},
                    "dca:ETH-USDT": {"trading_normal": True, "final_permissions": {"buy": True, "sell": True}},
                }, "pairs": {"BTC-FDUSD": {
                    "model_signal": "RISK_ON", "probability": .2,
                    "entry_threshold": .5, "model_week": 39}, "ETH-FDUSD": {
                    "model_signal": "RISK_OFF", "model_week": 39}}},
                "candidate": [{"release_sha256": "e" * 64, "model_sha256": "f" * 64,
                    "status": "AWAITING_APPROVAL", "model_week": 40,
                    "effective_start": 1787497200, "effective_end": 1788102000,
                    "review_deadline": int(time.time()) + 7200,
                    "checks": {"hashes": True, "evidence": False}, "exact_evidence_count": 0}],
                "history": [{"release_sha256": "9" * 64, "model_sha256": "7" * 64,
                    "activated_at": "2026-08-10T00:00:00Z", "retired_at": "2026-08-17T00:00:00Z",
                    "replacement_reason": "MODEL_CUTOVER_STABLE", "exact_evidence_count": 0}]},
            "history": [{"catalog_sha256": "8" * 64,
                         "recorded_at": "2026-08-22T00:00:00Z"}],
        }

    def evidence(self):
        return {"sets": []}

    def model_attachment(self, *_args, **_kwargs):
        raise ServiceError("当前模型精确360天回测缺失")

    def history(self, _digest):
        value = self.catalog()
        return {"recorded_at": "2026-08-22T00:00:00Z", "catalog_sha256": "8" * 64,
                "grid": value["grid"], "dca": value["dca"], "models": value["models"]}


class FakeStocks:
    def __init__(self):
        self.created = []
        self.whitelist_changes = []
        self.limit_changes = []
        self.market_phase = "MARKET_OPEN"
        self.schedules = {}
        self.preview_allowed = True

    def health(self):
        return {
            "status": "healthy", "runtime_mode": "LIVE", "connector_ready": True,
            "new_risk_enabled": True, "economic_requests_enabled": True,
            "live_authorized": True, "market_phase": self.market_phase,
            "economic_http_request_count": 0,
        }

    def whitelist(self):
        return [{"symbol": "AAPL", "enabled": True, "max_position_notional": "200"}]

    def put_whitelist(self, symbol, enabled, max_position):
        value = {"symbol": symbol, "enabled": enabled, "max_position_notional": max_position}
        self.whitelist_changes.append(("put", value))
        return {"updated": True, "item": value}

    def delete_whitelist(self, symbol):
        self.whitelist_changes.append(("delete", symbol))
        return {"deleted": True}

    def limits(self):
        return {
            "active": {"max_order_notional": "500", "max_symbol_exposure": "1000",
                       "max_managed_exposure": "2000", "daily_loss_limit": "200"},
            "usage": {"principal_and_mtm": "0", "pending_buy_principal": "0",
                      "fee_reserve": "0", "available_cash": "2000"},
        }

    def put_limits(self, order, symbol, total, daily_loss=None):
        value = (order, symbol, total, daily_loss)
        self.limit_changes.append(value)
        return {"updated": True, "active": value}

    def quote(self, _symbol):
        return {"bidPrice": "199", "askPrice": "200", "eventTime": int(time.time() * 1000)}

    def market_status(self, _symbol):
        return {
            "market_phase": self.market_phase, "trading_status": "TRADING",
            "tradability": "BUY_SELL", "quote_fresh": True,
        }

    def preview(self, config):
        return {"allowed": True, "fee_reserve": "0.35", "executor_id": config["id"]}

    def preview_order(self, payload):
        if not self.preview_allowed:
            return {"allowed": False, "violation": {
                "code": "超过单股票本金限额", "message": "AAPL本金占用超过运行限额",
                "requested": "300", "current": "900", "available": "100",
            }}
        return {"allowed": True, "fee_reserve": "0.35", "executor_id": payload["id"],
                "execution_scope": "live", "binance_economic_request": False}

    def preview_position(self, payload):
        return self.preview_order(payload)

    def create_order(self, payload):
        self.created.append(("order", payload))
        if payload.get("activation_policy") == "QUEUE_IF_CLOSED" and self.market_phase != "MARKET_OPEN":
            schedule_id = "sch-" + payload["id"][-12:]
            item = {
                "schedule_id": schedule_id, "status": "QUEUED", "version": 1,
                "request_payload": dict(payload), "target_session": "MARKET_OPEN",
                "quote_budget": payload.get("quote_budget"), "requested_shares": payload["amount"],
                "last_block_reason": "waiting_for_market_open",
            }
            self.schedules[schedule_id] = item
            return {"disposition": "QUEUED", "schedule_id": schedule_id, "schedule": item}
        return {"executor": {"status": "RUNNING"}, "execution_scope": "live"}

    def create_position(self, payload):
        self.created.append(("position", payload))
        if payload.get("activation_policy") == "QUEUE_IF_CLOSED" and self.market_phase != "MARKET_OPEN":
            return self.create_order(payload)
        return {"executor": {"status": "RUNNING"}, "execution_scope": "live"}

    def scheduled(self, active_only=True):
        return [item for item in self.schedules.values()
                if not active_only or item["status"] in {"QUEUED", "WAITING_SESSION", "WAITING_PREFLIGHT", "ACTIVATING"}]

    def scheduled_detail(self, schedule_id):
        return dict(self.schedules[schedule_id])

    def refresh_scheduled(self, schedule_id):
        return self.scheduled_detail(schedule_id)

    def cancel_scheduled(self, schedule_id):
        self.schedules[schedule_id]["status"] = "CANCELED"
        self.schedules[schedule_id]["version"] += 1
        return {"schedule": dict(self.schedules[schedule_id])}

class FakeReports:
    def profits(self):
        rows = []
        for strategy, pair, value in (
            ("grid", "BTC-FDUSD", "1.2345"), ("grid", "ETH-FDUSD", "2.3456"),
            ("dca", "BTC-USDT", "0.4567"), ("dca", "ETH-USDT", "-0.1234"),
        ):
            rows.append({
                "strategy": strategy, "pair": pair,
                "profit": {
                    "four_hour_mtm_quote": value, "twenty_four_hour_mtm_quote": value,
                    "seven_day_mtm_quote": value, "all_time_mtm_quote": value,
                },
            })
        return {"age_seconds": 8, "robots": rows}

    def status(self):
        rows = []
        for strategy, pair in (
            ("grid", "BTC-FDUSD"), ("grid", "ETH-FDUSD"),
            ("dca", "BTC-USDT"), ("dca", "ETH-USDT"),
        ):
            gates = []
            if strategy == "dca":
                gates.append({
                    "mechanism": "capital_budget_gate", "label": "资金预算告警",
                    "applicable": True, "health": "HEALTHY", "state": "ALERT_ONLY",
                    "buy_enabled": True, "sell_enabled": True,
                    "reason": "insufficient_quote_budget",
                })
            rows.append({
                "strategy": strategy, "pair": pair, "bot": f"{strategy}-{pair}",
                "trading_normal": True, "phase": "ACTIVE",
                "final_permissions": {"buy_enabled": True, "sell_enabled": True},
                "blockers": [], "gate_statuses": gates,
            })
        return {"age_seconds": 8, "robots": rows}

    def current_errors(self):
        return {"age_seconds": 2, "errors": []}


class FakeHummingbot:
    def status(self):
        return {"data": {"dca-BTC-USDT": {"error_logs": [{
            "timestamp": time.time() - 3600, "msg": "Not enough budget to create DCA."
        }]}}}


class FakeSystemMetrics:
    def snapshot(self):
        return {
            "cpu": {"used_pct": 12.5, "cores": 4},
            "load": {"one": 0.1, "five": 0.2, "fifteen": 0.3},
            "memory": {
                "used_bytes": 2 * 1024**3, "total_bytes": 8 * 1024**3,
                "available_bytes": 6 * 1024**3, "used_pct": 25.0,
            },
            "disks": {
                "root": {
                    "used_bytes": 20 * 1024**3, "total_bytes": 100 * 1024**3,
                    "available_bytes": 80 * 1024**3, "used_pct": 20.0,
                },
                "extra": {
                    "used_bytes": 80 * 1024**3, "total_bytes": 100 * 1024**3,
                    "available_bytes": 20 * 1024**3, "used_pct": 80.0,
                },
            },
            "uptime_seconds": 90000,
            "errors": [],
        }


class TelegramFlowTests(TestCase):
    def _bot(
        self, root: Path, *, live_enabled: bool = False, mutations_enabled: bool = False,
        model_approval_enabled: bool = False, miniapp_url: str = "",
    ) -> TradingManagementBot:
        token = root / "token"
        token.write_text("123456:test-token", encoding="utf-8")
        guard = root / "guard.json"
        guard.write_text(json.dumps({"last_success_at": time.time(), "phase": "ACTIVE"}), encoding="utf-8")
        inventory = root / "inventory.json"
        inventory.write_text(json.dumps({"healthy": True, "generated_at": time.time()}), encoding="utf-8")
        reports_root = root / "reports"
        runtime_dir = reports_root / "guard_contracts"
        runtime_dir.mkdir(parents=True)
        (runtime_dir / "runtime_risk.json").write_text(json.dumps({
            "schema": "runtime-risk-review-v1", "generated_at": time.time(), "grid": {
                "bot": "grid", "continuous_risk": {"mode": "off"},
                "portfolio_recovery": {"phase": "ACTIVE"}, "pair_recovery": {},
            },
        }), encoding="utf-8")
        settings = Settings(
            token_file=token,
            admin_user_id=7,
            state_dir=root / "state",
            health_path=root / "state" / "health.json",
            hummingbot_api_url="http://api",
            hummingbot_api_username="u",
            hummingbot_api_password="p",
            stocks_api_url="http://stocks",
            stocks_api_username="u",
            stocks_api_password="p",
            grid_guard_path=guard,
            dca_guard_path=guard,
            inventory_path=inventory,
            approval_request_root=root / "weekly",
            approval_evidence_root=root / "evidence",
            approval_decision_root=root / "decisions",
            mutations_enabled=mutations_enabled,
            model_approval_enabled=model_approval_enabled,
            bots={"grid": {"bot_name": "grid", "script": "grid", "conf": "grid"}},
            stocks_live_trading_enabled=live_enabled,
            stocks_miniapp_public_url=miniapp_url,
            reports_root=reports_root,
            btc_v23_approval_request_root=root / "v23" / "weekly",
            btc_v23_approval_evidence_root=root / "v23" / "evidence",
            btc_v23_approval_decision_root=root / "v23" / "decisions",
        )
        bot = TradingManagementBot(settings)
        bot.telegram = FakeTelegram()
        bot.stocks = FakeStocks()
        return bot

    def test_stock_menu_surfaces_effective_operator_capabilities(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), live_enabled=True, mutations_enabled=True)
            text, _ = bot._stock_menu()
            self.assertIn("配置维护：已开放", text)
            self.assertIn("LIVE交易：已授权", text)
            self.assertIn("Connector：正常｜市场阶段：MARKET_OPEN", text)
            self.assertIn("Binance真实经济请求计数：0", text)
            bot.store.close()

    def test_retired_runtime_mode_hides_stock_order_entry_points(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), live_enabled=True, mutations_enabled=True)
            bot.stocks = Mock()
            bot.stocks.health.return_value = {"runtime_mode": "PAPER"}
            text, rows = bot._stock_menu()
            self.assertIn("Runtime 交易状态不可用", text)
            self.assertEqual(["m:stock", "m:home"], [value for row in rows for _, value in row])
            bot.stocks.health.assert_called_once_with()
            bot.store.close()

    def test_live_and_shadow_desk_navigation(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            bot.stocks = Mock()
            bot.miniapp = Mock()
            for mode in ("LIVE","SHADOW"):
                bot.stocks.health.return_value = {"runtime_mode":mode}
                text,rows=bot._stock_menu()
                self.assertIn(mode,text)
                labels=[label for row in rows for label,_ in row]
                self.assertIn("币安账户持仓",labels)
                self.assertIn("打开美股交易台",labels)
            bot.store.close()

    def _pending_model(self, root):
        weekly = root / "weekly"
        weekly.mkdir(exist_ok=True)
        release = "a" * 64
        (weekly / f"approval-request-{release}.json").write_text(json.dumps({
            "release_sha256": release, "model_sha256": "b" * 64,
            "review_started_at": 1, "review_deadline": int(time.time()) + 3600,
        }), encoding="utf-8")
        (weekly / "automation_state.json").write_text(json.dumps({
            "phase": "AWAITING_APPROVAL", "candidate_release_sha256": release,
        }), encoding="utf-8")
        return release[:16]

    def test_model_approval_independent_of_maintenance_and_duplicate_safe(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            bot = self._bot(root, model_approval_enabled=True)
            candidate = self._pending_model(root)
            callback = {"id": "approve-test", "from": {"id": 7},
                        "message": {"chat": {"id": 7}, "message_id": 10}}
            self.assertFalse(bot.settings.mutations_enabled)
            self.assertIn("已启用", bot._approvals_menu()[0])
            result, _ = bot._handle_model_approval(f"a:{candidate}:approve2", callback, 20)
            self.assertIn("已批准", result)
            path = root / "decisions" / "review_decision.json"
            original = path.read_bytes()
            decision = json.loads(original)
            self.assertEqual("approve", decision["decision"])
            self.assertEqual("a" * 64, decision["release_sha256"])
            self.assertEqual("20", decision["telegram_update_id"])
            bot._handle_model_approval(f"a:{candidate}:approve2", callback, 20)
            self.assertEqual(original, path.read_bytes())
            bot.store.db.close()

    def test_model_reject_uses_independent_switch_including_stale_confirmation(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                bot = self._bot(root, model_approval_enabled=enabled, mutations_enabled=not enabled)
                candidate = self._pending_model(root)
                callback = {"id": "reject-test", "from": {"id": 7},
                            "message": {"chat": {"id": 7}, "message_id": 10}}
                session = bot.store.create_session(7, 7, "model_reject", 10)
                sid = session["session_id"]
                bot.store.update_session(sid, payload={"candidate_id": candidate, "reason": "证据不足"})
                result, _ = bot._handle_session_action(f"x:{sid}:reject_confirm", callback, 21)
                path = root / "decisions" / "review_decision.json"
                self.assertEqual(enabled, path.exists())
                if enabled:
                    self.assertEqual("reject", json.loads(path.read_text())["decision"])
                else:
                    self.assertIn("未启用", result)
                    for action in ("approve", "approve2", "reject"):
                        self.assertIn("未启用", bot._handle_model_approval(
                            f"a:{candidate}:{action}", callback, 22)[0])
                    self.assertFalse(path.exists())
                bot.store.db.close()

    def _pending_v23(self, bot, *, default_decision="manual"):
        store = bot.btc_v23_approvals
        release = "2" * 64
        now = int(time.time())
        store.request_root.mkdir(parents=True, exist_ok=True)
        evidence = store.evidence_root / release / "weekly_evidence.json"
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.write_text('{"metrics":{}}', encoding="utf-8")
        request = {
            "schema": REQUEST_SCHEMA, "model_type": MODEL_TYPE, "source_pair": "BTC-FDUSD",
            "release_sha256": release, "baseline_release_sha256": "1" * 64,
            "review_started_at": now - 10, "review_deadline": now + 3600,
            "activation_boundary": now + 7200, "candidate_effective_end": now + 7200 + 604800,
            "default_decision": default_decision,
            "checks": {"historical_grid_noninferior": True, "november_dca_protection": True},
            "attachments": [{"path": evidence.relative_to(store.evidence_root).as_posix(),
                             "sha256": hashlib.sha256(evidence.read_bytes()).hexdigest()}],
        }
        if default_decision == "approve":
            images = self._november_images(bot, "v23", request)
            manifest = json.loads((images / "manifest.json").read_bytes())
            request["attachments"].extend(
                {"path": (images / name).relative_to(store.evidence_root).as_posix(), "sha256": digest}
                for name, digest in manifest["images"].items()
            )
        request_path = store.request_root / f"approval-request-{release}.json"
        automation = store.request_root / "automation_state.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        automation.write_text(json.dumps({
            "schema": STATE_SCHEMA, "model_type": MODEL_TYPE, "phase": "AWAITING_APPROVAL",
            "candidate_release_sha256": release,
            "approval_request_sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
        }), encoding="utf-8")
        return store.candidate(), request_path, automation, evidence

    @staticmethod
    def _v23_callback(*, user_id=7, message_id=10, chat_type="private"):
        return {"id": "v23-action", "from": {"id": user_id},
                "message": {"chat": {"id": 7, "type": chat_type}, "message_id": message_id}}

    @staticmethod
    def _button(rows, label):
        return next(callback for row in rows for text, callback in row if text == label)

    def _november_images(self, bot, model, item):
        release = item["release_sha256"]
        folder = bot.settings.btc_v23_approval_evidence_root / "november" / model / release
        folder.mkdir(parents=True)
        files = {}
        for window in ("nov12", "nov18"):
            for strategy in ("grid", "dca"):
                name = f"{window}_{strategy}_btc.png"
                payload = bytes.fromhex("89504e470d0a1a0a") + name.encode()
                (folder / name).write_bytes(payload)
                files[name] = hashlib.sha256(payload).hexdigest()
        (folder / "manifest.json").write_text(json.dumps({
            "schema": "model-november-backtest-png/1", "model": model, "release_sha256": release,
            "model_sha256": item.get("model_sha256"), "slippage_bps": 2,
            "evidence_sha256": item.get("attachments", [{}])[0].get("sha256"), "images": files,
        }), encoding="utf-8")
        return folder

    def _november_full_images(self, bot, model, item, *, comparison=False):
        release = item["release_sha256"]
        evidence_sha = item.get("attachments", [{}])[0].get("sha256")
        window = "comparison" if comparison else "full"
        folder = bot.settings.btc_v23_approval_evidence_root / f"november_{window}" / model / release
        folder.mkdir(parents=True)
        files = {}
        for strategy in ("grid", "dca"):
            name = f"{window}_{strategy}_btc.png"
            payload = bytes.fromhex("89504e470d0a1a0a") + name.encode()
            (folder / name).write_bytes(payload)
            files[name] = hashlib.sha256(payload).hexdigest()
        proof = json.dumps({"schema": "btc-november-continuous-replay/1",
                            "candidate_release_sha256": release,
                            "candidate_weekly_evidence_sha256": evidence_sha}).encode()
        (folder / "replay_manifest.json").write_bytes(proof)
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps({
            "schema": f"model-november-{window}-backtest-png/1" if not comparison else "model-november-comparison-png/1",
            "model": model, "release_sha256": release,
            "model_sha256": item.get("model_sha256"), "slippage_bps": 2,
            "evidence_sha256": evidence_sha, "images": files,
            "window_start": 1793635200 if comparison else 1794326400, "window_end_exclusive": 1795536000,
            "equity_marks": 6337 if comparison else 4033,
            "comparison_v23_release_sha256": release,
            "replay_manifest_sha256": hashlib.sha256(proof).hexdigest(),
        }), encoding="utf-8")
        return folder, manifest

    def test_btc_v23_review_shows_only_bound_november_pngs(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            bot = self._bot(root, model_approval_enabled=True)
            self._pending_model(root)
            item, _, _, signed_report = self._pending_v23(bot)
            original = signed_report.read_bytes()
            folder = self._november_images(bot, "v23", item)
            _, rows = bot._approvals_menu()
            self.assertEqual("m:v23approvals", self._button(rows, "BTC v23 周审批 · 待审核"))
            bot._notify_new_model_candidates()
            bot._notify_new_model_candidates()
            self.assertEqual(2, len(bot.telegram.sent))
            page, rows = bot._v23_review_page()
            self.assertIn("Grid 历史表现 通过", page)
            self.assertIn("DCA 11 月主跌保护 通过", page)
            _, rows = bot._handle_v23_review(self._button(rows, "查看回测图片"), self._v23_callback())
            for window, label in (("nov12", "11 月 12–15 日主跌"), ("nov18", "11 月 18–21 日主跌")):
                action = self._button(rows, label)
                self.assertLessEqual(len(action.encode()), 64)
                result, _ = bot._handle_v23_review(action, self._v23_callback())
                self.assertIn("两张回测图", result)
                self.assertEqual({str(folder / f"{window}_{strategy}_btc.png") for strategy in ("grid", "dca")},
                                 {entry[2] for entry in bot.telegram.sent[-2:]})
            uploads = len(bot.telegram.sent)
            bot._handle_v23_review(bot._v23_review_callback(item, "files-0"), self._v23_callback())
            self.assertEqual(uploads, len(bot.telegram.sent))
            (folder / "nov18_dca_btc.png").write_bytes(b"altered")
            invalid, _ = bot._handle_v23_review(action, self._v23_callback())
            self.assertIn("校验失败", invalid)
            self.assertEqual(uploads, len(bot.telegram.sent))
            self.assertEqual(original, signed_report.read_bytes())
            self.assertFalse(bot.btc_v23_approvals.decision_root.exists())
            bot.store.close()

    def test_v22_november_charts_from_candidate_and_current_model(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            bot = self._bot(root, model_approval_enabled=True)
            candidate_id = self._pending_model(root)
            subject = bot.approvals.find(candidate_id)
            folder = self._november_images(bot, "v22", subject)
            _, rows = bot._approval_detail(candidate_id)
            _, rows = bot._handle_model_approval(
                self._button(rows, "11 月重点回测图"), self._v23_callback(), 21,
            )
            result, _ = bot._handle_model_approval(self._button(rows, "11 月 12–15 日主跌"),
                                                    self._v23_callback(), 22)
            self.assertIn("两张回测图", result)
            self.assertEqual(str(folder / "nov12_grid_btc.png"), bot.telegram.sent[-2][2])
            bot._parameter_catalog = lambda: {"models": {"active": subject}}
            token = subject["release_sha256"][:16]
            valid, _ = bot._handle_parameters(f"p:nov:{token}:nov18", 7)
            self.assertIn("两张回测图", valid)
            stale, _ = bot._handle_parameters("p:nov:old-release:nov18", 7)
            self.assertIn("已切换", stale)
            bot.store.close()

    def test_november_full_view_requires_the_complete_replay_window(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            bot = self._bot(root, model_approval_enabled=True)
            item, _, _, _ = self._pending_v23(bot)
            folder, manifest = self._november_full_images(bot, "v23", item)
            _, rows = bot._handle_v23_review(bot._v23_review_callback(item, "nov"), self._v23_callback())
            action = self._button(rows, "11 月 11–24 日完整触发过程")
            page, _ = bot._handle_v23_review(action, self._v23_callback())
            self.assertIn("两张回测图", page)
            self.assertEqual({str(folder / "full_grid_btc.png"), str(folder / "full_dca_btc.png")},
                             {entry[2] for entry in bot.telegram.sent[-2:]})
            truncated = {**json.loads(manifest.read_bytes()), "window_end_exclusive": 1795338000}
            manifest.write_text(json.dumps(truncated), encoding="utf-8")
            invalid, _ = bot._handle_v23_review(action, self._v23_callback())
            self.assertIn("时间范围或来源校验失败", invalid)
            self.assertEqual(2, len(bot.telegram.sent))
            bot.store.close()

    def test_november_comparison_sends_two_pngs_and_verifies_the_compared_release(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), model_approval_enabled=True)
            item, _, _, _ = self._pending_v23(bot)
            folder, manifest = self._november_full_images(bot, "v23", item, comparison=True)
            _, rows = bot._handle_v23_review(bot._v23_review_callback(item, "nov"), self._v23_callback())
            action = self._button(rows, "11 月 3–24 日 v22 / v23 同图对比")
            self.assertLessEqual(len(action.encode()), 64)
            page, _ = bot._handle_v23_review(action, self._v23_callback())
            self.assertIn("两张回测图", page)
            self.assertEqual({str(folder / "comparison_grid_btc.png"), str(folder / "comparison_dca_btc.png")},
                             {entry[2] for entry in bot.telegram.sent[-2:]})
            manifest.write_text(json.dumps({**json.loads(manifest.read_bytes()),
                                            "comparison_v23_release_sha256": "f" * 64}), encoding="utf-8")
            invalid, _ = bot._handle_v23_review(action, self._v23_callback())
            self.assertIn("校验失败", invalid)
            self.assertEqual(2, len(bot.telegram.sent))
            bot.store.close()

    def test_btc_v23_approval_checks_private_origin_and_writes_one_bound_decision(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            bot = self._bot(root, model_approval_enabled=True)
            item, _, _, _ = self._pending_v23(bot)
            approval = bot._v23_review_callback(item, "approve")
            with self.assertRaisesRegex(ValueError, "管理员私聊"):
                bot._handle_v23_review(approval, self._v23_callback(chat_type="group"))
            _, rows = bot._handle_v23_review(approval, self._v23_callback())
            confirm = self._button(rows, "确认批准")
            target = bot.btc_v23_approvals.decision_root / f"{item['release_sha256']}.json"
            wrong, _ = bot._handle_session_action(confirm, self._v23_callback(message_id=11), 22)
            self.assertIn("原始私聊消息", wrong)
            self.assertFalse(target.exists())
            result, _ = bot._handle_session_action(confirm, self._v23_callback(), 23)
            self.assertIn("已记录 BTC v23 批准", result)
            decision = json.loads(target.read_bytes())
            self.assertEqual(DECISION_SCHEMA, decision["schema"])
            self.assertEqual(item["request_sha256"], decision["approval_request_sha256"])
            self.assertEqual(item["baseline_release_sha256"], decision["baseline_release_sha256"])
            self.assertEqual("23", decision["telegram_update_id"])
            bot._handle_session_action(confirm, self._v23_callback(), 24)
            self.assertEqual(decision, json.loads(target.read_bytes()))
            self.assertFalse((root / "decisions" / "review_decision.json").exists())
            bot.store.close()

    def test_btc_v23_confirmation_rejects_changed_request_and_evidence(self):
        for change in ("request", "evidence", "withdrawal"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as raw:
                bot = self._bot(Path(raw), model_approval_enabled=True)
                item, request, state, evidence = self._pending_v23(bot)
                _, rows = bot._handle_v23_review(bot._v23_review_callback(item, "approve"), self._v23_callback())
                confirm = self._button(rows, "确认批准")
                if change == "request":
                    request.write_bytes(request.read_bytes() + b"\n")
                    current = json.loads(state.read_bytes())
                    state.write_text(json.dumps({
                        **current, "approval_request_sha256": hashlib.sha256(request.read_bytes()).hexdigest(),
                    }), encoding="utf-8")
                    text, _ = bot._handle_v23_review(
                        bot._v23_review_callback(item, "approve"), self._v23_callback(),
                    )
                    self.assertIn("审批材料已变化", text)
                elif change == "evidence":
                    evidence.write_bytes(evidence.read_bytes() + b"\n")
                else:
                    state.write_text(json.dumps({**json.loads(state.read_bytes()), "phase": "WITHDRAWN"}),
                                     encoding="utf-8")
                with self.assertRaises(ValueError):
                    bot._handle_session_action(confirm, self._v23_callback(), 22)
                self.assertFalse(bot.btc_v23_approvals.decision_root.exists())
                bot.store.close()

    def test_btc_v23_reject_flow_enabled_separately_from_maintenance(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), model_approval_enabled=True, mutations_enabled=False)
            item, _, _, _ = self._pending_v23(bot)
            _, rows = bot._handle_v23_review(bot._v23_review_callback(item, "reject"), self._v23_callback())
            session = bot.store.active_session(7, 7)
            with self.assertRaisesRegex(ValueError, "拒绝原因"):
                bot._handle_text_session({"text": "差"}, session)
            _, rows = bot._handle_text_session({"text": "历史回放需要复核"}, session)
            result, _ = bot._handle_session_action(self._button(rows, "确认拒绝"), self._v23_callback(), 22)
            self.assertIn("拒绝及原因", result)
            payload = json.loads((bot.btc_v23_approvals.decision_root / f"{item['release_sha256']}.json").read_bytes())
            self.assertEqual(("reject", "历史回放需要复核"), (payload["decision"], payload["reason"]))
            bot.store.close()

    def test_btc_v23_expiration_and_approval_permission_hide_approval(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), model_approval_enabled=False)
            item, _, _, _ = self._pending_v23(bot)
            _, rows = bot._v23_review_page()
            self.assertNotIn("批准", [label for row in rows for label, _ in row])
            text, _ = bot._handle_v23_review(bot._v23_review_callback(item, "approve"), self._v23_callback())
            self.assertIn("只开放查看", text)
            expired = bot.btc_v23_approvals.candidate(now=item["review_deadline"])
            self.assertEqual("EXPIRED", expired["phase"])
            self.assertFalse(bot.btc_v23_approvals.decision_root.exists())
            bot.store.close()

    def test_btc_v23_automatic_approval_delivery_waiting_and_result(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), model_approval_enabled=True)
            item, _, state, _ = self._pending_v23(bot, default_decision="approve")
            self.assertEqual("approve", item["default_decision"])
            receipt = bot.btc_v23_approvals.decision_root / "deliveries" / f"{item['release_sha256']}.json"
            original_send = bot.telegram.send_file

            def interrupted(chat_id, path, caption):
                if bot.telegram.sent:
                    raise TelegramError("temporary error")
                return original_send(chat_id, path, caption)

            with patch.object(bot.telegram, "send_file", side_effect=interrupted):
                bot._notify_new_model_candidates()
            self.assertEqual(1, len(bot.telegram.sent))
            self.assertFalse(receipt.exists())
            bot._notify_new_model_candidates()
            bot._notify_new_model_candidates()
            self.assertEqual(5, len(bot.telegram.sent))
            self.assertEqual(4, len({entry[2] for entry in bot.telegram.sent[:-1] if entry[2].endswith(".png")}))
            self.assertIn("无人拒绝且硬门槛复核通过后自动批准", bot.telegram.sent[-1][1])
            delivery = json.loads(receipt.read_bytes())
            self.assertEqual(DELIVERY_SCHEMA, delivery["schema"])
            self.assertEqual(item["request_sha256"], delivery["approval_request_sha256"])
            self.assertEqual(item["release_sha256"], delivery["release_sha256"])
            self.assertEqual(item["attachments"][0]["sha256"], delivery["evidence_sha256"])
            self.assertEqual({row["path"]: row["sha256"] for row in item["attachments"][1:]}, delivery["png_sha256"])
            self.assertTrue(item["review_started_at"] <= delivery["delivered_at"] < item["review_deadline"])
            page, rows = bot._v23_review_page()
            self.assertIn("无人拒绝且硬门槛复核通过后自动批准", page)
            self._button(rows, "批准")
            reject = self._button(rows, "拒绝")
            with patch("management_bot.btc_v23_approval.time.time", return_value=item["review_deadline"]):
                page, rows = bot._v23_review_page()
                self.assertIn("审核截止，等待后台复核", page)
                self.assertNotIn("拒绝", [label for row in rows for label, _ in row])
                text, _ = bot._handle_v23_review(reject, self._v23_callback())
                self.assertIn("已结束审批", text)
                self.assertFalse(list(bot.btc_v23_approvals.decision_root.glob("*.json")))
            state.write_text(json.dumps({**json.loads(state.read_bytes()), "phase": "APPROVED_PENDING_PREWARM",
                                        "approval_mode": "automatic_default"}), encoding="utf-8")
            page, rows = bot._v23_review_page()
            self.assertIn("已批准，待预热核验", page)
            self.assertIn("本候选已按默认策略自动批准", page)
            self.assertNotIn("批准", [label for row in rows for label, _ in row])
            bot.store.db.close()

    def test_btc_v23_automatic_notice_rejects_changed_evidence_before_delivery(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), model_approval_enabled=True)
            item, _, _, _ = self._pending_v23(bot, default_decision="approve")
            png = bot.btc_v23_approvals.evidence_root / item["attachments"][-1]["path"]
            png.write_bytes(b"changed")
            bot._notify_new_model_candidates()
            self.assertFalse(bot.telegram.sent)
            self.assertFalse(bot.btc_v23_approvals.decision_root.exists())
            bot.store.db.close()

    def test_btc_v23_failed_backtest_exposes_evidence_without_approval_button(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), model_approval_enabled=True)
            item, _, state, _ = self._pending_v23(bot)
            state.write_text(json.dumps({
                "schema": STATE_SCHEMA, "model_type": MODEL_TYPE, "phase": "VALIDATION_FAILED",
                "candidate_release_sha256": item["release_sha256"],
                "activation_boundary": item["activation_boundary"], "candidate_effective_end": item["candidate_effective_end"],
                "failed_checks": ["november_dca_protection"], "attachments": item["attachments"],
                "last_error": "当前候选未通过 11 月保护回放。",
            }), encoding="utf-8")
            page, rows = bot._v23_review_page()
            self.assertIn("DCA 11 月主跌保护 未通过", page)
            self.assertNotIn("批准", [label for row in rows for label, _ in row])
            self._november_images(bot, "v23", item)
            _, rows = bot._handle_v23_review(self._button(rows, "查看回测图片"), self._v23_callback())
            text, _ = bot._handle_v23_review(self._button(rows, "11 月 12–15 日主跌"), self._v23_callback())
            self.assertIn("两张回测图", text)
            self.assertTrue(bot.telegram.sent[-1][2].endswith(".png"))
            bot.store.close()
    def test_global_mutation_authorization_enables_stock_whitelist_and_limits(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), live_enabled=True, mutations_enabled=True)
            callback = {"from": {"id": 7}, "message": {"chat": {"id": 7}}}

            whitelist = bot.store.create_session(7, 7, "whitelist_input", 11)
            bot.store.update_session(
                whitelist["session_id"], step="confirm", payload={"symbol": "MSFT", "limit": "1000"},
            )
            text, _ = bot._handle_session_action(
                f"x:{whitelist['session_id']}:wl_confirm", callback, 10,
            )
            self.assertIn("白名单已更新", text)
            self.assertEqual("MSFT", bot.stocks.whitelist_changes[-1][1]["symbol"])

            limits = bot.store.create_session(7, 7, "limits_input", 12)
            bot.store.update_session(
                limits["session_id"], step="confirm",
                payload={"limits": ["500", "1000", "2000", "200"]},
            )
            text, _ = bot._handle_session_action(
                f"x:{limits['session_id']}:limits_confirm", callback, 11,
            )
            self.assertIn("限额已更新", text)
            self.assertEqual(("500", "1000", "2000", "200"), bot.stocks.limit_changes[-1])
            bot.store.close()

    def test_private_owner_only_and_duplicate_update_suppression(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            bot.handle_update({
                "update_id": 1,
                "message": {"from": {"id": 7}, "chat": {"id": 7, "type": "private"}, "text": "/start"},
            })
            bot.handle_update({
                "update_id": 1,
                "message": {"from": {"id": 7}, "chat": {"id": 7, "type": "private"}, "text": "/start"},
            })
            self.assertEqual(1, len(bot.telegram.sent))
            bot.handle_update({
                "update_id": 2,
                "message": {"from": {"id": 8}, "chat": {"id": 8, "type": "private"}, "text": "/start"},
            })
            self.assertEqual(1, len(bot.telegram.sent))
            bot.store.close()

    def test_stock_order_preview_is_inline_and_read_only_does_not_submit(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            text, rows = bot._new_stock_session("stock_order", 7, 7, 11)
            self.assertIn("请选择", text)
            sid = rows[0][0][1].split(":")[1]
            session = bot.store.get_session(sid)
            bot._stock_order_step(session, "symbol", "AAPL")
            session = bot.store.get_session(sid)
            bot._stock_order_step(session, "side", "BUY")
            session = bot.store.get_session(sid)
            bot._stock_order_step(session, "otype", "MARKET")
            session = bot.store.get_session(sid)
            preview, _ = bot._stock_order_step(session, "amount", "100")
            self.assertIn("权威预检通过", preview)
            session = bot.store.get_session(sid)
            result, _ = bot._stock_order_step(session, "confirm", "-")
            self.assertIn("Telegram 实盘提交权限关闭", result)
            bot.store.close()

    def test_stock_business_preflight_failure_keeps_wizard_and_offers_edits(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), live_enabled=True)
            bot.stocks.preview_allowed = False
            _, rows = bot._new_stock_session("stock_order", 7, 7, 11)
            sid = rows[0][0][1].split(":")[1]
            bot._stock_order_step(bot.store.get_session(sid), "symbol", "AAPL")
            bot._stock_order_step(bot.store.get_session(sid), "side", "BUY")
            bot._stock_order_step(bot.store.get_session(sid), "otype", "MARKET")
            text, buttons = bot._stock_order_step(bot.store.get_session(sid), "amount", "300")
            self.assertIn("预检未通过", text)
            self.assertIn("当前占用：900", text)
            self.assertEqual("修改金额", buttons[0][0][0])
            self.assertIsNotNone(bot.store.get_session(sid))
            self.assertEqual([], bot.stocks.created)
            bot.store.close()

    def test_stock_live_trading_is_independent_from_global_mutation_switch(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), live_enabled=True)
            _, rows = bot._new_stock_session("stock_order", 7, 7, 11)
            sid = rows[0][0][1].split(":")[1]
            bot._stock_order_step(bot.store.get_session(sid), "symbol", "AAPL")
            bot._stock_order_step(bot.store.get_session(sid), "side", "BUY")
            bot._stock_order_step(bot.store.get_session(sid), "otype", "MARKET")
            preview, _ = bot._stock_order_step(bot.store.get_session(sid), "amount", "100")
            self.assertIn("执行范围：LIVE", preview)
            self.assertIn("实盘授权", preview)
            result, _ = bot._stock_order_step(bot.store.get_session(sid), "confirm", "-")
            self.assertIn("LIVE创建请求已处理", result)
            self.assertEqual("order", bot.stocks.created[0][0])
            self.assertNotIn("connector_name", bot.stocks.created[0][1])
            bot.store.close()

    def test_stock_market_request_queues_while_closed_and_persists_notification_mapping(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), live_enabled=True)
            bot.stocks.market_phase = "MARKET_CLOSED"
            _, rows = bot._new_stock_session("stock_order", 7, 7, 11)
            sid = rows[0][0][1].split(":")[1]
            bot._stock_order_step(bot.store.get_session(sid), "symbol", "AAPL")
            bot._stock_order_step(bot.store.get_session(sid), "side", "BUY")
            bot._stock_order_step(bot.store.get_session(sid), "otype", "MARKET")
            preview, _ = bot._stock_order_step(bot.store.get_session(sid), "amount", "100")
            self.assertIn("闭市排队", preview)
            self.assertIn("开市按最新Ask重算股数", preview)
            result, _ = bot._stock_order_step(bot.store.get_session(sid), "confirm", "-")
            self.assertIn("开市自动激活", result)
            request = bot.stocks.created[0][1]
            self.assertEqual("QUEUE_IF_CLOSED", request["activation_policy"])
            self.assertEqual("100", request["quote_budget"])
            subscriptions = bot.store.stock_schedule_subscriptions()
            self.assertEqual(1, len(subscriptions))
            self.assertEqual(1, subscriptions[0]["last_version"])
            bot.store.close()

    def test_stock_schedule_notification_only_fires_on_status_transition(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), live_enabled=True)
            schedule_id = "sch-no-spam"
            bot.stocks.schedules[schedule_id] = {
                "schedule_id": schedule_id,
                "status": "WAITING_SESSION",
                "version": 2,
                "request_payload": {"symbol": "AAPL", "side": "BUY"},
                "last_block_reason": "waiting_for_market_open",
            }
            bot.store.subscribe_stock_schedule(schedule_id, 7, 7)
            bot.store.mark_stock_schedule_notified(schedule_id, "QUEUED", 1)

            bot._notify_stock_schedules()
            self.assertEqual(1, len(bot.telegram.sent))
            self.assertIn("等待交易时段", bot.telegram.sent[0][1])

            # Repeated scheduler heartbeats may advance the internal version,
            # but do not constitute a new Telegram lifecycle event.
            bot.stocks.schedules[schedule_id]["version"] = 99
            bot.stocks.schedules[schedule_id]["last_block_reason"] = "still_closed"
            bot._notify_stock_schedules()
            self.assertEqual(1, len(bot.telegram.sent))

            bot.stocks.schedules[schedule_id]["status"] = "WAITING_PREFLIGHT"
            bot.stocks.schedules[schedule_id]["version"] = 100
            bot._notify_stock_schedules()
            self.assertEqual(2, len(bot.telegram.sent))
            self.assertIn("等待开市预检", bot.telegram.sent[1][1])
            bot.store.close()

    def test_missing_schedule_is_retired_without_warning_loop(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), live_enabled=True)
            schedule_id = "sch-reset-history"
            bot.store.subscribe_stock_schedule(schedule_id, 7, 7)

            def missing(_schedule_id):
                raise ServiceError("schedule not found", status_code=404)

            bot.stocks.scheduled_detail = missing
            bot._notify_stock_schedules()
            self.assertEqual([], bot.store.stock_schedule_subscriptions())
            self.assertEqual([], bot.telegram.sent)
            bot.store.close()

    def test_position_limit_wizard_uses_live_quote_and_price_based_risk_preview(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), live_enabled=True)
            _, rows = bot._new_stock_session("stock_position", 7, 7, 11)
            sid = rows[0][0][1].split(":")[1]
            bot._stock_position_step(bot.store.get_session(sid), "symbol", "AAPL")
            bot._stock_position_step(bot.store.get_session(sid), "amount", "100")
            price_step, price_rows = bot._stock_position_step(
                bot.store.get_session(sid), "entry", "LIMIT"
            )
            self.assertIn("AAPL 最新行情", price_step)
            self.assertIn("买一 Bid：199", price_step)
            self.assertIn("卖一 Ask：200", price_step)
            self.assertIn("行情时间：", price_step)
            self.assertIn("按最新卖一 200", price_rows[0][0][0])

            barrier_step, _ = bot._stock_position_step(
                bot.store.get_session(sid), "price_latest", "-"
            )
            self.assertIn("LIMIT入场价：200", barrier_step)
            self.assertIn("止盈3% → 约 206.0000", barrier_step)
            self.assertIn("止损2% → 约 196.0000", barrier_step)
            self.assertIn("预期盈亏比：1.50:1", barrier_step)

            preview, _ = bot._stock_position_step(
                bot.store.get_session(sid), "barriers", "default"
            )
            self.assertIn("止盈触发参考：206.0000", preview)
            self.assertIn("止损触发参考：196.0000", preview)
            self.assertIn("限价相对最新卖一：0.0000%", preview)
            session = bot.store.get_session(sid)
            self.assertEqual("200", session["payload"]["request"]["entry_price"])
            result, _ = bot._stock_position_step(session, "confirm", "-")
            self.assertIn("LIVE创建请求已处理", result)
            self.assertEqual("position", bot.stocks.created[0][0])
            bot.store.close()

    def test_custom_limit_input_prompt_contains_current_market_reference(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            _, rows = bot._new_stock_session("stock_position", 7, 7, 11)
            sid = rows[0][0][1].split(":")[1]
            bot._stock_position_step(bot.store.get_session(sid), "symbol", "AAPL")
            bot._stock_position_step(bot.store.get_session(sid), "amount", "100")
            bot._stock_position_step(bot.store.get_session(sid), "entry", "LIMIT")
            session = bot.store.get_session(sid)
            bot.store.update_session(sid, step="input_price")
            context, _ = bot._stock_quote_context(session["payload"]["symbol"], "BUY")
            prompt = f"{context}\n\n请输入自定义LIMIT入场价（USDC）："
            self.assertIn("买一 Bid：199", prompt)
            self.assertIn("卖一 Ask：200", prompt)
            self.assertIn("价差：1", prompt)
            self.assertIn("数据年龄：", prompt)
            bot.store.close()

    def test_callback_data_stays_below_telegram_limit(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            _, rows = bot._new_stock_session("stock_order", 7, 7, 11)
            for row in rows:
                for _, callback in row:
                    self.assertLessEqual(len(callback.encode()), 64)
            bot.store.close()

    def test_profit_uses_owned_mtm_snapshots_for_grid_and_dca(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            bot.reports = FakeReports()
            text = bot._profit()
            self.assertIn("BTC-FDUSD", text)
            self.assertIn("+1.2345 FDUSD", text)
            self.assertIn("ETH-USDT", text)
            self.assertNotIn("无可信数据", text)
            bot.store.close()

    def test_overview_includes_host_cpu_memory_and_two_disks(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            bot.hummingbot = FakeHummingbot()
            bot.system_metrics = FakeSystemMetrics()
            text = bot._overview()
            self.assertIn("OCI宿主机资源", text)
            self.assertIn("CPU：12.5% / 4核", text)
            self.assertIn("内存：2.0/8.0 GiB （25.0%）", text)
            self.assertIn("根盘 /：20.0/100.0 GiB （20.0%）", text)
            self.assertIn("数据盘 extra_drive：80.0/100.0 GiB （80.0%）", text)
            self.assertIn("宿主机运行：1天1小时", text)
            bot.store.close()

    def test_overview_is_host_only_without_trading_dependencies(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            try:
                bot.system_metrics = FakeSystemMetrics()
                bot.hummingbot = Mock()
                bot.stocks = Mock()
                bot.reports = Mock()
                bot.contracts = Mock()
                text = bot._overview()
                for forbidden in ("Grid", "DCA", "Stock", "机器人", "风控", "交易"):
                    self.assertNotIn(forbidden, text)
                self.assertIn("查询时间", text)
                for client in (bot.hummingbot, bot.stocks, bot.reports, bot.contracts):
                    self.assertEqual([], client.mock_calls)
            finally:
                bot.store.close()

    def test_current_errors_are_grouped_by_effect_and_ignore_old_logs(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            bot.reports = FakeReports()
            bot.hummingbot = FakeHummingbot()
            text = bot._errors()
            self.assertIn("4/4 正常交易", text)
            self.assertIn("仅告警，BUY/SELL仍放行", text)
            self.assertNotIn("Not enough budget", text)
            self.assertNotIn("交易阻塞：", text)
            bot.store.close()

    def test_bot_menu_does_not_show_rolling_error_history(self):
        old = {
            "status": "running",
            "error_logs": [
                {"timestamp": time.time() - 3600, "msg": "old error"}
                for _ in range(7)
            ],
        }
        line = TradingManagementBot._bot_line("grid-live-fdusd-400", old)
        self.assertEqual("• grid-live-fdusd-400：运行中", line)
        self.assertNotIn("滚动历史", line)
        self.assertNotIn("当前错误", line)

    def test_current_grid_execution_failure_is_not_a_nonblocking_reminder(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            bot.reports = FakeReports()
            bot.hummingbot = FakeHummingbot()
            bot.reports.current_errors = lambda: {"errors": [{
                "component": "grid_order_execution:ETH-FDUSD", "pair": "ETH-FDUSD",
                "summary": "网格重建未完成", "first_seen_at": time.time() - 70,
                "residual_orders": [{"side": "SELL", "price": "2828.68",
                                     "origQty": "0.0104", "executedQty": "0.003"}],
            }]}
            text = bot._errors()
            self.assertIn("交易阻塞：", text)
            self.assertIn("正常交易 3/4", text)
            self.assertIn("2828.68", text)
            self.assertIn("0.0074", text)
            self.assertIn("解除条件", text)
            bot.store.close()

    def test_admin_menu_keeps_existing_commands_and_adds_stock_desk(self):
        from unittest.mock import Mock

        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw), miniapp_url="https://desk.example/stocks/")
            menu_url = "https://desk.example/stocks/?entry=menu"
            chat = {"id": 7, "type": "private"}
            bot.telegram = TelegramAPI("123:test")
            bot.telegram._call = Mock(return_value={"message_id": 1})
            bot._sync_command_menu()
            commands, admin_commands, menu = bot.telegram._call.call_args_list
            self.assertEqual("setMyCommands", commands.args[0])
            self.assertEqual({"type": "all_private_chats"}, json.loads(commands.args[1]["scope"]))
            base_commands = json.loads(commands.args[1]["commands"])
            self.assertEqual(["start", "status", "profit"], [item["command"] for item in base_commands])
            self.assertEqual("setMyCommands", admin_commands.args[0])
            self.assertEqual({"type": "chat", "chat_id": 7}, json.loads(admin_commands.args[1]["scope"]))
            self.assertEqual([*base_commands, {"command": "stocks", "description": "打开美股交易台"}],
                             json.loads(admin_commands.args[1]["commands"]))
            self.assertEqual("setChatMenuButton", menu.args[0])
            self.assertEqual("7", menu.args[1]["chat_id"])
            self.assertEqual({"type": "commands"}, json.loads(menu.args[1]["menu_button"]))

            bot.handle_update({"update_id": 1, "message": {"chat": chat, "from": chat, "text": "/start"}})
            bot.handle_update({"update_id": 2, "callback_query": {"id": "home", "from": chat, "data": "m:home",
                              "message": {"chat": chat, "message_id": 1}}})
            web_app_button = {"text": "打开美股交易台", "web_app": {"url": menu_url}}
            for method in ("sendMessage", "editMessageText"):
                payloads = [call.args[1] for call in bot.telegram._call.call_args_list if call.args[0] == method]
                self.assertEqual(1, len(payloads))
                rows = json.loads(payloads[0]["reply_markup"])["inline_keyboard"]
                self.assertEqual(web_app_button, rows[0][0])
                self.assertIn("m:stock", [item.get("callback_data") for row in rows for item in row])
            bot.handle_update({"update_id": 3, "message": {"chat": chat, "from": chat, "text": "/stocks"}})
            method, payload = bot.telegram._call.call_args.args
            self.assertEqual("sendMessage", method)
            self.assertEqual(web_app_button, json.loads(payload["reply_markup"])["inline_keyboard"][0][0])
            for update_id, sender, destination in (
                (4, {"id": 8}, {"id": 8, "type": "private"}),
                (5, chat, {"id": -10, "type": "group"}),
            ):
                bot.telegram._call.reset_mock()
                bot.handle_update({"update_id": update_id, "message": {
                    "chat": destination, "from": sender, "text": "/stocks",
                }})
                bot.telegram._call.assert_not_called()
            bot.store.close()

    def test_fixed_commands_map_to_the_same_inline_pages(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            bot.reports = FakeReports()
            bot.hummingbot = FakeHummingbot()
            bot.system_metrics = FakeSystemMetrics()
            bot._sync_command_menu()
            self.assertEqual(["start", "status", "profit"], [
                item["command"] for item in bot.telegram.commands
            ])
            self.assertEqual(bot.telegram.commands, bot.telegram.chat_commands[7])
            self.assertEqual(7, bot.telegram.command_menu_chat_id)
            for update_id, command, heading in (
                (101, "/start", "交易系统维护管理 Bot V3"),
                (102, "/status", "系统总览"),
                (103, "/profit", "Grid / DCA / Stock 收益"),
            ):
                bot.handle_update({
                    "update_id": update_id,
                    "message": {"from": {"id": 7}, "chat": {
                        "id": 7, "type": "private"}, "text": command},
                })
                self.assertIn(heading, bot.telegram.sent[-1][1])
            self.assertEqual(
                bot._command_route("m:profit")[0], bot.telegram.sent[-1][1]
            )
            bot.store.close()

    def test_risk_status_uses_final_per_robot_permissions(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            bot.reports = FakeReports()
            overview = bot._risk()
            self.assertIn("4/4 正常交易", overview)
            self.assertIn("GRID BTC-FDUSD", overview)
            self.assertIn("BUY 放行｜SELL 放行", overview)
            self.assertNotIn("合同已过期", overview)
            detail = bot._risk_detail("dca", "BTC-USDT")
            self.assertIn("✅ 正常交易", detail)
            self.assertIn("资金预算告警：提醒（不阻塞）", detail)
            self.assertIn("报价币预算不足，仅告警", detail)
            self.assertIn("当前没有阻塞交易的风控门", detail)
            for row in bot._risk_rows():
                for _, callback in row:
                    self.assertLessEqual(len(callback.encode()), 64)
            bot.store.close()

    def test_models_and_parameters_are_read_only_inline_pages(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            bot.parameters = FakeParameters()
            menu, rows = bot._models()
            self.assertIn("模型与参数（只读）", menu)
            self.assertIn("已上线历史模型：1个", menu)
            self.assertTrue(any(callback == "p:grid" for row in rows for _, callback in row))
            callbacks = [callback for row in rows for _, callback in row]
            self.assertIn("p:model", callbacks)
            self.assertIn("p:candidate", callbacks)
            self.assertIn("p:model_history", callbacks)
            self.assertNotIn("p:evidence", callbacks)
            self.assertNotIn("p:versions", callbacks)
            grid, _ = bot._grid_parameters("BTC")
            self.assertIn("Grid总范围：6.0000%", grid)
            self.assertIn("Maker费用：0.0000%", grid)
            dca, _ = bot._dca_parameters("BTC")
            self.assertIn("止损：5.0000%", dca)
            risk, _ = bot._risk_parameters("grid", "BTC")
            self.assertIn("交易结论：正常交易", risk)
            self.assertIn("最终权限：BUY=放行 / SELL=放行", risk)
            self.assertIn("亏损阈值=6", risk)
            model, _ = bot._v22_model()
            self.assertIn("当前模型周：第39周", model)
            self.assertIn("BTC：Risk-On（普通BUY放行）", model)
            self.assertIn("ETH：Risk-Off（普通BUY阻止）", model)
            self.assertIn("最近一根已收盘的5分钟K线", model)
            self.assertNotIn("Release", model)
            self.assertNotIn("Generation", model)
            self.assertNotIn("哈希", model)
            self.assertNotIn("valid_until", model)
            _, model_rows = bot._v22_model()
            self.assertFalse(any("p:img:" in callback for row in model_rows for _, callback in row))
            candidate, candidate_rows = bot._candidate_model()
            self.assertIn("目标模型周：第40周", candidate)
            self.assertIn("360天证据：0/4张已验证", candidate)
            self.assertNotIn("e" * 16, candidate)
            self.assertTrue(any(callback.startswith("a:") for row in candidate_rows for _, callback in row))
            history, history_rows = bot._model_history()
            self.assertIn("曾参与实盘", history)
            self.assertTrue(any(callback == "p:hist_model:0" for row in history_rows for _, callback in row))
            detail, _ = bot._model_history_detail(0)
            self.assertIn("实际上线", detail)
            self.assertIn("精确360天证据：无可信记录", detail)
            self.assertNotIn("9" * 16, detail)
            for _, callback in [button for row in rows for button in row]:
                self.assertLessEqual(len(callback.encode()), 64)
            bot.store.close()

    def test_current_model_rolling_buttons_replace_frozen_evidence_callbacks(self):
        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            parameters = FakeParameters()
            original_catalog = parameters.catalog
            parameters.catalog = lambda: {
                **original_catalog(),
                "models": {**original_catalog()["models"], "active": {
                    **original_catalog()["models"]["active"], "exact_evidence_count": 4,
                }},
            }
            image = Path(raw) / "current.png"
            image.write_bytes(b"png")
            parameters.model_attachment = lambda *_args, **_kwargs: {"path": str(image)}
            bot.parameters = parameters
            _, rows = bot._v22_model()
            callbacks = [callback for row in rows for _, callback in row]
            self.assertIn("p:roll:current:aaaaaaaaaaaaaaaa:grid:BTC", callbacks)
            text, _ = bot._handle_parameters("p:img:current:grid:BTC", 7)
            self.assertIn("最新模型页", text)
            self.assertFalse(bot.telegram.sent)
            bot.store.close()

    def test_model_approval_pages_do_not_expose_technical_hashes(self):
        class Approvals:
            item = {"candidate_id": "a" * 16, "model_type": "v22_weekly_buy_gate",
                    "release_sha256": "a" * 64, "model_sha256": "b" * 64,
                    "review_deadline": int(time.time()) + 3600, "checks": {"hashes": True},
                    "status": "PENDING"}

            def pending(self):
                return [self.item]

            def find(self, _candidate_id):
                return self.item

            def evidence(self, _item):
                return {"attachments": []}

        with tempfile.TemporaryDirectory() as raw:
            bot = self._bot(Path(raw))
            bot.approvals = Approvals()
            menu, _ = bot._approvals_menu()
            detail, _ = bot._approval_detail("a" * 16)
            combined = menu + detail
            self.assertNotIn("a" * 16, combined)
            self.assertNotIn("b" * 16, combined)
            self.assertNotIn("Release", combined)
            self.assertNotIn("模型哈希", combined)
            bot.store.close()


class ParameterDisplayTests(TestCase):
    def test_candidate_page_uses_the_supplied_clock_without_changing_evidence(self):
        now = 1792555200.75
        catalog = {"models": {"candidate": [{
            "release_sha256": "e" * 64, "status": "BLOCKED", "model_week": 40,
            "effective_start": "2026-10-21T00:00:00Z",
            "effective_end": "2026-10-28T00:00:00Z",
            "review_deadline": str(now + 3661),
            "checks": {"hashes": True, "evidence": False, "unknown": None},
            "exact_evidence_count": 5,
        }]}}
        original = deepcopy(catalog)
        self.assertEqual(parameter_display.candidate_model(catalog, now=now), (
            "🆕 v22 候选模型\n"
            "状态：检查失败\n"
            "目标模型周：第40周\n"
            "有效期（北京时间）：2026-10-21 08:00 至 2026-10-28 08:00\n"
            "自动审批倒计时：1小时1分钟\n"
            "硬门槛：1/3项通过\n"
            "失败原因：回测证据完整性、候选完整性检查\n"
            "360天证据：4/4张已验证\n\n"
            "本页只读；批准或拒绝请进入模型审批。",
            [[("前往模型审批", "a:eeeeeeeeeeeeeeee:view")],
             [("⬅️ 模型与参数", "m:models"), ("🏠 主菜单", "m:home")]],
        ))
        expired, _ = parameter_display.candidate_model(catalog, now=now + 7200)
        self.assertIn("自动审批倒计时：0小时0分钟", expired)
        self.assertEqual(catalog, original)

    def test_missing_grid_and_risk_parameters_preserve_unknown_values(self):
        self.assertEqual(parameter_display.grid_parameters({}, "BTC"), (
            "🟦 Grid BTC-FDUSD 当前生效参数\n"
            "落地状态：未知\n参数版本：-\n\n"
            "单对资金：- FDUSD\n单侧资金：- FDUSD\n"
            "Grid总范围：无可信数据\nGrid层数：-\n止盈：无可信数据\n"
            "移动阈值：无可信数据\n移动冷却：-\n挂单刷新：-\n"
            "最小订单：- FDUSD\nMaker费用：0.0000%",
            [[("BTC-FDUSD", "p:grid:BTC"), ("ETH-FDUSD", "p:grid:ETH")],
             [("⬅️ 模型与参数", "m:models"), ("🏠 主菜单", "m:home")]],
        ))
        self.assertEqual(parameter_display.risk_parameters({}, "grid", "BTC"), (
            "🛡 GRID BTC-FDUSD 风控门参数\n交易结论：交易受限\n"
            "最终权限：BUY=不适用 / SELL=不适用\n",
            [[("Grid BTC", "p:risk:grid:BTC"), ("Grid ETH", "p:risk:grid:ETH")],
             [("DCA BTC", "p:risk:dca:BTC"), ("DCA ETH", "p:risk:dca:ETH")],
             [("⬅️ 模型与参数", "m:models"), ("🏠 主菜单", "m:home")]],
        ))

    def test_history_limit_keeps_exact_evidence_buttons_bound_to_selected_entry(self):
        catalog = {"models": {"history": [{"exact_evidence_count": 4}] * 4}}
        text, rows = parameter_display.model_history_detail(catalog, 2)
        self.assertEqual(text,
                         "🕒 历史模型 3\n模型周：第-周\n"
                         "签名有效期（北京时间）：无可信记录 至 无可信记录\n"
                         "实际上线：无可信记录\n实际下线：无可信记录\n替换原因：无可信记录")
        self.assertEqual(rows, [
            [("Grid BTC 360天", "p:img:history:2:grid:BTC"),
             ("Grid ETH 360天", "p:img:history:2:grid:ETH")],
            [("DCA BTC 360天", "p:img:history:2:dca:BTC"),
             ("DCA ETH 360天", "p:img:history:2:dca:ETH")],
            [("⬅️ 历史模型", "p:model_history"), ("🏠 主菜单", "m:home")],
        ])
        for index in (-1, 3):
            with self.subTest(index=index):
                with self.assertRaisesRegex(ValueError, "历史模型不存在或列表已更新"):
                    parameter_display.model_history_detail(catalog, index)


class TelegramTransportTests(TestCase):
    def test_transport_error_does_not_leak_token(self):
        api = TelegramAPI("123456:super-secret")

        class Broken:
            @staticmethod
            def post(*_args, **_kwargs):
                raise RuntimeError("network down")

        api.session = Broken()
        with self.assertRaises(TelegramError) as raised:
            api.get_updates(0)
        self.assertNotIn("super-secret", str(raised.exception))
