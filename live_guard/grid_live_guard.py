#!/usr/bin/env python3
"""External fail-closed guard for the isolated live Grid portfolios."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import sys
import time
from contextlib import closing, nullcontext
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import requests

from grid_live_common import (
    PAIR_DRAWDOWN_LIMIT_PCT, PORTFOLIO_DRAWDOWN_LIMIT_PCT, PORTFOLIOS,
    budget_for_quote,
)
from grid_xgboost_risk_gate import MODEL_VERSION as XGBOOST_MODEL_VERSION
from grid_xgboost_risk_gate import SCHEMA as XGBOOST_GATE_SCHEMA
from grid_xgboost_risk_gate import atomic_json as atomic_gate_json
from grid_xgboost_risk_gate import load_runtime_xgboost_gate
from ethbtc_forced_exit_contract import (
    MODEL_VERSION as V22_MODEL_VERSION,
    PACKAGE_ID as V22_PACKAGE_ID,
    SCHEMA as V22_GATE_SCHEMA,
    atomic_json as atomic_v22_json,
    load_runtime_contract as load_runtime_v22_contract,
)
from risk_recovery import (
    EMERGENCY_ESCALATION_SECONDS,
    EXIT_CRITICAL_SECONDS,
    EXITING,
    PORTFOLIO_COOLDOWN_SECONDS,
    REQUIRED_HEALTHY_CYCLES,
    STRATEGY_COOLDOWN_SECONDS,
    advance_integrity_failure,
    classify_integrity_failure,
)
try:
    from grid_fill_reconciliation import flatten_candidates, native_flatten_candidates, native_intent_bindings, read_grid_accounting_view
except ModuleNotFoundError:
    from live_guard.grid_fill_reconciliation import flatten_candidates, native_flatten_candidates, native_intent_bindings, read_grid_accounting_view
try:
    from account_inventory import (
        SCHEMA as INVENTORY_STATUS_SCHEMA,
        UnifiedInventoryLedger,
        api_key_fingerprint,
        canonical_sha256,
    )
    from emergency_execution import execute_market_liquidation, verify_market_liquidation
    from runtime_endpoints import OFFICIAL_BINANCE_API, binance_api_base, scenario_mode
except ModuleNotFoundError:
    from live_guard.account_inventory import (
        SCHEMA as INVENTORY_STATUS_SCHEMA,
        UnifiedInventoryLedger,
        api_key_fingerprint,
        canonical_sha256,
    )
    from live_guard.emergency_execution import (
        execute_market_liquidation, verify_market_liquidation,
    )
    from live_guard.runtime_endpoints import (
        OFFICIAL_BINANCE_API, binance_api_base, scenario_mode,
    )
try:
    from telegram_notifications import (
        RuntimeErrorChannel, append_event, build_event,
        is_structured_grid_maker_rejection, runtime_error_lines,
        sanitize_runtime_error,
    )
except ModuleNotFoundError:
    from live_guard.telegram_notifications import (
        RuntimeErrorChannel, append_event, build_event,
        is_structured_grid_maker_rejection, runtime_error_lines,
        sanitize_runtime_error,
    )

try:
    from emergency_clients import BinanceEmergencyClient, DockerEmergencyClient
    from emergency_accounting import emergency_fill_metrics
except ModuleNotFoundError:
    from live_guard.emergency_clients import BinanceEmergencyClient, DockerEmergencyClient
    from live_guard.emergency_accounting import emergency_fill_metrics


LOG = logging.getLogger("grid-live-guard")

try:
    from get_only_read_client import GetOnlyReadClient, read_retry_session
except ModuleNotFoundError:
    from scripts.get_only_read_client import GetOnlyReadClient, read_retry_session


def _read_retry_session(*, retry_total: int = 2) -> requests.Session:
    return read_retry_session(retry_total=retry_total)
BINANCE_API = OFFICIAL_BINANCE_API
SCALE = Decimal("1000000")
EXIT_TAKEOVER_SECONDS = 60


def fill_pnl(
    rows: list[tuple[Any, ...]], mark_price: Decimal, base_asset: str | None = None,
) -> tuple[Decimal, Decimal]:
    cashflow, net_base, fees = Decimal("0"), Decimal("0"), Decimal("0")
    for row in rows:
        side, price_raw, amount_raw, fee_raw = row[:4]
        trade_fee_raw = row[4] if len(row) > 4 else None
        price, amount = Decimal(price_raw) / SCALE, Decimal(amount_raw) / SCALE
        fee = Decimal(fee_raw or 0) / SCALE
        base_fee = Decimal("0")
        if base_asset and trade_fee_raw:
            try:
                trade_fee = (
                    json.loads(trade_fee_raw)
                    if isinstance(trade_fee_raw, str) else trade_fee_raw
                )
                if isinstance(trade_fee, Mapping):
                    base_fee += sum(
                        (
                            Decimal(str(item.get("amount", "0")))
                            for item in trade_fee.get("flat_fees", ())
                            if str(item.get("token", "")).upper() == base_asset.upper()
                        ),
                        Decimal("0"),
                    )
                    if str(trade_fee.get("percent_token") or "").upper() == base_asset.upper():
                        base_fee += amount * Decimal(str(trade_fee.get("percent", "0")))
            except (TypeError, ValueError, json.JSONDecodeError):
                base_fee = Decimal("0")
        if str(side).upper() == "BUY":
            cashflow -= price * amount
            net_base += amount - base_fee
        elif str(side).upper() == "SELL":
            cashflow += price * amount
            net_base -= amount + base_fee
        # Base-denominated fees are already reflected in net inventory and
        # therefore must not be charged a second time as quote fees in MTM.
        fees += max(fee - base_fee * price, Decimal("0"))
    return cashflow + net_base * mark_price - fees, net_base


def peak_drawdown(current_equity: Decimal, stored_peak: Decimal,
                  initial_equity: Decimal) -> tuple[Decimal, Decimal]:
    peak = max(stored_peak, initial_equity, current_equity)
    drawdown = (peak - current_equity) / peak if peak > 0 else Decimal("0")
    return peak, drawdown


class ApiClient(GetOnlyReadClient):
    def __init__(self):
        super().__init__(
            os.getenv("HUMMINGBOT_API_URL", "http://hummingbot-api:8000"),
            auth=(os.environ["USERNAME"], os.environ["PASSWORD"]),
        )

    def status(self) -> Any:
        return self.request("GET", "/bot-orchestration/status")

    def stop(self, bot_name: str) -> Any:
        return self.request("POST", "/bot-orchestration/stop-bot", {
            "bot_name": bot_name, "skip_order_cancellation": False, "async_backend": False,
        })

    def active_containers(self, name_filter: str) -> Any:
        return self.request(
            "GET", "/docker/active-containers",
            params={"name_filter": name_filter}, timeout=30,
        )

    def market(self, profile: str, pair: str, side: str, amount: Decimal) -> Any:
        return self.request("POST", "/trading/orders", {
            "account_name": profile, "connector_name": "binance", "trading_pair": pair,
            "trade_type": side, "amount": str(amount), "order_type": "MARKET", "position_action": "OPEN",
        })


class Guard:
    def __init__(self):
        self.bots_path = Path(os.getenv("BOTS_PATH", "/workspace/bots"))
        self.state_dir = Path(os.getenv("GRID_LIVE_STATE_PATH", "/workspace/grid-live-state"))
        self.manifest_path = Path(os.getenv(
            "GRID_LIVE_RESERVATIONS", "/workspace/grid-live-state/capital_reservations.json"
        ))
        self.manifest = (
            json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if self.manifest_path.exists()
            else {"reservations": {}}
        )
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.state_dir / "guard_state.json"
        self.audit_path = self.state_dir / "risk_audit.jsonl"
        self.notification_path = self.state_dir / "telegram_events.jsonl"
        self.runtime_errors = RuntimeErrorChannel(
            event_path=self.notification_path,
            state_path=self.state_dir / "runtime_error_state.json",
            source="grid-live-guard", strategy="grid",
            bot="grid-live-fdusd-400", pair="BTC-FDUSD,ETH-FDUSD",
        )
        self.runtime_error_notify_after_seconds = min(
            10.0,
            max(5.0, float(os.getenv("GRID_RUNTIME_ERROR_NOTIFY_AFTER_SECONDS", "6"))),
        )
        self.runtime_log_cursor_path = self.state_dir / "runtime_log_cursor.json"
        try:
            self.runtime_log_cursors = json.loads(
                self.runtime_log_cursor_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError, TypeError):
            self.runtime_log_cursors = {"grid-live-fdusd-400": time.time()}
        self.inventory_ledger = UnifiedInventoryLedger(Path(os.getenv(
            "ACCOUNT_INVENTORY_LEDGER_PATH", "/workspace/account-inventory"
        )))
        self.interval = max(2, int(os.getenv("GRID_LIVE_GUARD_INTERVAL", "10")))
        self.fail_closed_seconds = max(
            20, int(os.getenv("GRID_LIVE_FAIL_CLOSED_SECONDS", "60"))
        )
        self.technical_refresh_seconds = max(
            10, int(os.getenv("GRID_XGBOOST_GATE_DISTRIBUTION_SECONDS", "30"))
        )
        self.armed = os.getenv("GRID_LIVE_TRADING_ENABLED", "false").lower() == "true"
        self.shadow = os.getenv("GRID_LIVE_GUARD_SHADOW", "false").lower() == "true"
        # FDUSD pair breakers live in the strategy so each pair can halt and
        # restore its own inventory.  An external full-bot trip would collapse
        # that isolation and is therefore intentionally disabled for FDUSD.
        self.fdusd_external_breakers_enabled = os.getenv(
            "GRID_FDUSD_EXTERNAL_BREAKERS_ENABLED", "false"
        ).lower() == "true"
        if self.armed and self.shadow:
            raise ValueError("Grid Guard cannot be armed and shadowed at the same time")
        self.technical_gate_path = self.state_dir / "xgboost_risk_gate.json"
        self.v21_in_guard_enabled = os.getenv(
            "GRID_V21_IN_GUARD_ENABLED", "true"
        ).lower() == "true"
        self.v21_live_authorized = os.getenv(
            "GRID_V21_LIVE_AUTHORIZED", "false"
        ).lower() == "true"
        self.v22_in_guard_enabled = os.getenv(
            "GRID_V22_IN_GUARD_ENABLED", "true"
        ).lower() == "true"
        self.v22_execution_mode = os.getenv(
            "GRID_V22_EXECUTION_MODE", "observe"
        ).lower()
        if self.v22_execution_mode not in {"observe", "live"}:
            raise ValueError("GRID_V22_EXECUTION_MODE must be observe or live")
        self.v22_observation_gate_path = self.state_dir / "ethbtc_forced_exit_observation.json"
        self.mechanisms = {
            "v22_weekly_buy_gate": os.getenv("GRID_RISK_V22_WEEKLY_GATE_ENABLED", "true").lower() == "true",
            "fomc_gate": os.getenv("GRID_RISK_FOMC_GATE_ENABLED", "true").lower() == "true",
            "strategy_loss_breaker": os.getenv("GRID_RISK_STRATEGY_LOSS_BREAKER_ENABLED", "true").lower() == "true",
            "strategy_drawdown_breaker": os.getenv("GRID_RISK_STRATEGY_DRAWDOWN_BREAKER_ENABLED", "true").lower() == "true",
            "portfolio_loss_breaker": os.getenv("GRID_RISK_PORTFOLIO_LOSS_BREAKER_ENABLED", "true").lower() == "true",
            "portfolio_drawdown_breaker": os.getenv("GRID_RISK_PORTFOLIO_DRAWDOWN_BREAKER_ENABLED", "true").lower() == "true",
            "position_protection": os.getenv("GRID_RISK_POSITION_PROTECTION_ENABLED", "true").lower() == "true",
        }
        self.binance_reads = GetOnlyReadClient(binance_api_base())
        if self.v21_in_guard_enabled:
            # Keep the heavyweight XGBoost/joblib dependency inside the Guard
            # container's inference path.  Importing Guard utilities for
            # preflight or unit tests must not require the ML runtime.
            from grid_v21_live_gate import V21LiveGateProducer
            self.v21_producer = V21LiveGateProducer(
                package_dir=Path(os.getenv("GRID_V21_PACKAGE_PATH", "/workspace/package")),
                cache_dir=Path(os.getenv("GRID_V21_CANDLE_PATH", "/workspace/v21-candles")),
                seed_cache_dir=Path(os.getenv(
                    "GRID_V21_SEED_CANDLE_PATH", "/workspace/research-candles"
                )),
                state_dir=self.state_dir,
                authorized=self.v21_live_authorized,
                refresh_binance=True,
            )
        else:
            self.v21_producer = None
        if self.v22_in_guard_enabled:
            from grid_v22_live_gate import V22LiveGateProducer
            self.v22_producer = V22LiveGateProducer(
                package_dir=Path(os.getenv("GRID_V22_PACKAGE_PATH", "/workspace/v22-package")),
                cache_dir=Path(os.getenv("GRID_V22_CANDLE_PATH", "/workspace/v22-candles")),
                seed_cache_dir=Path(os.getenv(
                    "GRID_V22_SEED_CANDLE_PATH", "/workspace/research-candles"
                )),
                state_dir=self.state_dir,
                authorization_path=Path(os.getenv(
                    "GRID_V22_AUTHORIZATION_PATH",
                    "/workspace/state/ethbtc_forced_exit_authorization.json",
                )),
                refresh_binance=True,
                runtime_root=Path(os.getenv(
                    "V22_RUNTIME_ROOT", "/workspace/state/v22-runtime",
                )),
                read_client=self.binance_reads,
            )
            self.v22_producer.output = self.v22_observation_gate_path
        else:
            self.v22_producer = None
        if self.v22_execution_mode == "live" and self.v21_in_guard_enabled:
            raise RuntimeError("live v22 mode forbids an enabled v21 producer")
        if self.armed and not self.v22_in_guard_enabled:
            raise RuntimeError("armed Grid Guard requires the in-process v22 producer")
        self.next_technical_refresh = 0.0
        self.api = ApiClient()
        secret_path = Path(os.getenv(
            "GRID_BINANCE_EMERGENCY_CREDENTIALS_FILE",
            "/run/secrets/grid_binance_emergency_credentials",
        ))
        self.emergency_exchange = (
            BinanceEmergencyClient.from_secret_file(secret_path)
            if secret_path.exists()
            else None
        )
        if self.emergency_exchange is not None:
            self.inventory_ledger.bind_account(
                api_key_fingerprint(self.emergency_exchange.api_key)
            )
        docker_socket = os.getenv("GRID_DOCKER_SOCKET", "/var/run/docker.sock")
        self.emergency_docker = (
            DockerEmergencyClient(docker_socket) if Path(docker_socket).exists() else None
        )
        manifest_keys = self.manifest.get("reservations", {}).keys()
        self.portfolio_keys = [key for key in manifest_keys if key in PORTFOLIOS]
        if not self.portfolio_keys and self.manifest.get("portfolio") in PORTFOLIOS:
            self.portfolio_keys = [str(self.manifest["portfolio"])]
        if not self.portfolio_keys:
            requested = os.getenv("GRID_LIVE_PORTFOLIOS", "FDUSD")
            self.portfolio_keys = [
                key.strip().upper() for key in requested.split(",")
                if key.strip().upper() in PORTFOLIOS
            ]
        if not self.portfolio_keys:
            raise RuntimeError("Grid Guard has no supported portfolio configured")
        if self.armed:
            if self.emergency_exchange is None or self.emergency_docker is None:
                raise RuntimeError(
                    "armed Grid Guard requires independent Binance credentials "
                    "and the Docker emergency socket"
                )
            pairs = [pair for key in self.portfolio_keys for pair in PORTFOLIOS[key].pairs]
            self.emergency_exchange.verify_ready(pairs)
            for key in self.portfolio_keys:
                self.emergency_docker.matching_containers(PORTFOLIOS[key].bot_name)
        self.state = (
            json.loads(self.state_path.read_text(encoding="utf-8"))
            if self.state_path.exists()
            else {"version": 3, "bots": {}, "first_failure_at": None, "last_success_at": 0}
        )
        # ``technical_buy_gate`` was the retired ROC/SQZMOM gate snapshot.
        # Keeping it after the v22 cutover makes status consumers report a
        # contradictory Risk-On state while the executable v22 contract is
        # Risk-Off.  It is telemetry only and must not survive state migration.
        self.state.pop("technical_buy_gate", None)
        self.state.update({
            "armed": self.armed,
            "shadow": self.shadow,
            "technical_gate_schema": XGBOOST_GATE_SCHEMA,
            "technical_model_version": XGBOOST_MODEL_VERSION,
            "mechanism1_runtime_fallback": False,
            "mechanisms": dict(self.mechanisms),
            "v21_in_guard": self.v21_in_guard_enabled,
            "v21_live_authorized": self.v21_live_authorized,
            "v22_in_guard": self.v22_in_guard_enabled,
            "v22_execution_mode": self.v22_execution_mode,
            "v22_package_id": V22_PACKAGE_ID,
            "fdusd_external_breakers_enabled": self.fdusd_external_breakers_enabled,
        })
        fdusd_budget = budget_for_quote("FDUSD")
        self.state["mechanism_parameters"] = {
            "v22_weekly_buy_gate": {
                "update_cycle": "weekly", "contract_max_age_seconds": 150,
                "scope": "ordinary_buy_only", "threshold_source": "fold_local_signed_model",
            },
            "fomc_gate": {
                "contract_max_age_seconds": 150, "scope": "configured_direction",
            },
            "strategy_loss_breaker": {
                "loss_limit_quote": str(fdusd_budget.pair_loss_limit), "quote_asset": "FDUSD",
                "cooldown_seconds": STRATEGY_COOLDOWN_SECONDS,
            },
            "strategy_drawdown_breaker": {
                "drawdown_limit_pct": str(PAIR_DRAWDOWN_LIMIT_PCT),
                "cooldown_seconds": STRATEGY_COOLDOWN_SECONDS,
            },
            "portfolio_loss_breaker": {
                "loss_limit_quote": str(fdusd_budget.portfolio_loss_limit), "quote_asset": "FDUSD",
                "cooldown_seconds": PORTFOLIO_COOLDOWN_SECONDS,
            },
            "portfolio_drawdown_breaker": {
                "drawdown_limit_pct": str(PORTFOLIO_DRAWDOWN_LIMIT_PCT),
                "cooldown_seconds": PORTFOLIO_COOLDOWN_SECONDS,
            },
            "position_protection": {
                "maximum_extra_inventory_hold_seconds": 48 * 60 * 60,
                "healthy_cycles_before_reentry": REQUIRED_HEALTHY_CYCLES,
            },
            "infrastructure_integrity_breaker": {
                "fail_closed_seconds": self.fail_closed_seconds, "auto_recovery": False,
            },
        }
        self.emergency_preflight_refresh_seconds = int(os.getenv(
            "GRID_EMERGENCY_PREFLIGHT_REFRESH_SECONDS", "15",
        ))
        self.next_emergency_preflight = 0.0
        if self.emergency_docker is not None:
            for key in self.portfolio_keys:
                portfolio = PORTFOLIOS[key]
                if self.emergency_docker.matching_containers(portfolio.bot_name):
                    self.state["bots"].setdefault(portfolio.bot_name, {
                        "portfolio": key,
                        "started_at": time.time(),
                        "tripped": False,
                        "action_complete": False,
                    })
        self._refresh_emergency_readiness(force=True)

    def save(self):
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        temporary.replace(self.state_path)

    def _refresh_emergency_readiness(self, *, force: bool = False) -> None:
        """Refresh dynamic emergency evidence instead of preserving startup state."""
        now = time.time()
        if not force and now < float(getattr(self, "next_emergency_preflight", 0)):
            return
        self.next_emergency_preflight = now + int(getattr(
            self, "emergency_preflight_refresh_seconds", 15,
        ))
        self.state["emergency_checked_at"] = now
        if (
            getattr(self, "emergency_exchange", None) is None
            or getattr(self, "emergency_docker", None) is None
        ):
            self.state.update({
                "emergency_ready": False,
                "emergency_status": "FAILED",
                "emergency_error": "independent emergency channel is unavailable",
                "emergency_healthy_cycles": 0,
            })
            self.save()
            return
        try:
            pairs = [
                pair for key in self.portfolio_keys for pair in PORTFOLIOS[key].pairs
            ]
            preflight = self.verify_shadow_exchange_ready(pairs)
            self.state["shadow_preflight"] = preflight
            self.state["emergency_ready"] = True
            self.state["emergency_status"] = "READY"
            self.state["emergency_last_success_at"] = now
            self.state["emergency_healthy_cycles"] = int(
                self.state.get("emergency_healthy_cycles", 0)
            ) + 1
            self.state.pop("emergency_error", None)
        except Exception as exc:
            message = repr(exc)
            immediate_integrity_failure = any(token in message.lower() for token in (
                "ownership deficit", "account fingerprint", "sources are unhealthy",
                "status is stale", "evidence hash", "managed inventory exceeds",
            ))
            last_success = float(self.state.get("emergency_last_success_at") or 0)
            within_retry_grace = not immediate_integrity_failure and now - last_success <= 30
            self.state["emergency_ready"] = bool(within_retry_grace)
            self.state["emergency_status"] = (
                "RETRYING" if within_retry_grace else "FAILED"
            )
            self.state["emergency_error"] = message
            self.state["emergency_healthy_cycles"] = 0
        self.save()

    _TRADE_SYNC_FAILURE = re.compile(
        r"Failed to fetch trade updates for order\s+([A-Za-z0-9_-]+).*?HTTP status is\s+(5\d\d)",
        re.IGNORECASE,
    )
    _ORDER_TERMINAL = re.compile(
        r"(?:order\s+([A-Za-z0-9_-]+).*?(?:has been filled|completely filled|"
        r"successfully cancel(?:led|ed)|has been canceled|has failed)|"
        r"(?:filled|cancel(?:led|ed))\s+order\s+([A-Za-z0-9_-]+))",
        re.IGNORECASE,
    )

    def _scan_runtime_logs(self) -> None:
        if self.emergency_docker is None:
            return
        now = time.time()
        name = "grid-live-fdusd-400"
        since = float(self.runtime_log_cursors.get(name, now))
        try:
            lines = self.emergency_docker.logs_since(name, since)
        except Exception as exc:
            self.runtime_errors.failure(
                "runtime_log_monitor", exc,
                trading_impact=(
                    "仅交易机器人日志采集暂时不可用；Grid Guard 主风控循环和交易权限不受影响。"
                ),
                severity="warning", action="retry_log_collection_next_cycle",
            )
            return
        self.runtime_errors.recovered(
            "runtime_log_monitor",
            trading_status="Grid 机器人日志采集恢复；主风控循环始终未受影响",
        )
        self.runtime_log_cursors[name] = now
        temporary = self.runtime_log_cursor_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.runtime_log_cursors, indent=2), encoding="utf-8")
        temporary.replace(self.runtime_log_cursor_path)
        if not hasattr(self, "state"):
            self.state = {}
        pending = self.state.setdefault("trade_sync_pending", {})
        pending_changed = False
        trade_sync_failure_lines: set[str] = set()
        for raw in lines:
            value = " ".join(str(raw).split())
            failure = self._TRADE_SYNC_FAILURE.search(value)
            if failure:
                client_order_id, http_status = failure.groups()
                trade_sync_failure_lines.add(sanitize_runtime_error(value))
                row = pending.setdefault(client_order_id, {
                    "client_order_id": client_order_id,
                    "first_seen_at": now,
                    "last_seen_at": now,
                    "http_status": http_status,
                    "occurrences": 0,
                    "timeout_alerted": False,
                })
                row["last_seen_at"] = now
                row["occurrences"] = int(row.get("occurrences", 0)) + 1
                row["last_error"] = sanitize_runtime_error(value)
                self.runtime_errors.failure(
                    f"trade_sync:{client_order_id}", value,
                    trading_impact=(
                        "成交同步读取暂时失败；原生轮询继续核对，单次读取失败不改变交易权限。"
                    ),
                    severity="warning", action="retry_trade_sync_and_verify_terminal_state",
                    details={"client_order_id": client_order_id, "http_status": http_status},
                    now=now,
                )
                pending_changed = True
            terminal = self._ORDER_TERMINAL.search(value)
            if terminal:
                client_order_id = terminal.group(1) or terminal.group(2)
                row = pending.pop(client_order_id, None)
                if row is not None:
                    self.runtime_errors.recovered(
                        f"trade_sync:{client_order_id}", now=now,
                        trading_status=(
                            "订单最终状态已由后续轮询核对；成交/撤单只记一次，无重复成交证据"
                        ),
                    )
                    self.runtime_errors.recovered(
                        f"trade_sync_timeout:{client_order_id}", now=now,
                        trading_status="订单最终状态已核对，成交同步超时告警解除",
                    )
                    pending_changed = True
        for client_order_id, row in list(pending.items()):
            if now - float(row.get("first_seen_at", now)) < 300:
                continue
            if row.get("timeout_alerted"):
                continue
            self.runtime_errors.failure(
                f"trade_sync_timeout:{client_order_id}",
                f"trade status remained unverified for 300 seconds: {client_order_id}",
                trading_impact="该订单成交状态仍待核对；不自动改变交易权限，持续只读复核。",
                severity="critical", action="escalate_trade_sync_verification",
                details={"client_order_id": client_order_id, "pending_seconds": 300},
                now=now,
            )
            row["timeout_alerted"] = True
            pending_changed = True
        errors = [
            value for value in runtime_error_lines(lines)
            if not is_structured_grid_maker_rejection(value)
            and value not in trade_sync_failure_lines
        ]
        component = f"container_log:{name}"
        if errors:
            self.runtime_errors.failure(
                component, errors[-1],
                trading_impact="交易机器人日志出现错误；是否限制交易仍由现有 Grid 风控状态决定。",
                severity="warning", action="inspect_and_continue_existing_safety_logic",
                details={"matched_log_lines": len(errors)},
            )
        self.runtime_errors.recover_if_quiet(
            component, quiet_seconds=300,
            trading_status="连续5分钟无新的 Grid 机器人日志错误；当前风控状态保持不变",
        )
        if pending_changed:
            self.save()

    def audit(self, event: str, **details):
        with self.audit_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": event,
                **details,
            }, default=str) + "\n")
        self._emit_notification(event, details)

    def _record_read_retry_events(self) -> None:
        telemetry = self.state.setdefault("read_retry_telemetry", {})
        for source, client in (
            ("hummingbot_api", getattr(self, "api", None)),
            ("binance_public", getattr(self, "binance_reads", None)),
        ):
            if client is None:
                continue
            consume = getattr(client, "consume_read_retry_events", lambda: [])
            for retry in consume():
                row = telemetry.setdefault(source, {
                    "retry_events": 0, "retry_attempts": 0,
                    "pool_replacements": 0, "longest_recovery_seconds": 0.0,
                })
                row["retry_events"] = int(row.get("retry_events", 0)) + 1
                row["retry_attempts"] = int(row.get("retry_attempts", 0)) + int(
                    retry.get("attempts", 1)
                )
                row["pool_replacements"] = int(row.get("pool_replacements", 0)) + int(
                    bool(retry.get("pool_replaced"))
                )
                duration = float(retry.get("duration_seconds", 0.0))
                row["longest_recovery_seconds"] = max(
                    float(row.get("longest_recovery_seconds", 0.0)), duration,
                )
                row["last_recovered_at"] = time.time()
                row["last_reason"] = str(retry.get("reason") or "transient GET retry")
                self.runtime_errors.record_transient_recovery(
                    f"guard_read:{source}",
                    retry.get("reason", "transient GET retry"),
                    occurrences=int(retry.get("attempts", 1)),
                    duration_seconds=duration,
                )

    def _emit_notification(self, audit_event: str, details: Dict[str, Any]) -> None:
        if audit_event == "grid_recoverable_exit_delayed":
            if not self.shadow:
                append_event(self.notification_path, build_event(
                    source="grid-live-guard", strategy="grid", bot=details["bot"],
                    pair=details["pair"], mechanism=details["mechanism"], transition="EXIT_DELAY",
                    severity="warning", phase_from=EXITING, phase_to=EXITING,
                    reason="退出仍在核对原有订单与成交，尚未接管。",
                    action="verify_original_exit", correlation_id=details["alert_id"],
                    details={"exit_progress": {"no_progress_seconds": details["no_progress_seconds"]}},
                ))
            return
        if audit_event == "grid_xgboost_risk_gate_transition":
            gate = details.get("gate") if isinstance(details.get("gate"), dict) else {}
            if not details.get("runtime_healthy"):
                failure_reason = str(details.get("reason") or "v22 runtime contract unhealthy")
                append_event(self.notification_path, build_event(
                    source="grid-live-guard", strategy="grid",
                    bot=PORTFOLIOS["FDUSD"].bot_name, pair="BTC-FDUSD,ETH-FDUSD",
                    mechanism="infrastructure_integrity_breaker", transition="TRIGGERED",
                    reason=failure_reason,
                    severity="critical", phase_to="FAIL_CLOSED",
                    action="ordinary_orders_blocked",
                    release_sha256=str(gate.get("release_sha256", "")),
                    model_sha256=str(gate.get("model_sha256", "")),
                    correlation_id=f"v22-integrity:{failure_reason}",
                ))
            elif details.get("previous_failure"):
                append_event(self.notification_path, build_event(
                    source="grid-live-guard", strategy="grid",
                    bot=PORTFOLIOS["FDUSD"].bot_name, pair="BTC-FDUSD,ETH-FDUSD",
                    mechanism="infrastructure_integrity_breaker", transition="RECOVERED",
                    reason="v22 runtime contract integrity restored", severity="info",
                    phase_from="FAIL_CLOSED", phase_to="ACTIVE",
                    action="release_only_this_integrity_gate",
                    release_sha256=str(gate.get("release_sha256", "")),
                    model_sha256=str(gate.get("model_sha256", "")),
                    correlation_id=f"v22-integrity-recovered:{details.get('previous_failure')}",
                ))
            previous_states = details.get("previous_risk_off", {})
            for pair, item in gate.get("pairs", {}).items():
                active = bool(item.get("risk_off_active"))
                if pair in previous_states and bool(previous_states[pair]) == active:
                    continue
                append_event(self.notification_path, build_event(
                    source="grid-live-guard", strategy="grid",
                    bot=PORTFOLIOS["FDUSD"].bot_name, pair=str(pair),
                    mechanism="v22_weekly_buy_gate",
                    transition="TRIGGERED" if active else "RECOVERED",
                    reason=str(item.get("reason") or item.get("transition") or "v22 state changed"),
                    severity="warning" if active else "info",
                    phase_from="ACTIVE" if active else "EXITING",
                    phase_to="EXITING" if active else "ACTIVE",
                    action="cancel_and_market_exit" if active else "await_all_gates_then_reentry",
                    trigger_value=item.get("probability"), threshold=item.get("entry_threshold"),
                    release_sha256=str(gate.get("release_sha256", "")),
                    model_sha256=str(gate.get("model_sha256", "")),
                    correlation_id=str(item.get("event_id", "")),
                ))
            return
        if audit_event not in {
            "grid_circuit_breaker_complete", "grid_circuit_breaker_action_failed",
        }:
            return
        failed = audit_event.endswith("action_failed")
        notification_state = None
        notification_key = ""
        notification_record = None
        reason = str(details.get("reason") or details.get("error") or audit_event)
        correlation_id = str(details.get("reason") or audit_event)
        notification_details: Dict[str, Any] = {}
        match = re.fullmatch(
            r"recoverable (PORTFOLIO|BTC-FDUSD|ETH-FDUSD) exit remained incomplete for ([0-9]+(?:\.[0-9]+)?)s",
            reason,
        )
        if match:
            bot_name = str(details.get("bot", ""))
            state = getattr(self, "state", {})
            bot = state.get("bots", {}).get(bot_name, {})
            snapshot = details.get("snapshot") or bot.get("latest") or {}
            recovery = snapshot.get("recovery_episodes", {}).get(match[1], {})
            try:
                triggered_at = Decimal(str(recovery.get("triggered_at")))
                if not triggered_at.is_finite() or triggered_at <= 0:
                    raise ValueError("invalid notification episode")
            except (ValueError, TypeError, ArithmeticError):
                triggered_at = None
            if triggered_at is not None:
                episode = {
                    "bot": bot_name, "scope": match[1],
                    "triggered_at": format(triggered_at.normalize(), "f"),
                    "mechanism": str(recovery.get("mechanism") or "unknown"),
                }
                error = sanitize_runtime_error(str(details.get("error") or ""))
                ownership = re.search(r"Grid owned (BTC|ETH) \S+ exceeds exchange total", error)
                fault = "complete" if not failed else (
                    f"ownership_exceeds_exchange:{ownership[1]}" if ownership
                    else "error:" + canonical_sha256(error)
                )
                episode_id = canonical_sha256(episode)
                signature = canonical_sha256({"episode": episode_id, "fault": fault, "failed": failed})
                notification_state = state.setdefault("breaker_notification_state", {})
                notification_key = f"{bot_name}:{match[1]}"
                previous = notification_state.get(notification_key, {})
                if previous.get("signature") == signature:
                    return
                sequence = int(previous.get("sequence", 0)) + 1 if previous.get("episode_id") == episode_id else 1
                correlation_id = f"grid-breaker:{episode_id}:{sequence}"
                # Keep changing elapsed time in audit evidence, not notification identity.
                reason = f"recoverable {match[1]} exit remained incomplete"
                notification_details = {"recovery_episode": episode, "failure_type": fault,
                                        "exit_age_seconds": float(match[2])}
                notification_record = {"episode_id": episode_id, "signature": signature, "sequence": sequence}
        append_event(self.notification_path, build_event(
            source="grid-live-guard", strategy="grid",
            bot=str(details.get("bot", "")), pair="BTC-FDUSD,ETH-FDUSD",
            mechanism="infrastructure_integrity_breaker",
            transition="ACTION_FAILED" if failed else "LATCHED",
            reason=reason,
            severity="critical", phase_to="LATCHED",
            action="manual_recovery_required" if not failed else "fail_closed_retry",
            requires_manual_action=not failed,
            correlation_id=correlation_id, details=notification_details,
        ))
        if notification_state is not None:
            notification_state[notification_key] = notification_record

    def verify_shadow_exchange_ready(self, pairs: list[str]) -> dict:
        if self.emergency_exchange is None:
            raise RuntimeError("Grid shadow preflight requires Binance credentials")
        fee_policy = self.emergency_exchange.verify_ready(pairs)
        restrictions = self.emergency_exchange._signed(
            "GET", "/sapi/v1/account/apiRestrictions"
        )
        if bool(restrictions.get("enableWithdrawals")):
            raise RuntimeError("Grid Binance key must not permit withdrawals")
        if not bool(restrictions.get("ipRestrict")):
            raise RuntimeError("Grid Binance key must use an IP allowlist")
        if bool(restrictions.get("enableFutures")):
            raise RuntimeError("Grid Binance key must not permit futures trading")
        if bool(restrictions.get("enableMargin")):
            raise RuntimeError("Grid Binance key must not permit margin trading")
        tested = []
        open_order_counts = {}
        exchange_order_evidence = {}
        commissions = {}
        for pair in pairs:
            orders = self.emergency_exchange.open_orders(pair)
            open_order_counts[pair] = len(orders)
            exchange_order_evidence[pair] = {
                "sampled_at": time.time(),
                "orders": [{key: order.get(key) for key in (
                    "clientOrderId", "orderId", "symbol", "side", "type", "status",
                    "price", "origQty", "executedQty",
                )} for order in orders],
            }
            fee_payload = self.emergency_exchange._signed(
                "GET", "/sapi/v1/asset/tradeFee",
                {"symbol": pair.replace("-", "")},
            )
            fee_row = fee_payload[0] if isinstance(fee_payload, list) and fee_payload else fee_payload
            commissions[pair] = {
                "maker_fee": str(fee_row["makerCommission"]),
                "taker_fee": str(fee_row["takerCommission"]),
            }
            self.emergency_exchange._signed(
                "POST",
                "/api/v3/order/test",
                {
                    "symbol": pair.replace("-", ""),
                    "side": "BUY",
                    "type": "MARKET",
                    "quoteOrderQty": "10",
                },
            )
            tested.append(pair)
        balances = self.emergency_exchange.account_balances()
        # The Grid and DCA guards share one Binance account.  The immutable
        # capital reservation is only the starting allocation; after a forced
        # exit its audited Grid ownership can legitimately be zero while DCA
        # still owns the account's BTC/ETH.  Reading the reservation here used
        # to double-claim DCA inventory and kept Grid emergency readiness false.
        # The DCA guard continuously publishes the transactionally reconciled
        # account-level ownership contract, so fail closed unless that contract
        # is fresh, source-healthy, and free of ownership deficits.  The v3
        # contract deliberately reports overall healthy=false while ordinary
        # strategy orders are open.  Those orders do not make ownership
        # evidence untrustworthy and must not disable the emergency channel;
        # the liquidation path still cancels orders, refreshes balances,
        # acquires the asset lease, and rechecks ownership before any sell.
        inventory_path = self.inventory_ledger.status_path
        if not inventory_path.is_file():
            raise RuntimeError("shared inventory status is missing")
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        if inventory.get("schema") != INVENTORY_STATUS_SCHEMA:
            raise RuntimeError(
                f"shared inventory status schema is not {INVENTORY_STATUS_SCHEMA}"
            )
        age = time.time() - float(inventory.get("generated_at") or 0)
        if age < -5 or age > 30:
            raise RuntimeError(f"shared inventory status is stale: age={age:.1f}s")
        if inventory.get("sources_healthy") is not True:
            raise RuntimeError("shared inventory sources are unhealthy")
        if not inventory.get("account_fingerprint"):
            raise RuntimeError("shared inventory account fingerprint is missing")
        if not inventory.get("evidence_sha256"):
            raise RuntimeError("shared inventory evidence hash is missing")
        try:
            active_order_count = int(inventory.get("active_order_count", 0))
        except (TypeError, ValueError) as exc:
            raise RuntimeError("shared inventory active order count is invalid") from exc
        if active_order_count < 0:
            raise RuntimeError("shared inventory active order count is invalid")
        # Order observation is independent of sell authorization. A real
        # ownership deficit must block readiness, not freeze exchange evidence.
        evidence = {
            "schema": "grid-exchange-orders-v1",
            "account_fingerprint": inventory["account_fingerprint"],
            "generated_at": time.time(), "pairs": exchange_order_evidence,
        }
        for instance in (getattr(self, "bots_path", Path("/workspace/bots")) / "instances").glob(f"{PORTFOLIOS['FDUSD'].bot_name}*"):
            target = instance / "data" / "grid_exchange_order_snapshot.json"
            if target.parent.is_dir():
                temporary = target.with_suffix(".tmp")
                temporary.write_text(json.dumps(evidence, sort_keys=True), encoding="utf-8")
                temporary.replace(target)
        ownership_coverage = {}
        for pair in pairs:
            asset = pair.split("-")[0]
            asset_status = inventory.get("assets", {}).get(asset, {})
            if Decimal(str(asset_status.get("ownership_deficit", "0"))) > 0:
                raise RuntimeError(f"shared inventory ownership deficit for {asset}")
            owner_key = f"grid:{PORTFOLIOS['FDUSD'].bot_name}"
            owners = asset_status.get("owners", {})
            if owner_key not in owners:
                raise RuntimeError(f"shared inventory has no Grid owner row for {asset}")
            managed = Decimal(str(owners[owner_key]))
            available = balances.get(asset, {}).get("total", Decimal("0"))
            ownership_coverage[pair] = {
                "managed_base": str(managed), "account_total_base": str(available),
                "covered": managed >= 0 and managed <= available,
                "source": "shared_account_inventory_v3",
            }
        if not all(item["covered"] for item in ownership_coverage.values()):
            raise RuntimeError("Grid managed inventory exceeds the emergency account balance")
        return {
            "account_read": True,
            "spot_trading": True,
            "spot_bnb_burn_disabled": bool(
                fee_policy.get("spot_bnb_burn_disabled")
            ),
            "withdrawals_disabled": True,
            "ip_restricted": True,
            "futures_disabled": True,
            "margin_disabled": True,
            "test_order_no_fill": True,
            "test_order_pairs": tested,
            "open_order_counts": open_order_counts,
            "commissions": commissions,
            "ownership_coverage": ownership_coverage,
            "inventory_contract": {
                "schema": INVENTORY_STATUS_SCHEMA,
                "sources_healthy": True,
                "overall_healthy": bool(inventory.get("healthy")),
                "active_order_count": active_order_count,
                "ordinary_orders_allowed_during_readiness": True,
                "orders_must_be_cancelled_before_liquidation": True,
            },
        }

    def _technical_gate_targets(self) -> list[Path]:
        targets = [self.technical_gate_path]
        for key in self.portfolio_keys:
            bot_name = PORTFOLIOS[key].bot_name
            for instance in (self.bots_path / "instances").glob(f"{bot_name}*"):
                targets.append(instance / "data" / "xgboost_risk_gate.json")
        return sorted(set(targets))

    @staticmethod
    def _is_distributable_technical_gate(gate: dict) -> bool:
        """Only the frozen live schema may cross into Hummingbot instances."""
        return bool(
            (gate.get("schema") == XGBOOST_GATE_SCHEMA
             and gate.get("model_version") == XGBOOST_MODEL_VERSION)
            or (gate.get("schema") == V22_GATE_SCHEMA
                and gate.get("model_version") == V22_MODEL_VERSION
                and gate.get("package_id") == V22_PACKAGE_ID)
        )

    @classmethod
    def _is_usable_cached_technical_gate(cls, gate: dict, now: float) -> bool:
        """Return true only while the prior signed contract remains valid."""
        if not cls._is_distributable_technical_gate(gate):
            return False
        if gate.get("source_healthy") is not True:
            return False
        if gate.get("schema") == V22_GATE_SCHEMA and gate.get("execution_authorized") is not True:
            return False
        if not all(pair in gate.get("pairs", {}) for pair in ("BTC-FDUSD", "ETH-FDUSD")):
            return False
        try:
            generated = datetime.fromisoformat(
                str(gate["generated_at"]).replace("Z", "+00:00")
            ).timestamp()
            valid_until = datetime.fromisoformat(
                str(gate["valid_until"]).replace("Z", "+00:00")
            ).timestamp()
        except (KeyError, TypeError, ValueError):
            return False
        return generated <= now + 10 and now <= valid_until

    @staticmethod
    def _runtime_error_is_active(runtime_errors: Any, component: str) -> bool:
        state = getattr(runtime_errors, "state", {})
        if not isinstance(state, dict):
            return False
        components = state.get("components", {})
        return bool(
            isinstance(components, dict)
            and isinstance(components.get(component), dict)
            and components[component].get("active")
        )

    def publish_technical_buy_gate(self, *, force: bool = False) -> dict:
        """Observe v22 beside v21, then permanently cut over at activation."""
        now = time.time()
        if not force and now < self.next_technical_refresh:
            gate = dict(self.state.get("xgboost_risk_gate", {}))
            if self._is_distributable_technical_gate(gate):
                for target in self._technical_gate_targets():
                    if target != self.technical_gate_path:
                        atomic_gate_json(target, gate)
            return gate
        self.next_technical_refresh = now + self.technical_refresh_seconds
        previous_gate = self.state.get("xgboost_risk_gate", {})
        if self.v22_producer is None:
            raise RuntimeError("in-guard v22 producer is disabled")
        try:
            v22_gate = self.v22_producer.produce(int(now))
            v22_runtime = load_runtime_v22_contract(self.v22_observation_gate_path)
        except Exception as exc:
            v22_gate = {}
            v22_runtime = {"runtime_gate_healthy": False, "reason": f"fail_closed:{exc!r}"}
        observation = self.state.setdefault("v22_observation", {})
        observation.setdefault(
            "source_error_total", int(observation.get("source_errors", 0))
        )
        observation.setdefault(
            "integrity_error_total", int(observation.get("integrity_errors", 0))
        )
        release = str(v22_gate.get("release_sha256", ""))
        if release and observation.get("release_sha256") != release:
            source_error_total = int(observation["source_error_total"])
            integrity_error_total = int(observation["integrity_error_total"])
            observation.clear()
            observation.update({"release_sha256": release, "started_at": now, "cycles": 0,
                                "source_errors": 0, "integrity_errors": 0,
                                "source_error_total": source_error_total,
                                "integrity_error_total": integrity_error_total})
        observation["last_seen_at"] = now
        observation["cycles"] = int(observation.get("cycles", 0)) + 1
        observation["event_ids"] = {
            pair: item.get("event_id") for pair, item in v22_gate.get("pairs", {}).items()
        }
        if not v22_runtime.get("runtime_gate_healthy"):
            failure = str(v22_runtime.get("reason", ""))
            category = (
                "source_errors"
                if classify_integrity_failure(failure) == "transient_transport"
                else "integrity_errors"
            )
            observation[category] = int(observation.get(category, 0)) + 1
            total_key = "source_error_total" if category == "source_errors" else "integrity_error_total"
            observation[total_key] = int(observation.get(total_key, 0)) + 1
            observation["last_error"] = failure
            observation["current_error_since"] = observation.get(
                "current_error_since", now,
            )
        elif observation.get("last_error"):
            observation["last_recovered_error"] = observation.pop("last_error")
            observation["last_recovered_at"] = now
            observation.pop("current_error_since", None)
        cutover = bool(self.state.get("v22_cutover_complete"))
        if bool(v22_gate.get("execution_authorized")):
            cutover = True
            self.state["v22_cutover_complete"] = True
            self.state["v22_activated_at"] = now
        if cutover or self.v22_execution_mode == "live":
            gate = v22_gate
            runtime = v22_runtime
            healthy = bool(runtime.get("runtime_gate_healthy"))
            self.state["active_technical_producer"] = "v22"
        else:
            if self.v21_producer is None:
                raise RuntimeError("v22 observation requires the existing v21 live producer")
            self.v21_producer.produce(int(now))
            gate = json.loads(self.technical_gate_path.read_text(encoding="utf-8"))
            runtime = load_runtime_xgboost_gate(self.technical_gate_path)
            healthy = bool(runtime.get("runtime_gate_healthy"))
            self.state["active_technical_producer"] = "v21_observation_bridge"

        raw_failure = None if healthy else str(
            runtime.get("reason") or "technical runtime unhealthy"
        )
        held_cached_contract = False
        if raw_failure is not None:
            failure = advance_integrity_failure(
                self.state.get("technical_refresh_failure"),
                reason=raw_failure,
                now=now,
                grace_seconds=self.fail_closed_seconds,
            )
            self.state["technical_refresh_failure"] = failure
            if (
                failure["classification"] == "transient_transport"
                and not failure["expired"]
                and self._is_usable_cached_technical_gate(previous_gate, now)
            ):
                # Never extend or rewrite timestamps/hashes.  The last verified
                # contract is reused only inside its original signed validity.
                gate = dict(previous_gate)
                healthy = True
                held_cached_contract = True
                runtime = {
                    "runtime_gate_healthy": True,
                    "reason": "transient_transport_grace_using_cached_contract",
                }
                if failure["attempts"] == 1:
                    self.audit(
                        "grid_v22_transport_grace_started",
                        reason=raw_failure,
                        grace_seconds=self.fail_closed_seconds,
                    )
                self.next_technical_refresh = min(
                    self.next_technical_refresh, now + getattr(self, "interval", 2),
                )
                if hasattr(self, "runtime_errors"):
                    self.runtime_errors.failure(
                        "v22_contract_refresh",
                        raw_failure,
                        trading_impact=(
                            "Transient source failure: keep the last still-valid signed contract; "
                            "retry without forced exit or integrity latch."
                        ),
                        now=now,
                        notify_after_seconds=getattr(
                            self, "runtime_error_notify_after_seconds", 6,
                        ),
                    )
            else:
                if (
                    failure["classification"] == "transient_transport"
                    and failure["expired"]
                    and isinstance(gate, dict)
                ):
                    gate = dict(gate)
                    gate["reason"] = (
                        "fail_closed:transient_grace_expired:"
                        f"{self.fail_closed_seconds}s:{raw_failure}"
                    )
                    runtime = {
                        **dict(runtime),
                        "runtime_gate_healthy": False,
                        "reason": gate["reason"],
                    }
                if hasattr(self, "runtime_errors"):
                    self.runtime_errors.failure(
                        "v22_contract_refresh",
                        raw_failure,
                        trading_impact=(
                            "Integrity failure or transport grace expired; publish Fail-Closed "
                            "and let the existing exit/latch path take control."
                        ),
                        now=now,
                        notify_after_seconds=(
                            getattr(self, "runtime_error_notify_after_seconds", 6)
                            if failure["classification"] == "transient_transport"
                            else 0
                        ),
                    )
        else:
            previous_refresh_failure = self.state.pop("technical_refresh_failure", None)
            runtime_failure_active = bool(
                hasattr(self, "runtime_errors")
                and self._runtime_error_is_active(
                    self.runtime_errors, "v22_contract_refresh"
                )
            )
            if previous_refresh_failure or runtime_failure_active:
                self.audit(
                    "grid_v22_transport_grace_recovered",
                    previous_failure=previous_refresh_failure or {},
                )
            if hasattr(self, "runtime_errors") and runtime_failure_active:
                self.runtime_errors.recovered(
                    "v22_contract_refresh",
                    trading_status="v22 contract refresh healthy; normal signed signal applies",
                )
        atomic_v22_json(self.technical_gate_path, gate)
        distributable = self._is_distributable_technical_gate(gate)
        for target in self._technical_gate_targets():
            if target != self.technical_gate_path and distributable:
                atomic_gate_json(target, gate)
        previous_states = {
            pair: bool(value.get("risk_off_active"))
            for pair, value in previous_gate.get("pairs", {}).items()
        }
        current_states = {
            pair: bool(value.get("risk_off_active"))
            for pair, value in gate.get("pairs", {}).items()
        }
        self.state["xgboost_risk_gate"] = gate
        current_failure = None if healthy else str(runtime.get("reason") or "v22 runtime unhealthy")
        previous_failure = self.state.get("v22_notification_failure")
        self.state["v22_notification_failure"] = current_failure
        if previous_states != current_states or current_failure != previous_failure:
            self.audit(
                "grid_xgboost_risk_gate_transition",
                previous_risk_off=previous_states,
                current_risk_off=current_states,
                runtime_healthy=healthy,
                reason=runtime.get("reason"), gate=gate,
                previous_failure=previous_failure,
                source_failure=raw_failure,
                held_cached_contract=held_cached_contract,
            )
        return gate

    def database(self, bot_name: str) -> Path | None:
        candidates = sorted((self.bots_path / "instances").glob(f"{bot_name}*/data/*.sqlite"),
                            key=lambda path: path.stat().st_mtime, reverse=True)
        return candidates[0] if candidates else None

    def _binance_read_client(self) -> GetOnlyReadClient:
        client = getattr(self, "binance_reads", None)
        if client is None:
            client = GetOnlyReadClient(binance_api_base())
            self.binance_reads = client
        return client

    def price(self, pair: str) -> Decimal:
        response = self._binance_read_client().request(
            "GET", "/api/v3/ticker/price",
            params={"symbol": pair.replace("-", "")}, timeout=15,
        )
        return Decimal(str(response["price"]))

    def market_filter(self, pair: str) -> tuple[Decimal, Decimal]:
        response = self._binance_read_client().request(
            "GET", "/api/v3/exchangeInfo",
            params={"symbol": pair.replace("-", "")},
            timeout=15,
        )
        filters = {
            item["filterType"]: item
            for item in response["symbols"][0]["filters"]
        }
        lot = filters.get("MARKET_LOT_SIZE") or filters["LOT_SIZE"]
        if Decimal(str(lot.get("stepSize", "0"))) <= 0:
            lot = filters["LOT_SIZE"]
        notional = filters.get("NOTIONAL") or filters["MIN_NOTIONAL"]
        return Decimal(str(lot["stepSize"])), Decimal(str(notional["minNotional"]))

    def quantity_step(self, pair: str) -> Decimal:
        return self.market_filter(pair)[0]

    @staticmethod
    def rows(database: Path, pair: str) -> list[tuple[Any, ...]]:
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=10)
        try:
            return connection.execute(
                "SELECT trade_type, price, amount, trade_fee_in_quote, trade_fee "
                "FROM TradeFill WHERE symbol=?",
                (pair,),
            ).fetchall()
        finally:
            connection.close()

    def snapshot(self, key: str) -> dict | None:
        portfolio = PORTFOLIOS[key]
        database = self.database(portfolio.bot_name)
        if database is None:
            return None
        pnl, pairs = Decimal("0"), {}
        bot_state = self.state.get("bots", {}).get(portfolio.bot_name, {})
        runtime_path = database.parent / "live_grid_runtime_state.json"
        if not runtime_path.exists():
            raise RuntimeError("Grid runtime ledger is unavailable")
        runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
        accounting_runtime = runtime
        if int(runtime.get("schema_version", 0)) < 12:
            raise RuntimeError("Grid runtime ledger schema is unsupported")
        runtime_ledgers = runtime.get("ledgers", {})
        if set(runtime_ledgers) != set(portfolio.pairs):
            raise RuntimeError("Grid runtime ledger pair set mismatch")
        accounting_receipt = {"status": "unchanged"}
        native_candidates = native_flatten_candidates(runtime)
        if flatten_candidates(runtime) or native_candidates:
            if self.emergency_docker is None:
                raise RuntimeError("Grid flatten accounting requires stopped-writer evidence")
            running = self.emergency_docker.matching_containers(portfolio.bot_name)
            stopped_observed_at = time.time()
            if native_candidates and not running:
                self._verify_native_exit_orders(native_candidates, runtime, now=stopped_observed_at)
            accounting_runtime, accounting_receipt = read_grid_accounting_view(
                runtime, database, stopped=not running, runtime_path=runtime_path,
            )
            accounting_receipt["stopped_observed_at"] = stopped_observed_at
            if accounting_receipt["status"] == "unverifiable":
                raise RuntimeError("Grid flatten accounting unverifiable: " + accounting_receipt["reason"])
            runtime_ledgers = accounting_runtime["ledgers"]
        for pair in portfolio.pairs:
            mark = self.price(pair)
            raw = runtime_ledgers[pair]
            quote_balance = Decimal(str(raw["quote"]))
            owned_base = Decimal(str(raw["base"]))
            if not quote_balance.is_finite() or not owned_base.is_finite() or owned_base < 0:
                raise RuntimeError(f"Grid runtime ledger ownership is invalid for {pair}")
            initial_base = Decimal(str(raw["initial_base"]))
            fees_quote = Decimal(str(raw.get("fees_quote", "0")))
            for adjustment in bot_state.get("emergency_adjustments", []):
                if adjustment.get("pair") != pair:
                    continue
                base_delta = Decimal(str(adjustment["base_delta"]))
                quote_cashflow = Decimal(str(adjustment["quote_cashflow"]))
                fee_quote = Decimal(str(adjustment.get("fee_quote", 0)))
                owned_base += base_delta
                quote_balance += quote_cashflow - fee_quote
                fees_quote += fee_quote
            pair_equity = quote_balance + owned_base * mark
            pair_pnl = pair_equity - budget_for_quote(key).pair_budget
            pnl += pair_pnl
            pairs[pair] = {
                "pnl": str(pair_pnl),
                "equity": str(pair_equity),
                "quote_balance": str(quote_balance),
                "owned_base": str(owned_base),
                "net_base": str(owned_base - initial_base),
                "fees_quote": str(fees_quote),
                "mark": str(mark),
                "equity_source": "grid_runtime_pair_ledger_v1",
                "runtime_schema_version": int(runtime.get("schema_version", 0)),
            }
        observed_at = time.time()
        self._capture_runtime_risk_evidence(
            portfolio.bot_name, runtime, accounting_runtime, accounting_receipt,
            observed_at, runtime_path,
        )
        return {
            "pnl": str(pnl),
            "pairs": pairs,
            "database": str(database),
            "updated_at": observed_at,
            "observed_at": observed_at,
            "database_event_at": database.stat().st_mtime,
            "runtime_state": str(runtime_path),
            "runtime_state_sha256": canonical_sha256(runtime),
            "flatten_fill_reconciliation": accounting_receipt,
            "recovery_episodes": {
                name: {field: recovery[field] for field in ("triggered_at", "mechanism", "scope")
                       if field in recovery}
                for name, recovery in {
                    "PORTFOLIO": runtime.get("portfolio_recovery"),
                    **runtime.get("pair_recovery", {}),
                }.items() if isinstance(recovery, dict)
            },
        }

    def _capture_runtime_risk_evidence(
        self, bot_name: str, runtime: dict, accounting_runtime: dict,
        accounting_receipt: dict, observed_at: float, runtime_path: Path,
    ) -> None:
        """Capture display evidence without changing the financial snapshot."""
        captures = getattr(self, "_runtime_risk_captures", {})
        self._runtime_risk_captures = captures
        try:
            try:
                orders = json.loads(runtime_path.with_name(
                    "grid_exchange_order_snapshot.json",
                ).read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                orders = {}
            risk = {key: deepcopy(accounting_runtime.get(key)) for key in (
                "loaded_source_sha256", "continuous_risk_states", "continuous_risk",
                "portfolio_recovery", "pair_recovery", "flatten_intents",
                "exit_fill_receipts", "pending_flatten", "flatten_order_ids",
            )}
            risk["ledgers"] = {
                pair: {key: deepcopy(row.get(key)) for key in ("halted", "base", "open_order_ids")}
                for pair, row in accounting_runtime["ledgers"].items()
            }
            evidence = {
                "schema": "grid-guard-runtime-risk-evidence-v1", "bot": bot_name,
                "runtime_schema_version": runtime.get("schema_version"),
                "runtime_sha256": canonical_sha256(runtime),
                "accounting_view_sha256": canonical_sha256(accounting_runtime),
                "source_time": runtime.get("updated_at"), "observed_at": observed_at,
                "flatten_fill_reconciliation": deepcopy(accounting_receipt),
                "risk": risk, "exchange_order_snapshot": deepcopy(orders),
            }
            evidence["evidence_sha256"] = canonical_sha256(evidence)
            captures[bot_name] = evidence
        except Exception:
            # Missing display evidence must not change protection execution.
            captures.pop(bot_name, None)

    def _bind_runtime_risk_evidence(self, bot_name: str, bot: dict, snapshot: dict) -> None:
        evidence = getattr(self, "_runtime_risk_captures", {}).get(bot_name)
        if (isinstance(evidence, dict)
                and evidence.get("runtime_sha256") == snapshot.get("runtime_state_sha256")
                and evidence.get("observed_at") == snapshot.get("observed_at")):
            bot["runtime_risk_evidence"] = deepcopy(evidence)
        else:
            bot.pop("runtime_risk_evidence", None)

    def _verify_native_exit_orders(self, candidates: dict, runtime: dict, *, now=None) -> None:
        """A stopped producer's old saved balance cannot authorize another SELL."""
        if self.emergency_exchange is None:
            raise RuntimeError("native Grid exit verification client unavailable")
        clock = time.time() if now is None else now
        try:
            bindings = native_intent_bindings(runtime, now=clock)
            if candidates != native_flatten_candidates(runtime):
                raise ValueError("native exit candidate scope mismatch")
        except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
            raise RuntimeError("native Grid exit intent requires original-episode reconciliation") from exc
        for pair, intent in candidates.items():
            bound = bindings[pair]
            order_id = str(intent.get("order_id") or "")
            if not order_id:
                raise RuntimeError("native Grid exit submission is unknown; manual order reconciliation required")
            response = self.emergency_exchange.order_by_client_id(pair, order_id)
            if (not isinstance(response, dict) or response.get("symbol") != pair.replace("-", "")
                    or str(response.get("clientOrderId")) != order_id
                    or response.get("side") != "SELL" or response.get("type") != "MARKET"
                    or response.get("status") not in {
                        "FILLED", "CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"}):
                raise RuntimeError("native Grid exit original order is not verified terminal")
            expected_exchange = intent.get("exchange_order_id")
            if not response.get("orderId") or expected_exchange and str(response.get("orderId")) != str(expected_exchange):
                raise RuntimeError("native Grid exit exchange identity mismatch")
            fills = response.get("fills") or []
            if not isinstance(fills, list) or any(not isinstance(row, dict) for row in fills):
                raise RuntimeError("native Grid exit fills are malformed")
            trade_ids = [str(row.get("tradeId") or "") for row in fills]
            applied = [str(value) for value in intent.get("applied_trade_ids", [])]
            try:
                amount = Decimal(str(response["executedQty"]))
                requested = Decimal(str(response["origQty"]))
                accounted = Decimal(str(intent.get("applied_amount", "0")))
                fill_amount = sum((Decimal(str(row["qty"])) for row in fills), Decimal(0))
                created = Decimal(str(response["time"])) / 1000
                terminal = Decimal(str(response["updateTime"])) / 1000
                valid = (all(value.is_finite() for value in (amount, requested, accounted, fill_amount, created, terminal))
                         and 0 <= amount <= requested <= bound["requested"] and requested > 0
                         and amount == accounted == fill_amount
                         and created > 0 and created + 1 >= bound["submitted"]
                         and terminal >= created and terminal <= Decimal(str(clock)) + 5
                         and (response["status"] != "FILLED" or amount == requested)
                         and len(set(trade_ids)) == len(trade_ids) and all(trade_ids)
                         and len(applied) == len(set(applied)) and set(trade_ids) == set(applied))
            except (KeyError, TypeError, ValueError, ArithmeticError):
                valid = False
            if not valid:
                raise RuntimeError("native Grid exit fills require durable producer accounting before compensation")
            for fill in fills:
                key = hashlib.sha256(json.dumps({
                    "pair": pair, "order_id": order_id, "trade_id": str(fill["tradeId"]),
                }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                marker = runtime.get("exit_fill_receipts", {}).get(key, {})
                try:
                    numeric = [Decimal(str(fill[name])) for name in ("qty", "price", "commission")]
                    same = (all(value.is_finite() for value in numeric)
                            and numeric[0] > 0 and numeric[1] > 0 and numeric[2] >= 0
                            and fill.get("commissionAsset") == pair.rsplit("-", 1)[1]
                            and all(marker.get(key) == value for key, value in (
                                ("pair", pair), ("order_id", order_id), ("trade_id", str(fill["tradeId"])), ("side", "SELL")))
                            and Decimal(str(marker["amount"])) == Decimal(str(fill["qty"]))
                            and Decimal(str(marker["price"])) == Decimal(str(fill["price"]))
                            and Decimal(str(marker["fee_quote"])) == Decimal(str(fill["commission"])))
                except (KeyError, TypeError, ValueError, ArithmeticError):
                    same = False
                if not same:
                    raise RuntimeError("native Grid exit original fill and financial checkpoint disagree")

    @staticmethod
    def _emergency_fill_metrics(pair: str, side: str, response: dict) -> Dict[str, Any]:
        return emergency_fill_metrics(pair, side, response)

    def _idempotent_market_order(
        self, pair: str, side: str, amount: Decimal, client_order_id: str,
    ) -> dict:
        existing = None
        if hasattr(self.emergency_exchange, "order_by_client_id"):
            existing = self.emergency_exchange.order_by_client_id(pair, client_order_id)
        if isinstance(existing, dict) and existing.get("status") == "FILLED":
            return existing
        try:
            return self.emergency_exchange.market_order(
                pair, side, amount, client_order_id
            )
        except TypeError:
            return self.emergency_exchange.market_order(pair, side, amount)
        except Exception:
            if hasattr(self.emergency_exchange, "order_by_client_id"):
                existing = self.emergency_exchange.order_by_client_id(pair, client_order_id)
                if isinstance(existing, dict) and existing.get("status") == "FILLED":
                    return existing
            raise

    def flatten_deltas(self, key: str, snapshot: dict, bot: dict):
        portfolio = PORTFOLIOS[key]
        results = bot.setdefault("flatten", {})
        reservations = getattr(self, "manifest", {}).get("reservations", {}).get(key, {}).get("base", {})
        for pair, values in snapshot["pairs"].items():
            if pair in results:
                continue
            delta, mark = Decimal(values["net_base"]), Decimal(values["mark"])
            base_asset = pair.split("-", 1)[0]
            if base_asset not in reservations:
                # No ownership proof means no emergency market order.
                results[pair] = "ownership_unavailable_no_action"
                self.save()
                continue
            # Ownership is bounded by the signed capital reservation plus this
            # bot's audited fills; never derive an amount from account balance.
            owned = max(Decimal(str(reservations[base_asset])) + delta, Decimal("0"))
            step, minimum_notional = self.market_filter(pair)
            if owned * mark < minimum_notional:
                results[pair] = "dust"
                self.save()
                continue
            amount = (owned / step).to_integral_value(rounding=ROUND_DOWN) * step
            if amount <= 0 or amount * mark < minimum_notional:
                results[pair] = "dust_after_exchange_rounding"
                self.save()
                continue
            side = "SELL"
            if self.emergency_exchange is None:
                raise RuntimeError("independent Binance emergency client is unavailable")
            digest = canonical_sha256({
                "bot": portfolio.bot_name, "pair": pair, "amount": str(amount),
                "tripped_at": bot.get("tripped_at"),
            })
            client_order_id = f"inv-{digest[:24]}"
            ledger = getattr(self, "inventory_ledger", None)
            lease_holder = f"grid-live-guard:{portfolio.bot_name}"
            lease = ledger.lease(
                base_asset, lease_holder, ttl_seconds=45
            ) if ledger else nullcontext()
            with lease:
                if ledger:
                    if ledger.has_registered_pair(pair) and self.emergency_exchange.open_orders(pair):
                        raise RuntimeError(f"shared {pair} still has orders; Grid protective exit pending")
                    job = ledger.start_job(
                        job_id=digest, asset=base_asset,
                        scope=f"grid:{portfolio.bot_name}", pair=pair,
                        requested_quantity=amount,
                        client_order_id=client_order_id,
                    )
                    if job.get("status") == "COMPLETED":
                        if not ledger.completed_job_verified(job):
                            raise RuntimeError(
                                f"completed Grid liquidation job {digest} lacks verification"
                            )
                        executed = str(job.get("executed_quantity") or "0")
                        adjustments = bot.setdefault("emergency_adjustments", [])
                        if not any(
                            str(row.get("client_order_id", "")) == client_order_id
                            for row in adjustments
                        ):
                            adjustments.append({
                                "recorded_at": datetime.now(timezone.utc).isoformat(),
                                "pair": pair, "side": "SELL",
                                "client_order_id": client_order_id,
                                "order_id": str(job.get("exchange_order_id") or ""),
                                "executed_qty": executed,
                                "cummulative_quote_qty": str(job.get("quote_quantity") or "0"),
                                "base_delta": str(-Decimal(executed)),
                                "quote_cashflow": str(job.get("quote_quantity") or "0"),
                                "fee_quote": str(job.get("fee_quote") or "0"),
                                "recovered_from_shared_ledger": True,
                            })
                            self.save()
                        results[pair] = {
                            "status": "filled", "order_id": job.get("exchange_order_id"),
                            "executed_qty": job.get("executed_quantity"),
                            "client_order_id": client_order_id,
                        }
                        continue
                try:
                    if ledger:
                        balances = self.emergency_exchange.account_balances()
                        before_total = balances.get(base_asset, {}).get(
                            "total", Decimal("0")
                        )
                        if amount > before_total + step:
                            raise RuntimeError(
                                f"Grid owned {base_asset} {amount} exceeds exchange total {before_total}"
                            )
                        ledger.assert_exit_allowed(
                            asset=base_asset, exchange_total=before_total,
                            owner_key=f"grid:{portfolio.bot_name}",
                            requested_quantity=amount, tolerance=step,
                        )
                        response = execute_market_liquidation(
                            exchange=self.emergency_exchange, ledger=ledger,
                            job_id=digest, pair=pair, side=side,
                            target_quantity=amount,
                            client_order_id=client_order_id,
                            step_size=step, minimum_notional=minimum_notional,
                            mark_price=mark, lease_asset=base_asset,
                            lease_holder=lease_holder,
                        )
                        verification = verify_market_liquidation(
                            exchange=self.emergency_exchange, pair=pair,
                            response=response, requested_quantity=amount,
                            before_total=before_total, step_size=step,
                            minimum_notional=minimum_notional,
                            mark_price=mark,
                            ledger=ledger, lease_asset=base_asset,
                            lease_holder=lease_holder,
                        )
                    else:
                        response = self._idempotent_market_order(
                            pair, side, amount, client_order_id
                        )
                        verification = None
                    metrics = self._emergency_fill_metrics(pair, side, response)
                    if ledger:
                        ledger.finish_job(
                            digest, status="COMPLETED",
                            exchange_order_id=str(response.get("orderId", "")),
                            executed_quantity=response.get("executedQty", "0"),
                            quote_quantity=response.get("cummulativeQuoteQty", "0"),
                            fee_quote=metrics.get("fee_quote", "0"),
                            fee_details=metrics.get("fee_details", []),
                            verification=verification,
                        )
                except Exception as exc:
                    if ledger:
                        ledger.finish_job(digest, status="FAILED", error=repr(exc))
                    raise
            adjustment = {
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "pair": pair,
                "side": side,
                "client_order_id": client_order_id,
                "order_id": str(response.get("orderId", "")),
                "executed_qty": str(response.get("executedQty", "0")),
                "cummulative_quote_qty": str(response.get("cummulativeQuoteQty", "0")),
                **metrics,
            }
            adjustments = bot.setdefault("emergency_adjustments", [])
            if not any(
                str(row.get("client_order_id", "")) == client_order_id
                for row in adjustments
            ):
                adjustments.append(adjustment)
            results[pair] = {"status": "filled", **adjustment}
            results[pair]["verification"] = verification
            self.save()
        return results

    @staticmethod
    def _exit_book_progress(pair, ledger, exchange, evidence, since, now):
        """Credit the disappearance of originally owned orders from a later, fresh exchange book."""
        row = exchange.get("pairs", {}).get(pair, {})
        stamp = row.get("sampled_at")
        fingerprint = exchange.get("account_fingerprint")
        if (exchange.get("schema") != "grid-exchange-orders-v1" or not fingerprint
                or not isinstance(stamp, (int, float)) or not 0 <= now - stamp <= 30
                or not isinstance(row.get("orders"), list)):
            return 0
        orders = row["orders"]
        if any(not isinstance(order, dict) or not order.get("clientOrderId")
               or order.get("symbol") != pair.replace("-", "") for order in orders):
            return 0
        ids = {str(order["clientOrderId"]) for order in orders}
        if "open_ids" not in evidence:
            evidence.update(open_ids=sorted(ids.intersection(ledger.get("open_order_ids", []))),
                            book_stamp=stamp, account=fingerprint)
            return 0
        if evidence["account"] != fingerprint or stamp <= evidence["book_stamp"] or stamp < since:
            return 0
        outstanding = set(evidence["open_ids"])
        remaining = outstanding & ids
        evidence.update(open_ids=sorted(remaining), book_stamp=stamp)
        return stamp if remaining != outstanding else 0

    @staticmethod
    def _recorded_exit_progress(database, pair, bound, intent, receipts, evidence, now):
        """A strategy checkpoint and its original SQLite TradeFill must agree."""
        order_id = bound["order_id"]
        seen = evidence.setdefault("verified_trades", {})
        rows = []
        for trade in intent.get("applied_trade_ids", []):
            key = canonical_sha256({"pair": pair, "order_id": order_id, "trade_id": str(trade)})
            receipt = receipts.get(key) or {}
            if (key not in seen and receipt.get("trade_id") == str(trade) and receipt.get("order_id") == order_id
                    and receipt.get("pair") == pair and receipt.get("side") == "SELL"):
                rows.append((key, receipt))
        if not rows:
            return 0
        at = 0
        try:
            with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
                for key, receipt in rows:
                    fills = db.execute(
                        'SELECT timestamp,amount,price,config_file_path FROM TradeFill WHERE market=? AND strategy=? '
                        'AND symbol=? AND order_id=? AND exchange_trade_id=? AND trade_type=? AND order_type=?',
                        ("binance", "walk_forward_portfolio_grid_live", pair, order_id, receipt["trade_id"], "SELL", "MARKET"),
                    ).fetchall()
                    if len(fills) != 1:
                        continue
                    stamp, raw_amount, raw_price, config = fills[0]
                    stamp = float(stamp) / 1000
                    qty, price = Decimal(str(raw_amount)) / SCALE, Decimal(str(raw_price)) / SCALE
                    if (Path(str(config)).stem == database.stem and float(bound["submitted"]) - 1 <= stamp <= now + 5
                            and 0 < qty <= bound["requested"] and qty == Decimal(str(receipt["amount"]))
                            and price > 0 and price == Decimal(str(receipt["price"]))):
                        seen[key] = True
                        at = max(at, min(stamp, now))
        except (OSError, sqlite3.Error, TypeError, ValueError, ArithmeticError, KeyError):
            pass  # An unavailable SQLite row is not evidence; the exchange can still prove progress.
        return at

    def _original_exit_progress(self, database, pair, state, runtime, evidence, now, *, portfolio):
        """Return the time of newly verified economic progress on the original MARKET SELL."""
        intent = (runtime.get("flatten_intents") or {}).get(pair) or {}
        episode = {"pair": pair, **{k: state.get(k) for k in ("triggered_at", "mechanism", "scope")}}
        expected = hashlib.sha256(json.dumps(episode, sort_keys=True, default=str).encode()).hexdigest()
        if not intent or (not portfolio and intent.get("episode_id") != expected) or pair not in (runtime.get("pending_flatten") or ()):
            return 0
        at = 0
        try:
            # Another pair's submission can be pending or legacy. It must not qualify or
            # disqualify this pair's evidence. The post-stop accounting still verifies all pairs.
            bound = native_intent_bindings({**runtime, "pending_flatten": [pair]}, now=now)[pair]
            order_id = bound["order_id"]
            at = self._recorded_exit_progress(database, pair, bound, intent, runtime.get("exit_fill_receipts") or {}, evidence, now)
            if self.emergency_exchange is None:
                return at
            order = self.emergency_exchange.order_by_client_id(pair, order_id)
            if (not isinstance(order, dict) or order.get("clientOrderId") != order_id
                    or order.get("symbol") != pair.replace("-", "") or order.get("side") != "SELL"
                    or order.get("type") != "MARKET" or not order.get("orderId")
                    or (intent.get("exchange_order_id") and str(order["orderId"]) != str(intent["exchange_order_id"]))):
                return at
            created, updated = float(order["time"]) / 1000, float(order["updateTime"]) / 1000
            qty, executed = Decimal(str(order["origQty"])), Decimal(str(order["executedQty"]))
            status = order["status"]
            if (not float(bound["submitted"]) - 1 <= created <= updated <= now + 5
                    or not 0 < qty <= bound["requested"] or not 0 <= executed <= qty
                    or status not in {"NEW", "PARTIALLY_FILLED", "FILLED", "CANCELED", "REJECTED", "EXPIRED", "EXPIRED_IN_MATCH"}
                    or (status == "FILLED" and executed != qty)):
                return at
            if not evidence.get("accepted") and status in {"NEW", "PARTIALLY_FILLED", "FILLED"}:
                evidence["accepted"] = True
                at = max(at, created)
            amounts = evidence.setdefault("executed_by_order", {})
            if executed > Decimal(str(amounts.get(order_id, "0"))):
                amounts[order_id] = str(executed)
                at = max(at, updated)
            # A verified terminal state changes the reconciliation stage once per pair
            # per episode. Repeated refused/zero-fill replacement orders earn no time.
            if not evidence.get("terminal") and status in {"FILLED", "CANCELED", "EXPIRED", "EXPIRED_IN_MATCH"}:
                evidence["terminal"] = True
                at = max(at, updated)
            return min(now, at)
        except (KeyError, TypeError, ValueError, ArithmeticError, OSError, RuntimeError, requests.RequestException):
            # Missing/unverified evidence never refreshes the deadline or authorizes a sale.
            return at

    def _stuck_recoverable_exit(self, snapshot: dict) -> tuple[bool, str]:
        if not snapshot.get("database"):
            return False, "runtime database absent"
        runtime_state_path = Path(snapshot["database"]).parent / "live_grid_runtime_state.json"
        if not runtime_state_path.exists():
            return False, "runtime state absent"
        runtime = json.loads(runtime_state_path.read_text(encoding="utf-8"))
        now = time.time()
        tick = time.monotonic()
        previous_tick = getattr(self, "_exit_watch_tick", None)
        self._exit_watch_tick = (now, tick)
        portfolio = PORTFOLIOS["FDUSD"]
        states = {pair: runtime.get("pair_recovery", {}).get(pair, {}) for pair in portfolio.pairs}
        states["PORTFOLIO"] = runtime.get("portfolio_recovery", {})
        watches = self.state.setdefault("recoverable_exit_observations", {})
        for name in list(watches):
            if states.get(name, {}).get("phase") != EXITING:
                del watches[name]
        if not any(s.get("phase") == EXITING for s in states.values()):
            return False, "no stuck recoverable exit"
        try:
            exchange = json.loads(runtime_state_path.with_name("grid_exchange_order_snapshot.json").read_text(encoding="utf-8"))
            if not isinstance(exchange, dict):
                exchange = {}
        except (OSError, ValueError):
            exchange = {}
        due = []
        for scope, recovery in states.items():
            if recovery.get("phase") != EXITING:
                continue
            identity = {k: recovery.get(k) for k in ("triggered_at", "mechanism", "scope")}
            watch = watches.get(scope)
            if not watch or watch.get("episode") != identity:
                trigger = recovery.get("triggered_at")
                valid = type(trigger) in (int, float) and math.isfinite(trigger) and 0 < trigger <= now
                # An old/legacy checkpoint without our observation history cannot prove a
                # minute of inactivity. A newly seen, just-triggered episode has a known start.
                start = trigger if valid and now - trigger <= EMERGENCY_ESCALATION_SECONDS else now
                watch = watches[scope] = {"episode": identity, "last_progress_at": start,
                                         "last_seen_at": now, "pairs": {}, "warned": False}
            trigger = recovery.get("triggered_at")
            verify_episode = type(trigger) in (int, float) and 0 < trigger <= now - EMERGENCY_ESCALATION_SECONDS
            previous = watch["last_seen_at"]
            if previous != now and (previous_tick is None or previous_tick[0] != previous
                    or now < previous or abs((now - previous) - (tick - previous_tick[1])) > 2):
                # Do not credit unobserved process downtime or jumps in wall time.
                # Long, actually observed intervals on a steady clock still count.
                elapsed = max(0, min(EXIT_TAKEOVER_SECONDS, previous - watch["last_progress_at"]))
                watch["last_progress_at"] = now - elapsed
            watch["last_seen_at"] = now
            for pair in portfolio.pairs if scope == "PORTFOLIO" else (scope,):
                evidence = watch["pairs"].setdefault(pair, {})
                at = self._exit_book_progress(pair, runtime.get("ledgers", {}).get(pair, {}),
                                              exchange, evidence, watch["last_progress_at"], now)
                verifying = verify_episode or now - watch["last_progress_at"] >= EMERGENCY_ESCALATION_SECONDS
                if verifying:
                    at = max(at, self._original_exit_progress(Path(snapshot["database"]), pair, recovery, runtime,
                                                              evidence, now, portfolio=scope == "PORTFOLIO"))
                if at > watch["last_progress_at"]:
                    watch.update(last_progress_at=at, warned=False)
            elapsed = now - watch["last_progress_at"]
            watch["status"] = ("takeover_due" if elapsed >= EXIT_TAKEOVER_SECONDS else
                               "delayed" if elapsed >= EXIT_CRITICAL_SECONDS else
                               "verifying" if verifying else "observing")
            if elapsed >= EXIT_CRITICAL_SECONDS and not watch["warned"]:
                try:
                    self.audit("grid_recoverable_exit_delayed", bot=portfolio.bot_name,
                               pair=scope, mechanism=identity["mechanism"] or "infrastructure_integrity_breaker",
                               alert_id=canonical_sha256([scope, identity, watch["last_progress_at"]]),
                               no_progress_seconds=round(elapsed, 3))
                except (OSError, ValueError, TypeError) as exc:
                    LOG.warning("Grid exit delay notification failed for %s: %s", scope, type(exc).__name__)
                watch["warned"] = True
            if elapsed >= EXIT_TAKEOVER_SECONDS:
                due.append((scope, elapsed))
        if due:
            # Exchange/SQLite reads may overlap the native writer's completion. Do not
            # latch a finished or replaced episode on the strength of our earlier copy.
            latest = json.loads(runtime_state_path.read_text(encoding="utf-8"))
            for scope, elapsed in due:
                current = (latest.get("portfolio_recovery", {}) if scope == "PORTFOLIO"
                           else latest.get("pair_recovery", {}).get(scope, {}))
                if current.get("phase") == EXITING and all(
                    current.get(k) == v for k, v in watches[scope]["episode"].items()
                ):
                    # Recheck an original order or fill that appeared during the read.
                    # A changed request/heartbeat alone cannot hold off intervention.
                    watch = watches[scope]
                    for pair in portfolio.pairs if scope == "PORTFOLIO" else (scope,):
                        old = (runtime.get("flatten_intents") or {}).get(pair) or {}
                        new = (latest.get("flatten_intents") or {}).get(pair) or {}
                        if any(new.get(k) != old.get(k) for k in ("order_id", "applied_trade_ids")):
                            at = self._original_exit_progress(Path(snapshot["database"]), pair, current, latest,
                                                              watch["pairs"][pair], now, portfolio=scope == "PORTFOLIO")
                            if at > watch["last_progress_at"]:
                                watch.update(last_progress_at=at, warned=False)
                    elapsed = now - watch["last_progress_at"]
                    if elapsed < EXIT_TAKEOVER_SECONDS:
                        watch["status"] = "verifying"
                        continue
                    return True, f"recoverable {scope} exit remained incomplete for {elapsed:.1f}s"
        return False, "no stuck recoverable exit"

    def _effective_order_status(self, snapshot: dict) -> dict[str, dict[str, Any]]:
        """Normalize executor facts with active gates for status consumers."""
        if not snapshot.get("database"):
            return {}
        runtime_path = Path(snapshot["database"]).parent / "live_grid_runtime_state.json"
        if not runtime_path.is_file():
            return {}
        try:
            runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return {}
        gate = dict(self.state.get("xgboost_risk_gate") or {})
        gate_pairs = gate.get("pairs", {}) if isinstance(gate.get("pairs"), dict) else {}
        macro = runtime.get("macro_gate", {}) if isinstance(runtime.get("macro_gate"), dict) else {}
        result: dict[str, dict[str, Any]] = {}
        try:
            exchange = json.loads((runtime_path.parent / "grid_exchange_order_snapshot.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            exchange = {}
        pairs = runtime.get("trading_pairs") or list(gate_pairs)
        for pair in pairs:
            raw = dict(runtime.get("order_build_status", {}).get(pair, {}))
            portfolio_recovery = runtime.get("portfolio_recovery", {})
            pair_recovery = runtime.get("pair_recovery", {}).get(pair, {})
            recovery = (
                portfolio_recovery
                if str(portfolio_recovery.get("phase") or "ACTIVE") != "ACTIVE"
                else pair_recovery
            )
            phase = str(recovery.get("phase") or "ACTIVE")
            signal = dict(gate_pairs.get(pair, {}))
            reason = ""
            if phase != "ACTIVE":
                mechanism = str(recovery.get("mechanism") or "risk_recovery")
                reason = f"{mechanism}:{phase}"
            elif bool(macro.get("paused")):
                reason = f"fomc_gate:{macro.get('reason') or 'paused'}"
            elif signal and (
                bool(signal.get("risk_off_active"))
                or str(signal.get("model_signal") or "") == "RISK_OFF"
            ):
                reason = "v22_risk_off"
            elif gate and not bool(gate.get("source_healthy", True)):
                reason = "model_signal_unavailable"
            if reason:
                raw.update({
                    "state": "EXPECTED_EMPTY", "reason": reason,
                    "expected_buy_layers": 0, "expected_sell_layers": 0,
                    "actual_buy_layers": 0, "actual_sell_layers": 0,
                    "trading_expected": False,
                })
            else:
                raw["trading_expected"] = True
            raw["source"] = "grid_guard_effective_order_status_v1"
            evidence = exchange.get("pairs", {}).get(pair, {})
            raw["exchange_open_orders"] = evidence.get("orders", [])
            expected_ids = set(runtime.get("ledgers", {}).get(pair, {}).get("open_order_ids", []))
            actual_ids = {str(order.get("clientOrderId")) for order in evidence.get("orders", [])}
            age = time.time() - float(evidence.get("sampled_at") or 0)
            raw["exchange_orders_verified"] = bool(
                exchange.get("schema") == "grid-exchange-orders-v1"
                and exchange.get("account_fingerprint") and -5 <= age <= 30
                and expected_ids and expected_ids == actual_ids
            )
            result[str(pair)] = raw
        return result

    def _monitor_order_execution(self, statuses: dict) -> None:
        """Execution health is a persistent current fault, not a log-only event."""
        now = time.time()
        for pair, row in statuses.items():
            component = f"grid_order_execution:{pair}"
            state = str(row.get("state") or "UNKNOWN")
            if not row.get("trading_expected"):
                continue  # A closed risk gate is not proof that rebuild recovered.
            refresh_age = now - float(row.get("refresh_requested_at") or now)
            if state in {"MISSING", "RETRYING", "RESTRICTED"} or (
                state in {"CANCEL_PENDING", "REBUILDING"} and refresh_age >= 30
            ):
                self.runtime_errors.failure(
                    component, "网格订单重建持续失败：残留订单或执行证据尚未核对完成",
                    trading_impact=(
                        f"{pair} 当前不能正常重建网格；不清仓、不锁存，不影响另一交易对。"
                        "解除条件：核对残留订单及成交，确认撤单终态并验证新网格。"
                    ),
                    action="reconcile_orders_then_rebuild_pair", notify_after_seconds=15,
                    details={"pair": pair, "reason": row.get("reason"),
                             "residual_orders": row.get("exchange_open_orders", []),
                             "failure_duration_seconds": max(0, now - float(row.get("first_failure_at") or now)),
                             "execution_first_failure_at": row.get("first_failure_at")},
                    now=now,
                )
            elif state in {"HEALTHY", "HEALTHY_DEFERRED"} and (
                int(row.get("actual_buy_layers") or 0) + int(row.get("actual_sell_layers") or 0) > 0
            ) and row.get("exchange_orders_verified"):
                self.runtime_errors.recovered(
                    component, trading_status=f"{pair} 订单核对完成，新网格已验证",
                    details={"pair": pair, "buy_orders": row.get("actual_buy_layers"),
                             "sell_orders": row.get("actual_sell_layers")}, now=now,
                )

    @staticmethod
    def _items(payload: Any) -> list[dict]:
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            for name in ("data", "items", "containers", "result", "response"):
                nested = payload.get(name)
                values = Guard._items(nested)
                if values:
                    return values
        return []

    def _actual_instances(self, bot_name: str) -> list[str]:
        names = []
        for item in self._items(self.api.active_containers(bot_name)):
            name = str(item.get("name", "")).lstrip("/")
            if name == bot_name or name.startswith(f"{bot_name}-"):
                names.append(name)
        return sorted(set(names))

    def _cancel_grid_pair_orders(self, key: str, pair: str, orders: list[dict]) -> list[dict]:
        """Shared pairs never use DELETE openOrders or CID-prefix ownership."""
        ledger = getattr(self, "inventory_ledger", None)
        if ledger is None or not ledger.has_registered_pair(pair):
            if orders:
                self.emergency_exchange.cancel_all_orders(pair)
            return []
        expected_owner = "grid:" + PORTFOLIOS[key].bot_name
        ours, foreign = [], []
        for order in orders:
            client_id = str(order.get("clientOrderId") or "")
            owner = ledger.order_owner(client_id, pair) if client_id else None
            if owner == expected_owner:
                ours.append(client_id)
            elif owner:
                foreign.append(order)
            else:
                # A legacy Grid Order row is authoritative ownership evidence;
                # the actual exchange order, not the old terminal flag, decides
                # whether that same owned CID still needs cancellation.
                database = self.database(PORTFOLIOS[key].bot_name)
                row = None
                if database is not None and client_id:
                    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True, timeout=1)
                    try:
                        row = connection.execute(
                            'SELECT config_file_path,strategy,market,symbol FROM "Order" WHERE id=?', (client_id,),
                        ).fetchone()
                    finally:
                        connection.close()
                if row and (Path(str(row[0])).name == database.with_suffix(".yml").name
                            and str(row[1]) == "walk_forward_portfolio_grid_live"
                            and str(row[2]) == "binance" and str(row[3]) == pair):
                    ours.append(client_id)
                else:
                    raise RuntimeError(f"shared {pair} order ownership unknown; pair cancellation prohibited")
        for client_id in ours:
            # This method is deliberately not cancel_all_orders: a timeout
            # remains pending and never authorizes touching a foreign order.
            self.emergency_exchange._signed(
                "DELETE", "/api/v3/order", {"symbol": pair.replace("-", ""), "origClientOrderId": client_id},
            )
        return foreign

    def _secure_stop(self, key: str) -> dict:
        if self.emergency_exchange is None or self.emergency_docker is None:
            raise RuntimeError("independent emergency clients are unavailable")
        portfolio = PORTFOLIOS[key]
        instances = set(self.emergency_docker.matching_containers(portfolio.bot_name))
        discovery_errors = []
        try:
            instances.update(self._actual_instances(portfolio.bot_name))
        except Exception as exc:
            discovery_errors.append(repr(exc))
        result = {
            "logical_bot_name": portfolio.bot_name,
            "resolved_instances": sorted(instances),
            "discovery_errors": discovery_errors,
            "graceful_stops": [],
            "exchange_cancellations": {},
            "container_stops": [],
        }
        for candidate in dict.fromkeys([portfolio.bot_name, *sorted(instances)]):
            try:
                result["graceful_stops"].append({
                    "name": candidate,
                    "response": self.api.stop(candidate),
                })
            except Exception as exc:
                result["graceful_stops"].append({"name": candidate, "error": repr(exc)})
        ledger = getattr(self, "inventory_ledger", None)
        shared_pair = bool(ledger and any(ledger.has_registered_pair(pair) for pair in portfolio.pairs))
        if shared_pair:
            # Stop this writer before inspecting a shared order book. Unknown
            # or foreign orders must not keep the failing Grid process active.
            for instance in sorted(instances):
                result["container_stops"].append({"name": instance, "response": self.emergency_docker.stop(instance)})
        for pair in portfolio.pairs:
            orders = self.emergency_exchange.open_orders(pair)
            result["exchange_cancellations"][pair] = [
                str(item.get("clientOrderId") or item.get("orderId")) for item in orders
            ]
            self._cancel_grid_pair_orders(key, pair, orders)
        for instance in ([] if shared_pair else sorted(instances)):
            result["container_stops"].append({
                "name": instance,
                "response": self.emergency_docker.stop(instance),
            })
        for pair in portfolio.pairs:
            remaining = self.emergency_exchange.open_orders(pair)
            if ledger and ledger.has_registered_pair(pair):
                foreign = self._cancel_grid_pair_orders(key, pair, remaining)
                if foreign:
                    raise RuntimeError(f"shared {pair} has other-strategy orders; protection exit remains pending")
                remaining = self.emergency_exchange.open_orders(pair)
            for _ in range(5):
                if not remaining:
                    break
                time.sleep(1)
                self._cancel_grid_pair_orders(key, pair, remaining)
                remaining = self.emergency_exchange.open_orders(pair)
            if remaining:
                raise RuntimeError(f"active exchange orders remain for {pair}: {remaining}")
        live_instances = self.emergency_docker.matching_containers(portfolio.bot_name)
        for _ in range(5):
            if not live_instances:
                break
            time.sleep(1)
            live_instances = self.emergency_docker.matching_containers(portfolio.bot_name)
        if live_instances:
            raise RuntimeError(f"Grid containers remain live: {live_instances}")
        result["verified_no_active_orders"] = True
        result["verified_no_live_instances"] = True
        return result

    def trip(self, key: str, reason: str, snapshot: Optional[dict]):
        portfolio = PORTFOLIOS[key]
        bot = self.state["bots"].setdefault(portfolio.bot_name, {})
        if getattr(self, "shadow", False):
            observation = {
                "reason": reason,
                "observed_at": time.time(),
                "snapshot": snapshot,
            }
            bot["would_trip"] = observation
            self.audit(
                "grid_circuit_breaker_would_trip",
                bot=portfolio.bot_name,
                **observation,
            )
            self.save()
            return
        if bot.get("action_complete"):
            return
        bot.update({"tripped": True, "reason": reason, "tripped_at": time.time()})
        self.save()
        try:
            stop = self._secure_stop(key)
            # The stopped strategy may have filled or flattened while stopping.
            # Re-read the database before any independent compensation so a
            # stale pre-stop delta can never create the opposite exposure.
            post_stop = None
            for _ in range(5):
                post_stop = self.snapshot(key)
                if post_stop is not None:
                    break
                time.sleep(1)
            if post_stop is None:
                raise RuntimeError("post-stop Grid inventory could not be read")
            bot["flatten"] = {}
            flatten = self.flatten_deltas(key, post_stop, bot)
            reconciled = self.snapshot(key)
            bot.update({
                "stop": stop,
                "stop_complete": True,
                "action_complete": True,
                "post_stop_snapshot": post_stop,
                "reconciled_snapshot": reconciled,
            })
            bot.pop("last_action_error", None)
            self.audit("grid_circuit_breaker_complete", bot=portfolio.bot_name,
                       reason=reason, snapshot=snapshot, post_stop=post_stop,
                       reconciled=reconciled, stop=stop, flatten=flatten)
        except Exception as exc:
            bot["action_complete"] = False
            bot["last_action_error"] = repr(exc)
            self.audit("grid_circuit_breaker_action_failed", bot=portfolio.bot_name,
                       reason=reason, error=repr(exc))
        finally:
            self.save()

    @staticmethod
    def _manual_reset_stop(bot_name: str, bot: dict, runtime: dict) -> dict:
        """Validate a latch-only reset without treating it as strategy recovery."""
        def reject(reason: str):
            raise RuntimeError(f"Grid manual guard reset invalid: {reason}")

        if not isinstance(runtime, dict):
            reject("runtime malformed")
        if type(runtime.get("schema_version")) is not int or runtime["schema_version"] != 13:
            reject("runtime schema mismatch")
        receipt = bot.get("manual_guard_reset")
        if not isinstance(receipt, dict):
            reject("receipt missing or malformed")
        if (
            receipt.get("schema") != "grid-guard-latch-reset-v1"
            or receipt.get("scope") != "grid_guard_latch_only"
            or bot_name != "grid-live-fdusd-400"
            or receipt.get("bot") != bot_name
        ):
            reject("schema, scope or bot mismatch")
        if any(bot.get(field) is not False for field in (
            "tripped", "action_complete", "stop_complete",
        )):
            reject("current breaker flags were not reset")
        for field, pattern in (
            ("reset_id", r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}"),
            ("event_id", r"[0-9a-f]{64}"),
        ):
            value = receipt.get(field)
            if not isinstance(value, str) or re.fullmatch(pattern, value) is None:
                reject(f"{field} missing or malformed")
        for field in ("event_sha256", "preflight_sha256", "runtime_sha256"):
            if not isinstance(receipt.get(field), str) or re.fullmatch(
                r"[0-9a-f]{64}", receipt[field],
            ) is None:
                reject(f"{field} missing or malformed")
        prior = receipt.get("prior")
        if not isinstance(prior, dict) or any(prior.get(field) is not True for field in (
            "tripped", "action_complete", "stop_complete",
        )):
            reject("prior breaker completion missing")
        stop = prior.get("stop")
        if not isinstance(stop, dict) or any(stop.get(field) is not True for field in (
            "verified_no_active_orders", "verified_no_live_instances",
        )):
            reject("prior stop verification missing")
        if not isinstance(prior.get("reason"), str) or not prior["reason"].strip() or not isinstance(
            prior.get("flatten"), dict,
        ):
            reject("prior action evidence missing")
        recovery = runtime.get("portfolio_recovery")
        episode = receipt.get("runtime_episode")
        fields = ("triggered_at", "mechanism", "scope")
        if (
            not isinstance(recovery, dict) or recovery.get("phase") != EXITING
            or not isinstance(episode, dict) or set(episode) != set(fields)
            or episode != {field: recovery.get(field) for field in fields}
            or not isinstance(episode.get("mechanism"), str) or not episode["mechanism"].strip()
            or episode.get("scope") != "portfolio"
        ):
            reject("runtime episode mismatch")
        timestamps = {}
        for field, value in (
            ("performed_at", receipt.get("performed_at")),
            ("tripped_at", prior.get("tripped_at")),
            ("triggered_at", episode.get("triggered_at")),
        ):
            try:
                if isinstance(value, bool) or value is None:
                    raise ValueError("invalid timestamp")
                timestamp = Decimal(str(value))
                if not timestamp.is_finite() or timestamp <= 0:
                    raise ValueError("invalid timestamp")
            except (ValueError, TypeError, ArithmeticError):
                reject(f"{field} missing or malformed")
            timestamps[field] = timestamp
        if not (
            timestamps["triggered_at"] <= timestamps["tripped_at"] <= timestamps["performed_at"]
            <= Decimal(str(time.time())) + 5
        ):
            reject("reset chronology mismatch")
        if canonical_sha256(runtime) != receipt["runtime_sha256"]:
            reject("runtime hash mismatch")
        return stop

    def cycle(self):
        self._refresh_emergency_readiness()
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        status = json.dumps(self.api.status(), ensure_ascii=True)
        self._record_read_retry_events()
        self.publish_technical_buy_gate()
        snapshots = {}
        for key in self.portfolio_keys:
            portfolio = PORTFOLIOS[key]
            docker_instances = (
                self.emergency_docker.matching_containers(portfolio.bot_name)
                if self.emergency_docker is not None else None
            )
            docker_running = bool(docker_instances)
            if portfolio.bot_name not in status and not docker_running:
                bot = self.state["bots"].get(portfolio.bot_name, {})
                stop = bot.get("stop")
                reset_runtime_sha256 = None
                if "manual_guard_reset" in bot and bot.get("tripped") is not True:
                    if docker_instances != [] or self.emergency_docker is None:
                        raise RuntimeError("Grid manual guard reset invalid: stopped writer not proven")
                    database = self.database(portfolio.bot_name)
                    if database is None:
                        raise RuntimeError("Grid manual guard reset invalid: runtime database missing")
                    runtime = json.loads((database.parent / "live_grid_runtime_state.json").read_text(
                        encoding="utf-8",
                    ))
                    stop = self._manual_reset_stop(portfolio.bot_name, bot, runtime)
                    reset_runtime_sha256 = bot["manual_guard_reset"]["runtime_sha256"]
                if (
                    docker_instances == []
                    and self.emergency_docker is not None
                    and (reset_runtime_sha256 is not None or (
                        bot.get("tripped") is True
                        and bot.get("action_complete") is True
                        and bot.get("stop_complete") is True
                    ))
                    and isinstance(stop, dict)
                    and stop.get("verified_no_active_orders") is True
                    and stop.get("verified_no_live_instances") is True
                ):
                    # Revalue the stopped bot without advancing strategy
                    # recovery or including it in active portfolio risk checks.
                    snapshot = self.snapshot(key)
                    if snapshot is None:
                        raise RuntimeError(f"Missing SQLite for stopped bot {portfolio.bot_name}")
                    if reset_runtime_sha256 is not None and snapshot.get(
                        "runtime_state_sha256",
                    ) != reset_runtime_sha256:
                        raise RuntimeError("Grid manual guard reset invalid: runtime changed during valuation")
                    budget = budget_for_quote(key)
                    equity = budget.capital_limit + Decimal(snapshot["pnl"])
                    peak, drawdown = peak_drawdown(
                        equity,
                        Decimal(str(bot.get("peak_equity", budget.capital_limit))),
                        budget.capital_limit,
                    )
                    snapshot.update({
                        "equity": str(equity), "peak_equity": str(peak),
                        "drawdown_pct": str(drawdown),
                    })
                    bot["latest"] = snapshot
                    self._bind_runtime_risk_evidence(portfolio.bot_name, bot, snapshot)
                continue
            snapshot = self.snapshot(key)
            if snapshot is None:
                raise RuntimeError(f"Missing SQLite for running bot {portfolio.bot_name}")
            snapshots[key] = snapshot
            bot = self.state["bots"].setdefault(portfolio.bot_name, {})
            budget = budget_for_quote(key)
            equity = budget.capital_limit + Decimal(snapshot["pnl"])
            peak, drawdown = peak_drawdown(
                equity,
                Decimal(str(bot.get("peak_equity", budget.capital_limit))),
                budget.capital_limit,
            )
            snapshot.update({
                "equity": str(equity),
                "peak_equity": str(peak),
                "drawdown_pct": str(drawdown),
            })
            bot["peak_equity"] = str(peak)
            bot["latest"] = snapshot
            self._bind_runtime_risk_evidence(portfolio.bot_name, bot, snapshot)
            if key == "FDUSD":
                self.state["effective_order_status"] = self._effective_order_status(snapshot)
                try:
                    self._monitor_order_execution(self.state["effective_order_status"])
                    self.state.pop("order_execution_monitor_error", None)
                except (OSError, ValueError, TypeError) as exc:
                    # Notification persistence is not a trading-integrity breaker.
                    self.state["order_execution_monitor_error"] = repr(exc)
            stuck, stuck_reason = self._stuck_recoverable_exit(snapshot) if key == "FDUSD" else (False, "")
            if stuck:
                self.trip(key, stuck_reason, snapshot)
                continue
            pair_limit = budget.pair_loss_limit
            breached_pair = next(
                (
                    pair for pair, values in snapshot["pairs"].items()
                    if Decimal(values["pnl"]) <= -pair_limit
                ),
                None,
            )
            pnl = Decimal(snapshot["pnl"])
            if bot.get("tripped") and not bot.get("action_complete"):
                self.trip(key, bot.get("reason", "retry incomplete breaker"), snapshot)
            elif breached_pair is not None and (
                key != "FDUSD" or getattr(self, "fdusd_external_breakers_enabled", False)
            ):
                self.trip(
                    key,
                    f"pair PnL {breached_pair} {snapshot['pairs'][breached_pair]['pnl']} "
                    f"<= -{pair_limit} {key}",
                    snapshot,
                )
            elif pnl <= -budget.portfolio_loss_limit and (
                key != "FDUSD" or getattr(self, "fdusd_external_breakers_enabled", False)
            ):
                self.trip(
                    key,
                    f"portfolio PnL {pnl} <= -{budget.portfolio_loss_limit} {key}",
                    snapshot,
                )
            elif drawdown >= PORTFOLIO_DRAWDOWN_LIMIT_PCT and (
                key != "FDUSD" or getattr(self, "fdusd_external_breakers_enabled", False)
            ):
                self.trip(
                    key,
                    f"portfolio peak drawdown {drawdown:.2%} >= {PORTFOLIO_DRAWDOWN_LIMIT_PCT:.2%}",
                    snapshot,
                )
        combined_pnl = sum((Decimal(item["pnl"]) for item in snapshots.values()), Decimal("0"))
        self.state["combined_pnl"] = str(combined_pnl)
        if len(snapshots) == len(self.portfolio_keys):
            initial = sum(
                (budget_for_quote(key).capital_limit for key in snapshots), Decimal("0")
            )
            combined_equity = initial + combined_pnl
            combined_peak, combined_drawdown = peak_drawdown(
                combined_equity,
                Decimal(str(self.state.get("combined_peak_equity", initial))),
                initial,
            )
            self.state["combined_peak_equity"] = str(combined_peak)
            self.state["combined_drawdown_pct"] = str(combined_drawdown)
        else:
            combined_drawdown = Decimal("0")
        if (
            getattr(self, "fdusd_external_breakers_enabled", False)
            and
            len(snapshots) == len(self.portfolio_keys)
            and combined_drawdown >= PORTFOLIO_DRAWDOWN_LIMIT_PCT
        ):
            for key, snapshot in snapshots.items():
                self.trip(
                    key,
                    f"combined peak drawdown {combined_drawdown:.2%} >= "
                    f"{PORTFOLIO_DRAWDOWN_LIMIT_PCT:.2%}",
                    snapshot,
                )
        self.state["first_failure_at"] = None
        self.state["last_success_at"] = time.time()
        # Include ticker/exchangeInfo retries performed by snapshot() in this
        # completed cycle rather than delaying telemetry to the next cycle.
        self._record_read_retry_events()
        self.save()

    def run(self):
        while True:
            try:
                self.cycle()
                self._scan_runtime_logs()
                self.runtime_errors.recovered(
                    "guard_cycle",
                    trading_status="Guard healthy；existing risk gates unchanged",
                )
            except Exception as exc:
                LOG.exception("Grid guard cycle failed")
                now = time.time()
                first = self.state.get("first_failure_at") or now
                self.runtime_errors.failure(
                    "guard_cycle", exc,
                    trading_impact=(
                        "本周期监控失败，Guard 正在自动重试；达到连续失败阈值前不改变交易权限，"
                        "达到阈值后由既有 Fail-Closed 风控事件接管。"
                    ),
                    severity="warning", action="retry_then_fail_closed_on_threshold",
                    details={"fail_closed_after_seconds": self.fail_closed_seconds},
                    now=now,
                    notify_after_seconds=self.runtime_error_notify_after_seconds,
                )
                self.state["first_failure_at"] = self.state.get("first_failure_at") or time.time()
                self.save()
                if time.time() - self.state["first_failure_at"] >= self.fail_closed_seconds:
                    for key in self.portfolio_keys:
                        portfolio = PORTFOLIOS[key]
                        if portfolio.bot_name in self.state["bots"]:
                            self.trip(
                                key,
                                f"monitor unavailable for {self.fail_closed_seconds} seconds",
                                self.state["bots"][portfolio.bot_name].get("latest"),
                            )
            time.sleep(self.interval)


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    if "--scenario-smoke" in sys.argv[1:]:
        if not scenario_mode():
            raise RuntimeError("Grid scenario smoke requires GUARD_SCENARIO_MODE=true")
        guard = Guard()
        result = {
            "scenario_id": os.environ["GUARD_SCENARIO_ID"],
            "prices": {pair: str(guard.price(pair)) for pair in ("BTC-FDUSD", "ETH-FDUSD")},
            "filters": {
                pair: [str(value) for value in guard.market_filter(pair)]
                for pair in ("BTC-FDUSD", "ETH-FDUSD")
            },
            "balances": guard.emergency_exchange.account_balances(),
        }
        print(json.dumps(result, default=str), flush=True)
        return 0
    armed = os.getenv("GRID_LIVE_TRADING_ENABLED", "false").lower() == "true"
    shadow = os.getenv("GRID_LIVE_GUARD_SHADOW", "false").lower() == "true"
    if not armed and not shadow:
        LOG.warning("Grid live guard is disabled; no API action will be taken.")
        return 0
    Guard().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
