#!/usr/bin/env python3
"""Fail-closed risk guard for the isolated 200 USD live DCA bots."""

from __future__ import annotations

import json
import hashlib
import logging
import os
import sqlite3
import statistics
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import quote

import requests
import yaml

try:
    from btc_v23_buy_guard import read_v23_buy_gate
except ModuleNotFoundError:
    from scripts.btc_v23_buy_guard import read_v23_buy_gate
from dca_live_common import (
    ACCOUNT_NAME,
    COMBINED_LOSS_LIMIT,
    CONNECTOR,
    LIVE_PAIRS,
    SINGLE_BOT_LOSS_LIMIT,
    STRATEGY_BUDGET_QUOTE,
    adjustment_timestamp_seconds,
    side_budget,
    trade_pnl_from_rows,
)
from grid_xgboost_risk_gate import load_runtime_xgboost_gate
try:
    from grid_fill_reconciliation import flatten_candidates, read_grid_accounting_view
except ModuleNotFoundError:
    from live_guard.grid_fill_reconciliation import flatten_candidates, read_grid_accounting_view
try:
    from dca_reentry import DcaReentryMixin, effective_recovery_scope
    from continuous_risk_control import ContinuousRiskControlMixin
except ModuleNotFoundError:
    from live_guard.dca_reentry import DcaReentryMixin, effective_recovery_scope
    from live_guard.continuous_risk_control import ContinuousRiskControlMixin
from ethbtc_forced_exit_contract import (
    SCHEMA as V22_CONTRACT_SCHEMA,
    load_runtime_contract as load_runtime_v22_contract,
)
try:
    from account_inventory import (
        UnifiedInventoryLedger, api_key_fingerprint, canonical_sha256,
        liquidation_identity, ownership_from_documents,
    )
    from emergency_execution import execute_market_liquidation, verify_market_liquidation
    from runtime_endpoints import (
        OFFICIAL_BINANCE_API, binance_api_base, guarded_endpoint, scenario_mode,
    )
except ModuleNotFoundError:
    from live_guard.account_inventory import (
        UnifiedInventoryLedger, api_key_fingerprint, canonical_sha256,
        liquidation_identity, ownership_from_documents,
    )
    from live_guard.emergency_execution import (
        execute_market_liquidation, verify_market_liquidation,
    )
    from live_guard.runtime_endpoints import (
        OFFICIAL_BINANCE_API, binance_api_base, guarded_endpoint, scenario_mode,
    )
from risk_recovery import (
    ACTIVE, COOLDOWN, EXITING, LATCHED, REENTRY,
    EMERGENCY_ESCALATION_SECONDS, EXIT_CRITICAL_SECONDS,
    POSITION_COOLDOWN_SECONDS, PORTFOLIO_COOLDOWN_SECONDS,
    REQUIRED_HEALTHY_CYCLES, STRATEGY_COOLDOWN_SECONDS,
    advance_integrity_failure, advance_recovery, active_state,
    classify_integrity_failure, cooldown_for_scope,
    mark_exit_complete, normalize_state, trigger_state,
)
try:
    from telegram_notifications import (
        RuntimeErrorChannel, append_event, build_event, runtime_error_lines,
    )
except ModuleNotFoundError:
    from live_guard.telegram_notifications import (
        RuntimeErrorChannel, append_event, build_event, runtime_error_lines,
    )


try:
    from emergency_clients import BinanceEmergencyClient, DockerEmergencyClient
    from emergency_accounting import emergency_fill_metrics
except ModuleNotFoundError:
    from live_guard.emergency_clients import BinanceEmergencyClient, DockerEmergencyClient
    from live_guard.emergency_accounting import emergency_fill_metrics


LOG = logging.getLogger("dca-live-guard")
BINANCE_API = OFFICIAL_BINANCE_API
V21_PAIR_MAP = {"BTC-USDT": "BTC-FDUSD", "ETH-USDT": "ETH-FDUSD"}
V22_PAIR_MAP = V21_PAIR_MAP
STOP_LOSS_EVENT_CURSOR_SCHEMA = "dca-stop-loss-event-v3"
EXIT_FORCE_TAKEOVER_SECONDS = 60
INVENTORY_OWNERSHIP_MAX_AGE_SECONDS = 30


try:
    from get_only_read_client import GetOnlyReadClient, read_retry_session
except ModuleNotFoundError:
    from scripts.get_only_read_client import GetOnlyReadClient, read_retry_session


def _read_retry_session() -> requests.Session:
    return read_retry_session(retry_total=2)


def _env_enabled(name: str, default: bool = True) -> bool:
    return os.getenv(name, "true" if default else "false").lower() == "true"


class ApiClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.session = _read_retry_session()
        self.session.auth = (os.environ["USERNAME"], os.environ["PASSWORD"])

    def request(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        response = self.session.request(method, f"{self.base_url}{path}", json=payload, timeout=30)
        if response.status_code >= 400:
            raise RuntimeError(f"{method} {path} failed ({response.status_code}): {response.text[:500]}")
        return response.json() if response.content else {}

    def status(self) -> Any:
        return self.request("GET", "/bot-orchestration/status")

    def stop_bot(self, bot_name: str) -> Any:
        return self.request("POST", "/bot-orchestration/stop-bot", {
            "bot_name": bot_name,
            "skip_order_cancellation": False,
            "async_backend": False,
        })

    def active_containers(self, name_filter: str) -> Any:
        response = self.session.get(
            f"{self.base_url}/docker/active-containers",
            params={"name_filter": name_filter},
            timeout=30,
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f"GET /docker/active-containers failed ({response.status_code}): "
                f"{response.text[:500]}"
            )
        return response.json() if response.content else []

    def stop_container(self, container_name: str) -> Any:
        encoded = quote(container_name, safe="")
        return self.request("POST", f"/docker/stop-container/{encoded}")

    def active_orders(self, pair: str) -> Any:
        return self.request("POST", "/trading/orders/active", {
            "limit": 1000,
            "account_names": [ACCOUNT_NAME],
            "connector_names": [CONNECTOR],
            "trading_pairs": [pair],
        })

    def cancel_order(self, client_order_id: str) -> Any:
        encoded = quote(client_order_id, safe="")
        return self.request(
            "POST",
            f"/trading/{ACCOUNT_NAME}/{CONNECTOR}/orders/{encoded}/cancel",
        )

    def market_order(self, pair: str, side: str, amount: Decimal) -> Any:
        return self.request("POST", "/trading/orders", {
            "account_name": ACCOUNT_NAME,
            "connector_name": CONNECTOR,
            "trading_pair": pair,
            "trade_type": side,
            "amount": str(amount),
            "order_type": "MARKET",
            "position_action": "OPEN",
        })

    def update_controller(
        self, bot_name: str, controller_name: str, profile: Dict[str, Any]
    ) -> Any:
        return self.request(
            "POST",
            f"/controllers/bots/{quote(bot_name, safe='')}/"
            f"{quote(controller_name, safe='')}/config",
            profile,
        )


class Guard(ContinuousRiskControlMixin, DcaReentryMixin):
    def __init__(self):
        self.bots_path = Path(os.getenv("BOTS_PATH", "/workspace/bots"))
        self.v23_weekly_root = (
            self.bots_path / "instances" / "grid-live-fdusd-400" / "data" / "btc_v23" / "weekly"
        )
        self.state_dir = Path(os.getenv("DCA_LIVE_STATE_PATH", "/workspace/state"))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.state_dir / "guard_state.json"
        self.audit_path = self.state_dir / "risk_audit.jsonl"
        self.notification_path = self.state_dir / "telegram_events.jsonl"
        self.runtime_errors = RuntimeErrorChannel(
            event_path=self.notification_path,
            state_path=self.state_dir / "runtime_error_state.json",
            source="dca-live-guard", strategy="dca",
            bot="dca-live-btcusdt-200,dca-live-ethusdt-200",
            pair="BTC-USDT,ETH-USDT",
        )
        self.runtime_log_cursor_path = self.state_dir / "runtime_log_cursor.json"
        try:
            self.runtime_log_cursors = json.loads(
                self.runtime_log_cursor_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError, TypeError):
            self.runtime_log_cursors = {
                spec.bot_name: time.time() for spec in LIVE_PAIRS.values()
            }
        self.telemetry_path = self.state_dir / "dca_macro_telemetry.json"
        self.managed_inventory_path = self.state_dir / "managed_inventory.json"
        self.grid_inventory_state_path = Path(os.getenv(
            "GRID_ACCOUNT_INVENTORY_STATE_PATH", "/workspace/grid/guard_state.json"
        ))
        self.grid_reservations_path = Path(os.getenv(
            "GRID_ACCOUNT_INVENTORY_RESERVATIONS_PATH",
            "/workspace/grid/capital_reservations.json",
        ))
        self.inventory_ledger = UnifiedInventoryLedger(Path(os.getenv(
            "ACCOUNT_INVENTORY_LEDGER_PATH", "/workspace/account-inventory"
        )))
        self.inventory_confirmation_cycles = max(
            3, int(os.getenv("ACCOUNT_INVENTORY_CONFIRMATION_CYCLES", "3"))
        )
        self.inventory_confirmation_seconds = max(
            30, int(os.getenv("ACCOUNT_INVENTORY_CONFIRMATION_SECONDS", "30"))
        )
        self.unattributed_auto_liquidate = _env_enabled(
            "ACCOUNT_INVENTORY_UNATTRIBUTED_AUTO_LIQUIDATE_ENABLED", False
        )
        self.inventory_filter_cache: Dict[str, tuple[float, Decimal, Decimal]] = {}
        self.inventory_ledger.set_bootstrap_caps({
            "BTC": os.getenv(
                "ACCOUNT_INVENTORY_BOOTSTRAP_BTC_CAP",
                "0.001554857672861421803102676728",
            ),
            "ETH": os.getenv(
                "ACCOUNT_INVENTORY_BOOTSTRAP_ETH_CAP",
                "0.00227157909293506300096269939",
            ),
        })
        self.interval = max(2, int(os.getenv("DCA_LIVE_GUARD_INTERVAL", "10")))
        self.binance_reads = GetOnlyReadClient(binance_api_base())
        self.fail_closed_seconds = max(20, int(os.getenv("DCA_LIVE_FAIL_CLOSED_SECONDS", "60")))
        self.v21_gate_path = Path(os.getenv(
            "DCA_V22_GATE_PATH",
            os.getenv("DCA_V21_GATE_PATH", "/workspace/technical/xgboost_risk_gate.json"),
        ))
        self.v22_observation_gate_path = Path(os.getenv(
            "DCA_V22_OBSERVATION_GATE_PATH",
            "/workspace/technical/ethbtc_forced_exit_observation.json",
        ))
        self.macro_state_path = Path(os.getenv(
            "DCA_MACRO_STATE_PATH", "/workspace/macro/state.json"
        ))
        self.macro_max_age_seconds = max(
            10, int(os.getenv("DCA_MACRO_STATE_MAX_AGE_SECONDS", "30"))
        )
        self.v21_max_age_seconds = max(
            30, int(os.getenv("DCA_V22_MAX_AGE_SECONDS", os.getenv("DCA_V21_MAX_AGE_SECONDS", "150")))
        )
        self.mechanisms = {
            "v22_weekly_buy_gate": _env_enabled("DCA_RISK_V22_WEEKLY_GATE_ENABLED"),
            "fomc_gate": _env_enabled("DCA_RISK_FOMC_GATE_ENABLED"),
            "strategy_loss_breaker": _env_enabled("DCA_RISK_STRATEGY_LOSS_BREAKER_ENABLED"),
            "strategy_drawdown_breaker": _env_enabled("DCA_RISK_STRATEGY_DRAWDOWN_BREAKER_ENABLED"),
            "portfolio_loss_breaker": _env_enabled("DCA_RISK_PORTFOLIO_LOSS_BREAKER_ENABLED"),
            "portfolio_drawdown_breaker": _env_enabled("DCA_RISK_PORTFOLIO_DRAWDOWN_BREAKER_ENABLED"),
            "position_protection": _env_enabled("DCA_RISK_POSITION_PROTECTION_ENABLED"),
        }
        self.strategy_drawdown_limit = Decimal(os.getenv(
            "DCA_STRATEGY_DRAWDOWN_LIMIT_PCT", "0.08"
        ))
        self.portfolio_drawdown_limit = Decimal(os.getenv(
            "DCA_PORTFOLIO_DRAWDOWN_LIMIT_PCT", "0.08"
        ))
        self.auto_reentry_enabled = _env_enabled("DCA_RISK_AUTO_REENTRY_ENABLED", False)
        self.continuous_risk_mode = os.getenv("DCA_CONTINUOUS_RISK_MODE", "off")
        self._continuous_mode()  # Validate configuration before any economic action.
        self.continuous_risk_bootstrap_path = os.getenv("DCA_CONTINUOUS_RISK_BOOTSTRAP_FILE", "")
        self.continuous_risk_bootstrap_sha256 = os.getenv("DCA_CONTINUOUS_RISK_BOOTSTRAP_SHA256", "")
        # Quote capital is advisory for ordinary DCA trading.  It is observed
        # and reported, but it must never participate in the aggregate
        # BUY/SELL permission decision: open BUY orders legitimately move
        # funds from ``free`` to ``locked`` and would otherwise create a
        # cancel/recreate feedback loop.  Transaction-level affordability is
        # still checked before an emergency market re-entry is submitted.
        self.quote_budget_buffer_pct = Decimal(os.getenv(
            "DCA_QUOTE_BUDGET_BUFFER_PCT", "0.002"
        ))
        self.quote_balance_cache_seconds = max(
            10, int(os.getenv("DCA_QUOTE_BALANCE_CACHE_SECONDS", "30"))
        )
        if not Decimal("0") < self.strategy_drawdown_limit < Decimal("1"):
            raise ValueError("DCA strategy drawdown limit must be between zero and one")
        if not Decimal("0") < self.portfolio_drawdown_limit < Decimal("1"):
            raise ValueError("DCA portfolio drawdown limit must be between zero and one")
        self.api = ApiClient(os.getenv("HUMMINGBOT_API_URL", "http://hummingbot-api:8000"))
        secret_path = Path(
            os.getenv(
                "DCA_BINANCE_EMERGENCY_CREDENTIALS_FILE",
                "/run/secrets/dca_binance_emergency_credentials",
            )
        )
        self.emergency_exchange = (
            BinanceEmergencyClient.from_secret_file(secret_path)
            if secret_path.exists()
            else None
        )
        self.inventory_account_fingerprint = (
            api_key_fingerprint(self.emergency_exchange.api_key)
            if self.emergency_exchange is not None else "unavailable"
        )
        if self.emergency_exchange is not None:
            self.inventory_ledger.bind_account(self.inventory_account_fingerprint)
        docker_socket = os.getenv("DCA_DOCKER_SOCKET", "/var/run/docker.sock")
        self.emergency_docker = (
            DockerEmergencyClient(docker_socket)
            if Path(docker_socket).exists()
            else None
        )
        fee_policy = None
        if os.getenv("DCA_LIVE_TRADING_ENABLED", "false").lower() == "true":
            if self.emergency_exchange is None or self.emergency_docker is None:
                raise RuntimeError(
                    "armed DCA Guard requires independent Binance credentials "
                    "and the Docker emergency socket"
                )
            fee_policy = self.emergency_exchange.verify_ready(list(LIVE_PAIRS))
            for spec in LIVE_PAIRS.values():
                self.emergency_docker.matching_containers(spec.bot_name)
        self.state = self._load_state()
        if fee_policy is not None:
            self.state["fee_policy"] = fee_policy
        self.state["emergency_ready"] = bool(
            self.emergency_exchange is not None and self.emergency_docker is not None
        )
        if self.state["emergency_ready"] and self.inventory_ledger.status_path.exists():
            try:
                inventory_status = self._read_json(self.inventory_ledger.status_path)
                managed = self._read_json(self.managed_inventory_path)
                self.state["ownership_preflight"] = self._ownership_preflight_from_status(
                    inventory_status, managed,
                )
            except Exception as exc:
                self.state["ownership_preflight"] = {
                    pair: {
                        "covered": False,
                        "source": "unified_account_inventory_v3",
                        "reason": f"inventory_status_unavailable:{type(exc).__name__}",
                    }
                    for pair in LIVE_PAIRS
                }
        self._migrate_incomplete_latched_inventory()
        self._save()

    def _load_state(self) -> Dict[str, Any]:
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        else:
            state = {"version": 2, "armed": True, "bots": {}, "last_success_at": 0,
                     "created_at": time.time()}
        legacy = state.get("roc_buy_guard")
        if legacy is not None:
            state["roc_buy_guard"] = {
                "retired": True,
                "retired_reason": "replaced_by_ethbtc_forced_exit_v22",
                "previous_active": bool(legacy.get("active", False)),
            }
        state["version"] = 2
        state["mechanisms"] = dict(self.mechanisms)
        state["mechanism_parameters"] = {
            "v22_weekly_buy_gate": {
                "update_cycle": "weekly", "contract_max_age_seconds": self.v21_max_age_seconds,
                "scope": "ordinary_buy_only", "threshold_source": "fold_local_signed_model",
            },
            "fomc_gate": {
                "contract_max_age_seconds": self.macro_max_age_seconds,
                "scope": "configured_direction",
            },
            "strategy_loss_breaker": {
                "loss_limit_quote": str(SINGLE_BOT_LOSS_LIMIT), "quote_asset": "USDT",
                "cooldown_seconds": STRATEGY_COOLDOWN_SECONDS,
            },
            "strategy_drawdown_breaker": {
                "drawdown_limit_pct": str(self.strategy_drawdown_limit),
                "cooldown_seconds": STRATEGY_COOLDOWN_SECONDS,
            },
            "portfolio_loss_breaker": {
                "loss_limit_quote": str(COMBINED_LOSS_LIMIT), "quote_asset": "USDT",
                "cooldown_seconds": PORTFOLIO_COOLDOWN_SECONDS,
            },
            "portfolio_drawdown_breaker": {
                "drawdown_limit_pct": str(self.portfolio_drawdown_limit),
                "cooldown_seconds": PORTFOLIO_COOLDOWN_SECONDS,
            },
            "position_protection": {
                "stop_loss_pct": "0.05", "cooldown_seconds": POSITION_COOLDOWN_SECONDS,
                "healthy_cycles_before_reentry": REQUIRED_HEALTHY_CYCLES,
            },
            "capital_budget_gate": {
                "mode": "alert_only", "strategy_budget_quote": str(STRATEGY_BUDGET_QUOTE),
                "quote_asset": "USDT",
            },
            "infrastructure_integrity_breaker": {
                "fail_closed_seconds": self.fail_closed_seconds,
                "auto_recovery": False,
            },
        }
        for bot in state.get("bots", {}).values():
            bot["recovery"] = normalize_state(bot.get("recovery"))
        return state

    def _save(self) -> None:
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(self.state_path)

    def _record_read_retry_events(self) -> None:
        client = getattr(self, "binance_reads", None)
        if client is None:
            return
        telemetry = self.state.setdefault("read_retry_telemetry", {})
        for retry in client.consume_read_retry_events():
            row = telemetry.setdefault("binance_public", {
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
                "guard_read:binance_public",
                retry.get("reason", "transient GET retry"),
                occurrences=int(retry.get("attempts", 1)),
                duration_seconds=duration,
            )

    @staticmethod
    def _read_json(path: Path) -> Dict[str, Any]:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise RuntimeError(f"inventory evidence is not an object: {path}")
        return value

    @staticmethod
    def _ownership_preflight_from_status(
        status: Dict[str, Any], managed_inventory: Dict[str, Any],
        *, observed_at: float | None = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Build approval coverage from current ownership, not startup inventory.

        ``latest.net_base`` already contains all Guard emergency adjustments.
        The immutable managed inventory remains an auditable cycle baseline, but
        it is not the amount that must still be present after confirmed exits.
        """
        now = time.time() if observed_at is None else observed_at
        generated_at = float(status.get("generated_at") or 0)
        fresh = generated_at > 0 and now - generated_at < 30
        contract_healthy = bool(
            fresh
            and status.get("schema") == "account-inventory-status-v3"
            and status.get("sources_healthy") is True
            and bool(status.get("account_fingerprint"))
            and bool(status.get("evidence_sha256"))
        )
        result: Dict[str, Dict[str, Any]] = {}
        for pair, spec in LIVE_PAIRS.items():
            row = status.get("assets", {}).get(spec.base_asset, {})
            owner_key = f"dca:{spec.bot_name}"
            owned = Decimal(str(row.get("owners", {}).get(owner_key, "0")))
            total = Decimal(str(row.get("exchange", {}).get("total", "0")))
            deficit = Decimal(str(row.get("ownership_deficit", "0")))
            target = Decimal(str(
                managed_inventory.get("pairs", {}).get(pair, {}).get("managed_base", "0")
            ))
            covered = bool(
                contract_healthy and deficit <= 0 and owned >= 0 and owned <= total
            )
            result[pair] = {
                "managed_base": str(owned),
                "managed_base_target": str(target),
                "owned_base": str(owned),
                "account_total_base": str(total),
                "ownership_deficit": str(deficit),
                "covered": covered,
                "source": "unified_account_inventory_v3",
                "evidence_sha256": status.get("evidence_sha256"),
                "generated_at": generated_at,
                "age_seconds": max(0.0, now - generated_at) if generated_at else None,
                "reason": "current_strategy_ownership_covered" if covered else (
                    "inventory_contract_untrusted_or_stale" if not contract_healthy
                    else "current_strategy_ownership_exceeds_account_balance"
                ),
            }
        return result

    def _migrate_incomplete_latched_inventory(self) -> None:
        """Do not keep claiming an integrity exit completed when startup stock remains.

        The migration intentionally does not submit an order.  Existing latches
        are marked for manual exit because this rollout was approved to clear
        only unattributed inventory.
        """
        if not self.managed_inventory_path.exists():
            return
        managed = self._read_json(self.managed_inventory_path)
        for pair, spec in LIVE_PAIRS.items():
            bot = self.state.get("bots", {}).get(spec.bot_name)
            if not isinstance(bot, dict):
                continue
            recovery = normalize_state(bot.get("recovery"))
            flatten = bot.get("flatten_response", {})
            if not (
                recovery.get("phase") == LATCHED
                and bot.get("action_complete") is True
                and isinstance(flatten, dict)
                and flatten.get("status") == "not_required"
                and recovery.get("exit_completed_at") is None
            ):
                continue
            target = Decimal(str(
                bot.get("managed_base_target")
                or managed.get("pairs", {}).get(pair, {}).get("managed_base", "0")
            ))
            remaining = max(
                target + Decimal(str(bot.get("latest", {}).get("net_base", "0"))),
                Decimal("0"),
            )
            if remaining <= 0:
                continue
            recovery["remaining_base"] = {pair: str(remaining)}
            recovery["exit_completed_at"] = None
            bot.update({
                "action_complete": False,
                "manual_exit_required": True,
                "exit_status": "pending_manual_existing_dca_inventory",
                "recovery": recovery,
            })

    def _inventory_evidence(self) -> tuple[dict[str, dict[str, Decimal]], str, bool]:
        reservations = self._read_json(self.grid_reservations_path)
        grid_state = self._read_json(self.grid_inventory_state_path)
        managed = self._read_json(self.managed_inventory_path)
        grid_database = self._database("grid-live-fdusd-400")
        grid_runtime_path = (
            grid_database.parent / "live_grid_runtime_state.json"
            if grid_database is not None else None
        )
        grid_runtime = (
            self._read_json(grid_runtime_path)
            if grid_runtime_path is not None and grid_runtime_path.exists()
            else {}
        )
        runtime_ledgers = grid_runtime.get("ledgers", {})
        runtime_healthy = bool(
            int(grid_runtime.get("schema_version", 0)) >= 12
            and set(runtime_ledgers) == {"BTC-FDUSD", "ETH-FDUSD"}
        )
        running = {}
        running_observed_at = {}
        for name in ("grid-live-fdusd-400", *[spec.bot_name for spec in LIVE_PAIRS.values()]):
            running[name] = bool(
                self.emergency_docker and self.emergency_docker.matching_containers(name)
            )
            running_observed_at[name] = time.time()
        grid_view = grid_runtime
        accounting_receipt = {"status": "unchanged"}
        if flatten_candidates(grid_runtime):
            stopped = self.emergency_docker is not None and not running["grid-live-fdusd-400"]
            grid_view, accounting_receipt = read_grid_accounting_view(
                grid_runtime, grid_database, stopped=stopped, runtime_path=grid_runtime_path,
            )
            accounting_receipt["stopped_observed_at"] = running_observed_at["grid-live-fdusd-400"]
            runtime_healthy = runtime_healthy and accounting_receipt["status"] != "unverifiable"
        ownership = ownership_from_documents(
            reservations=reservations, grid_state=grid_state,
            managed_inventory=managed, dca_state=self.state,
            grid_runtime=grid_view,
        )
        now = time.time()
        grid_latest = next(iter(grid_state.get("bots", {}).values()), {}).get("latest", {})
        timestamps = [float(grid_latest.get("observed_at") or 0)]
        timestamps.extend(
            float(self.state.get("bots", {}).get(spec.bot_name, {}).get("latest", {}).get("observed_at") or 0)
            for spec in LIVE_PAIRS.values()
        )
        # A stopped bot has immutable trade evidence; a running bot requires a
        # fresh monitor snapshot before an account-wide reconciliation is safe.
        sources_healthy = all(
            (not running[name]) or (timestamps[index] > 0 and now - timestamps[index] < 30)
            for index, name in enumerate(running)
        )
        sources_healthy = sources_healthy and runtime_healthy
        evidence = {
            "ownership": {
                asset: {key: str(value) for key, value in owners.items()}
                for asset, owners in ownership.items()
            },
            "grid_runtime": {
                "healthy": runtime_healthy,
                "schema_version": grid_runtime.get("schema_version"),
                "updated_at": grid_runtime.get("updated_at"),
                "sha256": canonical_sha256(grid_runtime) if grid_runtime else None,
                "view_sha256": canonical_sha256(grid_view) if grid_view else None,
                "flatten_fill_reconciliation": accounting_receipt,
            },
            "reservations_generated_at": reservations.get("generated_at"),
            "managed_source_sha256": managed.get("source_preflight_sha256"),
            "grid_database_event_at": grid_latest.get("database_event_at"),
            "dca_database_event_at": {
                spec.bot_name: self.state.get("bots", {}).get(spec.bot_name, {}).get(
                    "latest", {}
                ).get("database_event_at")
                for spec in LIVE_PAIRS.values()
            },
            "running": running,
        }
        return ownership, canonical_sha256(evidence), sources_healthy

    def _inventory_runtime_status(
        self, order_counts: Dict[str, int],
    ) -> Dict[str, Any]:
        grid_state = self._read_json(self.grid_inventory_state_path)
        grid_bot = next(iter(grid_state.get("bots", {}).values()), {})
        grid_recovery = grid_bot.get("recovery") or {}
        grid_phase = str(
            grid_recovery.get("phase")
            or ("TRIPPED" if grid_bot.get("tripped") else "ACTIVE")
        )
        robots: Dict[str, Dict[str, Any]] = {
            "grid-live-fdusd-400": {
                "phase": grid_phase,
                "running": bool(
                    self.emergency_docker
                    and self.emergency_docker.matching_containers("grid-live-fdusd-400")
                ),
            },
        }
        for spec in LIVE_PAIRS.values():
            bot = self.state.get("bots", {}).get(spec.bot_name, {})
            recovery = bot.get("recovery") or {}
            phase = str(recovery.get("phase") or "ACTIVE")
            robots[spec.bot_name] = {
                "phase": phase,
                "running": bool(
                    self.emergency_docker
                    and self.emergency_docker.matching_containers(spec.bot_name)
                ),
            }
        trading_normal = all(
            row["running"] and row["phase"] == "ACTIVE" for row in robots.values()
        )
        return {
            "robots": robots,
            "active_order_count": sum(int(value) for value in order_counts.values()),
            "open_order_counts": dict(order_counts),
            "trading_normal": trading_normal,
        }

    def _inventory_market_diagnostics(
        self, asset: str, row: Dict[str, Any],
    ) -> Dict[str, Any]:
        pair = f"{asset}-USDT"
        now = time.time()
        cache = getattr(self, "inventory_filter_cache", {})
        cached = cache.get(pair)
        if cached is None or now - cached[0] >= 300:
            step, minimum_notional = self._lot_filter(pair)
            cache[pair] = (now, step, minimum_notional)
            self.inventory_filter_cache = cache
            filter_fetched_at = now
        else:
            filter_fetched_at, step, minimum_notional = cached
        bot_name = f"dca-live-{asset.lower()}usdt-200"
        latest_mark = self.state.get("bots", {}).get(bot_name, {}).get(
            "latest", {}
        ).get("mark_price")
        mark = Decimal(str(latest_mark)) if latest_mark is not None else self._price(pair)
        unattributed = Decimal(str(row["unattributed"]))
        free = Decimal(str(row.get("exchange", {}).get("free", "0")))
        intended = min(unattributed, free)
        bootstrap_cap = self.inventory_ledger.bootstrap_cap(asset)
        if bootstrap_cap is not None:
            intended = min(intended, bootstrap_cap)
        amount = (intended / step).to_integral_value(rounding=ROUND_DOWN) * step
        estimated_notional = amount * mark
        if amount <= 0:
            dust_reason = "rounded_quantity_zero"
        elif estimated_notional < minimum_notional:
            dust_reason = "below_minimum_notional"
        else:
            dust_reason = ""
        return {
            "tradable_quantity": str(amount),
            "estimated_notional": str(estimated_notional),
            "minimum_notional": str(minimum_notional),
            "mark_price": str(mark),
            "step_size": str(step),
            "filter_fetched_at": filter_fetched_at,
            "price_source": "guard_snapshot" if latest_mark is not None else "binance_ticker",
            "dust_reason": dust_reason,
            "tradable": not dust_reason,
        }

    def _inventory_event(
        self, *, transition: str, asset: str, reason: str,
        severity: str, action: str, correlation_id: str,
        details: Dict[str, Any],
    ) -> None:
        event = build_event(
            source="dca-live-guard", strategy="account", bot="shared-binance-spot",
            pair=f"{asset}-USDT", mechanism="account_inventory",
            transition=transition, reason=reason, severity=severity,
            phase_from="", phase_to=transition, action=action,
            correlation_id=correlation_id, details=details,
        )
        if self.inventory_ledger.stage_event(event["event_id"], transition, event):
            append_event(self.notification_path, event)
            self.inventory_ledger.mark_event_delivered(event["event_id"])
            self.inventory_ledger.mark_episode_notified(asset, transition)

    def _inventory_deficit_diagnostics(
        self, asset: str, row: Dict[str, Any],
    ) -> Dict[str, Any]:
        pair = f"{asset}-USDT"
        bot_name = f"dca-live-{asset.lower()}usdt-200"
        latest_mark = self.state.get("bots", {}).get(bot_name, {}).get(
            "latest", {}
        ).get("mark_price")
        mark = Decimal(str(latest_mark)) if latest_mark is not None else self._price(pair)
        deficit = Decimal(str(row.get("ownership_deficit", "0")))
        return {
            "deficit_quantity": str(deficit),
            "deficit_estimated_notional": str(deficit * mark),
            "mark_price": str(mark),
            "price_source": "guard_snapshot" if latest_mark is not None else "binance_ticker",
        }

    @staticmethod
    def _confirmed_deficit_alert(row: Dict[str, Any]) -> bool:
        confirmation = row.get("deficit_confirmation", {})
        return bool(
            Decimal(str(row.get("ownership_deficit", "0"))) > 0
            and confirmation.get("confirmed") is True
            and confirmation.get("notified") is not True
        )

    def _flush_inventory_events(self) -> int:
        delivered = 0
        for row in self.inventory_ledger.pending_events():
            append_event(self.notification_path, row["payload"])
            self.inventory_ledger.mark_event_delivered(row["event_id"])
            delivered += 1
        return delivered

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
            # Compatibility for unit-test fakes. Production clients always
            # accept the deterministic client id.
            return self.emergency_exchange.market_order(pair, side, amount)
        except Exception:
            if hasattr(self.emergency_exchange, "order_by_client_id"):
                existing = self.emergency_exchange.order_by_client_id(pair, client_order_id)
                if isinstance(existing, dict) and existing.get("status") == "FILLED":
                    return existing
            raise

    def _liquidate_unattributed(self, asset: str, row: Dict[str, Any], evidence: str) -> None:
        pair = f"{asset}-USDT"
        holder = f"dca-live-guard:unattributed:{asset}"
        with self.inventory_ledger.lease(asset, holder, ttl_seconds=45):
            balances = self.emergency_exchange.account_balances()
            actual_free = balances.get(asset, {}).get("free", Decimal("0"))
            owned = Decimal(str(row["owned_total"]))
            self.inventory_ledger.assert_exit_allowed(
                asset=asset,
                exchange_total=balances.get(asset, {}).get("total", Decimal("0")),
            )
            live_unattributed = max(
                balances.get(asset, {}).get("total", Decimal("0")) - owned,
                Decimal("0"),
            )
            quantity = min(live_unattributed, actual_free)
            bootstrap_cap = self.inventory_ledger.bootstrap_cap(asset)
            if bootstrap_cap is not None:
                quantity = min(quantity, bootstrap_cap)
            step, minimum_notional = self._lot_filter(pair)
            mark = self._price(pair)
            intended = live_unattributed
            if bootstrap_cap is not None:
                intended = min(intended, bootstrap_cap)
            if actual_free + step < intended and intended * mark >= minimum_notional:
                raise RuntimeError(
                    f"unattributed {asset} is locked or unavailable: "
                    f"intended={intended};free={actual_free}"
                )
            amount = (quantity / step).to_integral_value(rounding=ROUND_DOWN) * step
            if amount <= 0 or amount * mark < minimum_notional:
                dust_quantity = max(quantity, Decimal("0"))
                job_id, client_order_id = liquidation_identity(
                    asset, "unattributed_dust", dust_quantity, evidence
                )
                job = self.inventory_ledger.start_job(
                    job_id=job_id, asset=asset, scope="unattributed_dust",
                    pair=pair, requested_quantity=dust_quantity,
                    client_order_id=client_order_id,
                )
                self.inventory_ledger.finish_job(
                    job_id, status="DUST", error=(
                        f"rounded_quantity={amount};notional={amount * mark};"
                        f"minimum_notional={minimum_notional}"
                    ),
                    consume_bootstrap_asset=asset if bootstrap_cap is not None else "",
                )
                self.inventory_ledger.set_episode_phase(asset, "DUST")
                # Expected exchange dust is durable audit evidence, not an
                # operator alert. A fill/ownership snapshot race commonly
                # settles here after the next monitor cycle.
                last_transition = str(row.get("last_notified_transition") or "")
                first_classification = bool(
                    str(job.get("status") or "") != "DUST"
                    and last_transition != "INVENTORY_DUST_CLASSIFIED"
                )
                if first_classification:
                    self._audit(
                        "inventory_dust_classified",
                        asset=asset, pair=pair, job_id=job_id,
                        quantity=str(dust_quantity), rounded_quantity=str(amount),
                        notional=str(amount * mark),
                        minimum_notional=str(minimum_notional),
                        dust_reason=(
                            "rounded_quantity_zero" if amount <= 0
                            else "below_minimum_notional"
                        ),
                    )
                self.inventory_ledger.mark_episode_notified(
                    asset, "INVENTORY_DUST_CLASSIFIED",
                )
                return
            related_pairs = (f"{asset}-USDT", f"{asset}-FDUSD")
            for related in related_pairs:
                orders = self.emergency_exchange.open_orders(related)
                if orders:
                    if self.inventory_ledger.has_registered_pair(related):
                        raise RuntimeError(f"shared {related} orders prevent unattributed cleanup; no cross-strategy cancellation")
                    self.emergency_exchange.cancel_all_orders(related)
                    return
            job_id, client_order_id = liquidation_identity(
                asset, "unattributed", amount, evidence
            )
            job = self.inventory_ledger.start_job(
                job_id=job_id, asset=asset, scope="unattributed", pair=pair,
                requested_quantity=amount, client_order_id=client_order_id,
            )
            if job.get("status") == "COMPLETED":
                if not self.inventory_ledger.completed_job_verified(job):
                    raise RuntimeError(
                        f"completed inventory job {job_id} lacks mandatory verification"
                    )
                return
            self.inventory_ledger.set_episode_phase(asset, "LIQUIDATING")
            self._audit(
                "inventory_liquidation_started",
                asset=asset, pair=pair, job_id=job_id,
                quantity=str(amount), client_order_id=client_order_id,
            )
            try:
                before_total = balances.get(asset, {}).get("total", Decimal("0"))
                response = execute_market_liquidation(
                    exchange=self.emergency_exchange,
                    ledger=self.inventory_ledger, job_id=job_id, pair=pair,
                    side="SELL", target_quantity=amount,
                    client_order_id=client_order_id, step_size=step,
                    minimum_notional=minimum_notional, mark_price=mark,
                    lease_asset=asset, lease_holder=holder,
                )
                verification = verify_market_liquidation(
                    exchange=self.emergency_exchange, pair=pair,
                    response=response, requested_quantity=amount,
                    before_total=before_total, step_size=step,
                    minimum_notional=minimum_notional, mark_price=mark,
                    ledger=self.inventory_ledger, lease_asset=asset,
                    lease_holder=holder,
                )
                metrics = self._emergency_fill_metrics(pair, "SELL", response)
                self.inventory_ledger.finish_job(
                    job_id, status="COMPLETED",
                    exchange_order_id=str(response.get("orderId", "")),
                    executed_quantity=response.get("executedQty", "0"),
                    quote_quantity=response.get("cummulativeQuoteQty", "0"),
                    fee_quote=metrics.get("fee_quote", "0"),
                    fee_details=metrics.get("fee_details", []),
                    verification=verification,
                    consume_bootstrap_asset=asset if bootstrap_cap is not None else "",
                )
            except Exception as exc:
                self.inventory_ledger.finish_job(
                    job_id, status="FAILED", error=repr(exc)
                )
                self.inventory_ledger.set_episode_phase(asset, "CONFIRMED")
                self._inventory_event(
                    transition="INVENTORY_LIQUIDATION_FAILED", asset=asset,
                    reason=repr(exc), severity="critical",
                    action="fail_closed_retry", correlation_id=job_id,
                    details={"quantity": str(amount)},
                )
                raise
            self._audit(
                "inventory_liquidation_completed",
                asset=asset, pair=pair, job_id=job_id,
                quantity=response.get("executedQty", "0"),
                quote_quantity=response.get("cummulativeQuoteQty", "0"),
                fee_quote=metrics.get("fee_quote", "0"),
                fee_details=metrics.get("fee_details", []),
                order_id=response.get("orderId", ""),
                verification=verification,
            )

    @staticmethod
    def _confirmed_unattributed_alert(row: Dict[str, Any]) -> bool:
        """Alert only after the persisted 3-cycle/30-second confirmation."""
        return bool(
            Decimal(str(row.get("unattributed", "0"))) > 0
            and str(row.get("inventory_phase") or "CLEAR") == "CONFIRMED"
            and row.get("confirmation", {}).get("confirmed") is True
        )

    def _reconcile_account_inventory(self, *, risk_actions_enabled: bool) -> dict[str, Any]:
        if self.emergency_exchange is None:
            raise RuntimeError("shared inventory reconciliation requires emergency exchange")
        self._flush_inventory_events()
        ownership, evidence, sources_healthy = self._inventory_evidence()
        pairs = ("BTC-USDT", "ETH-USDT", "BTC-FDUSD", "ETH-FDUSD")
        order_counts = {
            pair: len(self.emergency_exchange.open_orders(pair)) for pair in pairs
        }
        balances = self.emergency_exchange.account_balances()
        # Optional presentation telemetry; no extra query and no risk-state writes.
        try:
            try:
                from simple_audit import balance_snapshot
            except ModuleNotFoundError:
                from live_guard.simple_audit import balance_snapshot
            self.state["simple_audit_balance"] = balance_snapshot(
                balances, self.inventory_account_fingerprint, time.time(),
            )
        except Exception:
            LOG.warning("Simple audit balance snapshot unavailable")
        self.state["quote_balance_source"] = {
            "free_quote": str(balances.get("USDT", {}).get("free", Decimal("0"))),
            "observed_at": time.time(), "source": "account_reconciliation",
        }
        status = self.inventory_ledger.reconcile(
            account_fingerprint=self.inventory_account_fingerprint,
            balances=balances, ownership=ownership,
            evidence_sha256=evidence, open_order_counts=order_counts,
            sources_healthy=sources_healthy,
            confirmation_cycles=self.inventory_confirmation_cycles,
            confirmation_seconds=self.inventory_confirmation_seconds,
        )
        runtime = self._inventory_runtime_status(order_counts)
        status["runtime"] = runtime
        managed = self._read_json(self.managed_inventory_path)
        ownership_preflight = self._ownership_preflight_from_status(
            status, managed,
        )
        self.state["ownership_preflight"] = ownership_preflight
        ownership_ready = bool(ownership_preflight) and all(
            bool(row.get("covered")) for row in ownership_preflight.values()
        )
        self.state["ownership_preflight_checked_at"] = time.time()
        self.state["ownership_preflight_healthy_cycles"] = (
            int(self.state.get("ownership_preflight_healthy_cycles", 0)) + 1
            if ownership_ready else 0
        )
        self.state["account_inventory"] = {
            "healthy": status["healthy"], "evidence_sha256": evidence,
            "status_path": str(self.inventory_ledger.status_path),
            "registered_owner_protocol": status.get("registered_owner_protocol"),
            "registered_owners": status.get("registered_owners", {}),
        }
        for asset, row in status["assets"].items():
            row["runtime"] = runtime
            deficit = Decimal(row["ownership_deficit"])
            unattributed = Decimal(row["unattributed"])
            if deficit > 0:
                try:
                    row.update(self._inventory_deficit_diagnostics(asset, row))
                except Exception as exc:
                    row.update({
                        "deficit_quantity": str(deficit),
                        "deficit_estimated_notional": "",
                        "market_data_error": f"{type(exc).__name__}: {exc}",
                    })
                confirmation = row.get("deficit_confirmation", {})
                # Reconciliation is unhealthy immediately; only notification waits.
                if self._confirmed_deficit_alert(row):
                    episode_id = f"deficit:{asset}:{confirmation.get('first_seen', '')}"
                    self._inventory_event(
                        transition="INVENTORY_OWNERSHIP_DEFICIT", asset=asset,
                        reason="confirmed_strategy_ownership_exceeds_exchange_balance",
                        severity="critical", action="fail_closed_no_liquidation",
                        correlation_id=episode_id, details=row,
                    )
                    self.inventory_ledger.mark_deficit_notified(asset)
                continue
            try:
                market = self._inventory_market_diagnostics(asset, row)
                market["market_data_healthy"] = True
            except Exception as exc:
                market = {
                    "tradable_quantity": "0", "estimated_notional": "0",
                    "minimum_notional": "0", "dust_reason": "",
                    "tradable": False, "market_data_healthy": False,
                    "market_data_error": f"{type(exc).__name__}: {exc}",
                }
            row.update(market)
            if row["inventory_phase"] == "DUST":
                transitional_robot = any(
                    str(value.get("phase") or "ACTIVE") in {EXITING, REENTRY}
                    for value in runtime.get("robots", {}).values()
                )
                recheck_eligible = bool(
                    status.get("sources_healthy")
                    and Decimal(row["ownership_deficit"]) == 0
                    and market.get("market_data_healthy")
                    and market.get("tradable")
                    and not transitional_robot
                )
                recheck_evidence = canonical_sha256({
                    "episode_id": row.get("episode_id"),
                    "stability_sha256": row.get("stability_sha256"),
                    "tradable_quantity": market.get("tradable_quantity"),
                    "minimum_notional": market.get("minimum_notional"),
                    "step_size": market.get("step_size"),
                })
                recheck = self.inventory_ledger.observe_dust_recheck(
                    asset, episode_id=str(row.get("episode_id") or ""),
                    evidence_sha256=recheck_evidence,
                    tradable_quantity=Decimal(str(market.get("tradable_quantity") or "0")),
                    eligible=recheck_eligible,
                    confirmation_cycles=self.inventory_confirmation_cycles,
                    confirmation_seconds=self.inventory_confirmation_seconds,
                )
                row["dust_recheck"] = recheck
                if recheck.get("confirmed"):
                    new_episode = self.inventory_ledger.reopen_dust_episode(
                        asset,
                        expected_episode_id=str(row.get("episode_id") or ""),
                        evidence_sha256=str(row.get("stability_sha256") or ""),
                        quantity=unattributed,
                    )
                    row.update({
                        "episode_id": new_episode,
                        "inventory_phase": "DETECTED",
                        "last_notified_transition": "",
                        "confirmation_eligible": True,
                        "confirmation_block_reason": "dust_became_tradable_reconfirm",
                        "confirmation": {
                            "cycles": 0, "first_seen": status["generated_at"],
                            "last_seen": status["generated_at"], "confirmed": False,
                        },
                        "dust_recheck": {
                            "active": False, "cycles": 0, "confirmed": False,
                        },
                    })
                else:
                    row["confirmation_eligible"] = False
                    row["confirmation_block_reason"] = (
                        "dust_tradable_recheck_pending"
                        if recheck_eligible else "already_classified_dust"
                    )
            phase = str(row.get("inventory_phase") or "CLEAR")
            episode_id = str(row.get("episode_id") or "")
            confirmed_unattributed = self._confirmed_unattributed_alert(row)
            already_notified = str(row.get("last_notified_transition") or "") in {
                "INVENTORY_UNATTRIBUTED_CONFIRMED", "INVENTORY_DUST_CLASSIFIED",
            }
            if confirmed_unattributed and not already_notified:
                self._audit(
                    "inventory_unattributed_confirmed",
                    asset=asset, episode_id=episode_id,
                    unattributed=str(unattributed), details=row,
                )
                self.inventory_ledger.mark_episode_notified(
                    asset, "INVENTORY_UNATTRIBUTED_CONFIRMED",
                )
                row["last_notified_transition"] = "INVENTORY_UNATTRIBUTED_CONFIRMED"
            if (
                risk_actions_enabled and self.unattributed_auto_liquidate
                and confirmed_unattributed
                and market.get("market_data_healthy")
            ):
                self._liquidate_unattributed(asset, row, episode_id)
            elif confirmed_unattributed and not (
                risk_actions_enabled and self.unattributed_auto_liquidate
            ):
                self._inventory_event(
                    transition="INVENTORY_UNATTRIBUTED_DETECTED", asset=asset,
                    reason="confirmed_unattributed_inventory_has_no_auto_handler",
                    severity="warning", action="manual_review_required",
                    correlation_id=episode_id, details=row,
                )
        self.inventory_ledger.write_status(status)
        return status

    def _audit(self, event: str, **details: Any) -> None:
        record = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, **details}
        audit_path = getattr(self, "audit_path", None)
        if audit_path is not None:
            with audit_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        log = LOG.info if event == "inventory_dust_classified" else LOG.warning
        log("%s %s", event, json.dumps(details, ensure_ascii=False, default=str))
        try:
            self._emit_notification(event, details)
        except (OSError, ValueError) as exc:
            LOG.warning("DCA notification failed after %s: %s", event, type(exc).__name__)

    def _emit_notification(self, audit_event: str, details: Dict[str, Any]) -> None:
        path = getattr(self, "notification_path", None)
        if path is None:
            return
        if audit_event == "capital_budget_gate_transition":
            ready = bool(details.get("buy_enabled"))
            append_event(path, build_event(
                source="dca-live-guard", strategy="dca",
                bot=",".join(spec.bot_name for spec in LIVE_PAIRS.values()),
                pair=",".join(LIVE_PAIRS),
                mechanism="capital_budget_gate",
                transition="RECOVERED" if ready else "TRIGGERED",
                reason=str(details.get("reason") or audit_event),
                severity="info" if ready else "warning",
                phase_from="ALERT_ONLY" if ready else "OK",
                phase_to="OK" if ready else "ALERT_ONLY",
                action=str(details.get("action") or
                           "capital_alert_only_no_trade_block"),
                trigger_value=details.get("free_quote"),
                threshold=details.get("required_quote"),
                correlation_id=(
                    f"capital-budget-alert-only:{ready}:"
                    f"{details.get('reason')}"
                ),
                details={
                    "free_quote": details.get("free_quote"),
                    "required_quote": details.get("required_quote"),
                    "enforcement_mode": "alert_only",
                    "trading_permissions_changed": False,
                },
            ))
            return
        if audit_event in {"fomc_gate_transition", "v22_gate_transition"}:
            mechanism = "fomc_gate" if audit_event.startswith("fomc") else "v22_weekly_buy_gate"
            blocked = not bool(details.get("buy_enabled")) or (
                mechanism == "fomc_gate" and not bool(details.get("sell_enabled"))
            )
            transition = "TRIGGERED" if blocked else "RECOVERED"
            if mechanism == "v22_weekly_buy_gate":
                phase_from = "RISK_ON" if blocked else "RISK_OFF"
                phase_to = "RISK_OFF" if blocked else "RISK_ON"
            else:
                phase_from = "ACTIVE" if blocked else "RESTRICTED"
                phase_to = "RESTRICTED" if blocked else "ACTIVE"
            append_event(path, build_event(
                source="dca-live-guard", strategy="dca",
                bot=str(details.get("bot", "")), pair=str(details.get("pair", "")),
                mechanism=mechanism, transition=transition,
                reason=str(details.get("reason") or audit_event),
                severity="warning" if blocked else "info",
                phase_from=phase_from, phase_to=phase_to,
                action=("aggregate_gate_blocks_orders" if blocked
                        else "await_remaining_gates"),
                trigger_value=details.get("probability"),
                release_sha256=str(details.get("release_sha256", "")),
                model_sha256=str(details.get("model_sha256", "")),
                correlation_id=str(details.get("correlation_id") or (
                    f"{audit_event}:{details.get('bot')}:{blocked}:{details.get('reason')}"
                )),
                details={
                    "buy_enabled": details.get("buy_enabled"),
                    "sell_enabled": details.get("sell_enabled"),
                    "source_pair": details.get("source_pair"),
                    "effective_buy_enabled": details.get("effective_buy_enabled"),
                    "effective_sell_enabled": details.get("effective_sell_enabled"),
                    "recovery_phase": details.get("recovery_phase"),
                    "execution_applied": details.get("execution_applied"),
                    "controller_update_status": details.get("controller_update_status"),
                    "controller_update_error": details.get("controller_update_error"),
                },
            ))
            return
        mapping = {
            "recoverable_breaker_triggered": (["TRIGGERED", "EXITING"], "warning"),
            "integrity_failure_exit_then_latch": (["TRIGGERED", "EXITING"], "critical"),
            "recoverable_residual_inventory_detected": (["EXITING"], "warning"),
            "recoverable_exit_complete": (["EXIT_COMPLETE"], "info"),
            "recoverable_exit_critical_delay": ("EXIT_DELAY", "critical"),
            "recoverable_exit_progress_stalled": ("EXIT_DELAY", "warning"),
            "recoverable_exit_manual_intervention": ("ACTION_FAILED", "critical"),
            "recoverable_risk_constraint_escalated": ("EXIT_DELAY", "warning"),
            "recoverable_reentry_ready": ("REENTRY", "info"),
            "recoverable_reentry_complete": ("RECOVERED", "info"),
            "recoverable_reentry_leg_filled": ("REENTRY", "info"),
            "recoverable_reentry_wait": ("REENTRY", "warning"),
            "portfolio_reentry_committed": ("RECOVERED", "info"),
            "circuit_breaker_complete": ("LATCHED", "critical"),
            "circuit_breaker_action_failed": ("ACTION_FAILED", "critical"),
        }
        if audit_event not in mapping:
            return
        transitions, severity = mapping[audit_event]
        if isinstance(transitions, str):
            transitions = [transitions]
        recovery = details.get("recovery") if isinstance(details.get("recovery"), dict) else {}
        bot = str(details.get("bot") or ",".join(details.get("bots", [])))
        pair = str(details.get("pair") or "")
        mechanism = str(recovery.get("mechanism") or recovery.get("previous_mechanism") or (
            "infrastructure_integrity_breaker" if "circuit" in audit_event or "integrity" in audit_event
            else details.get("mechanism") or "infrastructure_integrity_breaker"
        ))
        final_phase = str(recovery.get("phase") or "")
        if audit_event == "recoverable_reentry_wait" and final_phase:
            transitions = [final_phase]
        if audit_event == "recoverable_reentry_complete" and final_phase == "REENTRY":
            transitions = ["REENTRY"]
        if audit_event == "recoverable_exit_complete" and final_phase in {"COOLDOWN", "LATCHED"}:
            transitions.append(final_phase)
        reason = str(details.get("reason") or recovery.get("reason") or audit_event)
        contract = getattr(self, "state", {}).get("v22_observation", {})
        correlation = str(recovery.get("triggered_at") or details.get("reason") or audit_event)
        for transition in transitions:
            phase_to = final_phase if transition == "EXIT_COMPLETE" and final_phase else transition
            manual_action = audit_event == "recoverable_exit_manual_intervention" or transition == "LATCHED" or (
                transition == "REENTRY" and not bool(getattr(self, "auto_reentry_enabled", False))
            )
            event = build_event(
                source="dca-live-guard", strategy="dca", bot=bot, pair=pair,
                mechanism=mechanism, transition=transition, reason=reason,
                severity=severity, phase_from="ACTIVE" if transition == "TRIGGERED" else "",
                phase_to=phase_to,
                action=("wait_for_reentry_verification" if audit_event == "recoverable_reentry_wait"
                        else "cancel_orders_and_flatten" if transition in {"TRIGGERED", "EXITING", "LATCHED"}
                        else audit_event),
                trigger_value=recovery.get("trigger_value"),
                release_sha256=str(contract.get("release_sha256", "")),
                model_sha256=str(contract.get("model_sha256", "")),
                requires_manual_action=manual_action,
                correlation_id=correlation,
                details={
                    "cooldown_until": recovery.get("cooldown_until"),
                    "auto_reentry_enabled": getattr(self, "auto_reentry_enabled", None),
                    "healthy_cycles_required": REQUIRED_HEALTHY_CYCLES,
                    "remaining_base": recovery.get("remaining_base"),
                    "ownership_source": recovery.get("ownership_source"),
                    "executor_takeover_stage": recovery.get("executor_takeover_stage"),
                    "exit_verification": recovery.get("exit_verification"),
                    "owned_base": details.get("owned_base"),
                    "tradable_amount": details.get("tradable_amount"),
                    "notional": details.get("notional"),
                    "flatten": details.get("flatten"),
                    "exit_progress": recovery.get("exit_progress"),
                    "recovery_constraints": recovery.get("recovery_constraints"),
                },
            )
            append_event(path, event)

    def _notify(self, message: str) -> None:
        # Telegram delivery is intentionally centralized in dca-live-report.
        # Guards only persist auditable events and must never hold the Hermes or
        # channel bot token.
        LOG.warning("guard notification queued through audit event: %s", message)

    def _scan_runtime_logs(self) -> None:
        if self.emergency_docker is None:
            return
        now = time.time()
        for spec in LIVE_PAIRS.values():
            name = spec.bot_name
            since = float(self.runtime_log_cursors.get(name, now))
            monitor_component = f"runtime_log_monitor:{name}"
            try:
                lines = self.emergency_docker.logs_since(name, since)
            except Exception as exc:
                self.runtime_errors.failure(
                    monitor_component, exc,
                    trading_impact=(
                        "仅该 DCA 机器人日志采集暂时不可用；Guard 主风控循环和交易权限不受影响。"
                    ),
                    severity="warning", action="retry_log_collection_next_cycle",
                )
                continue
            self.runtime_errors.recovered(
                monitor_component,
                trading_status="DCA 机器人日志采集恢复；主风控循环始终未受影响",
            )
            self.runtime_log_cursors[name] = now
            errors = runtime_error_lines(lines)
            component = f"container_log:{name}"
            if errors:
                self.runtime_errors.failure(
                    component, errors[-1],
                    trading_impact=(
                        "交易机器人日志出现错误；是否限制交易仍由现有 DCA 聚合风控门决定。"
                    ),
                    severity="warning",
                    action="inspect_and_continue_existing_executor_safety_logic",
                    details={"matched_log_lines": len(errors)},
                )
            self.runtime_errors.recover_if_quiet(
                component, quiet_seconds=300,
                trading_status="连续5分钟无新的 DCA 机器人日志错误；当前聚合风控状态保持不变",
            )
        temporary = self.runtime_log_cursor_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.runtime_log_cursors, indent=2), encoding="utf-8")
        temporary.replace(self.runtime_log_cursor_path)

    def _database(self, bot_name: str) -> Optional[Path]:
        exact = self.bots_path / "instances" / bot_name / "data" / f"{bot_name}.sqlite"
        if exact.exists():
            return exact
        candidates = sorted(
            (self.bots_path / "instances").glob(f"{bot_name}*/data/*.sqlite"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        return candidates[0] if candidates else None

    def _public_reads(self) -> GetOnlyReadClient:
        client = getattr(self, "binance_reads", None)
        if client is None:
            client = GetOnlyReadClient(binance_api_base())
            self.binance_reads = client
        return client

    def _price(self, pair: str) -> Decimal:
        response = self._public_reads().request(
            "GET", "/api/v3/ticker/price",
            params={"symbol": pair.replace("-", "")},
            timeout=15,
        )
        return Decimal(str(response["price"]))

    def _lot_filter(self, pair: str) -> tuple[Decimal, Decimal]:
        response = self._public_reads().request(
            "GET", "/api/v3/exchangeInfo",
            params={"symbol": pair.replace("-", "")},
            timeout=15,
        )
        filters = {item["filterType"]: item for item in response["symbols"][0]["filters"]}
        # MARKET_LOT_SIZE is authoritative for the forced-exit/re-entry market
        # orders. Some symbols expose a different market step than LOT_SIZE.
        lot = filters.get("MARKET_LOT_SIZE") or filters["LOT_SIZE"]
        if Decimal(str(lot.get("stepSize", "0"))) <= 0:
            lot = filters["LOT_SIZE"]
        notional = filters.get("NOTIONAL") or filters["MIN_NOTIONAL"]
        return Decimal(str(lot["stepSize"])), Decimal(str(notional["minNotional"]))

    @staticmethod
    def _rows(database: Path, pair: str) -> list[tuple[Any, ...]]:
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=10)
        try:
            return connection.execute(
                "SELECT trade_type, price, amount, trade_fee_in_quote, timestamp, trade_fee, symbol "
                "FROM TradeFill WHERE symbol = ? ORDER BY timestamp, rowid",
                (pair,),
            ).fetchall()
        finally:
            connection.close()

    def _snapshot(self, bot_name: str, pair: str) -> Optional[Dict[str, Any]]:
        database = self._database(bot_name)
        if database is None:
            return None
        price = self._price(pair)
        rows = self._rows(database, pair)
        managed_base = self._managed_base_target(pair)
        metrics = trade_pnl_from_rows(
            rows, price, managed_base=managed_base,
            managed_base_cost_quote=side_budget(),
        )
        for adjustment in self.state.get("bots", {}).get(bot_name, {}).get(
            "emergency_adjustments", []
        ):
            metrics["net_base"] += Decimal(str(adjustment["base_delta"]))
            metrics["quote_cashflow"] += Decimal(
                str(adjustment["quote_cashflow"])
            )
            metrics["fees_quote"] += Decimal(str(adjustment.get("fee_quote", 0)))
            metrics["trades"] += Decimal("1")
        ledger = getattr(self, "inventory_ledger", None)
        if ledger:
            # Shared trade facts are the durable accounting input, even while
            # order/balance reconciliation is pending. Never replay a JSON or
            # normal TradeFill entry a second time.
            facts = ledger.economic_fills(f"dca:{bot_name}")
            connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=10)
            try:
                columns = {row[1] for row in connection.execute("PRAGMA table_info(TradeFill)")}
                normal_ids = {str(row[0]) for row in connection.execute(
                    "SELECT exchange_trade_id FROM TradeFill WHERE symbol=?", (pair,)
                )} if "exchange_trade_id" in columns else set()
            finally:
                connection.close()
            legacy_orders = {str(row.get("order_id", "")) for row in self.state.get("bots", {}).get(bot_name, {}).get("emergency_adjustments", [])}
            for fill in facts:
                if fill["pair"] != pair or fill["trade_id"] in normal_ids or fill["order_id"] in legacy_orders:
                    continue
                quantity, price_value, fee = (Decimal(fill[key]) for key in ("quantity", "price", "commission"))
                metrics["net_base"] += quantity if fill["side"] == "BUY" else -quantity
                metrics["quote_cashflow"] += quantity * price_value * (-1 if fill["side"] == "BUY" else 1)
                base_asset, quote_asset = pair.split("-", 1)
                if fill["commission_asset"] == quote_asset:
                    metrics["fees_quote"] += fee
                elif fill["commission_asset"] == base_asset:
                    metrics["net_base"] -= fee
                    # The base fee already reduces inventory; do not also debit cash.
                elif fee:
                    raise RuntimeError("third-asset emergency fee requires independent valuation")
                metrics["trades"] += Decimal("1")
            ledger.acknowledge_economic_fills(f"dca:{bot_name}", facts)
        metrics["owned_base"] = managed_base + metrics["net_base"]
        metrics["pnl_quote"] = (
            metrics["quote_cashflow"]
            - metrics["fees_quote"]
            + metrics["owned_base"] * price
            - side_budget()
        )
        metrics["quote_balance"] = (
            side_budget() + metrics["quote_cashflow"] - metrics["fees_quote"]
        )
        metrics["owned_inventory_mtm_quote"] = metrics["owned_base"] * price
        metrics["equity"] = metrics["quote_balance"] + metrics["owned_inventory_mtm_quote"]
        metrics["equity_source"] = "cash_plus_strategy_owned_inventory_mtm_v1"
        metrics["reconciliation_status"] = (
            "RECONCILED" if metrics["owned_base"] >= 0 else "EQUITY_UNRECONCILED"
        )
        observed_at = time.time()
        database_event_at = database.stat().st_mtime
        if rows:
            last_fill_at = float(rows[-1][4])
            while last_fill_at > 10_000_000_000:
                last_fill_at /= 1000
            database_event_at = max(database_event_at, last_fill_at)
        latest_stop_loss = self._latest_stop_loss_event(database)
        return {
            "pair": pair,
            "database": str(database),
            "mark_price": str(price),
            **{key: str(value) for key, value in metrics.items()},
            "updated_at": observed_at,
            "observed_at": observed_at,
            "database_event_at": database_event_at,
            "database_event_age_seconds": max(0.0, observed_at - database_event_at),
            "latest_stop_loss_at": float(latest_stop_loss.get("timestamp", 0)),
            "latest_stop_loss_event": latest_stop_loss,
        }

    @staticmethod
    def _latest_stop_loss_event(database: Path) -> Dict[str, Any]:
        """Return the newest durable STOP_LOSS signal from either persistence path.

        Final executor rows expose ``close_timestamp``.  The live DCA runtime also
        writes a trigger snapshot immediately, before its in-memory closed-executor
        retention buffer is flushed; that timestamp lives in ``custom_info``.
        Reading both makes the event contract resilient to either writer lagging.
        """
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=10)
        try:
            rows = connection.execute(
                "SELECT id, close_timestamp, custom_info FROM Executors WHERE close_type = 2"
            ).fetchall()
        finally:
            connection.close()
        latest = {"timestamp": 0.0, "executor_id": None, "source": None, "side": None}
        for executor_id, close_timestamp, raw_custom_info in rows:
            try:
                custom_info = (
                    json.loads(raw_custom_info)
                    if isinstance(raw_custom_info, str)
                    else (raw_custom_info or {})
                )
            except (TypeError, ValueError):
                custom_info = {}
            trigger_timestamp = custom_info.get("stop_loss_trigger_timestamp")
            candidates = (
                (trigger_timestamp, "executor_trigger_snapshot"),
                (close_timestamp, "executor_terminal_row"),
            )
            for raw_timestamp, source in candidates:
                try:
                    value = float(raw_timestamp or 0)
                except (TypeError, ValueError):
                    continue
                while value > 10_000_000_000:
                    value /= 1000
                if value > float(latest["timestamp"]):
                    latest = {
                        "timestamp": value,
                        "executor_id": str(executor_id),
                        "source": source,
                        "side": Guard._side(custom_info.get("side")),
                    }
        return latest

    @staticmethod
    def _latest_stop_loss_at(database: Path) -> float:
        """Compatibility wrapper retained for existing diagnostics and tests."""
        return float(Guard._latest_stop_loss_event(database).get("timestamp", 0))

    @staticmethod
    def _consume_position_stop_event(
        bot_state: Dict[str, Any], snapshot: Dict[str, Any]
    ) -> tuple[Optional[Dict[str, Any]], bool]:
        """Advance the durable STOP_LOSS cursor without replaying upgrade history.

        The v3 cursor records when monitoring began. On the first upgraded
        cycle, baseline the newest durable row. A database restored or mounted
        later may contain a row newer than the old cursor, but events predating
        this monitoring epoch are still history and must never cause an exit.
        A genuine STOP_LOSS written while Guard is temporarily unavailable is
        newer than the epoch and remains consumable after Guard recovers.
        """
        event = dict(snapshot.get("latest_stop_loss_event") or {})
        try:
            timestamp = float(
                event.get("timestamp") or snapshot.get("latest_stop_loss_at") or 0
            )
        except (TypeError, ValueError):
            timestamp = 0.0
        event_id = str(event.get("executor_id") or "")
        if bot_state.get("position_stop_cursor_schema") != STOP_LOSS_EVENT_CURSOR_SCHEMA:
            bot_state["position_stop_cursor_schema"] = STOP_LOSS_EVENT_CURSOR_SCHEMA
            bot_state["last_position_stop_seen"] = timestamp
            bot_state["last_position_stop_event_id"] = event_id
            bot_state["position_stop_monitor_started_at"] = float(
                snapshot.get("observed_at") or time.time()
            )
            return None, True

        try:
            last_timestamp = float(bot_state.get("last_position_stop_seen") or 0)
        except (TypeError, ValueError):
            last_timestamp = 0.0
        last_event_id = str(bot_state.get("last_position_stop_event_id") or "")
        is_new = timestamp > last_timestamp or (
            timestamp > 0 and timestamp == last_timestamp and event_id != last_event_id
        )
        if not is_new:
            return None, False
        bot_state["last_position_stop_seen"] = timestamp
        bot_state["last_position_stop_event_id"] = event_id
        monitor_started_at = float(bot_state.get("position_stop_monitor_started_at") or 0)
        if timestamp < monitor_started_at:
            return None, True
        return event, False

    @staticmethod
    def _side(value: Any) -> str:
        text = str(value).upper()
        if text in {"1", "BUY", "TRADETYPE.BUY"}:
            return "buy"
        if text in {"2", "SELL", "TRADETYPE.SELL"}:
            return "sell"
        return "unknown"

    @staticmethod
    def _executor_counts(database: Path) -> Dict[str, int]:
        connection = sqlite3.connect(
            f"file:{database}?mode=ro", uri=True, timeout=10
        )
        try:
            rows = connection.execute(
                "SELECT is_active, is_trading, config FROM Executors "
                "WHERE is_active = 1 OR is_trading = 1"
            ).fetchall()
            try:
                order_rows = connection.execute(
                    'SELECT orders.id, orders.amount, orders.last_status, '
                    'COALESCE((SELECT SUM(fills.amount) FROM TradeFill fills '
                    'WHERE fills.order_id = orders.id), 0), '
                    'COALESCE((SELECT statuses.status FROM OrderStatus statuses '
                    'WHERE statuses.order_id = orders.id '
                    "AND statuses.status IN ('BuyOrderCreated', 'SellOrderCreated') "
                    'ORDER BY statuses.timestamp LIMIT 1), orders.last_status) '
                    'FROM "Order" orders'
                ).fetchall()
            except sqlite3.OperationalError:
                order_rows = []
        finally:
            connection.close()
        counts = {
            "active_buy_executors": 0,
            "trading_buy_executors": 0,
            "active_sell_executors": 0,
            "trading_sell_executors": 0,
            "open_orders": 0,
        }
        for is_active, is_trading, raw_config in rows:
            try:
                side = Guard._side(json.loads(raw_config).get("side"))
            except (TypeError, ValueError):
                continue
            if side not in {"buy", "sell"}:
                continue
            counts[f"active_{side}_executors"] += int(bool(is_active))
            counts[f"trading_{side}_executors"] += int(bool(is_trading))
        open_sides: set[str] = set()
        trading_sides: set[str] = set()
        for _, raw_amount, status, raw_filled, creation_status in order_rows:
            normalized_status = str(status).lower()
            terminal = any(
                value in normalized_status
                for value in ("cancel", "failure", "expired", "completed")
            )
            amount = Decimal(str(raw_amount or 0))
            filled = Decimal(str(raw_filled or 0))
            if terminal or (amount > 0 and filled >= amount):
                continue
            side = (
                "buy"
                if str(creation_status) == "BuyOrderCreated"
                else "sell"
                if str(creation_status) == "SellOrderCreated"
                else "unknown"
            )
            if side == "unknown":
                continue
            counts["open_orders"] += 1
            open_sides.add(side)
            if filled > 0:
                trading_sides.add(side)
        # Active executors are not persisted by some runtime releases until
        # completion. In that case, live orders are the authoritative fallback.
        if not rows:
            for side in open_sides:
                counts[f"active_{side}_executors"] = 1
            for side in trading_sides:
                counts[f"trading_{side}_executors"] = 1
        return counts

    @staticmethod
    def _controller_profile(database: Path) -> tuple[str, Dict[str, Any]]:
        connection = sqlite3.connect(
            f"file:{database}?mode=ro", uri=True, timeout=10
        )
        try:
            row = connection.execute(
                "SELECT id, config FROM Controllers "
                "ORDER BY timestamp DESC LIMIT 1"
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return "", {}
        controller_id, raw_config = row
        # Strategy V2 reloads this YAML every clock tick, so it is the live
        # source of truth. The Controllers row is historical executor evidence
        # and can lag a controller update indefinitely.
        live_config_path = (
            database.parent.parent / "conf" / "controllers"
            / f"{controller_id}.yml"
        )
        try:
            live_config = yaml.safe_load(live_config_path.read_text(encoding="utf-8"))
            if isinstance(live_config, dict):
                return str(controller_id), live_config
        except (OSError, yaml.YAMLError):
            # Preserve the database fallback for offline snapshots and the
            # short interval before a deployed config directory is mounted.
            pass
        try:
            config = json.loads(raw_config)
        except (TypeError, ValueError):
            config = {}
        return str(controller_id), config

    @staticmethod
    def _controller_gates(database: Path) -> Dict[str, Any]:
        controller_id, config = Guard._controller_profile(database)
        if not controller_id:
            return {
                "controller_name": "",
                "macro_buy_enabled": True,
                "macro_sell_enabled": True,
                "macro_decision_id": "",
            }
        buy_enabled = bool(config.get("macro_buy_enabled", True))
        return {
            "controller_name": str(controller_id),
            "macro_buy_enabled": buy_enabled,
            "macro_sell_enabled": bool(config.get("macro_sell_enabled", True)),
            "macro_decision_id": str(config.get("macro_decision_id", "")),
        }

    def _macro_gate(self, *, now: float | None = None) -> Dict[str, Any]:
        if not self.mechanisms["fomc_gate"]:
            return {"healthy": True, "buy_enabled": True, "sell_enabled": True,
                    "reason": "fomc_gate_disabled", "active_lease_ids": []}
        observed = now if now is not None else time.time()
        try:
            payload = json.loads(self.macro_state_path.read_text(encoding="utf-8"))
            if payload.get("schema_version") != 3:
                raise ValueError("unsupported macro state schema")
            reconciled = datetime.fromisoformat(
                str(payload["last_reconcile"]).replace("Z", "+00:00")
            ).astimezone(timezone.utc).timestamp()
            age = observed - reconciled
            if age < -10 or age > self.macro_max_age_seconds:
                raise ValueError(f"macro state age is {age:.0f}s")
            desired = payload["desired_gates"]
            if not isinstance(desired.get("buy"), bool) or not isinstance(desired.get("sell"), bool):
                raise ValueError("macro desired gates are invalid")
            active = sorted(
                key for key, lease in payload.get("leases", {}).items()
                if lease.get("status") == "active"
            )
            return {"healthy": True, "buy_enabled": desired["buy"],
                    "sell_enabled": desired["sell"], "reason": "macro_state_healthy",
                    "active_lease_ids": active, "age_seconds": max(0, age)}
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            return {"healthy": False, "buy_enabled": False, "sell_enabled": False,
                    "reason": f"fail_closed:{exc}", "active_lease_ids": []}

    def _v21_gate(self) -> Dict[str, Any]:
        # Keep the legacy key readable only for pre-cutover state/test
        # compatibility. It does not reinstate ROC/SQZMOM or a model fallback.
        enabled = self.mechanisms.get(
            "v22_weekly_buy_gate", self.mechanisms.get("v21_buy_gate", False)
        )
        if not enabled:
            return {"healthy": True, "reason": "v22_gate_disabled", "pairs": {
                pair: {"buy_enabled": True, "source_pair": source}
                for pair, source in V22_PAIR_MAP.items()
            }}
        contract = load_runtime_xgboost_gate(
            self.v21_gate_path, max_age_seconds=self.v21_max_age_seconds
        )
        healthy = bool(contract.get("runtime_gate_healthy"))
        mapped = {}
        for dca_pair, source_pair in V22_PAIR_MAP.items():
            source = contract.get("pairs", {}).get(source_pair, {})
            native_buy = bool(healthy and source.get("buy_enabled"))
            v23 = read_v23_buy_gate(
                self.v21_gate_path, "dca", dca_pair, weekly_root=getattr(self, "v23_weekly_root", None),
            )
            mapped[dca_pair] = {
                "source_pair": source_pair,
                "buy_enabled": native_buy and v23["buy_enabled"],
                "v22_buy_enabled": native_buy,
                "btc_v23": v23,
                "risk_off_active": bool(source.get("risk_off_active", True)),
                "model_signal": (
                    str(source.get("model_signal") or (
                        "RISK_OFF" if source.get("risk_off_active", True) else "RISK_ON"
                    )) if healthy else "UNAVAILABLE"
                ),
                "transition": source.get("transition", "fail_closed"),
                "reason": source.get("reason", contract.get("reason", "v21_unhealthy")),
                "event_id": source.get("event_id"),
                "force_exit": bool(source.get("force_exit", False)),
                "probability": source.get("probability"),
                "model_week": source.get("model_week"),
                "week_model_sha256": source.get("week_model_sha256"),
                "execution_authorized": bool(contract.get("execution_authorized", False)),
            }
        return {"healthy": healthy, "reason": contract.get("reason"),
                "schema": contract.get("schema"),
                "release_sha256": contract.get("release_sha256"),
                "model_sha256": contract.get("model_sha256"),
                "execution_authorized": bool(contract.get("execution_authorized", False)),
                "model_version": contract.get("model_version"),
                "runtime_generation": contract.get("runtime_generation"),
                "predecessor_release_sha256": contract.get("predecessor_release_sha256"),
                "state_lineage_sha256": contract.get("state_lineage_sha256"),
                "cutover_phase": contract.get("cutover_phase"),
                "fold_boundary": contract.get("fold_boundary"),
                "system_health": contract.get("system_health"),
                "generated_at": contract.get("generated_at"), "pairs": mapped}

    def _integrity_failure_requires_latch(
        self, source: str, reason: str, now: float,
    ) -> bool:
        """Apply grace only to transient transport failures.

        During grace the aggregate gate remains closed, so no new DCA risk is
        created, but inventory is not force-exited and the bot is not latched.
        """
        episodes = self.state.setdefault("integrity_failure_grace", {})
        decision = advance_integrity_failure(
            episodes.get(source), reason=reason, now=now,
            grace_seconds=self.fail_closed_seconds,
        )
        episodes[source] = decision
        if decision["classification"] == "transient_transport" and not decision["expired"]:
            self.runtime_errors.failure(
                f"{source}_transport",
                reason,
                trading_impact=(
                    "Aggregate order gate is temporarily closed while the Guard retries; "
                    "no forced exit or integrity latch before the grace deadline."
                ),
                details={
                    "grace_seconds": self.fail_closed_seconds,
                    "remaining_seconds": decision["remaining_seconds"],
                },
                now=now,
            )
            return False
        return True

    def _clear_integrity_failure(self, source: str, now: float) -> None:
        episode = self.state.setdefault("integrity_failure_grace", {}).pop(source, None)
        if episode:
            self.runtime_errors.recovered(
                f"{source}_transport",
                trading_status="contract healthy; aggregate gates again follow all active mechanisms",
                now=now,
            )

    def _observe_v22_contract(self, now: float) -> None:
        if not self.v22_observation_gate_path.exists():
            return
        contract = load_runtime_v22_contract(
            self.v22_observation_gate_path,
            now=datetime.fromtimestamp(now, timezone.utc),
            max_age_seconds=self.v21_max_age_seconds,
        )
        observation = self.state.setdefault("v22_observation", {})
        observation.setdefault(
            "source_error_total", int(observation.get("source_errors", 0))
        )
        observation.setdefault(
            "integrity_error_total", int(observation.get("integrity_errors", 0))
        )
        release = str(contract.get("release_sha256", ""))
        if release and observation.get("release_sha256") != release:
            source_error_total = int(observation["source_error_total"])
            integrity_error_total = int(observation["integrity_error_total"])
            observation.clear()
            observation.update({"release_sha256": release, "started_at": now,
                                "cycles": 0, "source_errors": 0, "integrity_errors": 0,
                                "source_error_total": source_error_total,
                                "integrity_error_total": integrity_error_total})
        observation["last_seen_at"] = now
        observation["cycles"] = int(observation.get("cycles", 0)) + 1
        observation["event_ids"] = {
            pair: contract.get("pairs", {}).get(source, {}).get("event_id")
            for pair, source in V22_PAIR_MAP.items()
        }
        if not contract.get("runtime_gate_healthy"):
            failure = str(contract.get("reason", ""))
            category = (
                "source_errors"
                if classify_integrity_failure(failure) == "transient_transport"
                else "integrity_errors"
            )
            observation[category] = int(observation.get(category, 0)) + 1
            total_key = (
                "source_error_total"
                if category == "source_errors" else "integrity_error_total"
            )
            observation[total_key] = int(observation.get(total_key, 0)) + 1
            observation["last_error"] = failure
            observation["current_error_since"] = observation.get(
                "current_error_since", now,
            )
        elif observation.get("last_error"):
            observation["last_recovered_error"] = observation.pop("last_error")
            observation["last_recovered_at"] = now
            observation.pop("current_error_since", None)

    def _set_effective_gates(
        self, bot_name: str, snapshot: Dict[str, Any], *, buy_enabled: bool,
        sell_enabled: bool, reasons: Dict[str, Any],
    ) -> Dict[str, Any]:
        database = Path(snapshot["database"])
        controller_name, profile = self._controller_profile(database)
        if not controller_name or not profile:
            raise RuntimeError(f"controller config is unavailable for {bot_name}")
        actual_buy = bool(profile.get("macro_buy_enabled", True))
        actual_sell = bool(profile.get("macro_sell_enabled", True))
        entry_enabled = reasons.get("continuous_entry_enabled", True) is True
        actual_entry = profile.get("continuous_entry_enabled", True) is True
        long_only_enabled = bool(profile.get("long_only_enabled", False))
        sell_stop_event = dict(reasons.get("sell_stop_event") or {})
        desired_stop_at = float(sell_stop_event.get("timestamp") or 0)
        desired_stop_id = str(sell_stop_event.get("executor_id") or "")
        actual_stop_at = float(profile.get("sell_stop_event_at") or 0)
        actual_stop_id = str(profile.get("sell_stop_event_id") or "")
        if (
            actual_buy == buy_enabled and actual_sell == sell_enabled
            and actual_stop_at == desired_stop_at
            and actual_stop_id == desired_stop_id
            and actual_entry == entry_enabled
        ):
            return {
                "status": "unchanged",
                "macro_buy_enabled": actual_buy,
                "macro_sell_enabled": actual_sell,
                "long_only_enabled": long_only_enabled,
                "macro_decision_id": str(profile.get("macro_decision_id", "")),
                "continuous_entry_enabled": actual_entry,
                "continuous_entry_applied": self._continuous_controller_ack(bot_name, controller_name, profile, actual_entry),
            }
        digest = hashlib.sha256(json.dumps(
            {"buy": buy_enabled, "sell": sell_enabled, "reasons": reasons},
            sort_keys=True, default=str, separators=(",", ":"),
        ).encode()).hexdigest()[:16]
        profile["macro_buy_enabled"] = buy_enabled
        profile["macro_sell_enabled"] = sell_enabled
        if "continuous_entry_enabled" in profile or not entry_enabled or self._continuous_mode() == "enforce":
            profile["continuous_entry_enabled"] = entry_enabled
        profile["sell_stop_event_at"] = desired_stop_at
        profile["sell_stop_event_id"] = desired_stop_id
        profile["macro_decision_id"] = f"risk-aggregate:{digest}"
        response = self.api.update_controller(bot_name, controller_name, profile)
        return {
            "status": "applied",
            "macro_buy_enabled": buy_enabled,
            "macro_sell_enabled": sell_enabled,
            "long_only_enabled": bool(profile.get("long_only_enabled", False)),
            "macro_decision_id": profile["macro_decision_id"],
            "response": response,
            "continuous_entry_enabled": entry_enabled,
            "continuous_entry_applied": self._continuous_controller_ack(bot_name, controller_name, profile, entry_enabled),
        }

    def _continuous_controller_ack(self, bot_name: str, controller_name: str, profile: dict, desired: bool) -> bool:
        if self._continuous_mode() != "enforce":
            return True
        try:
            payload = self._cycle_api_status
            row = payload["data"][bot_name]["performance"][controller_name]["custom_info"]
            age = time.time() - float(row["continuous_gate_observed_at"])
            return (row.get("continuous_entry_enabled") is desired
                    and row.get("macro_decision_id") == str(profile.get("macro_decision_id", ""))
                    and row.get("macro_buy_enabled") is bool(profile.get("macro_buy_enabled", True))
                    and row.get("macro_sell_enabled") is bool(profile.get("macro_sell_enabled", True))
                    and -5 <= age <= 60)
        except (AttributeError, TypeError, KeyError, ValueError, OverflowError):
            return False

    def _quote_budget_status(
        self, required_quote: Decimal, *, now: Optional[float] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Observe quote capital without changing ordinary trade permissions."""
        observed = time.time() if now is None else float(now)
        required = max(Decimal(str(required_quote)), Decimal("0"))
        buffer_pct = max(
            Decimal(str(getattr(self, "quote_budget_buffer_pct", "0.002"))),
            Decimal("0"),
        )
        required_with_buffer = required * (Decimal("1") + buffer_pct)
        previous = self.state.get("quote_budget_observation", {})
        source = self.state.get("quote_balance_source", {})
        exchange = getattr(self, "emergency_exchange", None)

        if required <= 0:
            result = {
                "healthy": True, "buy_ready": True, "free_quote": "0",
                "required_quote": "0", "required_with_buffer": "0",
                "reason": "no_buy_capital_required", "observed_at": observed,
                "cached": False,
            }
            self.state["quote_budget_observation"] = result
            return result

        # Offline/observation Guards may intentionally omit a signed exchange
        # channel. Armed production construction already rejects that setup.
        if exchange is None:
            return {
                "healthy": False, "buy_ready": True, "free_quote": None,
                "required_quote": str(required),
                "required_with_buffer": str(required_with_buffer),
                "reason": "quote_balance_channel_unavailable_observation_only",
                "observed_at": observed, "cached": False,
            }

        source_age = observed - float(source.get("observed_at") or 0)
        cache_seconds = int(getattr(self, "quote_balance_cache_seconds", 30))
        if (
            not force_refresh and source.get("free_quote") is not None
            and 0 <= source_age <= cache_seconds
        ):
            free_quote = Decimal(str(source["free_quote"]))
            ready = free_quote >= required_with_buffer
            result = {
                "healthy": True, "buy_ready": ready,
                "free_quote": str(free_quote),
                "required_quote": str(required),
                "required_with_buffer": str(required_with_buffer),
                "reason": "quote_budget_available" if ready else "insufficient_quote_budget",
                "observed_at": float(source["observed_at"]), "cached": True,
                "cache_age_seconds": source_age,
                "source": str(source.get("source", "account_reconciliation")),
            }
            self.state["quote_budget_observation"] = result
            return result

        try:
            balances = exchange.account_balances()
            free_quote = Decimal(str(balances.get("USDT", {}).get("free", "0")))
            self.state["quote_balance_source"] = {
                "free_quote": str(free_quote), "observed_at": observed,
                "source": "direct_preflight",
            }
            ready = free_quote >= required_with_buffer
            result = {
                "healthy": True, "buy_ready": ready,
                "free_quote": str(free_quote),
                "required_quote": str(required),
                "required_with_buffer": str(required_with_buffer),
                "reason": "quote_budget_available" if ready else "insufficient_quote_budget",
                "observed_at": observed, "cached": False,
            }
            self.state["quote_budget_observation"] = result
            return result
        except Exception as exc:
            age = observed - float(previous.get("observed_at") or 0)
            if (
                not force_refresh and previous.get("healthy")
                and previous.get("free_quote") is not None
                and 0 <= age <= cache_seconds
            ):
                free_quote = Decimal(str(previous["free_quote"]))
                ready = free_quote >= required_with_buffer
                return {
                    **previous, "buy_ready": ready,
                    "required_quote": str(required),
                    "required_with_buffer": str(required_with_buffer),
                    "reason": "quote_budget_cached_after_transient_read_error",
                    "cached": True, "cache_age_seconds": age,
                    "last_error": f"{type(exc).__name__}: {exc}",
                }
            result = {
                "healthy": False, "buy_ready": False, "free_quote": None,
                "required_quote": str(required),
                "required_with_buffer": str(required_with_buffer),
                "reason": "quote_balance_temporarily_unavailable",
                "observed_at": observed, "cached": False,
                "last_error": f"{type(exc).__name__}: {exc}",
            }
            self.state["quote_budget_observation"] = result
            return result

    def _reentry_quote_requirement(
        self, current_bot: str, v22_contract: Dict[str, Any]
    ) -> Decimal:
        """Cash needed to rebuild pending base while preserving BUY budgets."""
        risk_on = {
            spec.bot_name for pair, spec in LIVE_PAIRS.items()
            if v22_contract.get("pairs", {}).get(pair, {}).get("buy_enabled")
        }
        # Filled or partially filled legs need only their outstanding quote.
        pending_quote = Decimal("0")
        for bot_name in risk_on:
            state = normalize_state(self.state.get("bots", {}).get(bot_name, {}).get("recovery"))
            if state["phase"] in {COOLDOWN, REENTRY} or bot_name == current_bot:
                pending_quote += self._reentry_remaining_quote(state)
        return side_budget() * Decimal(len(risk_on)) + pending_quote

    def _apply_aggregate_gates(
        self, snapshots: Dict[str, Dict[str, Any]], *, risk_actions_enabled: bool,
    ) -> None:
        macro = self._macro_gate()
        v21 = self._v21_gate()
        previous_aggregate = self.state.get("gate_aggregate", {})
        previous_macro = previous_aggregate.get("macro", {})
        previous_capital = previous_aggregate.get("capital", {})
        previous_bots = previous_aggregate.get("bots", {})
        candidate_buy_bots = []
        for bot_name, snapshot in snapshots.items():
            bot_state = self.state.get("bots", {}).get(bot_name, {})
            if bot_state.get("tripped"):
                continue
            technical = v21["pairs"][str(snapshot["pair"])]
            recovery = normalize_state(bot_state.get("recovery"))
            if (
                recovery["phase"] == ACTIVE and macro["buy_enabled"]
                and technical["buy_enabled"]
            ):
                candidate_buy_bots.append(bot_name)
        capital = self._quote_budget_status(
            side_budget() * Decimal(len(candidate_buy_bots))
        )
        # The capital observation is intentionally advisory.  Keep the raw
        # readiness result in the contract for reports and alerts, while the
        # aggregate permission remains the AND of actual risk mechanisms.
        capital["mode"] = "alert_only"
        capital["enforced"] = False
        aggregate = {"macro": macro, "v22": v21, "capital": capital, "bots": {}}
        capital_mode_changed = bool(
            previous_capital.get("mode") != "alert_only"
            or previous_capital.get("enforced") is not False
        )
        if capital_mode_changed or (
            previous_capital.get("buy_ready") is not None
            and previous_capital.get("buy_ready") != capital.get("buy_ready")
        ):
            self._audit(
                "capital_budget_gate_transition",
                buy_enabled=bool(capital["buy_ready"]),
                reason=capital["reason"],
                free_quote=capital.get("free_quote"),
                required_quote=capital.get("required_quote"),
                action=("capital_alert_cleared_no_trade_change"
                        if capital["buy_ready"] else
                        "capital_alert_only_no_trade_block"),
                enforcement_mode="alert_only",
                trading_permissions_changed=False,
            )
        for bot_name, snapshot in snapshots.items():
            bot_state = self.state.get("bots", {}).get(bot_name, {})
            if bot_state.get("tripped"):
                continue
            pair = str(snapshot["pair"])
            technical = v21["pairs"][pair]
            recovery = normalize_state(bot_state.get("recovery"))
            recoverable_blocked = recovery["phase"] != ACTIVE
            risk_buy_enabled = bool(
                macro["buy_enabled"] and technical["buy_enabled"]
                and not recoverable_blocked
            )
            risk_sell_enabled = bool(macro["sell_enabled"] and not recoverable_blocked)
            entry_enabled = self._continuous_gate_allowed(pair)
            buy_enabled, sell_enabled = risk_buy_enabled and entry_enabled, risk_sell_enabled and entry_enabled
            reasons = {
                "fomc": macro["reason"],
                "v22": technical["reason"],
                "v22_source_pair": technical["source_pair"],
                "recovery_phase": recovery["phase"],
                "recovery_mechanism": recovery.get("mechanism", ""),
                "capital_gate": capital["reason"],
                "capital_gate_mode": "alert_only",
                "free_quote": capital.get("free_quote"),
                "required_quote": capital.get("required_quote"),
                "sell_stop_event": dict(
                    bot_state.get("sell_stop_recovery_event") or {}
                ),
            }
            if self._continuous_mode() == "enforce":
                reasons["continuous_entry_enabled"] = entry_enabled
            if technical.get("btc_v23", {}).get("enabled"):
                reasons["btc_v23"] = technical["btc_v23"]["reason"]
            aggregate["bots"][bot_name] = {
                "pair": pair, "buy_enabled": buy_enabled,
                "sell_enabled": sell_enabled, "reasons": reasons,
                "fomc_buy_enabled": bool(macro["buy_enabled"]),
                "fomc_sell_enabled": bool(macro["sell_enabled"]),
                "v22_buy_enabled": bool(technical.get("v22_buy_enabled", technical["buy_enabled"])),
                "btc_v23": technical.get("btc_v23"),
                "v22_event_id": technical.get("event_id"),
                "capital_buy_ready": bool(capital["buy_ready"]),
                "capital_gate_enforced": False,
                "continuous_entry_enabled": entry_enabled,
            }
            previous_bot = previous_bots.get(bot_name, {})
            macro_changed = (
                previous_macro.get("buy_enabled") != macro.get("buy_enabled")
                or previous_macro.get("sell_enabled") != macro.get("sell_enabled")
                or previous_macro.get("healthy") != macro.get("healthy")
            )
            v22_changed = (
                previous_bot.get("v22_buy_enabled") != technical.get("v22_buy_enabled", technical.get("buy_enabled"))
            )
            controller_result: Dict[str, Any] = {"status": "observation_only"}
            controller_error = ""
            if risk_actions_enabled:
                try:
                    controller_result = self._set_effective_gates(
                        bot_name, snapshot, buy_enabled=risk_buy_enabled,
                        sell_enabled=risk_sell_enabled, reasons=reasons,
                    )
                    if controller_result["status"] != "unchanged":
                        self._audit("aggregate_gate_update", bot=bot_name,
                                    desired=aggregate["bots"][bot_name], result=controller_result)
                except Exception as exc:
                    controller_error = repr(exc)
                    controller_result = {"status": "failed"}
                    self._audit("aggregate_gate_update_failed", bot=bot_name,
                                desired=aggregate["bots"][bot_name], error=controller_error)
            actual_buy = controller_result.get("macro_buy_enabled")
            actual_sell = controller_result.get("macro_sell_enabled")
            controller_applied = bool(
                risk_actions_enabled and not controller_error
                and isinstance(actual_buy, bool) and isinstance(actual_sell, bool)
                and actual_buy == risk_buy_enabled and actual_sell == risk_sell_enabled
                and (self._continuous_mode() != "enforce" or controller_result.get("continuous_entry_applied") is True)
            )
            aggregate["bots"][bot_name].update({
                "controller_update_status": controller_result.get("status", "unknown"),
                "controller_actual_buy_enabled": actual_buy,
                "controller_actual_sell_enabled": actual_sell,
                "long_only_enabled": bool(controller_result.get("long_only_enabled", False)),
                "controller_applied": controller_applied,
                "controller_update_error": controller_error,
                "continuous_controller_applied": controller_result.get("continuous_entry_applied"),
            })
            common_transition_details = {
                "effective_buy_enabled": buy_enabled,
                "effective_sell_enabled": sell_enabled,
                "recovery_phase": recovery["phase"],
                "execution_applied": controller_applied,
                "controller_update_status": controller_result.get("status", "unknown"),
                "controller_update_error": controller_error,
            }
            if macro_changed:
                self._audit(
                    "fomc_gate_transition", bot=bot_name, pair=pair,
                    buy_enabled=macro["buy_enabled"], sell_enabled=macro["sell_enabled"],
                    reason=macro["reason"], **common_transition_details,
                    correlation_id="|".join(macro.get("active_lease_ids", []))
                    or f"fomc:{macro['buy_enabled']}:{macro['sell_enabled']}:{macro['reason']}",
                )
            if v22_changed:
                self._audit(
                    "v22_gate_transition", bot=bot_name, pair=pair,
                    buy_enabled=technical.get("v22_buy_enabled", technical["buy_enabled"]), sell_enabled=True,
                    reason=technical["reason"], probability=technical.get("probability"),
                    source_pair=technical.get("source_pair"),
                    **common_transition_details,
                    release_sha256=v21.get("release_sha256", ""),
                    model_sha256=v21.get("model_sha256", ""),
                    correlation_id=technical.get("event_id") or "",
                )
        self.state["gate_aggregate"] = aggregate

    def _market_telemetry(self, pair: str) -> Dict[str, float]:
        symbol = pair.replace("-", "")
        read_client = self._public_reads()
        book_value = read_client.request(
            "GET", "/api/v3/ticker/bookTicker",
            params={"symbol": symbol},
            timeout=15,
        )
        bid = float(book_value["bidPrice"])
        ask = float(book_value["askPrice"])
        mid = (bid + ask) / 2
        kline_values = read_client.request(
            "GET", "/api/v3/klines",
            params={"symbol": symbol, "interval": "1m", "limit": 31},
            timeout=15,
        )
        closes = [float(item[4]) for item in kline_values]
        returns = [
            closes[index] / closes[index - 1] - 1
            for index in range(1, len(closes))
            if closes[index - 1] > 0
        ]
        return {
            "mid_price": mid,
            "spread_bps": 0.0 if mid <= 0 else (ask - bid) / mid * 10_000,
            "volatility_ratio_30m": (
                statistics.pstdev(returns) if len(returns) > 1 else 0.0
            ),
            "data_age_seconds": 0.0,
        }

    def _write_macro_telemetry(
        self, snapshots: Dict[str, Dict[str, Any]]
    ) -> None:
        bot_statuses = []
        for pair, spec in LIVE_PAIRS.items():
            snapshot = snapshots.get(spec.bot_name)
            if snapshot is None:
                continue
            database = Path(snapshot["database"])
            bot_state = self.state["bots"].get(spec.bot_name, {})
            equity = float(Decimal("190") + Decimal(snapshot["pnl_quote"]))
            peak = max(float(bot_state.get("peak_strategy_equity", equity)), equity)
            bot_state["peak_strategy_equity"] = peak
            counts = self._executor_counts(database)
            gates = self._controller_gates(database)
            observation_age = max(
                0.0, time.time() - float(snapshot["observed_at"])
            )
            database_event_age = max(
                0.0, time.time() - float(snapshot["database_event_at"])
            )
            bot_statuses.append(
                {
                    "bot_name": spec.bot_name,
                    "trading_pair": pair,
                    "strategy_equity": equity,
                    "peak_strategy_equity": peak,
                    "strategy_owned_long_base": max(
                        0.0, float(snapshot["net_base"])
                    ),
                    "active_executors": (
                        counts["active_buy_executors"]
                        + counts["active_sell_executors"]
                    ),
                    "open_orders": counts["open_orders"],
                    "fills": int(snapshot["trades"]),
                    # Compatibility field now means collector observation
                    # freshness, not database activity. A quiet five-hour
                    # ladder must not look unhealthy merely because it has no
                    # new fills.
                    "data_age_seconds": observation_age,
                    "observation_age_seconds": observation_age,
                    "database_event_age_seconds": database_event_age,
                    "database_event_at": datetime.fromtimestamp(
                        float(snapshot["database_event_at"]), timezone.utc
                    ).isoformat(),
                    "healthy": observation_age <= 60,
                    "hard_circuit_breaker": bool(bot_state.get("tripped")),
                    "buy_circuit_breaker": bool(
                        self.state.get("roc_buy_guard", {}).get("active", False)
                    ),
                    **counts,
                    **gates,
                }
            )
        payload = {
            "schema_version": 3,
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "bot_statuses": bot_statuses,
            "market": {
                pair: self._market_telemetry(pair) for pair in LIVE_PAIRS
            },
        }
        temporary = self.telemetry_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        temporary.replace(self.telemetry_path)

    @staticmethod
    def _emergency_fill_metrics(pair: str, side: str, response: dict) -> Dict[str, Any]:
        return emergency_fill_metrics(pair, side, response)

    @staticmethod
    def _completed_exit_jobs(ledger: Any, bot_name: str, pair: str) -> list[dict]:
        """Read upgrade-era completions without changing the shared ledger."""
        connection = sqlite3.connect(ledger.database_path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only=ON")
            return [dict(row) for row in connection.execute(
                "SELECT * FROM liquidation_jobs WHERE scope=? AND pair=? AND status='COMPLETED'",
                (f"dca:{bot_name}", pair),
            )]
        finally:
            connection.close()

    def _historical_exit_accounting(self, bot_name: str, pair: str, order: dict, epoch: Decimal) -> dict:
        """Prove an old SELL is already in this robot's existing accounting.

        This never imports fills or adjusts balances. A receipt in ``events``
        records the proof, not another consumption of the financial facts.
        """
        metrics = self._emergency_fill_metrics(pair, "SELL", order)
        facts = {str(row["trade_id"]): row for row in self.inventory_ledger.economic_fills(f"dca:{bot_name}")
                 if row["pair"] == pair and str(row["order_id"]) == str(order["orderId"]) and row["side"] == "SELL"}
        if set(facts) == {str(fill.get("tradeId", fill.get("id", ""))) for fill in order["fills"]} and all(
            (row := facts.get(str(fill.get("tradeId", fill.get("id", ""))))) is not None
            and all(Decimal(str(row[key])) == Decimal(str(fill[other]))
                    for key, other in (("quantity", "qty"), ("price", "price"), ("commission", "commission")))
            and row["commission_asset"] == fill["commissionAsset"]
            for fill in order["fills"]
        ):
            return {"source": "economic_fills", "sha256": canonical_sha256(facts)}
        adjustments = [row for row in self.state["bots"][bot_name].get("emergency_adjustments", [])
                       if row.get("pair") == pair and row.get("side") == "SELL"
                       and str(row.get("order_id")) == str(order["orderId"])]
        if adjustments:
            if len(adjustments) != 1:
                raise ValueError("duplicate_existing_adjustment")
            row = adjustments[0]
            expected = {"executed_qty": order["executedQty"],
                        "cummulative_quote_qty": order["cummulativeQuoteQty"],
                        **{key: metrics[key] for key in ("base_delta", "quote_cashflow", "fee_quote")}}
            if (str(row.get("client_order_id")) != str(order["clientOrderId"])
                    or not 0 < adjustment_timestamp_seconds(row.get("recorded_at")) < epoch
                    or any(Decimal(str(row.get(key, "NaN"))) != Decimal(str(value))
                           for key, value in expected.items())):
                raise ValueError("existing_adjustment_mismatch")
            return {"source": "emergency_adjustment", "sha256": canonical_sha256(row)}
        database = self._database(bot_name)
        if database is None:
            raise ValueError("existing_trade_database_missing")
        connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(TradeFill)")}
            required = {"symbol", "exchange_trade_id", "order_id", "trade_type", "price", "amount",
                        "trade_fee_in_quote", "trade_fee", "timestamp"}
            if not required.issubset(columns):
                raise ValueError("existing_trade_identity_missing")
            evidence = []
            for fill in order["fills"]:
                trade_id = str(fill.get("tradeId", fill.get("id", "")))
                rows = connection.execute(
                    "SELECT order_id,trade_type,price,amount,trade_fee_in_quote,trade_fee,timestamp "
                    "FROM TradeFill WHERE symbol=? AND exchange_trade_id=?", (pair, trade_id),
                ).fetchall()
                if len(rows) != 1:
                    raise ValueError("existing_trade_missing_or_duplicate")
                row = rows[0]
                price, quantity, fee = (Decimal(str(fill[key])) for key in ("price", "qty", "commission"))
                stored_fee = json.loads(row[5])
                entries = stored_fee.get("flat_fees", [])
                if (str(row[0]) not in {str(order["clientOrderId"]), str(order["orderId"])}
                        or str(row[1]).upper() != "SELL"
                        or Decimal(str(row[2])) / 1_000_000 != price
                        or Decimal(str(row[3])) / 1_000_000 != quantity
                        or Decimal(str(stored_fee.get("percent", "0"))) != 0
                        or len(entries) != (1 if fee else 0)
                        or (fee and (entries[0].get("token") != fill["commissionAsset"]
                                     or Decimal(str(entries[0].get("amount"))) != fee))
                        or abs(Decimal(str(row[4] or 0)) / 1_000_000
                               - fee * (price if fill["commissionAsset"] == pair.split("-")[0] else 1)) > Decimal("0.000001")
                        or not 0 < adjustment_timestamp_seconds(row[6]) / (
                            1000 if Decimal(str(row[6])) > 10_000_000_000 else 1) < epoch):
                    raise ValueError("existing_trade_mismatch")
                evidence.append({"trade_id": trade_id, "sha256": canonical_sha256(row)})
            return {"source": "TradeFill", "trades": evidence}
        finally:
            connection.close()

    def _prove_historical_exit(self, bot_name: str, pair: str, job: dict,
                               attempts: list[dict], epoch: Decimal) -> None:
        """GET original orders/trades; distinguish economic time from updated_at."""
        ledger = self.inventory_ledger
        required = {"order_verified", "balance_verified", "no_active_orders", "requested_quantity_verified"}
        verification = json.loads(job.get("verification_json") or "{}")
        terminal = {"FILLED", "CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"}
        if (job.get("scope") != f"dca:{bot_name}" or job.get("pair") != pair
                or job.get("asset") != pair.split("-")[0] or job.get("status") != "COMPLETED"
                or not all(verification.get(key) is True for key in required) or not attempts):
            raise ValueError("historical_job_not_verified")
        evidence, total = [], Decimal("0")
        seen_orders, seen_trades = set(), set()
        for attempt in attempts:
            if attempt.get("status") not in terminal:
                raise ValueError("historical_attempt_not_terminal")
            order = self.emergency_exchange.order_by_client_id(pair, attempt["client_order_id"])
            if not isinstance(order, dict):
                raise ValueError("original_order_unavailable")
            executed = Decimal(str(order.get("executedQty", "NaN")))
            requested_attempt = Decimal(str(attempt.get("requested_quantity", "NaN")))
            created = Decimal(str(order.get("time", "NaN"))) / 1000
            completed = Decimal(str(order.get("updateTime", "NaN"))) / 1000
            if (order.get("symbol") != pair.replace("-", "") or order.get("side") != "SELL" or order.get("type") != "MARKET"
                    or order.get("status") not in terminal or not order.get("orderId")
                    or order.get("clientOrderId") != attempt["client_order_id"]
                    or str(order["orderId"]) in seen_orders
                    or (attempt.get("exchange_order_id") and str(attempt["exchange_order_id"]) != str(order["orderId"]))
                    or not executed.is_finite() or executed < 0
                    or not requested_attempt.is_finite() or not 0 <= executed <= requested_attempt
                    or requested_attempt <= 0 or Decimal(str(order.get("origQty", "NaN"))) != requested_attempt
                    or executed != Decimal(str(attempt.get("executed_quantity", "NaN")))
                    or not created.is_finite() or not completed.is_finite()
                    or not 0 < created <= completed < epoch):
                raise ValueError("original_order_identity_or_episode_mismatch")
            seen_orders.add(str(order["orderId"]))
            fills = order.get("fills") or []
            quantities, quote_total = Decimal("0"), Decimal("0")
            for fill in fills:
                trade_id = str(fill.get("tradeId", fill.get("id", "")))
                quantity, price, fee = (Decimal(str(fill.get(key, "NaN"))) for key in ("qty", "price", "commission"))
                if (not trade_id or trade_id in seen_trades or not all(v.is_finite() for v in (quantity, price, fee))
                        or quantity <= 0 or price <= 0 or fee < 0
                        or fill.get("commissionAsset") not in pair.split("-")):
                    raise ValueError("original_trade_evidence_invalid")
                seen_trades.add(trade_id)
                quantities += quantity
                quote_total += quantity * price
            if quantities != executed or abs(quote_total - Decimal(str(order.get("cummulativeQuoteQty", "NaN")))) > Decimal("0.00000001"):
                raise ValueError("original_trade_totals_mismatch")
            accounting = self._historical_exit_accounting(bot_name, pair, order, epoch) if executed else {"source": "zero_execution"}
            evidence.append({"order_sha256": canonical_sha256(order), "accounting": accounting})
            total += executed
        requested = Decimal(str(job.get("requested_quantity", "NaN")))
        if (not requested.is_finite() or requested <= 0 or total != Decimal(str(job.get("executed_quantity", "NaN")))
                or not 0 <= total <= requested
                or (job.get("exchange_order_id") and str(job["exchange_order_id"]) not in seen_orders)):
            raise ValueError("historical_job_totals_mismatch")
        payload = {"schema": "dca-historical-exit-accounted-v1", "bot": bot_name, "pair": pair,
                   "job_id": job["job_id"], "before_episode": str(epoch), "evidence": evidence,
                   "financial_delta": "0"}
        event_id = canonical_sha256({"kind": payload["schema"], "job": job["job_id"], "epoch": str(epoch)})
        if ledger.record_event_once(event_id, payload["schema"], payload,
                                    expected_job=job, expected_attempts=attempts):
            self._audit("historical_exit_accounting_proved", bot=bot_name, pair=pair,
                        proof_sha256=canonical_sha256(payload), financial_delta="0")

    def _flatten(self, snapshot: Dict[str, Any], bot_name: str = "") -> Dict[str, Any]:
        pair = snapshot["pair"]
        step_size, minimum_notional = self._lot_filter(pair)
        if bot_name:
            owned, ownership = self._verified_owned_base(
                bot_name, snapshot, step_size,
            )
        else:
            owned = max(Decimal(snapshot["net_base"]), Decimal("0"))
            ownership = {
                "source": "latest_net_base", "computed": str(owned),
                "contract": str(owned), "difference": "0", "verified": True,
            }
        mark_price = Decimal(snapshot["mark_price"])
        amount = (owned / step_size).to_integral_value(rounding=ROUND_DOWN) * step_size
        if amount <= 0 or amount * mark_price < minimum_notional:
            return {
                "status": "dust", "side": "SELL", "amount": str(amount),
                "notional": str(amount * mark_price), "remaining_base": str(owned),
                "exit_complete": True, "ownership": ownership,
            }
        if self.emergency_exchange is None:
            raise RuntimeError("independent Binance emergency client is unavailable")
        base_asset = pair.split("-", 1)[0]
        bot = getattr(self, "state", {}).get("bots", {}).get(bot_name, {})
        recovery = bot.get("recovery") or {}
        recoverable = recovery.get("phase") == EXITING and not bot.get("tripped")
        epoch = recovery.get("triggered_at") if recoverable else bot.get("tripped_at")
        try:
            # The bot-less, ledger-less call remains an offline compatibility
            # entry point. Every deployed bot must have a durable exit epoch.
            offline = not bot_name and getattr(self, "inventory_ledger", None) is None
            epoch_value = Decimal(str(epoch)) if not offline else Decimal("0")
            if not offline and (not epoch_value.is_finite() or epoch_value <= 0):
                raise ValueError("invalid exit epoch")
        except (ValueError, TypeError, ArithmeticError) as exc:
            raise RuntimeError("liquidation requires a valid risk episode timestamp") from exc
        identity = {"bot": bot_name, "pair": pair, "amount": str(amount), "triggered_at": epoch}
        if recoverable:
            identity.update({
                "purpose": "dca_recoverable_exit_v2",
                "triggered_at": format(epoch_value.normalize(), "f"),
                "amount": format(amount.normalize(), "f"),
                "mechanism": recovery.get("mechanism"), "scope": recovery.get("scope"),
            })
        digest = canonical_sha256(identity)
        legacy_digest = canonical_sha256({
            "bot": bot_name, "pair": pair, "amount": str(amount),
            "triggered_at": bot.get("tripped_at"),
        })
        client_order_id = f"inv-{digest[:24]}"
        ledger = getattr(self, "inventory_ledger", None)
        lease_holder = f"dca-live-guard:{bot_name}"
        lease = ledger.lease(base_asset, lease_holder, ttl_seconds=45) if ledger else nullcontext()
        job_id = digest
        resumed_executed = Decimal("0")
        execution_target = amount
        if ledger and bot_name:
            pending = [job for job in ledger.pending_jobs(f"dca:{bot_name}") if ledger.attempts(job["job_id"])]
            if len(pending) > 1:
                raise RuntimeError("multiple unsettled liquidation jobs require reconciliation before selling")
            if pending:
                prior = pending[0]
                resumed_executed = sum((Decimal(str(row.get("executed_quantity") or "0")) for row in ledger.attempts(prior["job_id"])), Decimal("0"))
                execution_target = Decimal(prior["requested_quantity"])
                outstanding = max(execution_target - resumed_executed, Decimal("0"))
                if outstanding <= 0 or outstanding > owned:
                    raise RuntimeError("existing liquidation must be verified before any new sell")
                job_id, client_order_id = prior["job_id"], prior["client_order_id"]
                amount = (outstanding / step_size).to_integral_value(rounding=ROUND_DOWN) * step_size
        with lease:
            if ledger:
                if recoverable and job_id != legacy_digest:
                    legacy = ledger.get_job(legacy_digest)
                    candidates = {legacy_digest: legacy} if legacy is not None else {}
                    for completed in self._completed_exit_jobs(ledger, bot_name, pair):
                        if completed["job_id"] == job_id:
                            continue  # The ordinary same-intent check below rejects replay.
                        try:
                            completed_attempts = ledger.attempts(completed["job_id"])
                            old_times = [Decimal(str(row.get(key)))
                                         for row in [completed, *completed_attempts]
                                         for key in ("created_at", "updated_at")]
                            clearly_old = bool(completed_attempts) and all(
                                value.is_finite() and 0 < value < epoch_value for value in old_times
                            ) and ledger.completed_job_verified(completed) and all(
                                row.get("status") in {"FILLED", "CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"}
                                for row in completed_attempts
                            )
                            old_quantity = Decimal(str(completed["requested_quantity"]))
                            if not old_quantity.is_finite() or old_quantity <= 0:
                                raise ValueError("invalid historical liquidation quantity")
                            same_quantity = old_quantity == amount
                        except (ValueError, TypeError, ArithmeticError):
                            clearly_old, same_quantity = False, False
                        if not clearly_old or same_quantity:
                            candidates[completed["job_id"]] = completed
                    facts = ledger.economic_fills(f"dca:{bot_name}") if candidates else []
                    for legacy in candidates.values():
                        attempts = ledger.attempts(legacy["job_id"])
                        try:
                            timestamps = [Decimal(str(row.get(key)))
                                          for row in [legacy, *attempts]
                                          for key in ("created_at", "updated_at")]
                            executed = Decimal(str(legacy.get("executed_quantity")))
                            requested = Decimal(str(legacy.get("requested_quantity")))
                            historical = bool(
                                legacy.get("scope") == f"dca:{bot_name}"
                                and legacy.get("pair") == pair and legacy.get("asset") == base_asset
                                and ledger.completed_job_verified(legacy) and attempts
                                and executed.is_finite() and requested.is_finite()
                                and 0 <= executed <= requested and requested > 0
                                and all(value.is_finite() and 0 < value < epoch_value for value in timestamps)
                                and all(row.get("status") in {
                                    "FILLED", "CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"
                                } for row in attempts)
                                and sum((Decimal(str(row.get("executed_quantity"))) for row in attempts), Decimal("0"))
                                == Decimal(str(legacy.get("executed_quantity")))
                                and sum((Decimal(fill["quantity"]) for fill in facts
                                         if fill["job_id"] == legacy["job_id"] and fill["pair"] == pair and fill["side"] == "SELL"), Decimal("0"))
                                == Decimal(str(legacy.get("executed_quantity")))
                            )
                        except (ValueError, TypeError, ArithmeticError):
                            historical = False
                        if not historical:
                            try:
                                self._prove_historical_exit(bot_name, pair, legacy, attempts, epoch_value)
                            except Exception as exc:
                                code = str(exc) if isinstance(exc, ValueError) and str(exc).isidentifier() else type(exc).__name__
                                raise RuntimeError(
                                    "legacy liquidation requires risk-episode reconciliation before any new sell: "
                                    + code
                                ) from exc
                balances = self.emergency_exchange.account_balances()
                total = balances.get(base_asset, {}).get("total", Decimal("0"))
                free = balances.get(base_asset, {}).get("free", Decimal("0"))
                if owned > total + step_size:
                    raise RuntimeError(
                        f"DCA owned {base_asset} {owned} exceeds exchange total {total}"
                    )
                if free + step_size < amount:
                    raise RuntimeError(
                        f"DCA owned {base_asset} is locked or not currently sellable"
                    )
                ledger.assert_exit_allowed(
                    asset=base_asset, exchange_total=total,
                    owner_key=f"dca:{bot_name}", requested_quantity=amount,
                    tolerance=step_size,
                )
                job = ledger.start_job(
                    job_id=job_id, asset=base_asset, scope=f"dca:{bot_name}",
                    pair=pair, requested_quantity=amount,
                    client_order_id=client_order_id,
                )
                if job.get("status") == "COMPLETED":
                    if not ledger.completed_job_verified(job):
                        raise RuntimeError(
                            f"completed DCA liquidation job {job_id} lacks verification"
                        )
                    # Current ownership already includes durable economic fills.
                    # A historical completion is never a new fill to subtract
                    # again, nor permission to submit another order on restart.
                    raise RuntimeError(
                        "completed liquidation requires reconciled ownership before any new sell"
                    )
            try:
                if ledger:
                    response = execute_market_liquidation(
                        exchange=self.emergency_exchange, ledger=ledger,
                        job_id=job_id, pair=pair, side="SELL",
                        target_quantity=execution_target, client_order_id=client_order_id,
                        step_size=step_size, minimum_notional=minimum_notional,
                        mark_price=mark_price, lease_asset=base_asset,
                        lease_holder=lease_holder,
                    )
                    metrics = self._emergency_fill_metrics(pair, "SELL", response)
                    ledger.finish_job(
                        job_id, status="EXECUTED_PENDING_VERIFICATION",
                        exchange_order_id=str(response.get("orderId", "")),
                        executed_quantity=response.get("executedQty", "0"),
                        quote_quantity=response.get("cummulativeQuoteQty", "0"),
                        fee_quote=metrics["fee_quote"], fee_details=metrics["fee_details"],
                    )
                    if resumed_executed:
                        # Current balance is not the original pre-order balance.
                        # Do not invent one; the next cycle verifies actual
                        # trade facts against the reconciled current ownership.
                        return {
                            "status": "filled", "side": "SELL", "amount": str(amount),
                            "executed_qty": str(Decimal(response["executedQty"]) - resumed_executed),
                            "remaining_base": str(max(owned - Decimal(response["executedQty"]) + resumed_executed, Decimal("0"))),
                            "exit_complete": False, "ownership": ownership,
                            "client_order_id": client_order_id, "verification_pending": True,
                        }
                    verification = verify_market_liquidation(
                        exchange=self.emergency_exchange, pair=pair,
                        response=response, requested_quantity=amount,
                        before_total=total, step_size=step_size,
                        minimum_notional=minimum_notional,
                        mark_price=mark_price,
                        ledger=ledger, lease_asset=base_asset,
                        lease_holder=lease_holder,
                    )
                else:
                    response = self._idempotent_market_order(
                        pair, "SELL", amount, client_order_id
                    )
                    verification = None
                metrics = self._emergency_fill_metrics(pair, "SELL", response)
                if ledger:
                    if not all(verification.get(key) is True for key in (
                        "order_verified", "balance_verified", "no_active_orders", "requested_quantity_verified"
                    )):
                        ledger.finish_job(job_id, status="EXECUTED_PENDING_VERIFICATION", verification=verification,
                                          exchange_order_id=str(response.get("orderId", "")),
                                          executed_quantity=response.get("executedQty", "0"),
                                          quote_quantity=response.get("cummulativeQuoteQty", "0"),
                                          fee_quote=metrics["fee_quote"], fee_details=metrics["fee_details"])
                        raise RuntimeError("executed liquidation is accounted; four-part verification pending")
                    ledger.finish_job(
                        job_id, status="COMPLETED",
                        exchange_order_id=str(response.get("orderId", "")),
                        executed_quantity=response.get("executedQty", "0"),
                        quote_quantity=response.get("cummulativeQuoteQty", "0"),
                        fee_quote=metrics.get("fee_quote", "0"),
                        fee_details=metrics.get("fee_details", []),
                        verification=verification,
                    )
            except Exception as exc:
                if ledger:
                    ledger.finish_job(job_id, status="FAILED", error=repr(exc))
                raise
        executed = Decimal(str(response.get("executedQty", "0")))
        remaining = max(owned - executed, Decimal("0"))
        if bot_name and not (ledger and ledger.economic_fills(f"dca:{bot_name}") and response.get("fills")
                             and all(fill.get("tradeId") is not None for fill in response["fills"])):
            adjustment = {
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "pair": pair,
                "side": "SELL",
                "client_order_id": client_order_id,
                "order_id": str(response.get("orderId", "")),
                "executed_qty": str(response.get("executedQty", "0")),
                "cummulative_quote_qty": str(
                    response.get("cummulativeQuoteQty", "0")
                ),
                **metrics,
            }
            adjustments = self.state["bots"].setdefault(bot_name, {}).setdefault(
                "emergency_adjustments", []
            )
            if not any(
                str(row.get("client_order_id", "")) == client_order_id
                for row in adjustments
            ):
                adjustments.append(adjustment)
            self._save()
        return {
            "status": "filled",
            "side": "SELL",
            "amount": str(amount),
            "order_id": str(response.get("orderId", "")),
            "executed_qty": str(response.get("executedQty", "0")),
            "remaining_base": str(remaining),
            "exit_complete": bool(
                remaining <= 0 or remaining * mark_price < minimum_notional
            ),
            "client_order_id": client_order_id,
            "verification": verification,
            "ownership": ownership,
            **metrics,
        }

    def _recover_pending_exit_fills(self, now: float) -> None:
        """Read-only exchange recovery before the ownership gate; never submits orders."""
        ledger = getattr(self, "inventory_ledger", None)
        if not ledger or self.emergency_exchange is None:
            return
        if now - getattr(self, "_fill_recovery_checked_at", 0) < 15:
            return
        self._fill_recovery_checked_at = now
        for pair, spec in LIVE_PAIRS.items():
            for job in ledger.pending_jobs(f"dca:{spec.bot_name}"):
                if not ledger.attempts(job["job_id"]):
                    continue
                try:
                    prior_trade_ids = {row["trade_id"] for row in ledger.economic_fills(f"dca:{spec.bot_name}")}
                    total_qty, total_quote, total_fee = Decimal("0"), Decimal("0"), Decimal("0")
                    details = []
                    for attempt in ledger.attempts(job["job_id"]):
                        order = self.emergency_exchange.order_by_client_id(pair, attempt["client_order_id"])
                        if order is None:
                            raise RuntimeError("original emergency order not yet queryable; no new order permitted")
                        if Decimal(str(order.get("executedQty", "0"))) > 0:
                            if order.get("side", "SELL") != "SELL":
                                raise RuntimeError("liquidation order side mismatch")
                            ledger.record_economic_fills(job["job_id"], order, side="SELL")
                            metrics = self._emergency_fill_metrics(pair, "SELL", order)
                            total_qty += Decimal(str(order["executedQty"]))
                            total_quote += Decimal(str(order["cummulativeQuoteQty"]))
                            total_fee += Decimal(metrics["fee_quote"])
                            details.extend(metrics["fee_details"])
                        ledger.finish_attempt(job_id=job["job_id"], sequence=attempt["sequence"],
                                              status=order["status"], response=order)
                    if total_qty > 0:
                        ledger.finish_job(job["job_id"], status="EXECUTED_PENDING_VERIFICATION",
                                          exchange_order_id=str(order["orderId"]), executed_quantity=total_qty,
                                          quote_quantity=total_quote, fee_quote=total_fee, fee_details=details,
                                          error=job.get("error") or "")
                        snapshot = self._snapshot(spec.bot_name, pair)
                        if snapshot:
                            bot = self.state["bots"].setdefault(spec.bot_name, {})
                            bot["latest"] = snapshot
                            bot.setdefault("equity_ledger", {}).update({
                                "schema": "dca-equity-ledger-v1", "owned_base": snapshot["owned_base"],
                                "reconciliation_status": snapshot["reconciliation_status"],
                                "observed_at": snapshot["observed_at"],
                            })
                            self._save()
                            recovered_ids = [row["trade_id"] for row in ledger.economic_fills(f"dca:{spec.bot_name}") if row["trade_id"] not in prior_trade_ids]
                            if recovered_ids:
                                self._audit("emergency_economic_fills_recovered", bot=spec.bot_name, pair=pair,
                                            job_id=job["job_id"], trade_ids=recovered_ids,
                                            executed_quantity=str(total_qty), quote_quantity=str(total_quote),
                                            fee_quote=str(total_fee), action="account_confirmed_fills_no_new_order")
                except Exception as exc:
                    self.runtime_errors.failure(
                        f"exit_reconciliation:{spec.bot_name}", "清仓退出未完成，成交或库存归属待复核",
                        trading_impact="普通交易保持关闭；只查询原订单及成交，不因复核失败重复卖出。解除条件：成交、归属、余额和活动执行器核验通过。",
                        details={"bot": spec.bot_name, "pair": pair, "reason": str(exc)},
                    )

        try:
            ledger.publish_economic_fills(time.time())
        except Exception as exc:
            self.runtime_errors.failure(
                "economic_fill_export", "已确认成交的只读报告合同发布失败",
                trading_impact="收益报告降级；经济成交账本和保护性退出不受影响。",
                details={"reason": str(exc)},
            )
        else:
            self.runtime_errors.recovered("economic_fill_export", trading_status="成交只读合同已更新")

    def _verify_pending_exit_jobs(self, bot_name: str, snapshot: dict, runtime: dict) -> bool:
        ledger = getattr(self, "inventory_ledger", None)
        if not ledger:
            return True
        pair = snapshot["pair"]
        step, minimum = self._lot_filter(pair)
        owned = Decimal(snapshot["owned_base"])
        for job in ledger.pending_jobs(f"dca:{bot_name}"):
            attempts = ledger.attempts(job["job_id"])
            if not attempts:
                continue
            quantities = Decimal("0")
            order_verified = True
            for attempt in attempts:
                order = self.emergency_exchange.order_by_client_id(pair, attempt["client_order_id"])
                if order is None or order.get("status") not in {"FILLED", "CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"}:
                    order_verified = False
                    continue
                quantities += Decimal(str(order.get("executedQty", "0")))
                if Decimal(str(order.get("executedQty", "0"))) > 0:
                    ledger.record_economic_fills(job["job_id"], order, side="SELL")
            balances = self.emergency_exchange.account_balances()
            account = json.loads(ledger.status_path.read_text(encoding="utf-8"))
            asset = pair.split("-")[0]
            asset_status = account.get("assets", {}).get(asset, {})
            owners = sum((Decimal(str(value)) for value in asset_status.get("owners", {}).values()), Decimal("0"))
            total = Decimal(str(balances.get(asset, {}).get("total", "0")))
            requested = Decimal(job["requested_quantity"])
            verification = {
                "order_verified": order_verified,
                "balance_verified": account.get("sources_healthy") is True and 0 <= time.time() - float(account.get("generated_at", 0)) <= 30
                    and Decimal(str(asset_status.get("ownership_deficit", "0"))) == 0 and owners <= total,
                "no_active_orders": bool(runtime.get("terminal")) and not self.emergency_exchange.open_orders(pair),
                "requested_quantity_verified": quantities <= requested and (requested - quantities < step or (requested - quantities) * Decimal(snapshot["mark_price"]) < minimum)
                    and owned >= 0 and (owned < step or owned * Decimal(snapshot["mark_price"]) < minimum),
                "after_total": str(total), "reconciled_owners": str(owners), "checked_at": time.time(),
                "verification_mode": "recovered_trade_facts_and_current_ownership",
            }
            passed = all(verification[key] is True for key in ("order_verified", "balance_verified", "no_active_orders", "requested_quantity_verified"))
            ledger.finish_job(job["job_id"], status="COMPLETED" if passed else "EXECUTED_PENDING_VERIFICATION",
                              exchange_order_id=job.get("exchange_order_id") or "", executed_quantity=quantities,
                              quote_quantity=job.get("quote_quantity") or "0", fee_quote=job.get("fee_quote") or "0",
                              fee_details=json.loads(job.get("fee_details") or "[]"), error=job.get("error") or "", verification=verification)
            if not passed:
                return False
        return True

    @staticmethod
    def _items(payload: Any) -> list[Dict[str, Any]]:
        """Normalize the list wrappers used by different API releases."""
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if not isinstance(payload, dict):
            return []
        for key in ("data", "items", "containers", "result", "response"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
            if isinstance(value, dict):
                nested = Guard._items(value)
                if nested:
                    return nested
        return []

    def _actual_instances(self, bot_name: str) -> list[str]:
        instances = []
        for item in self._items(self.api.active_containers(bot_name)):
            name = str(item.get("name", "")).lstrip("/")
            if name == bot_name or name.startswith(f"{bot_name}-"):
                instances.append(name)
        return sorted(set(instances))

    @staticmethod
    def _mqtt_bot_running(payload: Any, instance_name: str) -> bool:
        node = payload.get("data", payload) if isinstance(payload, dict) else {}
        if not isinstance(node, dict):
            return False
        value = node.get(instance_name)
        if not isinstance(value, dict):
            return False
        return str(value.get("status", "")).lower() in {
            "running", "started", "starting"
        }

    @staticmethod
    def _mqtt_stop_confirmed(
        payload: Any, instance_name: str, requested_at: float
    ) -> bool:
        node = payload.get("data", payload) if isinstance(payload, dict) else {}
        value = node.get(instance_name) if isinstance(node, dict) else None
        if not isinstance(value, dict):
            return False
        if str(value.get("status", "")).lower() == "stopped":
            return True
        # The process intentionally keeps MQTT alive after stopping the
        # strategy. Its command acknowledgement is published in general_logs.
        return any(
            float(record.get("timestamp", 0)) >= requested_at - 1
            and "Hummingbot stopped." in str(record.get("msg", ""))
            for record in value.get("general_logs", [])
            if isinstance(record, dict)
        )

    def _instance_database(self, instance_name: str) -> Optional[Path]:
        exact = (
            self.bots_path / "instances" / instance_name / "data"
            / f"{instance_name}.sqlite"
        )
        return exact if exact.exists() else None

    def _wait_for_instance_terminal(
        self, instance_name: str, database: Optional[Path], requested_at: float
    ) -> Dict[str, Any]:
        timeout = max(10, int(os.getenv("DCA_LIVE_STOP_CONFIRM_SECONDS", "30")))
        deadline = time.monotonic() + timeout
        last: Dict[str, Any] = {}
        while time.monotonic() <= deadline:
            mqtt_stop_confirmed = self._mqtt_stop_confirmed(
                self.api.status(), instance_name, requested_at
            )
            counts = self._executor_counts(database) if database is not None else None
            database_terminal = counts is not None and all(
                counts[key] == 0
                for key in (
                    "active_buy_executors",
                    "trading_buy_executors",
                    "active_sell_executors",
                    "trading_sell_executors",
                    "open_orders",
                )
            )
            last = {
                "instance": instance_name,
                "mqtt_stop_confirmed": mqtt_stop_confirmed,
                "database": str(database) if database is not None else None,
                "database_terminal": database_terminal,
                "executor_counts": counts,
            }
            if mqtt_stop_confirmed and database_terminal:
                return last
            time.sleep(1)
        raise RuntimeError(
            f"bot terminal confirmation timed out after {timeout}s: {last}"
        )

    def _active_order_ids(self, pair: str) -> list[str]:
        identifiers = []
        for item in self._items(self.api.active_orders(pair)):
            order_pair = str(item.get("trading_pair", pair)).upper()
            if order_pair and order_pair != pair.upper():
                continue
            identifier = item.get("client_order_id") or item.get("order_id") or item.get("id")
            if identifier:
                identifiers.append(str(identifier))
        return sorted(set(identifiers))

    @staticmethod
    def _stop_succeeded(response: Any) -> bool:
        if not isinstance(response, dict):
            return False
        if response.get("success") is True:
            return True
        return Guard._stop_succeeded(response.get("response"))

    def _secure_stop(self, bot_name: str, pair: str) -> Dict[str, Any]:
        """Stop a bot with independent exchange and Docker fallbacks."""
        if self.emergency_exchange is None or self.emergency_docker is None:
            raise RuntimeError("independent emergency clients are unavailable")
        discovery_errors = []
        instances = set(self.emergency_docker.matching_containers(bot_name))
        try:
            instances.update(self._actual_instances(bot_name))
        except Exception as exc:
            discovery_errors.append(repr(exc))
        result: Dict[str, Any] = {
            "logical_bot_name": bot_name,
            "resolved_instances": sorted(instances),
            "discovery_errors": discovery_errors,
            "graceful_stops": [],
            "terminal_confirmations": [],
            "cancelled_order_ids": [],
            "container_stops": [],
            "emergency_path_used": False,
        }
        candidates = [bot_name, *result["resolved_instances"]]
        successful_instances = set()
        stop_requested_at: Dict[str, float] = {}
        for candidate in dict.fromkeys(candidates):
            try:
                stop_requested_at[candidate] = time.time()
                response = self.api.stop_bot(candidate)
                succeeded = self._stop_succeeded(response)
                result["graceful_stops"].append({
                    "name": candidate,
                    "succeeded": succeeded,
                    "response": response,
                })
                if succeeded and candidate in result["resolved_instances"]:
                    successful_instances.add(candidate)
            except Exception as exc:
                result["graceful_stops"].append({
                    "name": candidate,
                    "succeeded": False,
                    "error": repr(exc),
                })

        for instance in result["resolved_instances"]:
            if instance not in successful_instances:
                continue
            try:
                result["terminal_confirmations"].append(
                    self._wait_for_instance_terminal(
                        instance,
                        self._instance_database(instance),
                        stop_requested_at[instance],
                    )
                )
            except Exception as exc:
                result["terminal_confirmations"].append(
                    {"instance": instance, "confirmed": False, "error": repr(exc)}
                )

        unresolved = sorted(set(result["resolved_instances"]) - successful_instances)
        terminal_failed = any(
            item.get("confirmed") is False or item.get("database_terminal") is False
            for item in result["terminal_confirmations"]
        )
        result["emergency_path_used"] = bool(unresolved or terminal_failed)

        # Binance, not the orchestration API, is authoritative. Cancel all
        # orders for this isolated pair before terminating the process. This
        # remains available when MQTT and Hummingbot API are unavailable.
        exchange_orders = self.emergency_exchange.open_orders(pair)
        result["cancelled_order_ids"] = [
            str(item.get("clientOrderId") or item.get("orderId"))
            for item in exchange_orders
        ]
        if exchange_orders:
            self.emergency_exchange.cancel_all_orders(pair)

        # Stop through the Docker Engine socket, independently of MQTT and the
        # Hummingbot orchestration service. Stopping after exchange cancellation
        # prevents the bot from recreating orders during the final check.
        for instance in result["resolved_instances"]:
            response = self.emergency_docker.stop(instance)
            result["container_stops"].append(
                {"name": instance, "channel": "docker_socket", "response": response}
            )

        remaining_orders = self.emergency_exchange.open_orders(pair)
        for _ in range(5):
            if not remaining_orders:
                break
            time.sleep(1)
            self.emergency_exchange.cancel_all_orders(pair)
            remaining_orders = self.emergency_exchange.open_orders(pair)
        if remaining_orders:
            raise RuntimeError(
                f"active exchange orders remain for {bot_name}: {remaining_orders}"
            )

        live_instances = self.emergency_docker.matching_containers(bot_name)
        for _ in range(5):
            if not live_instances:
                break
            time.sleep(1)
            live_instances = self.emergency_docker.matching_containers(bot_name)
        if live_instances:
            raise RuntimeError(
                f"Docker instances remain for {bot_name}: {live_instances}"
            )
        result["verified_no_active_orders"] = True
        result["verified_mqtt_and_database_terminal"] = not unresolved and not terminal_failed
        result["verified_no_live_instances"] = True
        return result

    def _managed_base_target(self, pair: str) -> Decimal:
        """Return the deployment-audited base allocation; never use account-wide balance."""
        payload = json.loads(self.managed_inventory_path.read_text(encoding="utf-8"))
        value = payload.get("pairs", {}).get(pair, {}).get("managed_base")
        if value is None:
            raise RuntimeError(f"managed base ownership is not recorded for {pair}")
        amount = Decimal(str(value))
        if amount <= 0:
            raise RuntimeError(f"managed base ownership is invalid for {pair}")
        return amount

    def _owned_base(self, bot_name: str, snapshot: Dict[str, Any]) -> Decimal:
        """Return DCA-owned base from the single accounting identity.

        ``_snapshot`` already folds every persisted emergency adjustment into
        ``net_base``.  Adding ``emergency_adjustments`` again here understates
        a SELL residual (and overstates a BUY residual), which can incorrectly
        mark an exit complete.  The account-level inventory ledger uses this
        same target-plus-net identity.
        """
        bot = self.state["bots"].setdefault(bot_name, {})
        target = Decimal(str(bot.get("managed_base_target", "0")))
        if target <= 0:
            target = self._managed_base_target(str(snapshot["pair"]))
            bot["managed_base_target"] = str(target)
        return max(
            target + Decimal(str(snapshot["net_base"])),
            Decimal("0"),
        )

    def _verified_owned_base(
        self, bot_name: str, snapshot: Dict[str, Any], step_size: Decimal,
        *, observed_at: Optional[float] = None,
    ) -> tuple[Decimal, Dict[str, Any]]:
        """Cross-check DCA ownership against the fresh account contract.

        Tests and old offline tools that do not configure a unified ledger keep
        the local accounting result.  Production always has the ledger and is
        fail-closed on stale, deficient, or divergent ownership evidence.
        """
        computed = self._owned_base(bot_name, snapshot)
        ledger = getattr(self, "inventory_ledger", None)
        if ledger is None:
            return computed, {
                "source": "dca_target_plus_latest_net_base",
                "computed": str(computed), "contract": str(computed),
                "difference": "0", "verified": True,
            }
        status = json.loads(ledger.status_path.read_text(encoding="utf-8"))
        now = time.time() if observed_at is None else float(observed_at)
        generated_at = float(status.get("generated_at") or 0)
        if status.get("schema") != "account-inventory-status-v3":
            raise RuntimeError("unified inventory contract schema is invalid")
        if status.get("sources_healthy") is not True:
            raise RuntimeError("unified inventory ownership sources are unhealthy")
        if generated_at <= 0 or now - generated_at > INVENTORY_OWNERSHIP_MAX_AGE_SECONDS:
            raise RuntimeError("unified inventory contract is stale")
        base_asset = str(snapshot["pair"]).split("-", 1)[0]
        asset = status.get("assets", {}).get(base_asset)
        if not isinstance(asset, dict):
            raise RuntimeError(f"unified inventory contract is missing {base_asset}")
        deficit = Decimal(str(asset.get("ownership_deficit", "0")))
        if deficit > 0:
            raise RuntimeError(f"unified inventory ownership deficit for {base_asset}: {deficit}")
        owner_key = f"dca:{bot_name}"
        owners = asset.get("owners", {})
        if owner_key not in owners:
            raise RuntimeError(f"unified inventory contract is missing owner {owner_key}")
        contracted = Decimal(str(owners[owner_key]))
        difference = abs(contracted - computed)
        if difference > step_size:
            raise RuntimeError(
                f"DCA ownership mismatch for {base_asset}: "
                f"computed={computed} contract={contracted} step={step_size}"
            )
        return min(computed, contracted), {
            "source": "account_inventory_status",
            "computed": str(computed), "contract": str(contracted),
            "difference": str(difference), "verified": True,
            "generated_at": generated_at, "evidence_sha256": status.get("evidence_sha256", ""),
            "owner_key": owner_key,
        }

    def _trigger_recoverable(
        self, bot_name: str, snapshot: Dict[str, Any], *, mechanism: str,
        scope: str, trigger_value: Any, reason: str,
    ) -> None:
        bot = self.state["bots"].setdefault(bot_name, {})
        current = normalize_state(bot.get("recovery"))
        rank = {"technical": 0, "position": 1, "strategy": 2, "portfolio": 3}
        if current["phase"] != ACTIVE and rank.get(scope, -1) > rank.get(effective_recovery_scope(current), -1):
            # Keep the original exit identity. More severe risk can only extend
            # recovery constraints, never reset a pending order or its epoch.
            current["recovery_constraints"] = {
                "scope": scope, "mechanism": mechanism, "trigger_value": str(trigger_value),
                "reason": reason, "observed_at": time.time(),
            }
            if current["phase"] == COOLDOWN and current.get("exit_completed_at"):
                current["cooldown_until"] = max(float(current.get("cooldown_until") or 0),
                    float(current["exit_completed_at"]) + cooldown_for_scope(scope))
            bot["recovery"] = current
            self._save()
            self._audit("recoverable_risk_constraint_escalated", bot=bot_name, pair=snapshot["pair"], recovery=current)
        pending_reentry = bool(current.get("reentry") or current.get("reentry_filled"))
        if current["phase"] != ACTIVE and not (
            current["phase"] == REENTRY and pending_reentry
            and (mechanism != current.get("mechanism")
                 or mechanism in {"v22_weekly_buy_gate", "btc_v23_owned_exit"})
        ):
            return
        if mechanism == "btc_v23_owned_exit" and rank.get(effective_recovery_scope(current), -1) > rank[scope]:
            scope = effective_recovery_scope(current)
        replacement = trigger_state(
            mechanism=mechanism, scope=scope, now=time.time(),
            trigger_value=trigger_value, signal_price=snapshot["mark_price"], reason=reason,
        )
        self._preserve_reentry_for_exit(bot_name, replacement)
        bot["recovery"] = replacement
        self._audit("recoverable_breaker_triggered", bot=bot_name,
                    pair=snapshot["pair"], recovery=bot["recovery"])
        self._save()

    def _supervise_exit_progress(self, bot_name: str, snapshot: dict, now: float, *, attempted: bool,
                                 error: Exception | None = None) -> None:
        state = self.state["bots"][bot_name]["recovery"]
        progress = state.get("exit_progress", {})
        trigger = state.get("triggered_at")
        if state.get("phase") != EXITING:
            if progress and progress.get("status") != "complete" and state.get("exit_completed_at"):
                progress.update(status="complete", reason="exit_verified", critical=False,
                                manual_action_required=False, next_retry_at=None, blocked_since=None,
                                last_progress_at=now)
                state["exit_progress"] = progress
            return
        if progress.get("episode_triggered_at") != trigger:
            progress = {"episode_triggered_at": trigger, "last_progress_at": float(trigger or now),
                        "retry_count": 0, "notified_levels": []}
        remaining = state.get("remaining_base", {}).get(snapshot["pair"], snapshot.get("owned_base"))
        actual_progress = False
        if remaining is not None:
            value = Decimal(str(remaining))
            previous = progress.get("remaining_base")
            actual_progress = previous is not None and value < Decimal(str(previous))
            progress["remaining_base"] = str(value)
        if state.get("executor_runtime", {}).get("terminal") is True and progress.get("runtime_terminal") is False:
            actual_progress = True
        if "executor_runtime" in state:
            progress["runtime_terminal"] = state["executor_runtime"].get("terminal")
        if actual_progress:
            progress.update(last_progress_at=now, retry_count=0, blocked_since=None, next_retry_at=None)
        reason = ("ownership_reconciliation_pending" if state.get("ownership_reconciliation_pending")
                  else "runtime_untrusted" if state.get("last_runtime_check_error")
                  else "reentry_order_verification_pending" if state.get("reentry_abort_pending")
                  else "executor_exit_pending" if state.get("executor_takeover_stage") == "waiting_for_hummingbot_exit"
                  else "exit_verification_pending")
        if error is not None:
            reason = "exit_step_failed"
            progress["error_type"] = type(error).__name__
        stalled = max(0.0, now - float(progress["last_progress_at"]))
        critical = stalled >= EXIT_FORCE_TAKEOVER_SECONDS
        blocked = stalled >= EXIT_CRITICAL_SECONDS
        progress.update(status="critical" if critical else "blocked" if blocked else "pending",
                        reason=reason, critical=critical, manual_action_required=critical,
                        no_progress_seconds=stalled, observed_at=now)
        if blocked and progress.get("blocked_since") is None:
            progress["blocked_since"] = float(progress["last_progress_at"])
        if attempted and not actual_progress:
            progress["retry_count"] = int(progress.get("retry_count", 0)) + 1
            delay = (2, 5, 10, 30, 60)[min(progress["retry_count"] - 1, 4)]
            progress["next_retry_at"] = now + delay
            escalation_at = float(trigger or now) + EMERGENCY_ESCALATION_SECONDS
            if now < escalation_at:
                progress["next_retry_at"] = min(progress["next_retry_at"], escalation_at)
        state["exit_progress"] = progress
        for level, due in (("delay_10s", blocked), ("manual_60s", critical)):
            if due and level not in progress["notified_levels"]:
                progress["notified_levels"].append(level)
                self._save()
                self._audit("recoverable_exit_manual_intervention" if level == "manual_60s"
                            else "recoverable_exit_progress_stalled", bot=bot_name, pair=snapshot["pair"],
                            reason=reason, recovery=state)

    def _latch_integrity_failure(self, bot_name: str, snapshot: Dict[str, Any], reason: str) -> None:
        bot = self.state["bots"].setdefault(bot_name, {})
        current = normalize_state(bot.get("recovery"))
        if current["phase"] == LATCHED:
            return
        if current["phase"] == EXITING:
            # Retain the original order/episode while tightening its eventual
            # recovery. A new integrity fault must not inherit a technical
            # exit's automatic, zero-delay reentry path.
            constraints = dict(current.get("recovery_constraints") or {})
            escalation = dict(current.get("integrity_escalation") or {})
            reasons = list(escalation.get("reasons") or ([escalation["reason"]] if escalation.get("reason") else []))
            if (reason in reasons and current.get("latch_after_exit") is True
                    and constraints.get("requires_manual_integrity_review") is True):
                return
            observed_at = time.time()
            escalation.setdefault("mechanism", "infrastructure_integrity_breaker")
            escalation.setdefault("reason", reason)
            escalation.setdefault("observed_at", observed_at)
            escalation["reasons"] = list(dict.fromkeys([*reasons, reason]))
            escalation["last_observed_at"] = observed_at
            constraints["requires_manual_integrity_review"] = True
            current.update(latch_after_exit=True, recovery_constraints=constraints, integrity_escalation=escalation)
            previous = bot.get("recovery")
            bot["recovery"] = current
            try:
                self._save()
            except Exception:
                bot["recovery"] = previous  # The next cycle must retry the durable escalation.
                raise
            self._audit("integrity_failure_exit_then_latch", bot=bot_name,
                        pair=snapshot["pair"], reason=reason, integrity_escalation=escalation,
                        exit_identity={key: current.get(key) for key in ("triggered_at", "mechanism", "scope")})
            return
        replacement = trigger_state(
            mechanism="infrastructure_integrity_breaker", scope="infrastructure",
            now=time.time(), trigger_value=reason, signal_price=snapshot["mark_price"],
            reason=reason, latch_after_exit=True,
        )
        self._preserve_reentry_for_exit(bot_name, replacement)
        bot["recovery"] = replacement
        self._audit("integrity_failure_exit_then_latch", bot=bot_name,
                    pair=snapshot["pair"], reason=reason)
        # The integrity latch is a safety boundary.  Persist it immediately so
        # a process crash cannot reopen trading on restart.
        self._save()

    def _record_emergency_fill(self, bot_name: str, pair: str, side: str,
                               response: Dict[str, Any]) -> Dict[str, str]:
        metrics = self._emergency_fill_metrics(pair, side, response)
        self.state["bots"].setdefault(bot_name, {}).setdefault(
            "emergency_adjustments", []
        ).append({
            "recorded_at": datetime.now(timezone.utc).isoformat(), "pair": pair,
            "side": side, "order_id": str(response.get("orderId", "")),
            "executed_qty": str(response.get("executedQty", "0")),
            "cummulative_quote_qty": str(response.get("cummulativeQuoteQty", "0")),
            **metrics,
        })
        return metrics

    def _exit_runtime_status(
        self, snapshot: Dict[str, Any], pair: str,
    ) -> Dict[str, Any]:
        database = Path(str(snapshot.get("database") or ""))
        if not database.is_file():
            raise RuntimeError(f"DCA runtime database is unavailable: {database}")
        counts = self._executor_counts(database)
        exchange_orders = self.emergency_exchange.open_orders(pair)
        active_executors = sum(
            int(counts.get(key, 0)) for key in (
                "active_buy_executors", "trading_buy_executors",
                "active_sell_executors", "trading_sell_executors",
            )
        )
        return {
            "counts": counts,
            "exchange_order_count": len(exchange_orders),
            "active_executors": active_executors,
            "terminal": active_executors == 0 and len(exchange_orders) == 0,
        }

    @staticmethod
    def _exit_verification(
        *, runtime: Dict[str, Any], flatten: Dict[str, Any],
        amount: Decimal, mark: Decimal, minimum_notional: Decimal,
    ) -> Dict[str, Any]:
        verification = flatten.get("verification")
        order_verified = bool(
            flatten.get("status") == "dust"
            or (isinstance(verification, dict) and verification.get("order_verified"))
            or flatten.get("order_id")
        )
        ownership = flatten.get("ownership", {})
        return {
            "order_verified": order_verified,
            "trade_verified": bool(
                flatten.get("status") == "dust"
                or Decimal(str(flatten.get("executed_qty", "0"))) > 0
            ),
            "balance_verified": bool(ownership.get("verified")),
            "runtime_verified": bool(runtime.get("terminal")),
            "residual_below_exchange_minimum": bool(
                amount <= 0 or amount * mark < minimum_notional
            ),
            "ownership": ownership,
            "runtime": runtime,
        }

    @staticmethod
    def _four_part_exit_verified(verification: Dict[str, Any]) -> bool:
        return all(bool(verification.get(key)) for key in (
            "order_verified", "trade_verified", "balance_verified",
            "runtime_verified", "residual_below_exchange_minimum",
        ))

    def _process_recoverable(
        self, bot_name: str, snapshot: Dict[str, Any], *,
        macro: Dict[str, Any], technical: Dict[str, Any], now: float,
        portfolio_all_gates: bool = True,
    ) -> None:
        started_clock = time.monotonic()
        state = self.state["bots"][bot_name].get("recovery", {})
        progress = state.get("exit_progress", {})
        if state.get("phase") == EXITING and progress.get("episode_triggered_at") != state.get("triggered_at"):
            progress = {"episode_triggered_at": state.get("triggered_at"),
                        "last_progress_at": float(state.get("triggered_at") or now),
                        "remaining_base": str(snapshot.get("owned_base", snapshot.get("net_base", "0"))),
                        "retry_count": 0, "notified_levels": []}
            state["exit_progress"] = progress
        attempted = False
        error = None
        try:
            backoff = (state.get("phase") == EXITING
                       and progress.get("episode_triggered_at") == state.get("triggered_at")
                       and now < float(progress.get("next_retry_at") or 0))
            takeover_due = (state.get("executor_takeover_stage") == "waiting_for_hummingbot_exit"
                            and now - float(state.get("triggered_at") or now) >= EXIT_FORCE_TAKEOVER_SECONDS)
            if not backoff or takeover_due:
                attempted = state.get("phase") == EXITING
                self._process_recoverable_step(bot_name, snapshot, macro=macro, technical=technical,
                                               now=now, portfolio_all_gates=portfolio_all_gates)
        except Exception as exc:
            error = exc
            raise
        finally:
            observed_at = now + max(0.0, time.monotonic() - started_clock)
            self._supervise_exit_progress(bot_name, snapshot, observed_at, attempted=attempted, error=error)

    def _process_recoverable_step(
        self, bot_name: str, snapshot: Dict[str, Any], *, macro: Dict[str, Any],
        technical: Dict[str, Any], now: float, portfolio_all_gates: bool = True,
    ) -> None:
        bot = self.state["bots"][bot_name]
        state = normalize_state(bot.get("recovery"))
        if state["phase"] in {ACTIVE, LATCHED}:
            return
        pair = str(snapshot["pair"])
        step, minimum_notional = self._lot_filter(pair)
        mark = Decimal(snapshot["mark_price"])
        if state["phase"] == EXITING:
            bot["action_complete"] = False
            bot["exit_status"] = "pending_verification"
            if (state.get("reentry") or state.get("reentry_filled")) and not state.get("reentry_abort_pending"):
                # Older releases could leave a filled marker in EXITING.
                # Do not treat that marker as evidence authorizing another SELL.
                state["reentry_abort_pending"] = True
                state["legacy_reentry_pending"] = not bool(state.get("reentry"))
                bot["recovery"] = state
                self._save()
            if not self._settle_reentry_before_exit(bot_name, pair):
                return
            state = normalize_state(bot.get("recovery"))
            # Give the in-process executor one short window to complete its
            # market close. The independent channel takes over only after the
            # persisted deadline, preventing a stale double-close race.
            if now - float(state.get("triggered_at") or now) < EMERGENCY_ESCALATION_SECONDS:
                bot["recovery"] = state
                return
            self.emergency_exchange.cancel_all_orders(pair)
            try:
                refreshed = self._snapshot(bot_name, pair)
                if refreshed is not None:
                    snapshot = refreshed
                    mark = Decimal(snapshot["mark_price"])
            except Exception as exc:
                self._audit("exit_snapshot_refresh_failed", bot=bot_name,
                            pair=pair, error=repr(exc))
            elapsed = now - float(state.get("triggered_at") or now)
            try:
                runtime = self._exit_runtime_status(snapshot, pair)
            except Exception as exc:
                state["executor_takeover_stage"] = "runtime_untrusted"
                state["last_runtime_check_error"] = repr(exc)
                bot["recovery"] = state
                return
            if not runtime["terminal"]:
                state["executor_takeover_stage"] = "waiting_for_hummingbot_exit"
                state["executor_runtime"] = runtime
                state["executor_wait_started_at"] = state.get(
                    "executor_wait_started_at"
                ) or now
                if elapsed < EXIT_FORCE_TAKEOVER_SECONDS:
                    bot["recovery"] = state
                    return
                stop = self._secure_stop(bot_name, pair)
                state["executor_takeover_stage"] = "guard_takeover_after_60s"
                state["takeover_stop"] = stop
                state["latch_after_exit"] = True
                refreshed = self._snapshot(bot_name, pair)
                if refreshed is None:
                    state["last_runtime_check_error"] = "post-stop snapshot unavailable"
                    bot["recovery"] = state
                    return
                snapshot = refreshed
                mark = Decimal(snapshot["mark_price"])
                runtime = self._exit_runtime_status(snapshot, pair)
                if not runtime["terminal"]:
                    state["last_runtime_check_error"] = "runtime remained active after secure stop"
                    bot["recovery"] = state
                    return
            else:
                state["executor_takeover_stage"] = "guard_reconciliation"

            state["exit_attempts"] = int(state.get("exit_attempts", 0)) + 1
            state["reconciliation_checks"] = state["exit_attempts"]
            if getattr(self, "inventory_ledger", None):
                state["exit_order_attempts"] = sum(len(self.inventory_ledger.attempts(job["job_id"])) for job in self.inventory_ledger.pending_jobs(f"dca:{bot_name}"))
            try:
                flatten = self._flatten(snapshot, bot_name)
            except Exception as exc:
                state["ownership_reconciliation_pending"] = True
                state["ownership_reconciliation_error"] = repr(exc)
                if getattr(self, "runtime_errors", None):
                    self.runtime_errors.failure(
                        f"exit_reconciliation:{bot_name}", "清仓退出未完成，成交或库存归属待复核",
                        trading_impact="本机器人普通交易关闭；正在核对原订单、成交和余额。核验通过且残余不可成交后进入原冷却流程，不直接恢复交易。",
                        details={"bot": bot_name, "pair": pair, "phase": "EXITING", "checks": state["reconciliation_checks"], "reason": str(exc)},
                    )
                if not state.get("ownership_reconciliation_alerted"):
                    state["ownership_reconciliation_alerted"] = True
                    self._audit(
                        "recoverable_ownership_reconciliation_wait", bot=bot_name,
                        pair=pair, error=repr(exc), recovery=state,
                    )
                bot["recovery"] = state
                return
            state.pop("ownership_reconciliation_pending", None)
            state.pop("ownership_reconciliation_error", None)
            state["last_flatten_result"] = flatten
            owned = Decimal(str(flatten.get("remaining_base", "0")))
            amount = (owned / step).to_integral_value(rounding=ROUND_DOWN) * step
            state["remaining_base"] = {pair: str(owned)}
            if flatten.get("status") == "filled":
                state["first_exit_order_at"] = state.get("first_exit_order_at") or now
                state["last_exit_fill"] = flatten
                bot["recovery"] = state
                self._audit(
                    "recoverable_residual_inventory_exit_submitted",
                    bot=bot_name, pair=pair, recovery=state, flatten=flatten,
                )
                return
            verification = self._exit_verification(
                runtime=runtime, flatten=flatten, amount=amount, mark=mark,
                minimum_notional=minimum_notional,
            )
            state["exit_verification"] = verification
            final_verified = self._four_part_exit_verified(verification) and self._verify_pending_exit_jobs(bot_name, snapshot, runtime)
            if not final_verified and getattr(self, "runtime_errors", None):
                self.runtime_errors.failure(
                    f"exit_reconciliation:{bot_name}", "清仓退出未完成，成交或库存归属待复核",
                    trading_impact="退出仍待复核；普通交易保持关闭，核验通过后遵守原冷却与其他风控门。",
                    details={"bot": bot_name, "pair": pair, "phase": "EXITING", "checks": state["reconciliation_checks"], "verification": verification},
                )
            if final_verified:
                bot["action_complete"] = True
                bot["exit_status"] = "complete"
                if getattr(self, "runtime_errors", None):
                    self.runtime_errors.recovered(f"exit_reconciliation:{bot_name}", trading_status="成交及归属核验完成，继续遵守原冷却与其他风控门")
                state = mark_exit_complete(
                    state, now=now, remaining_base={pair: owned},
                    execution={"target": "quote_only", "attempts": state["exit_attempts"],
                               "last_fill": state.get("last_exit_fill", {}),
                               "verification": verification,
                               "ownership_source": flatten.get("ownership", {})},
                )
                if state["phase"] == COOLDOWN:
                    state["cooldown_until"] = max(float(state["cooldown_until"]),
                        now + cooldown_for_scope(effective_recovery_scope(state)))
                self._audit("recoverable_exit_complete", bot=bot_name, pair=pair, recovery=state)
            bot["recovery"] = state
            return

        if state.get("reentry") or state.get("reentry_filled"):
            if state["phase"] != REENTRY:
                self._reentry_wait(bot_name, "reentry_evidence_in_wrong_phase")
                return
            allowed = self._reentry_permitted(state, macro, technical, portfolio_all_gates)
            self._run_reentry(bot_name, snapshot, allow_submit=allowed, now=now)
            return

        # A restarted bot can restore connector-tracked orders from its
        # database even though the persisted aggregate controller gate is
        # already closed.  COOLDOWN/REENTRY are quote-only phases: actively
        # remove such residual orders instead of waiting forever for
        # no_runtime_risk to become true.
        residual_orders = self.emergency_exchange.open_orders(pair)
        if residual_orders:
            self.emergency_exchange.cancel_all_orders(pair)
            self._audit(
                "recoverable_residual_orders_cancelled",
                bot=bot_name,
                pair=pair,
                phase=state["phase"],
                order_count=len(residual_orders),
            )
            bot["recovery"] = state
            return
        counts = self._executor_counts(Path(snapshot["database"]))
        no_runtime_risk = all(counts[key] == 0 for key in counts)
        try:
            owned, ownership = self._verified_owned_base(
                bot_name, snapshot, step, observed_at=now,
            )
        except Exception as exc:
            state["ownership_reconciliation_pending"] = True
            state["ownership_reconciliation_error"] = repr(exc)
            bot["recovery"] = state
            return
        amount = (owned / step).to_integral_value(rounding=ROUND_DOWN) * step
        if amount > 0 and amount * mark >= minimum_notional:
            previous_phase = state["phase"]
            original_triggered_at = state.get("triggered_at")
            state.update({
                "phase": EXITING,
                "reentry_filled": False,
                "original_triggered_at": state.get(
                    "original_triggered_at", original_triggered_at
                ),
                "triggered_at": now,
                "exit_completed_at": None,
                "cooldown_until": None,
                "healthy_cycles": 0,
                "reentry_allowed": False,
                "remaining_base": {pair: str(owned)},
                "residual_reconciliation_started_at": now,
                "ownership_source": ownership,
                "executor_takeover_stage": "residual_inventory_detected",
            })
            if not state.get("residual_inventory_alerted"):
                state["residual_inventory_alerted"] = True
                self._audit(
                    "recoverable_residual_inventory_detected", bot=bot_name,
                    pair=pair, phase_from=previous_phase, recovery=state,
                    owned_base=str(owned), tradable_amount=str(amount),
                    notional=str(amount * mark), ownership=ownership,
                )
            bot["recovery"] = state
            return
        state["ownership_source"] = ownership
        state["remaining_base"] = {pair: str(owned)}
        state.pop("ownership_reconciliation_pending", None)
        state.pop("ownership_reconciliation_error", None)
        if state.get("latch_after_exit") and no_runtime_risk:
            state.update(phase=LATCHED, cooldown_until=None, reentry_allowed=False)
            bot["recovery"] = state
            self._save()
            return
        underlying_healthy = bool(macro["healthy"] and technical.get("buy_enabled"))
        gates_allow = self._reentry_permitted(state, macro, technical, portfolio_all_gates)
        previous_phase = state["phase"]
        state = advance_recovery(
            state, now=now, healthy=underlying_healthy and no_runtime_risk,
            gates_allow_reentry=gates_allow,
        )
        if state["phase"] == REENTRY and previous_phase != REENTRY:
            self._audit("recoverable_reentry_ready", bot=bot_name, pair=pair,
                        recovery=state)
        bot["recovery"] = state
        if state.get("reentry_allowed"):
            self._run_reentry(bot_name, snapshot, allow_submit=True, now=now)

    def _trip(self, bot_name: str, reason: str, snapshot: Optional[Dict[str, Any]]) -> None:
        bot_state = self.state["bots"].setdefault(bot_name, {})
        if bot_state.get("manual_exit_required"):
            return
        if bot_state.get("action_complete"):
            return
        observed = time.time()
        signal_price = snapshot.get("mark_price", "") if snapshot else ""
        previous_recovery = bot_state.get("recovery", {})
        bot_state.update({
            "tripped": True, "trip_reason": reason, "tripped_at": observed,
            "recovery": trigger_state(
                mechanism="infrastructure_integrity_breaker", scope="infrastructure",
                now=observed, trigger_value=reason, signal_price=signal_price,
                reason=reason, latched=True,
            ),
        })
        replacement = bot_state["recovery"]
        bot_state["recovery"] = previous_recovery
        self._preserve_reentry_for_exit(bot_name, replacement)
        bot_state["recovery"] = replacement
        self._save()
        try:
            pair = snapshot["pair"] if snapshot is not None else next(
                pair for pair, spec in LIVE_PAIRS.items() if spec.bot_name == bot_name
            )
            stop_response = self._secure_stop(bot_name, pair)
            if not self._settle_reentry_before_exit(bot_name, pair):
                raise RuntimeError("reentry order remains unverified before infrastructure exit")
            # Reconcile after bot-side closes, exchange cancellations and
            # process termination. Never flatten from the pre-stop snapshot:
            # doing so can double-close and create the opposite exposure.
            post_stop_snapshot = None
            for _ in range(5):
                post_stop_snapshot = self._snapshot(bot_name, pair)
                if post_stop_snapshot is not None:
                    break
                time.sleep(1)
            if post_stop_snapshot is None:
                raise RuntimeError("post-stop strategy inventory could not be read")
            flatten_response = self._flatten(post_stop_snapshot, bot_name)
            if not bool(flatten_response.get("exit_complete")):
                raise RuntimeError(
                    f"DCA inventory exit remains incomplete: {flatten_response}"
                )
            reconciled_snapshot = self._snapshot(bot_name, pair)
            if getattr(self, "inventory_ledger", None) and self.inventory_ledger.pending_jobs(f"dca:{bot_name}"):
                if reconciled_snapshot is None or not self._verify_pending_exit_jobs(
                    bot_name, reconciled_snapshot, self._exit_runtime_status(reconciled_snapshot, pair)
                ):
                    raise RuntimeError("infrastructure exit economic fills accounted; final verification pending")
            recovery = normalize_state(bot_state.get("recovery"))
            recovery.update({
                "exit_completed_at": time.time(),
                "remaining_base": {
                    pair: str(flatten_response.get("remaining_base", "0"))
                },
            })
            bot_state.update({
                "action_complete": True,
                "exit_status": "complete",
                "stop_response": stop_response,
                "flatten_response": flatten_response,
                "post_stop_snapshot": post_stop_snapshot,
                "reconciled_snapshot": reconciled_snapshot,
                "recovery": recovery,
            })
            self._audit("circuit_breaker_complete", bot=bot_name, reason=reason,
                        snapshot=snapshot, post_stop_snapshot=post_stop_snapshot,
                        reconciled_snapshot=reconciled_snapshot,
                        stop=stop_response, flatten=flatten_response)
            self._notify(
                f"DCA LIVE CIRCUIT BREAKER: {bot_name}\n"
                f"Reason: {reason}\nBot stopped, orders cancelled, inventory restore submitted."
            )
        except Exception as exc:
            bot_state["action_complete"] = False
            bot_state["last_action_error"] = repr(exc)
            self._audit("circuit_breaker_action_failed", bot=bot_name, reason=reason, error=repr(exc))
            self._notify(f"DCA LIVE CIRCUIT BREAKER ACTION FAILED: {bot_name}\n{exc}")
        finally:
            self._save()

    def cycle(self, *, risk_actions_enabled: bool = True) -> None:
        snapshots: Dict[str, Dict[str, Any]] = {}
        now = time.time()
        self._observe_v22_contract(now)
        self._recover_pending_exit_fills(now)
        self._reconcile_account_inventory(risk_actions_enabled=risk_actions_enabled)
        self._cycle_api_status = self.api.status()
        status_text = json.dumps(self._cycle_api_status, ensure_ascii=True)
        mechanisms = getattr(self, "mechanisms", {})
        for pair, spec in LIVE_PAIRS.items():
            # A stopped but deployed bot still has a live controller YAML that
            # must be fail-closed before the process is restarted.  Requiring
            # it to appear in MQTT status created a startup race where stale
            # permissive gates were loaded before the Guard could correct them.
            if spec.bot_name not in status_text and self._database(spec.bot_name) is None:
                continue
            bot_state = self.state["bots"].setdefault(spec.bot_name, {
                "pair": pair,
                "started_at": now,
                "tripped": False,
                "action_complete": False,
                "recovery": active_state(),
            })
            bot_state["recovery"] = normalize_state(bot_state.get("recovery"))
            snapshot = self._snapshot(spec.bot_name, pair)
            if snapshot is None:
                continue
            snapshots[spec.bot_name] = snapshot
            raw_pnl = Decimal(snapshot["pnl_quote"])
            if bot_state.get("equity_accounting_version") != "owned-inventory-mtm-v1":
                bot_state["retired_pnl_offset_quote"] = str(
                    bot_state.get("pnl_offset_quote", "0")
                )
                bot_state["pnl_offset_quote"] = "0"
                bot_state["pnl_offset_pending"] = False
                bot_state["equity_accounting_version"] = "owned-inventory-mtm-v1"
            if bot_state.pop("pnl_offset_pending", False):
                bot_state["pnl_offset_quote"] = str(-raw_pnl)
            pnl = raw_pnl + Decimal(str(bot_state.get("pnl_offset_quote", "0")))
            snapshot["raw_pnl_quote"] = str(raw_pnl)
            snapshot["pnl_quote"] = str(pnl)
            equity = STRATEGY_BUDGET_QUOTE + pnl
            bot_state["equity_ledger"] = {
                "schema": "dca-equity-ledger-v1",
                "capital_baseline_quote": str(STRATEGY_BUDGET_QUOTE),
                "quote_balance": str(snapshot.get("quote_balance", "0")),
                "owned_base": str(snapshot.get("owned_base", "0")),
                "owned_inventory_mtm_quote": str(
                    snapshot.get("owned_inventory_mtm_quote", "0")
                ),
                "equity": str(equity),
                "fees_quote": str(snapshot.get("fees_quote", "0")),
                "equity_source": snapshot.get("equity_source"),
                "reconciliation_status": snapshot.get("reconciliation_status"),
                "database_event_at": snapshot.get("database_event_at"),
                "observed_at": snapshot.get("observed_at"),
            }
            peak = max(
                STRATEGY_BUDGET_QUOTE,
                Decimal(str(bot_state.get("peak_equity", STRATEGY_BUDGET_QUOTE))),
                equity,
            )
            drawdown = (peak - equity) / peak if peak > 0 else Decimal("0")
            snapshot.update({
                "equity": str(equity), "peak_equity": str(peak),
                "drawdown_pct": str(drawdown),
                "executor_counts": self._executor_counts(Path(snapshot["database"])),
            })
            bot_state["peak_equity"] = str(peak)
            bot_state["latest"] = snapshot
            if risk_actions_enabled and bot_state.get("tripped"):
                if (
                    not bot_state.get("action_complete")
                    and not bot_state.get("manual_exit_required")
                ):
                    self._trip(spec.bot_name, bot_state.get("trip_reason", "retry"), snapshot)
                continue
            stop_event, cursor_migrated = self._consume_position_stop_event(
                bot_state, snapshot
            )
            if cursor_migrated:
                self._audit(
                    "POSITION_STOP_CURSOR_BASELINED",
                    bot=spec.bot_name,
                    pair=pair,
                    cursor_schema=STOP_LOSS_EVENT_CURSOR_SCHEMA,
                    executor_id=bot_state.get("last_position_stop_event_id"),
                    event_at=bot_state.get("last_position_stop_seen", 0),
                )
            if stop_event is not None and stop_event.get("side") == "sell":
                bot_state["sell_stop_recovery_event"] = dict(stop_event)
            if (
                risk_actions_enabled
                and mechanisms.get("position_protection", True)
                and stop_event is not None
                and bot_state["recovery"]["phase"] == ACTIVE
            ):
                self._trigger_recoverable(
                    spec.bot_name, snapshot, mechanism="position_protection",
                    scope="position", trigger_value="5%",
                    reason=(
                        "executor_stop_loss:"
                        f"{stop_event.get('executor_id') or 'unknown'}"
                    ),
                )
            strategy_loss_enabled = mechanisms.get("strategy_loss_breaker", True)
            strategy_drawdown_enabled = mechanisms.get("strategy_drawdown_breaker", True)
            if risk_actions_enabled and strategy_loss_enabled and pnl <= -SINGLE_BOT_LOSS_LIMIT:
                self._trigger_recoverable(
                    spec.bot_name, snapshot, mechanism="strategy_loss_breaker",
                    scope="strategy", trigger_value=pnl,
                    reason=f"single bot PnL {pnl} <= -{SINGLE_BOT_LOSS_LIMIT} USDT",
                )
            elif (
                risk_actions_enabled and strategy_drawdown_enabled
                and drawdown >= getattr(self, "strategy_drawdown_limit", Decimal("0.08"))
            ):
                limit = getattr(self, "strategy_drawdown_limit", Decimal("0.08"))
                self._trigger_recoverable(
                    spec.bot_name, snapshot, mechanism="strategy_drawdown_breaker",
                    scope="strategy", trigger_value=drawdown,
                    reason=(f"single bot peak drawdown {drawdown:.2%} >= "
                            f"{limit:.2%}"),
                )

        combined_pnl = sum((Decimal(item["pnl_quote"]) for item in snapshots.values()), Decimal("0"))
        self.state["combined_pnl_quote"] = str(combined_pnl)
        initial_equity = STRATEGY_BUDGET_QUOTE * Decimal(len(LIVE_PAIRS))
        combined_equity = initial_equity + combined_pnl
        combined_peak = max(
            initial_equity,
            Decimal(str(self.state.get("combined_peak_equity", initial_equity))),
            combined_equity,
        )
        combined_drawdown = (
            (combined_peak - combined_equity) / combined_peak
            if combined_peak > 0 else Decimal("0")
        )
        self.state["combined_equity"] = str(combined_equity)
        self.state["combined_peak_equity"] = str(combined_peak)
        self.state["combined_drawdown_pct"] = str(combined_drawdown)
        if (
            risk_actions_enabled
            and len(snapshots) == len(LIVE_PAIRS)
            and mechanisms.get("portfolio_loss_breaker", True)
            and combined_pnl <= -COMBINED_LOSS_LIMIT
        ):
            for bot_name, snapshot in snapshots.items():
                self._trigger_recoverable(
                    bot_name, snapshot, mechanism="portfolio_loss_breaker",
                    scope="portfolio", trigger_value=combined_pnl,
                    reason=f"combined PnL {combined_pnl} <= -{COMBINED_LOSS_LIMIT} USDT",
                )
        elif (
            risk_actions_enabled
            and len(snapshots) == len(LIVE_PAIRS)
            and mechanisms.get("portfolio_drawdown_breaker", True)
            and combined_drawdown >= getattr(self, "portfolio_drawdown_limit", Decimal("0.08"))
        ):
            limit = getattr(self, "portfolio_drawdown_limit", Decimal("0.08"))
            for bot_name, snapshot in snapshots.items():
                self._trigger_recoverable(
                    bot_name, snapshot, mechanism="portfolio_drawdown_breaker",
                    scope="portfolio", trigger_value=combined_drawdown,
                    reason=(f"combined peak drawdown {combined_drawdown:.2%} >= "
                            f"{limit:.2%}"),
                )
        # Fresh observations are stamped after their network/SQLite reads, not
        # against the earlier cycle clock that may precede them by >5 seconds.
        self._update_continuous_risk(snapshots, now=time.time(), risk_actions_enabled=risk_actions_enabled)
        macro_contract = self._macro_gate()
        v21_contract = self._v21_gate()
        if macro_contract["healthy"]:
            self._clear_integrity_failure("macro_contract", now)
        if v21_contract["healthy"]:
            self._clear_integrity_failure("v22_contract", now)
        macro_requires_latch = bool(
            not macro_contract["healthy"]
            and self._integrity_failure_requires_latch(
                "macro_contract", str(macro_contract["reason"]), now,
            )
        )
        v22_requires_latch = bool(
            macro_contract["healthy"]
            and not v21_contract["healthy"]
            and self._integrity_failure_requires_latch(
                "v22_contract", str(v21_contract["reason"]), now,
            )
        )
        if risk_actions_enabled:
            for bot_name, snapshot in snapshots.items():
                if not macro_contract["healthy"]:
                    reason = str(macro_contract["reason"])
                    if macro_requires_latch:
                        self._latch_integrity_failure(bot_name, snapshot, reason)
                elif not v21_contract["healthy"]:
                    reason = str(v21_contract["reason"])
                    if v22_requires_latch:
                        self._latch_integrity_failure(bot_name, snapshot, reason)
                else:
                    technical = v21_contract["pairs"][snapshot["pair"]]
                    if (
                        v21_contract.get("schema") == V22_CONTRACT_SCHEMA
                        and technical.get("force_exit")
                    ):
                        self._trigger_recoverable(
                            bot_name, snapshot, mechanism="v22_weekly_buy_gate",
                            scope="technical", trigger_value=technical.get("probability"),
                            reason=str(technical.get("reason", "v22_risk_off")),
                        )
                    elif v21_contract.get("schema") == V22_CONTRACT_SCHEMA and technical.get("execution_authorized"):
                        v23 = technical.get("btc_v23", {})
                        if v23.get("force_exit"):
                            self._trigger_recoverable(
                                bot_name, snapshot, mechanism="btc_v23_owned_exit",
                                scope="technical", trigger_value=v23["signal_ts"],
                                reason=v23["reason"],
                            )
        self._apply_aggregate_gates(
            snapshots, risk_actions_enabled=risk_actions_enabled
        )
        if risk_actions_enabled:
            macro = macro_contract
            v21 = v21_contract
            portfolio_all_gates = bool(
                macro["healthy"] and macro["buy_enabled"] and macro["sell_enabled"]
                and len(snapshots) == len(LIVE_PAIRS)
                and all(item.get("buy_enabled") and item.get("execution_authorized")
                        and not item.get("force_exit") for item in v21["pairs"].values())
            )
            for bot_name, snapshot in snapshots.items():
                self._process_recoverable(
                    bot_name, snapshot, macro=macro,
                    technical=v21["pairs"][snapshot["pair"]], now=now,
                    portfolio_all_gates=portfolio_all_gates,
                )
            self._commit_reentries(
                snapshots, macro=macro, technical=v21["pairs"], now=now,
            )
        self.state["last_success_at"] = now
        self.state.pop("last_monitor_error", None)
        self.state.pop("first_failure_at", None)
        self._record_read_retry_events()
        self._write_macro_telemetry(snapshots)
        self._save()

    def fail_closed(self, error: Exception) -> None:
        now = time.time()
        self.state["last_monitor_error"] = repr(error)
        self.state.setdefault("first_failure_at", now)
        self._save()
        if now - float(self.state["first_failure_at"]) < self.fail_closed_seconds:
            return
        for spec in LIVE_PAIRS.values():
            bot_state = self.state["bots"].get(spec.bot_name)
            if bot_state and not bot_state.get("tripped"):
                self._trip(spec.bot_name, f"monitor unavailable for {self.fail_closed_seconds}s",
                           bot_state.get("latest"))

    def run(self, *, observe_only: bool = False) -> None:
        LOG.info(
            "DCA live guard %s for %s",
            "observing with risk actions disabled" if observe_only else "armed",
            ", ".join(spec.bot_name for spec in LIVE_PAIRS.values()),
        )
        while True:
            try:
                self.cycle(risk_actions_enabled=not observe_only)
                self._scan_runtime_logs()
                self.runtime_errors.recovered(
                    "guard_cycle",
                    trading_status="Guard healthy；existing aggregate gates apply normally",
                )
            except Exception as exc:
                LOG.error("Guard cycle failed: %s", exc)
                first = float(self.state.get("first_failure_at") or time.time())
                self.runtime_errors.failure(
                    "guard_cycle", exc,
                    trading_impact=(
                        "本周期监控失败，Guard 正在自动重试；达到连续失败阈值前不新增限制，"
                        "达到阈值后由既有 Fail-Closed 清仓与锁存流程接管。"
                    ),
                    severity="warning", action="retry_then_fail_closed_on_threshold",
                    details={"fail_closed_after_seconds": self.fail_closed_seconds},
                    now=first,
                )
                if not observe_only:
                    self.fail_closed(exc)
            time.sleep(self.interval)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if "--scenario-inventory-cycles" in sys.argv[1:]:
        if not scenario_mode():
            raise RuntimeError("scenario inventory loop requires GUARD_SCENARIO_MODE=true")
        index = sys.argv.index("--scenario-inventory-cycles")
        cycles = int(sys.argv[index + 1])
        sleep_seconds = float(os.getenv("GUARD_SCENARIO_CYCLE_SECONDS", "15.1"))
        guard = Guard()
        reports = []
        for number in range(cycles):
            reports.append(guard._reconcile_account_inventory(risk_actions_enabled=True))
            if number + 1 < cycles:
                time.sleep(sleep_seconds)
        print(json.dumps({
            "scenario_id": os.environ["GUARD_SCENARIO_ID"],
            "cycles": cycles, "final": reports[-1],
        }, default=str), flush=True)
        return 0
    if "--emergency-stop-all" in sys.argv[1:]:
        guard = Guard()
        results = {
            pair: guard._secure_stop(spec.bot_name, pair)
            for pair, spec in LIVE_PAIRS.items()
        }
        print(json.dumps({"status": "stopped", "results": results}, default=str))
        return 0
    if "--check-emergency" in sys.argv[1:]:
        guard = Guard()
        open_order_counts = {
            pair: len(guard.emergency_exchange.open_orders(pair))
            for pair in LIVE_PAIRS
        }
        live_containers = {
            spec.bot_name: guard.emergency_docker.matching_containers(spec.bot_name)
            for spec in LIVE_PAIRS.values()
        }
        print(
            json.dumps(
                {
                    "emergency_exchange": guard.emergency_exchange is not None,
                    "emergency_docker": guard.emergency_docker is not None,
                    "pairs": sorted(LIVE_PAIRS),
                    "open_order_counts": open_order_counts,
                    "live_containers": live_containers,
                    "status": "ready",
                },
                sort_keys=True,
            )
        )
        return 0
    if os.getenv("DCA_LIVE_TRADING_ENABLED", "false").lower() != "true":
        LOG.warning(
            "DCA live trading is DISABLED. Guard emits telemetry only; "
            "no live action will be taken."
        )
        Guard().run(observe_only=True)
    Guard().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
