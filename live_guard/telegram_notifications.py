"""Fail-safe Telegram channel notifications for live Grid and DCA.

This module deliberately has no trading dependencies. Producers append immutable
JSONL events; the existing dca-live-report service is the sole process allowed
to deliver them to Telegram.
"""

from __future__ import annotations

import hashlib
import json
import math
import mimetypes
import os
import re
import sqlite3
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from zoneinfo import ZoneInfo

import requests

try:
    from runtime_endpoints import telegram_api_base
except ModuleNotFoundError:
    try:
        # API-managed Hummingbot instances mount this module under the
        # namespace-package directory /home/hummingbot/scripts.
        from scripts.runtime_endpoints import telegram_api_base
    except ModuleNotFoundError:
        from live_guard.runtime_endpoints import telegram_api_base

try:
    from PIL import Image, ImageDraw, ImageFont
except ModuleNotFoundError:  # Trading producers only need JSONL event helpers.
    Image = ImageDraw = ImageFont = None


SCHEMA = "ethbtc-telegram-event-v1"
MARKDOWN_MESSAGE_PREFIX = "__TELEGRAM_MARKDOWN_V1__\n"
MECHANISMS = (
    "v22_weekly_buy_gate",
    "btc_v23_owned_exit",
    "fomc_gate",
    "strategy_loss_breaker",
    "strategy_drawdown_breaker",
    "portfolio_loss_breaker",
    "portfolio_drawdown_breaker",
    "position_protection",
    "capital_budget_gate",
    "cumulative_risk_budget",
)
LIFECYCLE_TRANSITIONS = {
    "TRIGGERED", "EXITING", "EXIT_COMPLETE", "COOLDOWN", "REENTRY",
    "RECOVERED", "LATCHED", "EXIT_DELAY", "ACTION_FAILED",
}
RUNTIME_ERROR_TRANSITIONS = {"ERROR_OCCURRED", "ERROR_RECOVERED"}
MODEL_CUTOVER_TRANSITIONS = {
    "MODEL_CUTOVER_PREWARMED", "MODEL_CUTOVER_STABLE",
    "MODEL_CUTOVER_PRECHECK_FAILED", "MODEL_FOLD_ACTIVATED",
    "MODEL_FOLD_HANDOVER_STABLE",
    "MODEL_RETENTION_PRUNED", "MODEL_RETENTION_FAILED",
}
INVENTORY_TRANSITIONS = {
    "INVENTORY_UNATTRIBUTED_DETECTED",
    "INVENTORY_DUST_CLASSIFIED",
    "INVENTORY_STATUS_CORRECTED",
    "INVENTORY_LIQUIDATION_STARTED",
    "INVENTORY_LIQUIDATION_COMPLETED",
    "INVENTORY_LIQUIDATION_FAILED",
    "INVENTORY_OWNERSHIP_DEFICIT",
    "INVENTORY_RECONCILIATION_RECOVERED",
    "INVENTORY_LIQUIDATION_FEE_RECONCILED",
}
SHANGHAI = ZoneInfo("Asia/Shanghai")
MOBILE_CARD_SIZE = (1600, 2000)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def _clean(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _clean(item) for key, item in value.items() if item is not None}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


def build_event(
    *, source: str, strategy: str, bot: str, pair: str, mechanism: str,
    transition: str, reason: str, severity: str = "warning",
    phase_from: str = "", phase_to: str = "", action: str = "",
    trigger_value: Any = None, threshold: Any = None,
    release_sha256: str = "", model_sha256: str = "",
    parameter_sha256: str = "", attachments: Iterable[Mapping[str, Any]] = (),
    requires_manual_action: bool = False, occurred_at: str | None = None,
    correlation_id: str = "", details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    transition = transition.upper()
    if transition not in LIFECYCLE_TRANSITIONS and transition not in INVENTORY_TRANSITIONS and transition not in RUNTIME_ERROR_TRANSITIONS and transition not in MODEL_CUTOVER_TRANSITIONS and transition not in {
        "PARAMETER_CANDIDATE", "PARAMETER_APPROVAL_PENDING",
        "PARAMETER_ACTIVATED", "PARAMETER_RETAINED",
        "MODEL_APPROVAL_PENDING", "MODEL_DEFAULT_APPROVED",
        "MODEL_APPROVAL_REJECTED", "MODEL_UPDATE_BLOCKED",
        "REPORT_EVIDENCE_MISSING", "PROFIT_REPORT",
    }:
        raise ValueError(f"unsupported notification transition {transition!r}")
    if mechanism not in MECHANISMS and mechanism not in {
        "infrastructure_integrity_breaker", "parameter_update", "profit_report",
        "account_inventory", "runtime_error",
    }:
        raise ValueError(f"unsupported notification mechanism {mechanism!r}")
    occurred_at = occurred_at or datetime.now(timezone.utc).isoformat()
    identity = {
        "source": source, "strategy": strategy, "bot": bot, "pair": pair,
        "mechanism": mechanism, "transition": transition,
        "phase_from": phase_from, "phase_to": phase_to,
        "correlation_id": correlation_id, "reason": reason,
    }
    # Producers may observe the same transition on every guard cycle.  A
    # stable correlation id therefore owns the notification identity; the
    # wall-clock timestamp is only part of the identity when no durable source
    # event id exists.
    if not correlation_id:
        identity["occurred_at"] = occurred_at
    return _clean({
        "schema": SCHEMA,
        "event_id": canonical_sha256(identity),
        "occurred_at": occurred_at,
        **identity,
        "severity": severity,
        "action": action,
        "trigger_value": trigger_value,
        "threshold": threshold,
        "release_sha256": release_sha256,
        "model_sha256": model_sha256,
        "parameter_sha256": parameter_sha256,
        "requires_manual_action": bool(requires_manual_action),
        "attachments": [dict(item) for item in attachments],
        "details": dict(details or {}),
    })


_SECRET_PATTERNS = (
    (re.compile(r"(?i)(authorization\s*[:=]\s*)(?:bearer\s+)?[^\s,;]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:api[_-]?key|api[_-]?secret|token|password|signature)\s*[:=]\s*)[^\s,;]+"), r"\1[REDACTED]"),
    (re.compile(r"https://api\.telegram\.org/bot[^/\s]+"), "https://api.telegram.org/bot[REDACTED]"),
    (re.compile(r"([?&](?:signature|timestamp|recvWindow|apiKey)=[^&\s]+)", re.I), ""),
)


def sanitize_runtime_error(error: BaseException | str, *, limit: int = 600) -> str:
    """Return a channel-safe one-line error without credentials or request signatures."""
    if isinstance(error, BaseException):
        text = f"{type(error).__name__}: {error}"
    else:
        text = str(error)
    text = " ".join(text.replace("\x00", " ").split())
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return (text or "unknown runtime error")[:limit]


_RUNTIME_ERROR_VOLATILE_PREFIXES = (
    # Docker prepends RFC3339Nano timestamps when logs are requested with
    # timestamps enabled.  The application then prepends its own HH:MM:SS
    # timestamp.  Neither value belongs in an error episode fingerprint.
    re.compile(
        r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
        r"(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})\s+"
    ),
    re.compile(r"^\[\d{4}-\d{2}-\d{2}T[^\]]+\]\s*"),
    re.compile(r"^\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\s*-\s*"),
)


def runtime_error_fingerprint_text(error: BaseException | str) -> str:
    """Return the stable part of a runtime error for episode correlation.

    The full sanitized line remains available for the human-facing alert.  We
    remove only volatile logging prefixes here so distinct error messages keep
    distinct episodes while a once-per-second traceback does not flood the
    channel with a new event for every timestamp.
    """
    value = sanitize_runtime_error(error)
    previous = None
    while value != previous:
        previous = value
        for pattern in _RUNTIME_ERROR_VOLATILE_PREFIXES:
            value = pattern.sub("", value, count=1).strip()
    return value or "unknown runtime error"


_RUNTIME_LOG_ERROR = re.compile(
    r"(?i)(\bERROR\b|\bCRITICAL\b|Traceback \(most recent call last\)|"
    r"\bexception\b|cycle failed|\border\b.*\b(?:failed|rejected)\b|"
    r"failed to (?:start|load|submit|place))"
)


def runtime_error_lines(lines: Iterable[str]) -> list[str]:
    """Return relevant log errors, excluding known non-error status phrases."""
    found = []
    for raw in lines:
        line = " ".join(str(raw).split())
        if not line or "0 errors" in line.lower():
            continue
        if _RUNTIME_LOG_ERROR.search(line):
            found.append(sanitize_runtime_error(line))
    return found


def is_structured_grid_maker_rejection(error: BaseException | str) -> bool:
    """Return True for Binance post-only crossings owned by Grid events.

    The Grid strategy emits layer-scoped deferred/escalated/recovered events
    with real recovery timing.  Sending the same line through the generic
    five-minute log-silence channel would duplicate the alert and report a
    fictitious 300-second outage.
    """
    value = sanitize_runtime_error(error).lower()
    return (
        "order would immediately match and take" in value
        or ('"code":-2010' in value and "immediately match" in value)
    )


class RuntimeErrorChannel:
    """Persist and emit one alert per runtime-error episode plus one recovery.

    The journal is deliberately separate from trading state. Notification I/O
    can fail without changing any trading gate, and a process restart does not
    create a duplicate alert for an already active error fingerprint.
    """

    def __init__(
        self, *, event_path: Path, state_path: Path, source: str, strategy: str,
        bot: str, pair: str,
    ) -> None:
        self.event_path = Path(event_path)
        self.state_path = Path(state_path)
        self.source = source
        self.strategy = strategy
        self.bot = bot
        self.pair = pair
        try:
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            self.state = {"schema": "runtime-error-channel-v3", "components": {}}
        self.state["schema"] = "runtime-error-channel-v3"
        self.state.setdefault("components", {})
        self.state.setdefault("history", [])

    def _save(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            temporary.replace(self.state_path)
        except OSError:
            # Notification persistence must never break a trading/guard loop.
            return

    def _emit(self, event: Mapping[str, Any]) -> bool:
        try:
            append_event(self.event_path, event)
            return True
        except (OSError, ValueError, TypeError):
            # The report service will retry persisted events, but a producer
            # unable to write its event file must still continue risk work.
            return False

    def _failure_event(self, component: str, row: Mapping[str, Any]) -> dict[str, Any]:
        return build_event(
            source=self.source, strategy=self.strategy, bot=self.bot,
            pair=str((row.get("details") or {}).get("pair") or self.pair),
            mechanism="runtime_error", transition="ERROR_OCCURRED",
            reason=str(row.get("summary") or "unknown runtime error"),
            severity=str(row.get("severity") or "warning"),
            phase_to="ERROR_ACTIVE", action=str(row.get("action") or "automatic_retry"),
            correlation_id=str(row["episode_id"]), details={
                "component": component, "error_summary": row.get("summary", ""),
                "first_seen_at": datetime.fromtimestamp(
                    float(row.get("first_seen_at", time.time())), timezone.utc
                ).isoformat(),
                "occurrences": int(row.get("occurrences", 1)),
                "trading_impact": row.get("trading_impact", ""),
                "notification_delay_seconds": float(
                    row.get("notification_delay_seconds", 0)
                ),
                **dict(row.get("details") or {}),
            },
        )

    def _remember_recovery(self, component: str, row: Mapping[str, Any], now: float) -> None:
        history = self.state.setdefault("history", [])
        history.append({
            "component": component,
            "episode_id": row.get("episode_id"),
            "summary": row.get("summary", ""),
            "first_seen_at": float(row.get("first_seen_at", now)),
            "recovered_at": now,
            "duration_seconds": max(0, now - float(row.get("first_seen_at", now))),
            "occurrences": int(row.get("occurrences", 1)),
            "alert_sent": bool(row.get("notified")),
            "suppressed_as_transient": not bool(row.get("notified")),
        })
        self.state["history"] = history[-1000:]

    def record_transient_recovery(
        self, component: str, error: BaseException | str, *, occurrences: int = 1,
        duration_seconds: float = 0.0, now: float | None = None,
    ) -> None:
        """Persist an internally recovered transport retry without alerting."""
        now = time.time() if now is None else float(now)
        duration = max(0.0, float(duration_seconds))
        row = {
            "episode_id": canonical_sha256({
                "source": self.source, "component": component,
                "summary": sanitize_runtime_error(error), "recovered_at": now,
            }),
            "summary": sanitize_runtime_error(error),
            "first_seen_at": now - duration,
            "occurrences": max(1, int(occurrences)),
            "notified": False,
        }
        self._remember_recovery(component, row, now)
        self._save()

    def failure(
        self, component: str, error: BaseException | str, *,
        trading_impact: str, severity: str = "warning", action: str = "automatic_retry",
        details: Mapping[str, Any] | None = None, now: float | None = None,
        notify_after_seconds: float = 0,
    ) -> bool:
        now = time.time() if now is None else float(now)
        notify_after_seconds = max(0.0, float(notify_after_seconds))
        summary = sanitize_runtime_error(error)
        fingerprint_summary = runtime_error_fingerprint_text(summary)
        fingerprint = canonical_sha256({
            "component": component, "summary": fingerprint_summary,
        })
        components = self.state["components"]
        previous = components.get(component, {})
        if previous.get("active") and previous.get("fingerprint") == fingerprint:
            previous["occurrences"] = int(previous.get("occurrences", 1)) + 1
            previous["last_seen_at"] = now
            previous["details"] = dict(details or previous.get("details") or {})
            emitted = False
            elapsed = now - float(previous.get("first_seen_at", now))
            if not previous.get("notified") and elapsed >= float(
                previous.get("notification_delay_seconds", notify_after_seconds)
            ):
                emitted = self._emit(self._failure_event(component, previous))
                if emitted:
                    previous["notified"] = True
                    previous["notified_at"] = now
            self._save()
            return emitted
        episode_id = canonical_sha256({
            "source": self.source, "component": component,
            "fingerprint": fingerprint, "first_seen_at": now,
        })
        row = {
            "active": True, "episode_id": episode_id, "fingerprint": fingerprint,
            "summary": summary, "fingerprint_summary": fingerprint_summary,
            "first_seen_at": now, "last_seen_at": now,
            "occurrences": 1, "trading_impact": trading_impact,
            "severity": severity, "action": action, "details": dict(details or {}),
            "notification_delay_seconds": notify_after_seconds, "notified": False,
        }
        components[component] = row
        emitted = False
        if notify_after_seconds <= 0:
            emitted = self._emit(self._failure_event(component, row))
            if emitted:
                row["notified"] = True
                row["notified_at"] = now
        self._save()
        return emitted

    def recovered(
        self, component: str, *, trading_status: str = "normal",
        details: Mapping[str, Any] | None = None, now: float | None = None,
    ) -> bool:
        now = time.time() if now is None else float(now)
        row = self.state["components"].get(component, {})
        if not row.get("active"):
            return False
        row["active"] = False
        row["recovered_at"] = now
        self._remember_recovery(component, row, now)
        emitted = False
        if row.get("notified"):
            emitted = self._emit(build_event(
                source=self.source, strategy=self.strategy, bot=self.bot,
                pair=str((details or {}).get("pair") or self.pair),
                mechanism="runtime_error", transition="ERROR_RECOVERED",
                reason=f"{component} recovered", severity="info",
                phase_from="ERROR_ACTIVE", phase_to="HEALTHY",
                action="resume_normal_monitoring",
                correlation_id=f"{row['episode_id']}:recovered", details={
                    "component": component, "error_summary": row.get("summary", ""),
                    "first_seen_at": datetime.fromtimestamp(
                        float(row.get("first_seen_at", now)), timezone.utc
                    ).isoformat(),
                    "recovered_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                    "duration_seconds": max(
                        0, now - float(row.get("first_seen_at", now))
                    ),
                    "occurrences": int(row.get("occurrences", 1)),
                    "trading_status": trading_status, **dict(details or {}),
                },
            ))
        self._save()
        return emitted

    def recover_if_quiet(
        self, component: str, *, quiet_seconds: float,
        trading_status: str = "normal", now: float | None = None,
    ) -> bool:
        now = time.time() if now is None else float(now)
        row = self.state["components"].get(component, {})
        if not row.get("active"):
            return False
        if now - float(row.get("last_seen_at", now)) < float(quiet_seconds):
            return False
        return self.recovered(
            component, trading_status=trading_status, now=now,
            details={"recovery_basis": f"no recurrence for {quiet_seconds:g} seconds"},
        )


def append_event(path: Path, event: Mapping[str, Any]) -> None:
    if event.get("schema") != SCHEMA:
        raise ValueError("notification event schema mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(dict(event), ensure_ascii=False, default=str) + "\n")
        output.flush()


def mechanism_enabled(mechanism: str, environ: Mapping[str, str] | None = None) -> bool:
    environ = os.environ if environ is None else environ
    if mechanism in MECHANISMS:
        key = f"TELEGRAM_ALERT_{mechanism.upper()}_ENABLED"
        return str(environ.get(key, "true")).lower() == "true"
    return True


RISK_NAMES = {
    "v22_weekly_buy_gate": "v22 周模型",
    "btc_v23_owned_exit": "BTC v23",
    "fomc_gate": "美联储议息保护",
    "strategy_loss_breaker": "单交易对亏损保护",
    "strategy_drawdown_breaker": "单交易对回撤保护",
    "portfolio_loss_breaker": "组合亏损保护",
    "portfolio_drawdown_breaker": "组合回撤保护",
    "position_protection": "持仓保护",
    "capital_budget_gate": "资金预算",
    "cumulative_risk_budget": "累计风险保护",
    "infrastructure_integrity_breaker": "运行安全检查",
}
REENTRY_ACTIONS = {"risk_reentry_complete", "recoverable_reentry_complete", "portfolio_reentry_committed"}
GRID_MODEL_REFRESH = "xgboost_buy_gate_recovered_immediate_refresh"
GRID_BTC_PAIR = "BTC-FDUSD"
GRID_LIVE_BOT = "grid-live-fdusd-400"
MODEL_HOUR_SECONDS = 3600
V23_SIGNAL_DELAY_SECONDS = 300
ALERT_EVIDENCE_WINDOW_SECONDS = 150
DCA_LOSS_MECHANISMS = {"strategy_loss_breaker", "portfolio_loss_breaker"}
DCA_PORTFOLIO_PAIRS = ("BTC-USDT", "ETH-USDT")
DCA_TAIL_ONLY = "尾仓核验完成，本次未卖出"
ALERT_ZONE = ZoneInfo("Asia/Taipei")
STRATEGY_LABELS = {
    "grid": "Grid", "dca": "DCA", "grid+dca": "Grid / DCA",
    "account": "账户", "stocks": "Stock", "v22-weekly-risk-gate": "v22 周模型",
}
ALERT_REASONS = {
    "risk_off": "模型进入保护状态。",
    "probability_armed_and_persistent_bearish_4h": "模型风险达到阈值，跌势也已持续确认。",
    "long_risk_off_waiting_for_structural_relief": "模型仍在等跌势缓解。",
    "adaptive_structural_relief_confirmed": "模型已确认跌势缓解。",
    "v23_activation_unavailable": "BTC v23 的启用资料暂时无法读取。",
    "v23_activation_invalid": "BTC v23 的启用资料未通过校验。",
    "v23_signal_unavailable": "BTC v23 暂无可用的新信号。",
    "ownership_reconciliation_pending": "持仓归属仍在核对。",
    "runtime_untrusted": "机器人运行状态仍待核实。",
    "reentry_order_verification_pending": "恢复用的订单仍在核对。",
    "executor_exit_pending": "仍在等待机器人结束原有订单。",
    "exit_verification_pending": "清仓成交或剩余持仓仍在核对。",
    "exit_step_failed": "清仓中的一项操作失败。",
    "model_gate_still_blocks": "模型仍限制恢复。",
    "reentry_evidence_in_wrong_phase": "恢复订单的核对结果与当前阶段不一致。",
    "expected_orders_missing": "交易所缺少原本应有的网格挂单。",
    "pair_order_set_rebuilt": "已在交易所确认网格挂单恢复。",
    "limit_maker_would_take": "原挂单价格会立即成交，交易所拒绝了这笔只挂单委托。",
    "original_grid_price_still_crosses_book": "原挂单价格仍会立即成交。",
    "maker_layer_unsafe_for_30_seconds": "原挂单价格超过 30 秒仍不适合挂单。",
    "maker_order_confirmed_active": "已在交易所确认该笔限价单挂出。",
    "insufficient_budget_or_inventory_for_legal_order": "可用资金或持仓不足以下一笔符合交易所规则的订单。",
    "connection reset by peer": "连接被远端中断。",
    "v22 contract refresh healthy; normal signed signal applies": "v22 签名模型信号已恢复更新。",
    "Guard healthy；existing risk gates unchanged": "风控检查已恢复，原有交易限制仍有效。",
    "Guard healthy；existing aggregate gates apply normally": "风控检查已恢复，买卖权限继续按各项风控执行。",
    "contract healthy; aggregate gates again follow all active mechanisms": "风控资料已恢复，买卖权限继续按各项风控执行。",
    "operator rejected": "审批人已拒绝候选版本。",
}


def _alert_details(event: Mapping[str, Any]) -> Mapping[str, Any]:
    details = event.get("details")
    return details if isinstance(details, Mapping) else {}


def _read_notification_state(path: Path) -> tuple[float, dict[str, Any]]:
    try:
        with path.open(encoding="utf-8") as stream:
            written_at = os.fstat(stream.fileno()).st_mtime
            row = json.load(stream)
        if isinstance(row, dict):
            return written_at, row
    except (OSError, ValueError):
        pass
    return 0.0, {}


def _state_section(row: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    found = row.get(key)
    return found if isinstance(found, Mapping) else {}


def _alert_epoch(value: Any) -> float | None:
    try:
        if type(value) in (int, float):
            return float(value) if math.isfinite(value) else None
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return stamp.timestamp() if stamp.tzinfo is not None else None
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _dca_reentry_funding_notice(event: Mapping[str, Any]) -> bool:
    reason = str(event.get("reason") or "")
    return (
        event.get("strategy") == "dca"
        and event.get("action") == "wait_for_reentry_verification"
        and (reason == "insufficient_quote_budget" or reason.startswith("重入资金不足"))
    )


def _dca_pnl_pairs(event: Mapping[str, Any]) -> tuple[str, ...]:
    if str(event.get("mechanism") or "").startswith("portfolio_"):
        return DCA_PORTFOLIO_PAIRS
    pairs = tuple(pair.strip() for pair in str(event.get("pair") or "").split(","))
    return pairs if all(pair in DCA_PORTFOLIO_PAIRS for pair in pairs) and len(set(pairs)) == len(pairs) else ()


class ChannelEventContext:
    """Use published execution evidence to label events from older producers."""

    def __init__(self, bots_path: Path, dca_state: Path) -> None:
        self.grid_state = bots_path / "instances" / GRID_LIVE_BOT / "data" / "live_grid_runtime_state.json"
        self.dca_state = dca_state / "guard_state.json"
        self.dca_audit = dca_state / "risk_audit.jsonl"
        self.grid_hours: dict[int, dict[str, Any]] = {}

    def observe_grid(self, *, now: float | None = None) -> None:
        observed, state = _read_notification_state(self.grid_state)
        now = time.time() if now is None else now
        if not 0 <= now - observed <= ALERT_EVIDENCE_WINDOW_SECONDS:
            return
        technical = _state_section(state, "technical_buy_gate")
        pair = _state_section(_state_section(technical, "pairs"), GRID_BTC_PAIR)
        native = _state_section(pair, "signal")
        v23 = _state_section(native, "btc_v23")
        closed_hour = int(observed // MODEL_HOUR_SECONDS) * MODEL_HOUR_SECONDS
        hour = int((observed - V23_SIGNAL_DELAY_SECONDS) // MODEL_HOUR_SECONDS) * MODEL_HOUR_SECONDS
        if (
            pair.get("healthy") is not True
            or v23.get("enabled") is not True or v23.get("healthy") is not True
            or native.get("signal_ts") not in (closed_hour, closed_hour - MODEL_HOUR_SECONDS)
            or v23.get("signal_ts") != hour
            or not isinstance(native.get("event_id"), str) or not native["event_id"]
            or not re.fullmatch(r"[a-f0-9]{64}", str(v23.get("release_sha256") or ""))
            or type(v23.get("generated_at")) is not int
            or not hour + V23_SIGNAL_DELAY_SECONDS <= v23["generated_at"] <= observed
            or not 0 <= observed - v23["generated_at"] <= 90
            or type(native.get("v22_buy_enabled")) is not bool
            or type(v23.get("buy_enabled")) is not bool
        ):
            return
        self.grid_hours[hour] = {
            "observed": observed, "v22_id": native["event_id"], "v23_release": v23["release_sha256"],
            "v22_buy": native["v22_buy_enabled"], "v23_buy": v23["buy_enabled"],
        }
        for previous in sorted(self.grid_hours)[:-2]:
            self.grid_hours.pop(previous)

    def annotate(self, event: dict[str, Any], *, report: Mapping[str, Any] | None = None) -> None:
        when = _alert_epoch(event.get("occurred_at"))
        if when is None:
            return
        details = dict(_alert_details(event))
        if (
            event.get("source") == "grid-live-strategy" and event.get("pair") == GRID_BTC_PAIR
            and event.get("action") == GRID_MODEL_REFRESH and "released_models" not in details
        ):
            self._annotate_grid(event, details, when)
        elif (
            event.get("source") == "dca-live-guard" and event.get("strategy") == "dca"
            and event.get("mechanism") in RISK_NAMES
        ):
            self._annotate_dca(event, details, when, report or {})
        else:
            return
        event["details"] = details

    def _annotate_grid(self, event: Mapping[str, Any], details: dict[str, Any], when: float) -> None:
        hour = int((when - V23_SIGNAL_DELAY_SECONDS) // MODEL_HOUR_SECONDS) * MODEL_HOUR_SECONDS
        effective = hour + V23_SIGNAL_DELAY_SECONDS
        previous = self.grid_hours.get(hour - MODEL_HOUR_SECONDS)
        current = self.grid_hours.get(hour)
        if (
            previous is None or current is None
            or not 0 <= when - effective <= ALERT_EVIDENCE_WINDOW_SECONDS
            or not 0 < effective - previous["observed"] <= ALERT_EVIDENCE_WINDOW_SECONDS
            or not 0 <= current["observed"] - when <= ALERT_EVIDENCE_WINDOW_SECONDS
            or previous["v23_release"] != current["v23_release"]
            or current["v22_id"] != event.get("correlation_id")
            or not (current["v22_buy"] and current["v23_buy"])
        ):
            return
        released = [name for key, name in (("v22_buy", "v22"), ("v23_buy", "btc_v23")) if not previous[key]]
        details["released_models"] = released
        if not released:
            details["v23_data_restored"] = True

    def _annotate_dca(
        self, event: Mapping[str, Any], details: dict[str, Any], when: float, report: Mapping[str, Any],
    ) -> None:
        observed, state = _read_notification_state(self.dca_state)
        if (
            event.get("mechanism") == "v22_weekly_buy_gate"
            and event.get("action") in {"aggregate_gate_blocks_orders", "await_remaining_gates"}
            and details.get("execution_applied") is True
        ):
            self._confirm_dca_permissions(event, details, when, observed, state)
        self._dca_pnl_context(event, details, when, state)

        if _dca_reentry_funding_notice(event):
            recovery = self._dca_audit_recovery(event, when, "recoverable_reentry_wait")
            funding = _state_section(recovery, "reentry_capital")
            checked = _alert_epoch(funding.get("observed_at"))
            if (
                funding.get("healthy") is True and funding.get("buy_ready") is False
                and funding.get("reason") == "insufficient_quote_budget"
                and checked is not None and 0 <= when - checked <= ALERT_EVIDENCE_WINDOW_SECONDS
            ):
                details["dca_reentry_funding"] = {
                    key: funding.get(key) for key in ("free_quote", "required_quote", "required_with_buffer")
                }
        if event.get("action") == "recoverable_exit_complete" and event.get("transition") in {"EXIT_COMPLETE", "COOLDOWN"}:
            recovery = self._dca_audit_recovery(event, when, "recoverable_exit_complete")
            if self._dca_verified_no_fill_tail(event, recovery, report):
                details["dca_exit_tail_only"] = True

    @staticmethod
    def _confirm_dca_permissions(
        event: Mapping[str, Any], details: dict[str, Any], when: float, observed: float, state: Mapping[str, Any],
    ) -> None:
        aggregate = _state_section(state, "gate_aggregate")
        row = _state_section(_state_section(aggregate, "bots"), str(event.get("bot")))
        same_update = (
            0 <= observed - when <= ALERT_EVIDENCE_WINDOW_SECONDS
            and row.get("pair") == event.get("pair")
            and row.get("v22_event_id") == event.get("correlation_id")
            and _state_section(row, "reasons").get("recovery_phase") == details.get("recovery_phase")
            and row.get("buy_enabled") is details.get("effective_buy_enabled")
            and row.get("sell_enabled") is details.get("effective_sell_enabled")
        )
        details["execution_applied"] = row.get("controller_applied") if same_update else None

    @staticmethod
    def _dca_pnl_context(
        event: Mapping[str, Any], details: dict[str, Any], when: float, state: Mapping[str, Any],
    ) -> None:
        pairs = _dca_pnl_pairs(event)
        if not pairs:
            return
        bots = _state_section(state, "bots")
        recent = {}
        for name, bot in bots.items():
            if not isinstance(bot, Mapping) or bot.get("pair") not in pairs:
                continue
            if len(pairs) == 1 and event.get("bot") and name != event["bot"]:
                continue
            snapshot = _state_section(bot, "latest")
            at = _alert_epoch(snapshot.get("observed_at"))
            raw = _alert_decimal(snapshot.get("raw_pnl_quote"))
            window = _alert_decimal(snapshot.get("pnl_quote"))
            if (
                at is not None and abs(at - when) <= ALERT_EVIDENCE_WINDOW_SECONDS
                and snapshot.get("reconciliation_status") == "RECONCILED"
                and snapshot.get("equity_source") == "cash_plus_strategy_owned_inventory_mtm_v1"
                and raw is not None and window is not None
            ):
                if bot["pair"] in recent:
                    return
                recent[bot["pair"]] = (at, raw, window)
        if set(recent) == set(pairs):
            details["dca_pnl_snapshot"] = {
                "observed_at": max(recent[pair][0] for pair in pairs),
                "cumulative_quote": str(sum(recent[pair][1] for pair in pairs)),
                "window_quote": str(sum(recent[pair][2] for pair in pairs)),
            }

    def _dca_audit_recovery(
        self, event: Mapping[str, Any], when: float, audit_event: str,
    ) -> Mapping[str, Any]:
        if not event.get("bot") or not event.get("correlation_id"):
            return {}
        try:
            with self.dca_audit.open("rb") as stream:
                offset = max(0, os.fstat(stream.fileno()).st_size - 1024 * 1024)
                stream.seek(offset)
                if offset and stream.read(1) != b"\n":
                    stream.readline()
                lines = stream.read().splitlines()
        except OSError:
            return {}
        for line in reversed(lines):
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if not isinstance(item, Mapping) or item.get("event") != audit_event or item.get("bot") != event["bot"]:
                continue
            stamp = _alert_epoch(item.get("timestamp"))
            recovery = _state_section(item, "recovery")
            if (
                stamp is not None and 0 <= when - stamp <= 3
                and str(recovery.get("triggered_at")) == event["correlation_id"]
                and (not event.get("pair") or item.get("pair") == event["pair"])
                and (audit_event != "recoverable_reentry_wait" or item.get("reason") == event.get("reason"))
            ):
                return recovery
        return {}

    @staticmethod
    def _dca_verified_no_fill_tail(
        event: Mapping[str, Any], recovery: Mapping[str, Any], report: Mapping[str, Any],
    ) -> bool:
        verification = _state_section(recovery, "exit_verification")
        if (
            _state_section(recovery, "last_flatten_result").get("status") != "dust"
            or recovery.get("exit_order_attempts") != 0
            or recovery.get("last_exit_fill") or _state_section(recovery, "execution").get("last_fill")
            or not all(verification.get(key) is True for key in (
                "order_verified", "trade_verified", "balance_verified", "runtime_verified",
                "residual_below_exchange_minimum",
            ))
        ):
            return False
        beginning = _alert_epoch(recovery.get("triggered_at"))
        completed = _alert_epoch(recovery.get("exit_completed_at"))
        window = _state_section(report, "window")
        start = _alert_epoch(window.get("start_at_epoch"))
        end = _alert_epoch(window.get("end_at_epoch"))
        if None in (beginning, completed, start, end) or not start <= beginning <= completed <= end:
            return False
        bots = report.get("bots")
        if not isinstance(bots, list):
            return False
        for bot in bots:
            if not isinstance(bot, Mapping) or (
                bot.get("bot_name"), bot.get("trading_pair")
            ) != (event.get("bot"), event.get("pair")):
                continue
            trades = _state_section(bot, "trades")
            fills = trades.get("fills_7d")
            if (
                bot.get("database_available") is not True
                or _state_section(bot, "position").get("reconciliation_status") != "RECONCILED"
                or trades.get("truncated") is not False or not isinstance(fills, list)
            ):
                return False
            times = [_alert_epoch(fill.get("timestamp")) for fill in fills if isinstance(fill, Mapping)]
            return len(times) == len(fills) and all(
                at is not None and not beginning - 1 <= at <= completed + 1 for at in times
            )
        return False


def _alert_time(value: Any) -> str:
    try:
        if isinstance(value, (int, float)):
            stamp = datetime.fromtimestamp(value, timezone.utc)
        else:
            stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if stamp.tzinfo is not None:
            return stamp.astimezone(ALERT_ZONE).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError, OverflowError):
        pass
    return ""


def _alert_scope(event: Mapping[str, Any]) -> str:
    strategy = str(event.get("strategy") or "").lower()
    pair = "、".join(part.strip() for part in str(event.get("pair") or "").split(",") if part.strip())
    pair = {"Stock LIVE": "实盘", "Stock PAPER": "模拟交易"}.get(pair, pair)
    return " ".join(part for part in (STRATEGY_LABELS.get(strategy, ""), pair) if part)


def _alert_header(event: Mapping[str, Any], title: str) -> str:
    severity = str(event.get("severity") or "warning").lower()
    icon = {"critical": "🔴", "warning": "🟠", "info": "🔵"}.get(severity, "🟠")
    return f"{icon} " + " · ".join(part for part in (_alert_scope(event), title) if part)


def _alert_footer(event: Mapping[str, Any]) -> str:
    stamp = _alert_time(event.get("occurred_at"))
    reference = str(event.get("event_id") or "")[:20]
    return " · ".join(part for part in (
        f"{stamp} 台北时间" if stamp else "",
        f"编号 {reference}" if reference else "",
    ) if part)


def _alert_decimal(value: Any) -> Decimal | None:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return result if result.is_finite() else None


def _alert_reason(value: Any) -> str:
    if not value:
        return ""
    line = sanitize_runtime_error(str(value), limit=220)
    if line in ALERT_REASONS:
        return ALERT_REASONS[line]
    _, _, error_text = line.partition(": ")
    if error_text in ALERT_REASONS:
        return ALERT_REASONS[error_text]
    if line.startswith("executor_stop_loss"):
        return "原交易已触发止损。"
    if "hash mismatch" in line.lower():
        return "运行文件与核准版本的校验结果不一致。"
    if re.search(r"recoverable .+ exit remained incomplete", line):
        return "清仓仍未核验完成。"
    return line if re.search(r"[\u4e00-\u9fff]", line) else ""


def hermes_recovery_prompt(event: Mapping[str, Any]) -> str:
    return (
        "可复制到 Hermes 私聊\n"
        f"检查恢复事件 {event.get('event_id')}。请先核对清仓、挂单、资金归属、"
        "模型与交易所规则，确认其他风控已放行。通过后生成与此事件绑定的一次性恢复审批。"
    )


def _permission_text(buy: Any, sell: Any) -> str:
    labels = {True: "已放行", False: "受限", None: "待确认"}
    return f"普通买入{labels[buy if isinstance(buy, bool) else None]}，普通卖出{labels[sell if isinstance(sell, bool) else None]}。"


def explain_event(event: Mapping[str, Any]) -> str:
    """Describe the effect this event can establish on ordinary trading."""
    mechanism, transition, action = (event.get(key) for key in ("mechanism", "transition", "action"))
    details = _alert_details(event)
    if mechanism == "capital_budget_gate":
        return "这条资金提醒不影响买卖权限。"
    if action == GRID_MODEL_REFRESH:
        if details.get("v23_data_restored") is True and details.get("released_models"):
            return "BTC v23 信号也已更新。Grid 已安排刷新挂单，交易仍需通过其他风控和恢复检查。"
        return "Grid 已安排刷新挂单。若仍在清仓、冷却或有其他风控限制，普通交易会继续受限。"
    if transition == "RECOVERED" and action in REENTRY_ACTIONS:
        return "清仓后的恢复检查已完成，普通挂单按当时的交易权限恢复。"
    if mechanism == "fomc_gate":
        if transition == "RECOVERED":
            return "议息时段的交易限制已解除，其他风控仍然有效。"
        if isinstance(details.get("buy_enabled"), bool) or isinstance(details.get("sell_enabled"), bool):
            direction = _permission_text(details.get("buy_enabled"), details.get("sell_enabled"))
            return f"议息保护下，{direction}其他风控仍然有效。"
        return "议息保护已生效，受限方向暂停下单。"
    model_status = mechanism == "v22_weekly_buy_gate" and transition in {"TRIGGERED", "RECOVERED"}
    if model_status and str(event.get("strategy")).lower() == "dca" and action not in {
        "cancel_orders_and_flatten", "cancel_and_market_exit",
    }:
        buy = details.get("effective_buy_enabled")
        sell = details.get("effective_sell_enabled")
        if details.get("execution_applied") is False:
            return "机器人尚未确认应用最新风控，当前买卖权限待核实。"
        if details.get("execution_applied") is not True or not isinstance(buy, bool) or not isinstance(sell, bool):
            return "目前只确认了模型状态，实际买卖权限还需查看机器人状态。"
        if details.get("recovery_phase") in {"EXITING", "COOLDOWN", "REENTRY", "LATCHED"}:
            return "普通交易仍在暂停，等待清仓后的恢复检查。"
        if buy and sell and details.get("recovery_phase") != "ACTIVE":
            return "买卖限制已放行，机器人恢复阶段待确认。"
        return _permission_text(buy, sell)
    if transition == "TRIGGERED":
        if action == "ordinary_orders_blocked":
            return "普通买卖暂停，等待运行数据通过安全检查。"
        if mechanism == "v22_weekly_buy_gate" and action != "cancel_orders_and_flatten":
            return "暂停新增买单，并按已获授权的清仓流程处理持仓。"
        return "系统将暂停普通交易、撤销相关挂单，并卖出该策略可交易的归属持仓。"
    if transition == "EXITING":
        return "普通交易已暂停。系统正在撤单、核对成交并处理剩余可卖持仓。"
    if transition == "EXIT_COMPLETE":
        if details.get("dca_exit_tail_only") is True:
            if event.get("phase_to") == "LATCHED":
                return "普通交易继续暂停，等待人工复核。"
            return "恢复普通交易还需通过后续检查。"
        if event.get("phase_to") == "LATCHED":
            return "已确认没有剩余可卖持仓。普通交易继续暂停，等待人工复核。"
        return "已确认没有剩余可卖持仓。恢复普通交易还需通过后续检查。"
    if transition == "COOLDOWN":
        return "普通交易继续暂停，冷却结束后再检查是否可恢复。"
    if transition == "REENTRY":
        if _dca_reentry_funding_notice(event):
            return "普通交易继续暂停。"
        if action == "recoverable_reentry_leg_filled":
            return "恢复持仓的买单已有成交，整个组合仍在核对，普通交易继续暂停。"
        if event.get("requires_manual_action"):
            return "自动恢复暂未获准，普通交易继续暂停，等待人工核验。"
        return "正在检查挂单、余额和其他风控，满足恢复条件后才恢复普通交易。"
    if transition == "RECOVERED":
        return "这项限制已解除。普通交易仍需通过其他风控和恢复检查。"
    if transition == "LATCHED":
        return "普通交易继续暂停。需要人工复核并批准恢复。"
    if transition == "EXIT_DELAY":
        return "清仓仍未完成，普通交易继续暂停，系统会再核对并重试。"
    if transition == "ACTION_FAILED":
        if event.get("requires_manual_action"):
            return "普通交易继续暂停，请人工核对清仓进度。"
        return "普通交易继续暂停，系统会按原流程核对并重试。"
    return "实际买卖权限请查看机器人状态。"


def _risk_title(event: Mapping[str, Any]) -> str:
    mechanism, transition, action = (event.get(key) for key in ("mechanism", "transition", "action"))
    details = _alert_details(event)
    name = RISK_NAMES.get(mechanism, "交易风控")
    if action == GRID_MODEL_REFRESH:
        released = details.get("released_models")
        released = released if isinstance(released, (list, tuple)) else ()
        labels = [label for key, label in (("v22", "v22"), ("btc_v23", "BTC v23")) if key in released]
        if not labels and details.get("v23_data_restored") is True:
            return "BTC v23 本小时信号已就绪"
        return f"{' 和 '.join(labels)} 买入限制已解除" if labels else "模型买入限制已解除"
    if mechanism == "capital_budget_gate":
        if event.get("reason") == "no_buy_capital_required":
            return "当前无需预留买入资金"
        return "可用资金已回到预算水平" if transition == "RECOVERED" else "可用资金低于计划预算"
    if mechanism == "v22_weekly_buy_gate" and transition == "RECOVERED" and action not in REENTRY_ACTIONS:
        return "v22 已解除新增买入限制"
    if mechanism == "btc_v23_owned_exit" and transition == "TRIGGERED":
        return "BTC v23 触发清仓"
    label = {
        "TRIGGERED": "已触发", "EXITING": "清仓中", "EXIT_COMPLETE": "清仓核验完成",
        "COOLDOWN": "冷却中", "REENTRY": "恢复检查中", "RECOVERED": "限制已解除",
        "LATCHED": "交易暂停，待人工复核", "EXIT_DELAY": "清仓进度延迟",
        "ACTION_FAILED": "风控操作失败",
    }.get(transition, "状态更新")
    if transition == "RECOVERED" and action in REENTRY_ACTIONS:
        label = "恢复检查已完成"
    elif mechanism == "fomc_gate" and transition == "RECOVERED":
        label = "时段限制已解除"
    elif transition == "ACTION_FAILED" and action == "recoverable_exit_manual_intervention":
        label = "清仓未完成，需人工核对"
    elif transition == "EXIT_COMPLETE" and details.get("dca_exit_tail_only") is True:
        label = DCA_TAIL_ONLY
    elif transition == "REENTRY" and _dca_reentry_funding_notice(event):
        label = "重入资金不足"
    return f"{name} · {label}"


def _risk_measurements(event: Mapping[str, Any]) -> str:
    details = _alert_details(event)
    pair = str(event.get("pair") or "")
    quotes = {item.rsplit("-", 1)[-1] for item in pair.split(",") if "-" in item}
    quote = details.get("quote_asset") or (next(iter(quotes)) if len(quotes) == 1 else "")
    trigger = _alert_decimal(event.get("trigger_value"))
    threshold = _alert_decimal(event.get("threshold"))
    mechanism = str(event.get("mechanism") or "")
    if mechanism == "capital_budget_gate":
        free = _alert_decimal(details.get("free_quote", trigger))
        required = _alert_decimal(details.get("required_quote", threshold))
        return "，".join(part for part in (
            f"可用 {free:f} USDT" if free is not None else "",
            f"计划预算 {required:f} USDT" if required is not None else "",
        ) if part)
    if mechanism == "btc_v23_owned_exit":
        if trigger is None or not 1_000_000_000 <= trigger <= 4_102_444_800:
            return ""
        at = _alert_time(int(trigger))
        return f"信号收盘 {at} 台北时间" if at else ""
    if mechanism.endswith("_drawdown_breaker") or mechanism == "v22_weekly_buy_gate":
        name = "触发时回撤" if mechanism.endswith("_drawdown_breaker") else "模型风险概率"
        if trigger is None and mechanism.endswith("_drawdown_breaker"):
            match = re.search(r"\bdrawdown\s*=?\s*(\d+(?:\.\d+)?)%", str(event.get("reason") or ""))
            if match:
                trigger = Decimal(match.group(1)) / 100
        return "，".join(part for part in (
            f"{name} {trigger:.2%}" if trigger is not None else "",
            f"阈值 {threshold:.2%}" if threshold is not None else "",
        ) if part)
    if mechanism.endswith("_loss_breaker"):
        if event.get("strategy") == "dca" and mechanism in DCA_LOSS_MECHANISMS:
            if threshold is None:
                match = re.search(r"<=\s*(-\d+(?:\.\d+)?)\s+USDT\s*$", str(event.get("reason") or ""))
                threshold = _alert_decimal(match.group(1)) if match else None
            return f"亏损限额 {abs(threshold):.2f} USDT" if threshold is not None else ""
        return "，".join(part for part in (
            f"触发时净损益 {trigger:.4f} {quote}".rstrip() if trigger is not None else "",
            f"亏损限额 {abs(threshold):.4f} {quote}".rstrip() if threshold is not None else "",
        ) if part)
    return ""


def _dca_pnl_lines(event: Mapping[str, Any], details: Mapping[str, Any]) -> list[str]:
    snapshot = _state_section(details, "dca_pnl_snapshot")
    cumulative = _alert_decimal(snapshot.get("cumulative_quote"))
    risk = _alert_decimal(event.get("trigger_value")) if event.get("mechanism") in DCA_LOSS_MECHANISMS else None
    timing = "触发时" if risk is not None else "账本时点"
    if risk is None:
        risk = _alert_decimal(snapshot.get("window_quote"))
    scope = "组合，" if len(_dca_pnl_pairs(event)) == 2 else ""
    cumulative_text = f"{cumulative:+.2f} USDT" if cumulative is not None else "暂无可核对数据"
    risk_text = f"{risk:+.4f} USDT" if risk is not None else "暂无可核对数据"
    lines = [
        f"累计实际盈亏（{scope}扣费后含持仓估值） {cumulative_text}",
        f"本轮风控盈亏（{scope}{timing}） {risk_text}",
    ]
    at = _alert_time(snapshot.get("observed_at"))
    if at:
        lines.append(f"账本截至 {at} 台北时间")
    return lines


def _dca_funding_line(details: Mapping[str, Any]) -> str:
    evidence = _state_section(details, "dca_reentry_funding")
    free = _alert_decimal(evidence.get("free_quote"))
    planned = _alert_decimal(evidence.get("required_quote"))
    buffered = _alert_decimal(evidence.get("required_with_buffer"))
    required = buffered if buffered is not None and buffered > 0 else planned
    if free is None or required is None or not 0 <= free < required:
        return "当时的可用金额和所需金额待核对。"
    hint = f"（含缓冲，计划额度 {planned:.2f} USDT）" if planned is not None and required > planned else ""
    return f"实际可用 {free:.2f} USDT，所需 {required:.2f} USDT{hint}"


def _risk_message(event: Mapping[str, Any]) -> list[str]:
    details = _alert_details(event)
    transition = event.get("transition")
    mechanism = event.get("mechanism")
    lines = [_alert_header(event, _risk_title(event)), explain_event(event)]
    funding_notice = _dca_reentry_funding_notice(event)
    if funding_notice:
        lines.append(_dca_funding_line(details))
    if event.get("strategy") == "dca" and mechanism in RISK_NAMES:
        lines.extend(_dca_pnl_lines(event, details))
    measurement = _risk_measurements(event)
    if measurement:
        lines.append(measurement)
    if not funding_notice and transition in {"TRIGGERED", "EXIT_DELAY", "ACTION_FAILED", "LATCHED", "REENTRY"}:
        reason = _alert_reason(event.get("reason"))
        if reason:
            lines.append(reason)
    progress = details.get("exit_progress")
    elapsed = _alert_decimal(progress.get("no_progress_seconds")) if isinstance(progress, Mapping) else None
    if elapsed is not None and transition in {"EXIT_DELAY", "ACTION_FAILED"}:
        lines.append(f"已 {elapsed:.0f} 秒未见清仓进展。")
    if transition in {"COOLDOWN", "EXIT_COMPLETE"}:
        if transition == "COOLDOWN" and details.get("dca_exit_tail_only") is True:
            lines.append(f"{DCA_TAIL_ONLY}。")
        manually_held = event.get("phase_to") == "LATCHED" or mechanism == "cumulative_risk_budget"
        cooldown = _alert_time(details.get("cooldown_until"))
        if cooldown and not manually_held:
            lines.append(f"最早 {cooldown} 台北时间可检查恢复条件。")
        remaining = details.get("remaining_base")
        amounts = dict(remaining) if isinstance(remaining, Mapping) else {}
        if details.get("remaining_dust_base") is not None:
            amounts[str(event.get("pair") or "")] = details["remaining_dust_base"]
        dust = [f"{qty:f} {str(pair).split('-', 1)[0]}" for pair, value in amounts.items()
                if (qty := _alert_decimal(value)) is not None and qty > 0]
        if dust:
            value = _alert_decimal(details.get("remaining_dust_quote"))
            amount = f"，估值约 {value:.4f} {details['quote_asset']}" if value is not None and details.get("quote_asset") else ""
            lines.append(f"剩余低于交易所下单门槛的小额持仓 {'、'.join(dust)}{amount}")
        if details.get("auto_reentry_enabled") is True and not manually_held:
            cycles = details.get("healthy_cycles_required")
            checks = f"通过连续 {cycles} 次检查" if isinstance(cycles, int) and cycles > 0 else "通过系统检查"
            lines.append(f"确认无残留挂单、各项风控放行并{checks}后，才会自动重建持仓。")
        elif details.get("auto_reentry_enabled") is False and not manually_held:
            lines.append("自动恢复未开启，需要人工复核。")
    if mechanism == "cumulative_risk_budget" and transition == "TRIGGERED":
        lines.append("累计风险预算需要人工复核。")
    if event.get("requires_manual_action") and event.get("event_id"):
        lines.extend(("", hermes_recovery_prompt(event)))
    return lines


INVENTORY_ALERTS = {
    "INVENTORY_UNATTRIBUTED_DETECTED": ("发现未归属余额", "交易所余额高于各机器人账本合计，正在核对差额。"),
    "INVENTORY_DUST_CLASSIFIED": ("小额余额已登记", "余额低于交易所下单门槛，未提交卖单。"),
    "INVENTORY_STATUS_CORRECTED": ("库存状态已更正", "已更正此前通知中的运行状态。"),
    "INVENTORY_LIQUIDATION_STARTED": ("开始处理可卖余额", "正在卖出已核验的这部分余额。"),
    "INVENTORY_LIQUIDATION_COMPLETED": ("余额处理完成", "系统已核对成交与剩余余额。"),
    "INVENTORY_LIQUIDATION_FAILED": ("余额处理失败", "需要继续核对余额与成交，确认后再处理。"),
    "INVENTORY_OWNERSHIP_DEFICIT": ("账本与交易所余额不符", "机器人账本中的持仓高于交易所余额。归属未核清前，暂停这项余额卖出。"),
    "INVENTORY_RECONCILIATION_RECOVERED": ("持仓对账已恢复", "机器人账本已通过余额核对。"),
    "INVENTORY_LIQUIDATION_FEE_RECONCILED": ("清仓手续费已核对", "清仓手续费与交易所成交记录已核对。"),
}


def _inventory_message(event: Mapping[str, Any]) -> list[str]:
    details = _alert_details(event)
    transition = str(event.get("transition"))
    title, outcome = INVENTORY_ALERTS.get(transition, ("库存状态更新", "请查看账户库存状态。"))
    if transition == "INVENTORY_LIQUIDATION_COMPLETED" and event.get("action") == "record_dust_no_order":
        title, outcome = INVENTORY_ALERTS["INVENTORY_DUST_CLASSIFIED"]
    scope = str(details.get("ownership_scope") or "")
    if scope.startswith("grid:"):
        title = f"Grid 归属库存 · {title}"
    lines = [_alert_header(event, title), outcome]
    asset, _, quote = str(event.get("pair") or "").partition("-")
    if transition == "INVENTORY_OWNERSHIP_DEFICIT":
        quantity = details.get("deficit_quantity", details.get("ownership_deficit"))
        estimate = details.get("deficit_estimated_notional")
        if quantity is not None:
            line = f"差额 {quantity} {asset}".rstrip()
            if estimate is not None:
                line += f"，估值约 {estimate} {quote or 'USDT'}"
            lines.append(line)
        confirmation = details.get("deficit_confirmation")
    else:
        if details.get("quantity") is not None:
            lines.append(f"数量 {details['quantity']} {asset}".rstrip())
        estimate, minimum = details.get("estimated_notional"), details.get("minimum_notional")
        if estimate is not None and minimum is not None:
            lines.append(f"估值约 {estimate} {quote or 'USDT'}，交易所最低单笔 {minimum} {quote or 'USDT'}")
        if details.get("quote_quantity") is not None:
            lines.append(f"到账 {details['quote_quantity']} {quote or 'USDT'}")
        if details.get("fee_quote") is not None:
            lines.append(f"手续费 {details['fee_quote']} {quote or 'USDT'}")
        fees = details.get("fee_details") or []
        if fees:
            lines.append("手续费明细 " + "、".join(
                f"{fee.get('commission')} {fee.get('asset')}" for fee in fees if isinstance(fee, Mapping)
            ))
        if details.get("order_id") is not None:
            lines.append(f"交易所订单号 {details['order_id']}")
        confirmation = details.get("confirmation")
    if isinstance(confirmation, Mapping) and confirmation.get("cycles") is not None:
        status = "已确认" if confirmation.get("confirmed") is True else "继续核对中"
        lines.append(f"连续核对 {confirmation['cycles']}/3 次，{status}。")
    runtime = details.get("runtime")
    if isinstance(runtime, Mapping):
        robots = runtime.get("robots") or {}
        manual = isinstance(robots, Mapping) and any(
            isinstance(row, Mapping) and row.get("phase") == "LATCHED" for row in robots.values()
        )
        if manual:
            lines.append("有机器人仍在等待人工复核。")
        elif runtime.get("trading_normal") is True:
            lines.append("事件发生时，机器人交易正常。")
        if runtime.get("active_order_count") is not None:
            lines.append(f"当时有 {runtime['active_order_count']} 笔活动挂单。")
    return lines


RUNTIME_COMPONENTS = {
    "grid_order_execution": "网格挂单",
    "container_log": "机器人运行",
    "guard_cycle": "风控检查",
    "report_data_sources": "收益报告数据",
    "runtime_log_monitor": "运行日志采集",
    "exit_reconciliation": "清仓成交对账",
    "telegram_delivery": "Telegram 消息发送",
    "report_cycle": "收益报告生成",
    "stock_database_capacity": "数据库容量",
    "guard_read": "风控资料读取",
    "trade_sync": "成交同步",
    "economic_fill_export": "成交报告资料",
    "profit_report_png": "收益图表生成",
    "v22_contract": "v22 模型资料",
    "macro_contract": "议息保护资料",
}
RUNTIME_NEXT_STEPS = {
    "automatic_retry": "系统将自动重试。",
    "retry_log_collection_next_cycle": "下次检查会重新读取日志。",
    "retry_then_fail_closed_on_threshold": "系统将重试。若持续失败，风控会暂停相关交易。",
    "persistent_outbox_retry": "未发出的通知会留在队列中重发。",
    "reconcile_orders_then_rebuild_pair": "系统会先核对交易所实际挂单，再补齐缺少的订单。",
    "retry_trade_sync_and_verify_terminal_state": "系统会重试同步成交，并核对订单是否已经结束。",
    "escalate_trade_sync_verification": "系统会继续核对订单是否已成交或撤销。",
    "continue_degraded_report_and_retry_sources": "系统会继续发送有可信数据的报告，并重试缺失来源。",
    "retry_current_profit_slot_without_blocking_outbox": "系统会重试这期报告，其他通知照常排队发送。",
}


def _runtime_message(event: Mapping[str, Any]) -> list[str]:
    details = _alert_details(event)
    action = event.get("action")
    component = str(details.get("component") or "").split(":", 1)[0]
    label = RUNTIME_COMPONENTS.get(component, "运行")
    recovered = event.get("transition") == "ERROR_RECOVERED"
    state = "已恢复" if recovered else "异常"
    if component == "stock_database_capacity" and not recovered:
        state = "达到维护阈值"
    if action in {"grid_maker_layer_deferred", "grid_maker_layer_retry_delayed", "grid_maker_topology_refreshed"}:
        state = "部分限价挂单调整中"
    lines = [_alert_header(event, f"{label} · {state}")]
    if recovered:
        status = details.get("trading_status")
        meaning = _alert_reason(status)
        if meaning:
            lines.append(meaning)
        duration = _alert_decimal(details.get("duration_seconds"))
        occurrences = details.get("occurrences")
        if duration is not None:
            count = f"，共记录 {occurrences} 次" if occurrences is not None else ""
            lines.append(f"持续 {duration:.1f} 秒{count}。")
    else:
        impact = details.get("trading_impact")
        meaning = _alert_reason(impact)
        if meaning:
            lines.append(meaning)
        elif action not in RUNTIME_NEXT_STEPS:
            lines.append("实际买卖权限请查看机器人状态。")
        if action in RUNTIME_NEXT_STEPS:
            lines.append(RUNTIME_NEXT_STEPS[action])
    raw_reason = details.get("error_summary") or (None if recovered else event.get("reason"))
    reason = _alert_reason(raw_reason)
    if raw_reason:
        lines.append(reason or f"排查详情 {sanitize_runtime_error(str(raw_reason), limit=170)}")
    if str(details.get("runtime_event") or "").startswith("grid_maker_"):
        side = {"BUY": "买单", "SELL": "卖单"}.get(str(details.get("side")), "挂单")
        if details.get("original_price") is not None:
            lines.append(f"原{side}价格 {details['original_price']}，已重试 {details.get('retry_count', 0)} 次")
        if details.get("best_bid") is not None and details.get("best_ask") is not None:
            lines.append(f"当时最高买价 {details['best_bid']}，最低卖价 {details['best_ask']}")
    if component == "grid_order_execution" and not recovered:
        duration = _alert_decimal(details.get("failure_duration_seconds"))
        if duration is not None:
            lines.append(f"挂单异常已持续 {duration:.0f} 秒。")
        orders = details.get("residual_orders") or []
        if orders:
            lines.append(f"交易所仍有 {len(orders)} 笔相关挂单。")
            for order in orders[:6]:
                if not isinstance(order, Mapping):
                    continue
                side = {"BUY": "买单", "SELL": "卖单"}.get(order.get("side"), "挂单")
                quantity = _alert_decimal(order.get("origQty"))
                executed = _alert_decimal(order.get("executedQty"))
                if quantity is not None and executed is not None:
                    lines.append(f"{side}价格 {order.get('price')}，剩余 {quantity - executed:f}")
    return lines


PARAMETER_ALERTS = {
    "PARAMETER_CANDIDATE": ("参数候选已生成", "候选等待核验，当前参数继续使用。"),
    "PARAMETER_APPROVAL_PENDING": ("参数候选待审批", "请复核候选证据，当前参数继续使用。"),
    "PARAMETER_ACTIVATED": ("新参数已启用", "机器人开始使用本次发布的参数。"),
    "PARAMETER_RETAINED": ("继续使用现有参数", "本次保留当前参数。"),
    "MODEL_APPROVAL_PENDING": ("新周模型待审批", "审批期间继续使用当前模型。"),
    "MODEL_DEFAULT_APPROVED": ("新周模型已按规则批准", "已通过默认审批，按计划切换。"),
    "MODEL_APPROVAL_REJECTED": ("候选模型已拒绝", "本次候选不会启用。"),
    "MODEL_UPDATE_BLOCKED": ("模型更新未通过检查", "候选暂不能启用。"),
    "MODEL_CUTOVER_PREWARMED": ("候选模型已通过切换前检查", "候选已在独立环境试运行，等待切换。"),
    "MODEL_CUTOVER_STABLE": ("发布切换已确认稳定", "当前周信号已核对，新的一周按计划接续。"),
    "MODEL_CUTOVER_PRECHECK_FAILED": ("模型切换检查失败", "候选切换暂缓。"),
    "MODEL_FOLD_ACTIVATED": ("新一周模型已启用", "模型开始使用这一周的签名参数。"),
    "MODEL_FOLD_HANDOVER_STABLE": ("新一周信号已确认", "周模型已接续输出信号。"),
    "MODEL_RETENTION_PRUNED": ("历史模型整理完成", "正在使用的模型已保留。"),
    "MODEL_RETENTION_FAILED": ("历史模型整理未完成", "本次整理失败不影响已启用的模型。"),
    "REPORT_EVIDENCE_MISSING": ("回测证据不完整", "部分图表未生成或缺少验证资料，请核对这次发布的证据。"),
    "ACTION_FAILED": ("新参数挂单失败", "受影响交易对暂停新挂单，系统会核对后继续处理。"),
    "RECOVERED": ("参数挂单已恢复", "已确认该交易对重新挂单。"),
}


def _parameter_message(event: Mapping[str, Any]) -> list[str]:
    transition = event.get("transition")
    action = event.get("action")
    details = _alert_details(event)
    title, outcome = PARAMETER_ALERTS.get(transition, ("参数或模型更新", "请查看更新记录。"))
    weekly_approval = (
        transition == "PARAMETER_ACTIVATED"
        and action == "wait_without_touching_current_trade_then_activate_at_boundary"
    )
    if weekly_approval:
        title, outcome = "新周模型已批准", "当前模型继续运行，按计划切换。"
    elif action == "wait_for_telegram_evidence_delivery":
        title, outcome = "新网格参数等待回测图送达", "回测图送达前，机器人继续使用现有参数。"
    elif action in {"instances_reload_after_order_cancellation", "publish_pair_parameter_selection"}:
        title, outcome = "新网格参数已发布", "应用新参数时，机器人会先核对并撤掉相关旧单，再重建挂单。"
    elif action == "publish_legacy_selection_during_consumer_upgrade":
        title, outcome = "继续使用现有网格参数", "机器人仍在准备读取新版参数，当前交易继续使用旧版参数。"
    if event.get("source") == "v22-weekly-release-manager":
        title = f"v22 · {title}"
    if action == "signed_week_unavailable_fail_closed":
        outcome = "当前周缺少通过验证的签名模型，普通交易保持受限。"
    lines = [_alert_header(event, title), outcome]
    if transition in {
        "MODEL_APPROVAL_REJECTED", "MODEL_UPDATE_BLOCKED", "MODEL_CUTOVER_PRECHECK_FAILED",
        "MODEL_RETENTION_FAILED", "REPORT_EVIDENCE_MISSING", "ACTION_FAILED",
    } and action != "signed_week_unavailable_fail_closed":
        reason = _alert_reason(event.get("reason"))
        if reason:
            lines.append(reason)
        elif event.get("reason"):
            lines.append(f"排查详情 {sanitize_runtime_error(str(event['reason']), limit=170)}")
    for label, key in (("复核截止", "review_deadline"), ("计划启用", "activate_at"), ("周模型接续时间", "fold_boundary")):
        stamp = _alert_time(details.get(key))
        if stamp:
            lines.append(f"{label} {stamp} 台北时间")
    if transition == "MODEL_APPROVAL_PENDING":
        lines.append("截止前无人拒绝且各项检查持续通过时，系统会按默认规则批准。")
        if details.get("prompt"):
            lines.extend(("", "可复制到 Hermes 私聊", str(details["prompt"])))
    release = str(event.get("release_sha256") or "")
    if release:
        lines.append(f"发布编号 {release[:12]}")
    elif event.get("parameter_sha256"):
        lines.append(f"参数编号 {str(event['parameter_sha256'])[:12]}")
    return lines


def format_event(event: Mapping[str, Any]) -> str:
    mechanism = event.get("mechanism")
    if mechanism == "profit_report":
        details = _alert_details(event)
        slot = _alert_time(details.get("slot"))
        lines = ["📊 *Grid / DCA 策略收益（含持仓浮动盈亏）*"]
        if slot:
            lines.append(f"`{slot} 台北时间`")
        for item in details.get("robots", []):
            profit = item.get("profit", {})
            quote = item.get("quote_asset", "")
            strategy = STRATEGY_LABELS.get(item.get("strategy"), "策略")
            lines.extend(("", f"*{strategy} · {item.get('pair')}*"))
            for label, key in (
                ("4 小时", "four_hour_mtm_quote"), ("24 小时", "twenty_four_hour_mtm_quote"),
                ("7 天", "seven_day_mtm_quote"), ("累计", "all_time_mtm_quote"),
            ):
                value = profit.get(key)
                display = f"{_number(value)} {quote}".rstrip() if value is not None else "暂无数据"
                lines.append(f"- {label} `{display}`")
        lines.extend(("", "_各机器人按自己的计价币统计。_"))
        return MARKDOWN_MESSAGE_PREFIX + "\n".join(lines)[:4096]
    formatter = {
        "runtime_error": _runtime_message,
        "account_inventory": _inventory_message,
        "parameter_update": _parameter_message,
    }.get(mechanism, _risk_message)
    footer = _alert_footer(event)
    lines = formatter(event)
    if footer:
        lines.extend(("", footer))
    return "\n".join(lines)[:4096]


class TelegramChannelClient:
    def __init__(self, token_file: Path, channel_id: str,
                 *, session: requests.Session | None = None) -> None:
        token = token_file.read_text(encoding="utf-8").strip()
        if not token or not channel_id:
            raise ValueError("Telegram notification token and channel ID are required")
        self.base_url = f"{telegram_api_base()}/bot{token}"
        self.channel_id = str(channel_id)
        self.session = session or requests.Session()

    def _request(self, method: str, *, data: Mapping[str, Any],
                 files: Mapping[str, Any] | None = None) -> str:
        try:
            response = self.session.post(
                f"{self.base_url}/{method}", data=dict(data), files=files, timeout=35,
            )
        except requests.RequestException as exc:
            # requests exceptions normally include the URL, which contains the
            # Bot token. Never persist that exception text in the outbox.
            raise RuntimeError(
                f"Telegram {method} transport failure: {type(exc).__name__}"
            ) from None
        if int(getattr(response, "status_code", 200)) >= 400:
            raise RuntimeError(f"Telegram {method} HTTP {response.status_code}")
        try:
            payload = response.json()
        except ValueError:
            raise RuntimeError(f"Telegram {method} returned invalid JSON") from None
        if not payload.get("ok"):
            raise RuntimeError(f"Telegram {method} failed")
        return str(payload.get("result", {}).get("message_id", ""))

    def send_message(self, text: str) -> str:
        data = {
            "chat_id": self.channel_id,
            "text": text[:4096],
            "disable_web_page_preview": "true",
        }
        if text.startswith(MARKDOWN_MESSAGE_PREFIX):
            data["text"] = text[len(MARKDOWN_MESSAGE_PREFIX):][:4096]
            data["parse_mode"] = "Markdown"
        return self._request("sendMessage", data=data)

    def send_file(self, path: Path, *, caption: str = "", kind: str = "document") -> str:
        if kind not in {"photo", "document"}:
            raise ValueError("Telegram attachment kind must be photo or document")
        field = "photo" if kind == "photo" else "document"
        method = "sendPhoto" if kind == "photo" else "sendDocument"
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        with path.open("rb") as stream:
            return self._request(method, data={
                "chat_id": self.channel_id, "caption": caption[:1024],
            }, files={field: (path.name, stream, mime)})


class TelegramOutbox:
    def __init__(
        self, path: Path, *, channel_id: str = "",
        max_bytes: int | None = None,
        profit_retention_days: int | None = None,
        profit_high_resolution_days: int | None = None,
        sent_retention_days: int | None = None,
        maintenance_seconds: int | None = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.channel_id = str(channel_id)
        self.max_bytes = max(8 * 1024 * 1024, int(
            max_bytes if max_bytes is not None else
            float(os.getenv("TELEGRAM_SQLITE_MAX_MIB", "128")) * 1024 * 1024
        ))
        self.profit_retention_days = max(8, int(
            profit_retention_days if profit_retention_days is not None else
            os.getenv("TELEGRAM_PROFIT_RETENTION_DAYS", "370")
        ))
        self.profit_high_resolution_days = max(1, min(
            self.profit_retention_days,
            int(profit_high_resolution_days if profit_high_resolution_days is not None else
                os.getenv("TELEGRAM_PROFIT_HIGH_RES_DAYS", "8")),
        ))
        self.sent_retention_days = max(1, int(
            sent_retention_days if sent_retention_days is not None else
            os.getenv("TELEGRAM_SENT_RETENTION_DAYS", "90")
        ))
        self.maintenance_seconds = max(60, int(
            maintenance_seconds if maintenance_seconds is not None else
            os.getenv("TELEGRAM_SQLITE_MAINTENANCE_SECONDS", "3600")
        ))
        self._last_maintenance = 0.0
        self._last_maintenance_report: dict[str, Any] = {}
        self.connection = sqlite3.connect(path, timeout=30)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA wal_autocheckpoint=1000")
        self.connection.execute("PRAGMA journal_size_limit=8388608")
        self.connection.executescript("""
        CREATE TABLE IF NOT EXISTS outbox (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          dedupe_key TEXT NOT NULL UNIQUE,
          event_id TEXT NOT NULL,
          kind TEXT NOT NULL,
          text TEXT NOT NULL,
          file_path TEXT,
          file_sha256 TEXT,
          status TEXT NOT NULL DEFAULT 'pending',
          attempts INTEGER NOT NULL DEFAULT 0,
          next_attempt REAL NOT NULL,
          created_at REAL NOT NULL,
          sent_at REAL,
          telegram_message_id TEXT,
          last_error TEXT
        );
        CREATE TABLE IF NOT EXISTS source_cursor (
          source_path TEXT PRIMARY KEY,
          offset INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS schedule_slot (
          schedule TEXT PRIMARY KEY,
          slot TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS profit_snapshot (
          strategy TEXT NOT NULL,
          pair TEXT NOT NULL,
          observed_at REAL NOT NULL,
          mtm_quote REAL,
          equity REAL,
          drawdown_pct REAL,
          payload_json TEXT NOT NULL,
          PRIMARY KEY(strategy,pair,observed_at)
        );
        CREATE INDEX IF NOT EXISTS profit_snapshot_lookup
          ON profit_snapshot(strategy,pair,observed_at);
        """)
        self.connection.commit()
        self.maintain(force=True)

    @staticmethod
    def _snapshot_payload(report: Mapping[str, Any]) -> str:
        """Persist only fields needed to audit one MTM point.

        The previous implementation stored the complete mobile-card input on
        every minute, including gate tables and warning text.  Historical chart
        generation reads the indexed scalar columns, so retaining the complete
        report multiplied the database size without adding recoverability.
        """
        profit = report.get("profit", {})
        return json.dumps({
            "schema": "telegram-profit-snapshot-v2",
            "strategy": str(report.get("strategy") or ""),
            "pair": str(report.get("pair") or ""),
            "quote_asset": str(report.get("quote_asset") or ""),
            "generated_at_bjt": report.get("generated_at_bjt"),
            "all_time_mtm_quote": profit.get("all_time_mtm_quote"),
        }, ensure_ascii=False, separators=(",", ":"), default=str)

    def _database_size_bytes(self) -> int:
        return sum(
            candidate.stat().st_size
            for candidate in (
                self.path, Path(f"{self.path}-wal"), Path(f"{self.path}-shm"),
            )
            if candidate.exists()
        )

    def _downsample_profit(self, cutoff: float, bucket_seconds: int) -> int:
        cursor = self.connection.execute("""
            DELETE FROM profit_snapshot WHERE rowid IN (
              SELECT rowid FROM (
                SELECT rowid, ROW_NUMBER() OVER (
                  PARTITION BY strategy,pair,CAST(observed_at / ? AS INTEGER)
                  ORDER BY observed_at DESC
                ) AS rank_in_bucket
                FROM profit_snapshot WHERE observed_at < ?
              ) WHERE rank_in_bucket > 1
            )
        """, (int(bucket_seconds), float(cutoff)))
        return max(0, int(cursor.rowcount))

    def maintain(self, *, force: bool = False, now: float | None = None) -> dict[str, Any]:
        """Bound the SQLite store without ever deleting pending notifications."""
        now = time.time() if now is None else float(now)
        before = self._database_size_bytes()
        if (
            not force and before <= self.max_bytes
            and now - self._last_maintenance < self.maintenance_seconds
        ):
            return dict(self._last_maintenance_report)
        deleted_sent = self.connection.execute(
            "DELETE FROM outbox WHERE status IN ('sent','superseded') "
            "AND COALESCE(sent_at,created_at)<?",
            (now - self.sent_retention_days * 86400,),
        ).rowcount
        deleted_expired = self.connection.execute(
            "DELETE FROM profit_snapshot WHERE observed_at<?",
            (now - self.profit_retention_days * 86400,),
        ).rowcount
        # Existing databases may contain full card payloads. Scalar columns are
        # authoritative; replace oversized legacy JSON with a schema marker.
        compacted_payloads = self.connection.execute(
            "UPDATE profit_snapshot SET payload_json=? WHERE LENGTH(payload_json)>512",
            ('{"schema":"telegram-profit-snapshot-compacted-v2"}',),
        ).rowcount
        deleted_downsampled = self._downsample_profit(
            now - self.profit_high_resolution_days * 86400, 3600,
        )
        self.connection.commit()
        self.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        changed = any(int(value or 0) > 0 for value in (
            deleted_sent, deleted_expired, compacted_payloads, deleted_downsampled,
        ))
        if before > self.max_bytes or (changed and force):
            try:
                self.connection.execute("VACUUM")
            except sqlite3.OperationalError:
                # A read-only dashboard may briefly hold a lock. The deletion
                # is already committed; the next hourly maintenance retries
                # physical compaction without affecting notifications.
                pass
        self.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        regular_size = self._database_size_bytes()
        # If the hourly archive still exceeds the configured cap, retain daily
        # points outside the high-resolution window and shorten only *sent*
        # delivery audit. Pending/retrying messages are never candidates.
        emergency = regular_size > self.max_bytes
        if emergency:
            deleted_downsampled += self._downsample_profit(
                now - self.profit_high_resolution_days * 86400, 86400,
            )
            deleted_sent += self.connection.execute(
                "DELETE FROM outbox WHERE status IN ('sent','superseded') "
                "AND COALESCE(sent_at,created_at)<?",
                (now - 7 * 86400,),
            ).rowcount
            self.connection.commit()
            self.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            try:
                self.connection.execute("VACUUM")
            except sqlite3.OperationalError:
                pass
        self.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        after = self._database_size_bytes()
        self._last_maintenance = now
        self._last_maintenance_report = {
            "database_size_bytes": after,
            "max_bytes": self.max_bytes,
            "within_limit": after <= self.max_bytes,
            "deleted_sent": max(0, int(deleted_sent or 0)),
            "deleted_expired_snapshots": max(0, int(deleted_expired or 0)),
            "deleted_downsampled_snapshots": max(0, int(deleted_downsampled or 0)),
            "compacted_payloads": max(0, int(compacted_payloads or 0)),
            "emergency_compaction": emergency,
        }
        return dict(self._last_maintenance_report)

    def enqueue(self, *, event_id: str, kind: str, text: str,
                file_path: Path | None = None, file_sha256: str = "") -> bool:
        if kind not in {"message", "photo", "document"}:
            raise ValueError("unsupported outbox kind")
        if file_path is not None:
            file_path = file_path.resolve()
            actual = sha256_file(file_path)
            if file_sha256 and actual != file_sha256:
                raise ValueError("notification attachment hash mismatch")
            file_sha256 = actual
        dedupe = canonical_sha256({
            "event_id": event_id, "kind": kind,
            "file_sha256": file_sha256, "channel_id": self.channel_id,
        })
        cursor = self.connection.execute(
            "INSERT OR IGNORE INTO outbox "
            "(dedupe_key,event_id,kind,text,file_path,file_sha256,next_attempt,created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (dedupe, event_id, kind, text, str(file_path) if file_path else None,
             file_sha256 or None, time.time(), time.time()),
        )
        self.connection.commit()
        self.maintain()
        return cursor.rowcount == 1

    def close(self) -> None:
        self.connection.close()

    def ingest(self, source: Path, *,
               attachment_builder: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
               event_context: Callable[[dict[str, Any]], None] | None = None) -> int:
        source_key = str(source.resolve())
        row = self.connection.execute(
            "SELECT offset FROM source_cursor WHERE source_path=?", (source_key,),
        ).fetchone()
        offset = int(row[0]) if row else 0
        if not source.exists():
            return 0
        size = source.stat().st_size
        if size < offset:
            offset = 0
        added = 0
        with source.open("r", encoding="utf-8") as stream:
            stream.seek(offset)
            while True:
                position = stream.tell()
                line = stream.readline()
                if not line:
                    offset = position
                    break
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    offset = position
                    break
                offset = stream.tell()
                if event.get("schema") != SCHEMA or not mechanism_enabled(str(event.get("mechanism"))):
                    continue
                if event_context is not None:
                    event_context(event)
                if attachment_builder is not None:
                    try:
                        event["attachments"] = [
                            *event.get("attachments", []), *attachment_builder(event),
                        ]
                    except Exception as exc:
                        event["severity"] = "critical"
                        event["transition"] = "REPORT_EVIDENCE_MISSING"
                        event["reason"] = (
                            f"{event.get('reason', '')}; 360天或重点窗口PNG证据生成失败："
                            f"{type(exc).__name__}: {exc}"
                        )
                        event.setdefault("details", {})["evidence_complete"] = False
                event_id = str(event["event_id"])
                added += int(self.enqueue(
                    event_id=event_id, kind="message", text=format_event(event),
                ))
                for number, attachment in enumerate(event.get("attachments", []), 1):
                    path = Path(str(attachment["path"]))
                    raw_caption = attachment.get("caption")
                    caption = str(raw_caption) if raw_caption is not None else f"{event.get('pair') or event.get('bot')} 附件 {number}"
                    added += int(self.enqueue(
                        event_id=event_id, kind=str(attachment.get("kind", "document")),
                        text=caption, file_path=path,
                        file_sha256=str(attachment.get("sha256", "")),
                    ))
        self.connection.execute(
            "INSERT INTO source_cursor(source_path,offset) VALUES (?,?) "
            "ON CONFLICT(source_path) DO UPDATE SET offset=excluded.offset",
            (source_key, offset),
        )
        self.connection.commit()
        return added

    def drain(self, client: TelegramChannelClient, *, limit: int = 10,
              now: float | None = None) -> int:
        now = time.time() if now is None else now
        rows = self.connection.execute(
            "SELECT id,kind,text,file_path,file_sha256,attempts FROM outbox "
            "WHERE status='pending' AND next_attempt<=? ORDER BY id LIMIT ?",
            (now, limit),
        ).fetchall()
        sent = 0
        for row_id, kind, text, raw_path, expected_sha, attempts in rows:
            try:
                if kind == "message":
                    message_id = client.send_message(text)
                else:
                    path = Path(raw_path)
                    if not path.is_file() or sha256_file(path) != expected_sha:
                        raise ValueError("queued Telegram attachment changed or disappeared")
                    message_id = client.send_file(path, caption=text, kind=kind)
                self.connection.execute(
                    "UPDATE outbox SET status='sent',sent_at=?,telegram_message_id=?,last_error=NULL "
                    "WHERE id=?", (time.time(), message_id, row_id),
                )
                self.connection.commit()
                sent += 1
                time.sleep(1.05)
            except Exception as exc:
                attempts = int(attempts) + 1
                delay = min(3600, 5 * 2 ** min(attempts - 1, 9))
                self.connection.execute(
                    "UPDATE outbox SET attempts=?,next_attempt=?,last_error=? WHERE id=?",
                    (attempts, time.time() + delay,
                     f"{type(exc).__name__}: {exc}"[:1000], row_id),
                )
                self.connection.commit()
        return sent

    def slot_due(self, *, now: datetime | None = None) -> tuple[bool, str]:
        local = (now or datetime.now(timezone.utc)).astimezone(SHANGHAI)
        hour = local.hour - local.hour % 4
        slot = local.replace(hour=hour, minute=0, second=0, microsecond=0).isoformat()
        row = self.connection.execute(
            "SELECT slot FROM schedule_slot WHERE schedule='profit_4h'"
        ).fetchone()
        return row is None or row[0] != slot, slot

    def mark_slot(self, slot: str) -> None:
        self.connection.execute(
            "INSERT INTO schedule_slot(schedule,slot) VALUES ('profit_4h',?) "
            "ON CONFLICT(schedule) DO UPDATE SET slot=excluded.slot", (slot,),
        )
        self.connection.commit()

    def health(self) -> dict[str, Any]:
        pending, oldest = self.connection.execute(
            "SELECT COUNT(*),MIN(created_at) FROM outbox WHERE status='pending'"
        ).fetchone()
        retrying, max_attempts, last_error = self.connection.execute(
            "SELECT COUNT(*),COALESCE(MAX(attempts),0),MAX(last_error) "
            "FROM outbox WHERE status='pending' AND attempts>0"
        ).fetchone()
        return {
            "pending": int(pending),
            "oldest_pending_age_seconds": max(0.0, time.time() - oldest) if oldest else 0.0,
            "retrying": int(retrying),
            "max_attempts": int(max_attempts),
            "last_error": sanitize_runtime_error(last_error or "") if retrying else None,
            "database": {
                "size_bytes": self._database_size_bytes(),
                "max_bytes": self.max_bytes,
                "within_limit": self._database_size_bytes() <= self.max_bytes,
                "maintenance": dict(self._last_maintenance_report),
            },
        }

    def event_delivery(self, event_id: str) -> dict[str, Any]:
        """Return durable Telegram delivery evidence for one event."""
        rows = self.connection.execute(
            "SELECT kind,status,file_sha256,sent_at,telegram_message_id,last_error "
            "FROM outbox WHERE event_id=? ORDER BY id", (str(event_id),),
        ).fetchall()
        return {
            "event_id": str(event_id),
            "items": [
                {
                    "kind": row[0], "status": row[1], "file_sha256": row[2],
                    "sent_at": row[3], "telegram_message_id": row[4],
                    "last_error": sanitize_runtime_error(row[5] or "") or None,
                }
                for row in rows
            ],
            "all_sent": bool(rows) and all(row[1] == "sent" for row in rows),
        }

    def record_profit(self, report: Mapping[str, Any], *, observed_at: float) -> None:
        profit = report.get("profit", {})
        self.connection.execute(
            "INSERT OR REPLACE INTO profit_snapshot "
            "(strategy,pair,observed_at,mtm_quote,equity,drawdown_pct,payload_json) "
            "VALUES (?,?,?,?,?,?,?)",
            (str(report["strategy"]), str(report["pair"]), float(observed_at),
             profit.get("all_time_mtm_quote"), report.get("equity"),
             report.get("drawdown_pct"),
             self._snapshot_payload(report)),
        )
        self.connection.commit()
        self.maintain(now=float(observed_at))

    def profit_history(self, strategy: str, pair: str, *, days: int = 7) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT observed_at,mtm_quote,equity,drawdown_pct,payload_json "
            "FROM profit_snapshot WHERE strategy=? AND pair=? AND observed_at>=? "
            "ORDER BY observed_at",
            (strategy, pair, time.time() - days * 86400),
        ).fetchall()
        return [{"observed_at": row[0], "mtm_quote": row[1], "equity": row[2],
                 "drawdown_pct": row[3], "payload": json.loads(row[4])} for row in rows]

    def mtm_delta(self, strategy: str, pair: str, hours: int,
                  current: float | None) -> float | None:
        if current is None:
            return None
        row = self.connection.execute(
            "SELECT mtm_quote FROM profit_snapshot WHERE strategy=? AND pair=? "
            "AND observed_at<=? AND mtm_quote IS NOT NULL ORDER BY observed_at DESC LIMIT 1",
            (strategy, pair, time.time() - hours * 3600),
        ).fetchone()
        return None if row is None else float(current) - float(row[0])


def _require_pillow() -> None:
    if Image is None or ImageDraw is None or ImageFont is None:
        raise RuntimeError("Pillow is required only for Telegram image/PDF rendering")


def report_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    _require_pillow()
    configured = os.getenv("TELEGRAM_REPORT_FONT_PATH", "").strip()
    candidates = [
        configured,
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _number(value: Any, suffix: str = "") -> str:
    if value is None or value == "":
        return "无可信数据"
    try:
        number = Decimal(str(value))
        if not number.is_finite():
            return "无可信数据"
        return f"{float(number):+,.4f}{suffix}"
    except (InvalidOperation, OverflowError, TypeError, ValueError):
        return f"{value}{suffix}"


def dust_usdt_display(dust: Mapping[str, Any]) -> str:
    """Format mobile-card dust exclusively in quote-value terms."""
    try:
        return f"约 {float(dust.get('estimated_notional')):.4f} USDT"
    except (TypeError, ValueError):
        return "无可信美元估值"


SYSTEM_HEALTH_DISPLAY = {
    "HEALTHY": "健康",
    "DEGRADED": "部分降级",
    "FAILED": "故障",
    "UNKNOWN": "未知",
}
TRADE_MODE_DISPLAY = {
    "NORMAL": "正常交易",
    "BUY_BLOCKED": "仅买入受限",
    "BOTH_BLOCKED": "买卖均受限",
    "EXITING": "清仓中，暂停交易",
    "COOLDOWN": "冷却中，暂停交易",
    "REENTRY": "等待重入，暂停交易",
    "LATCHED": "已锁存，暂停交易",
    "STOPPED": "机器人已停止",
    "EXECUTION_DEGRADED": "交易异常/自动重建中",
    "UNKNOWN": "交易状态未知",
}
PHASE_DISPLAY = {
    "ACTIVE": "正常交易",
    "EXITING": "清仓中",
    "COOLDOWN": "冷却中",
    "REENTRY": "等待重入",
    "LATCHED": "已锁存",
    "STOPPED": "已停止",
    "UNKNOWN": "未知",
}
GATE_STATE_DISPLAY = {
    "RISK_ON": "模型放行",
    "RISK_OFF": "模型风控",
    "ALLOW": "放行",
    "BLOCK": "阻止",
    "ACTIVE": "正常交易",
    "APPLIED": "已落地",
    "MISMATCH": "未同步",
    "DISABLED": "已关闭",
    "UNAVAILABLE": "不可用",
    "HEALTHY": "挂单正常",
    "EXPECTED_EMPTY": "预期无挂单",
    "INTENTIONAL_IDLE": "门控预期暂停",
    "MISSING": "挂单缺失",
    "RETRYING": "自动重建中",
    "RESTRICTED": "该交易对受限",
    "REFRESH_REQUESTED": "成交后准备刷新",
    "CANCEL_PENDING": "正在撤销旧网格",
    "REBUILDING": "正在建立新网格",
    "HEALTHY_DEFERRED": "正常交易，部分Maker层等待",
    "MAKER_WAIT": "Maker挂单等待中",
    "N/A": "不适用",
}
GATE_REASON_DISPLAY = {
    "long_risk_gate_clear": "模型风险解除",
    "adaptive_structural_relief_confirmed": "结构性恢复已确认",
    "no_active_fomc_window": "无生效FOMC限制",
    "macro_state_healthy": "宏观数据正常",
    "not_triggered": "未触发",
    "all_sources_fresh": "全部数据源正常",
    "not_applicable_to_grid": "Grid不适用",
    "already_classified_dust": "已归类Dust，不影响交易",
    "quote_budget_available": "资金预算充足",
    "runtime_consumed_current_gates": "运行时已应用最新门控",
    "orders_submitted": "挂单已提交",
    "active_orders_confirmed": "活动挂单已确认",
    "expected_orders_missing": "应有挂单但当前为零",
    "pair_order_set_rebuilt": "挂单已自动恢复",
    "expected_fill_refresh": "正常成交后刷新网格",
    "technical_buy_gate_blocks_buy": "模型门预期阻止BUY",
    "insufficient_budget_or_inventory_for_legal_order": "余额不足以形成合格订单",
    "runtime_order_status_unavailable": "暂无挂单执行状态",
    "unchanged": "控制器已同步",
    "ACTIVE": "正常交易",
}


def system_health_display(value: Any) -> str:
    text = str(value or "UNKNOWN").upper()
    return SYSTEM_HEALTH_DISPLAY.get(text, text)


def trade_mode_display(value: Any) -> str:
    text = str(value or "UNKNOWN").upper()
    return TRADE_MODE_DISPLAY.get(text, text)


def phase_display(value: Any) -> str:
    text = str(value or "UNKNOWN").upper()
    return PHASE_DISPLAY.get(text, text)


def gate_state_display(value: Any) -> str:
    text = str(value or "UNKNOWN").upper()
    extra = {"DATA_UNAVAILABLE": "数据不可用", "BREACHED": "累计预算触发",
             "OBSERVE": "仅观测", "ALERT_ONLY": "仅告警", "OK": "正常"}
    return GATE_STATE_DISPLAY.get(text, PHASE_DISPLAY.get(text, extra.get(text, str(value or "未知"))))


def gate_reason_display(value: Any) -> str:
    text = str(value or "unknown")
    return GATE_REASON_DISPLAY.get(text, text)


def dust_metric(pair: Any, dust: Any) -> tuple[str, str]:
    """Return one stable account-level dust row for every robot card."""
    base_asset = str(pair or "").split("-", 1)[0] or "资产"
    value = dust_usdt_display(dust) if isinstance(dust, Mapping) else "无"
    return f"共享账户 {base_asset} Dust", value


def _runtime_summary(value: Any) -> str:
    if not isinstance(value, Mapping) or not value:
        return "无可信数据"
    parts = []
    for key, label in (("orders", "订单"), ("buy_executors", "BUY执行器"),
                       ("sell_executors", "SELL执行器")):
        if value.get(key) is not None:
            parts.append(f"{label}{value[key]}")
    return " / ".join(parts) if parts else "无可信数据"


def _line(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int],
          values: list[float], color: str) -> None:
    left, top, right, bottom = box
    draw.rounded_rectangle(box, radius=18, fill="#ffffff", outline="#dce3ea", width=2)
    if len(values) < 2:
        draw.text((left + 30, top + 50), "无可信时间序列", fill="#b91c1c",
                  font=report_font(34))
        return
    low, high = min(values), max(values)
    if high == low:
        high += 1
        low -= 1
    points = []
    for index, value in enumerate(values):
        x = left + 30 + int(index / (len(values) - 1) * (right - left - 60))
        y = top + 30 + int((high - value) / (high - low) * (bottom - top - 60))
        points.append((x, y))
    for grid in range(5):
        y = top + 30 + int(grid / 4 * (bottom - top - 60))
        draw.line((left + 30, y, right - 30, y), fill="#e5e7eb", width=2)
    draw.line(points, fill=color, width=5, joint="curve")
    draw.text((left + 30, top + 35), f"高 {high:,.4f}", fill="#64748b", font=report_font(30))
    draw.text((left + 30, bottom - 70), f"低 {low:,.4f}", fill="#64748b", font=report_font(30))


def profit_card_blocker_text(status: Mapping[str, Any]) -> str:
    """One current restriction sentence; full diagnostic gates stay in JSON."""
    gates = status.get("gate_statuses")
    gates = gates if isinstance(gates, list) else []
    by_id = {row.get("mechanism"): row for row in gates if isinstance(row, Mapping)}
    blockers = status.get("blockers")
    if not isinstance(blockers, list):
        blockers = [row for row in gates
                    if isinstance(row, Mapping) and row.get("enabled") and row.get("applicable")
                    and (row.get("buy_enabled") is not True or row.get("sell_enabled") is not True
                         or row.get("health") != "HEALTHY")]
    # evaluate_status.blockers is a short identity/reason list. Resolve the
    # canonical gate before classifying a trusted Risk-Off as missing data.
    blockers = [{**by_id.get(row.get("mechanism"), {}), **row}
                for row in blockers if isinstance(row, Mapping)]
    phase = str(status.get("phase") or "UNKNOWN")
    recovery = status.get("recovery") or {}
    active = str(recovery.get("mechanism") or "") if isinstance(recovery, Mapping) else ""
    names = {row.get("mechanism") for row in blockers if isinstance(row, Mapping)}
    phase_reasons = {"EXITING": "正在退出持仓", "COOLDOWN": "退出后冷却中",
                     "REENTRY": "等待恢复核验", "LATCHED": "等待人工核验"}
    reasons = []
    for row in blockers:
        if not isinstance(row, Mapping):
            continue
        mechanism = str(row.get("mechanism") or "")
        if mechanism == "recovery_phase_gate" and active in names:
            continue  # The same exit episode already has its current reason.
        raw = str(row.get("reason") or "").strip()
        if mechanism in {"strategy_loss_breaker", "strategy_drawdown_breaker", "portfolio_loss_breaker",
                         "portfolio_drawdown_breaker", "position_protection"}:
            reason = {"strategy_loss_breaker": "亏损保护后暂停交易", "strategy_drawdown_breaker": "回撤保护后暂停交易",
                      "portfolio_loss_breaker": "组合亏损后暂停交易", "portfolio_drawdown_breaker": "组合回撤后暂停交易",
                      "position_protection": "持仓保护处理中"}[mechanism]
        elif mechanism == "recovery_phase_gate":
            reason = phase_reasons.get(phase, "恢复状态待核验")
        elif mechanism == "cumulative_risk_budget":
            reason = ("累计风险资料待核验" if row.get("state") == "DATA_UNAVAILABLE"
                      else "累计风险限制，等待人工复核")
        elif mechanism == "v22_weekly_buy_gate":
            reason = "当前模型限制新买入" if row.get("health") == "HEALTHY" else "模型数据待核验"
        elif mechanism == "fomc_gate":
            reason = "宏观时段暂停交易" if row.get("health") == "HEALTHY" else "宏观数据待核验"
        elif mechanism == "exit_execution_gate":
            reason = "保护性退出待核验"
        else:
            reason = gate_reason_display(raw) if raw else "当前交易资料待核验"
            if reason == raw and not any("\u4e00" <= character <= "\u9fff" for character in reason):
                reason = "当前交易资料待核验"
        if reason and reason not in reasons:
            reasons.append(reason)
    if not reasons and status.get("trade_mode") == "STOPPED":
        reasons.append("机器人当前未运行")
    if not reasons and status.get("system_health") in {"FAILED", "UNKNOWN"}:
        reasons.append("当前数据待核验")
    return "；".join(reasons)


def _profit_wrapped_lines(draw, text: Any, font, width: int) -> list[str]:
    """Wrap CJK and long identifiers by measured glyph width without clipping."""
    lines = []
    for paragraph in str(text).split("\n"):
        line = ""
        for character in paragraph:
            if line and draw.textbbox((0, 0), line + character, font=font)[2] > width:
                lines.append(line)
                line = character
            else:
                line += character
        lines.append(line)
    return lines


def _profit_absolute(value: Any, suffix: str = "", *, places: int = 4) -> str:
    try:
        number = Decimal(str(value))
        if not number.is_finite():
            return "无可信数据"
        if places == 8 and 0 < number < Decimal("0.00000001"):
            return "<0.00000001" + suffix
        return f"{number:,.{places}f}" + suffix
    except (InvalidOperation, ValueError, TypeError):
        return "无可信数据"


def _profit_time(value: Any) -> str:
    if not value:
        return "无可信时间"
    try:
        observed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if observed.tzinfo is not None:
            observed = observed.astimezone(SHANGHAI)
        return observed.strftime("%Y-%m-%d %H:%M")
    except (ValueError, TypeError, OverflowError):
        return str(value)


def render_mobile_profit_card(report: Mapping[str, Any], output: Path) -> None:
    """Draw one concise, native-resolution card; diagnostics remain archived."""
    _require_pillow()
    width, minimum_height = MOBILE_CARD_SIZE
    margin, inner, gap = 72, width - 144, 28
    scratch = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    commands = []
    fonts = {size: report_font(size) for size in (30, 32, 34, 40)}
    bold = {size: report_font(size, bold=True) for size in (36, 46, 56)}

    def text(value, x, y, *, font=None, color="#334155", available=inner, step=46):
        font = font or fonts[32]
        lines = _profit_wrapped_lines(scratch, value, font, available)
        for line in lines:
            commands.append(("text", (x, y), line, color, font))
            y += step
        return y

    def panel(left, top, right, bottom, fill="#ffffff", outline="#dce3ea"):
        commands.append(("panel", (left, top, right, bottom), fill, outline))

    quote = str(report.get("quote_asset") or "无可信币种")
    y = text(f"{str(report.get('strategy', '')).upper()} · {report.get('pair', '无可信交易对')}",
             margin, 42, font=bold[56], step=76)
    y = text(f"北京时间 {_profit_time(report.get('generated_at_bjt'))}", margin, y + 8,
             font=fonts[30], color="#64748b", step=44)
    try:
        age = Decimal(str(report.get("data_age_seconds")))
        age_text = f"{age:.1f} 秒" if age.is_finite() and age >= 0 else "无可信数据"
    except (InvalidOperation, ValueError, TypeError):
        age_text = "无可信数据"
    y = text(f"源数据年龄：{age_text}", margin, y,
             font=fonts[30], color="#64748b", step=44)
    status = report.get("trading_status") or {}
    status = status if isinstance(status, Mapping) else {}
    health = str(status.get("system_health") or "UNKNOWN")
    trade_mode = str(status.get("trade_mode") or "UNKNOWN")
    normal = status.get("trading_normal") is True and health == "HEALTHY" and trade_mode == "NORMAL"
    trade_text = "正常交易" if normal else trade_mode_display(trade_mode)
    if trade_mode == "UNKNOWN" or (trade_mode == "NORMAL" and health == "UNKNOWN"):
        trade_text = "数据不可用"
    elif trade_mode == "NORMAL" and not normal:
        trade_text = "交易异常"
    color = "#b91c1c" if health == "FAILED" else "#15803d" if normal else "#b45309"
    fill = "#fef2f2" if health == "FAILED" else "#f0fdf4" if normal else "#fff7ed"
    box_top = y + 20
    status_commands = len(commands)
    y = text(trade_text, margin + 28, box_top + 22, font=bold[46], color=color,
             available=inner - 56, step=64)
    permissions = status.get("final_permissions") or {}
    long_only = str(report.get("strategy", "")).lower() == "dca" and (
        report.get("long_only_enabled") is True or status.get("long_only_enabled") is True
        or any(isinstance(row, Mapping) and row.get("mechanism") == "strategy_mode_gate"
               and row.get("state") == "LONG_ONLY" and row.get("enabled") and row.get("applicable")
               for row in status.get("gate_statuses", [])))
    def permission(key):
        value = permissions.get(key)
        return "允许" if value is True else "暂停" if value is False else "未知"
    ordinary_sell = "不创建" if long_only else permission("sell_enabled")
    y = text(f"普通订单  BUY {permission('buy_enabled')}   /   SELL {ordinary_sell}",
             margin + 28, y + 3, font=fonts[34], available=inner - 56, step=48)
    restriction = profit_card_blocker_text(status)
    if restriction:
        y = text(restriction, margin + 28, y + 10, font=fonts[32], color=color,
                 available=inner - 56, step=46)
    protective = status.get("protective_exit")
    if isinstance(protective, Mapping) and protective.get("required") is True:
        y = text("保护性退出：处理中", margin + 28, y + 5,
                 font=fonts[30], available=inner - 56, step=44)
    elif long_only and permissions.get("sell_enabled") is True:
        y = text("保护性卖出：权限保留", margin + 28, y + 5,
                 font=fonts[30], available=inner - 56, step=44)
    commands.insert(status_commands, ("panel", (margin, box_top, width - margin, y + 24), fill, color))
    y += 56
    profits = report.get("profit") or {}
    cell_width = (inner - gap) // 2
    windows = [("最近4小时", profits.get("four_hour_mtm_quote")), ("最近24小时", profits.get("twenty_four_hour_mtm_quote")),
               ("最近7天", profits.get("seven_day_mtm_quote")), ("上线以来", profits.get("all_time_mtm_quote"))]
    for offset in (0, 2):
        row_end = y
        for index, (label, value) in enumerate(windows[offset:offset + 2]):
            left = margin + index * (cell_width + gap)
            value_text = _number(value, " " + quote)
            marker = len(commands)
            end = text(label, left + 26, y + 18, font=fonts[30], color="#64748b", available=cell_width - 52, step=44)
            try:
                amount = Decimal(str(value))
                value_color = "#15803d" if amount.is_finite() and amount >= 0 else "#b91c1c" if amount.is_finite() else "#64748b"
            except (InvalidOperation, ValueError, TypeError):
                value_color = "#64748b"
            end = text(value_text, left + 26, end + 8, font=bold[46], color=value_color,
                       available=cell_width - 52, step=62)
            commands.insert(marker, ("panel", (left, y, left + cell_width, end + 20), "#ffffff", "#dce3ea"))
            row_end = max(row_end, end + 20)
        y = row_end + gap
    metrics = [
        ("当前权益", _profit_absolute(report.get("equity"), " " + quote)),
        ("归属现金", _profit_absolute(report.get("cash_balance_quote"), " " + quote)),
        ("归属持仓", _profit_absolute(report.get("owned_base"), " " + str(report.get("pair", "")).split("-", 1)[0], places=8)),
        ("归属库存市值", _profit_absolute(report.get("owned_inventory_mtm_quote"), " " + quote)),
        ("可成交持仓市值", _profit_absolute(report.get("tradable_risk_exposure_quote"), " " + quote)),
        ("费用", _profit_absolute(report.get("fees_quote"), " " + quote)),
        ("当前回撤", _profit_absolute(report.get("drawdown_pct"), "%")),
    ]
    for offset in range(0, len(metrics), 2):
        row_end = y
        for index, (label, value) in enumerate(metrics[offset:offset + 2]):
            left = margin + index * (cell_width + gap)
            end = text(f"{label}  {value}", left, y, font=fonts[32], available=cell_width, step=46)
            row_end = max(row_end, end)
        y = row_end + 12
    y += 20
    gates = status.get("gate_statuses", [])
    gates = [row for row in gates if isinstance(row, Mapping)] if isinstance(gates, list) else []
    if gates:
        y = text("完整机制状态", margin, y, font=bold[36], step=56)
        table_top, marker = y, len(commands)
        columns = [(margin + 24, 414), (margin + 464, 124), (margin + 614, 374),
                   (margin + 1012, 176), (margin + 1214, 194)]
        for (x, available), label in zip(columns, ("机制", "开关", "状态", "BUY", "SELL")):
            text(label, x, y + 18, font=bold[36], available=available, step=48)
        y += 78
        short_states = {"ALERT_ONLY": "仅告警", "LONG_ONLY": "只做多", "BILATERAL": "双向",
                        "DATA_UNAVAILABLE": "数据不可用", "EXPECTED_EMPTY": "预期无挂单"}
        for index, row in enumerate(gates):
            applicable, enabled = row.get("applicable"), row.get("enabled")
            switch = "不适用" if applicable is False else "开启" if enabled is True else "关闭" if enabled is False else "未知"
            state = str(row.get("state") or "UNKNOWN")
            values = [str(row.get("label") or row.get("mechanism") or "未知"), switch,
                      short_states.get(state, gate_state_display(state))]
            for key in ("buy_enabled", "sell_enabled"):
                value = row.get(key)
                values.append("允许" if value is True else "暂停" if value is False else "N/A" if applicable is False else "未知")
            wrapped = [_profit_wrapped_lines(scratch, value, fonts[32], available)
                       for value, (_, available) in zip(values, columns)]
            height = max(len(lines) for lines in wrapped) * 44 + 28
            panel(margin + 10, y, width - margin - 10, y + height,
                  fill="#f8fafc" if index % 2 else "#ffffff", outline="#edf1f5")
            effective = enabled is True and applicable is True
            state_color = ("#64748b" if not effective or state == "ALERT_ONLY" else
                           "#b91c1c" if row.get("health") == "FAILED" else
                           "#b45309" if row.get("buy_enabled") is False or row.get("sell_enabled") is False else "#166534")
            for column, ((x, _), lines) in enumerate(zip(columns, wrapped)):
                value_color = state_color if column == 2 else "#334155"
                if column in {3, 4}:
                    permission = row.get("buy_enabled" if column == 3 else "sell_enabled")
                    value_color = "#166534" if permission is True else "#b45309" if permission is False else "#64748b"
                for line_index, line in enumerate(lines):
                    commands.append(("text", (x, y + 12 + line_index * 44), line, value_color, fonts[32]))
            y += height
        commands.insert(marker, ("panel", (margin, table_top, width - margin, y + 10), "#ffffff", "#dce3ea"))
        y += 42
    # Charts stay separate and small; values are the existing robot-owned series.
    chart_boxes = []
    for title, key, chart_color in (("归属权益 · " + quote, "equity_series", "#2563eb"),
                                    ("回撤 · %", "drawdown_series", "#dc2626")):
        y = text(title, margin, y, font=bold[36], step=54)
        chart_boxes.append(((margin, y + 6, width - margin, y + 256), key, chart_color))
        y += 286
    image = Image.new("RGB", (width, max(minimum_height, y + 40)), "#f5f7fa")
    draw = ImageDraw.Draw(image)
    for command in commands:
        if command[0] == "panel":
            _, box, panel_fill, outline = command
            draw.rounded_rectangle(box, radius=20, fill=panel_fill, outline=outline, width=2)
        else:
            _, point, value, text_color, font = command
            draw.text(point, value, fill=text_color, font=font)
    for box, key, chart_color in chart_boxes:
        values = []
        for value in report.get(key, []):
            try:
                number = float(value)
                if math.isfinite(number):
                    values.append(number)
            except (ValueError, TypeError, OverflowError):
                pass
        _line(draw, box, values, chart_color)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, "PNG", optimize=True)


def render_analysis_pdf(report: Mapping[str, Any], output: Path) -> None:
    """Render a UTF-8 Chinese mobile report as rasterized PDF pages."""
    width, height = 1240, 1754
    pages: list[Image.Image] = []

    def new_page(*, continued: bool = False) -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
        page = Image.new("RGB", (width, height), "#ffffff")
        canvas = ImageDraw.Draw(page)
        title = str(report.get("title", "参数分析报告")) + ("（续）" if continued else "")
        canvas.text((70, 70), title, fill="#172033", font=report_font(44, bold=True))
        return page, canvas, 155

    image, draw, y = new_page()
    rows = [
        ("报告ID", report.get("report_id")),
        ("状态", report.get("status")),
        ("生成时间", report.get("generated_at")),
        ("参数版本", report.get("parameter_version")),
        ("Release", report.get("release_sha256")),
        ("模型哈希", report.get("model_sha256")),
        ("360天证据", "完整" if report.get("evidence_complete") else "缺失或不完整"),
        ("结论", report.get("conclusion")),
    ]
    for label, value in rows:
        draw.text((70, y), f"{label}：{value or '-'}", fill="#334155", font=report_font(28))
        y += 54
    y += 20
    sections = report.get("sections", [])
    for section in sections:
        if y > height - 180:
            pages.append(image)
            image, draw, y = new_page(continued=True)
        draw.text((70, y), str(section.get("title", "分析")), fill="#172033",
                  font=report_font(32, bold=True))
        y += 55
        text = str(section.get("text", ""))
        while text:
            line, text = text[:46], text[46:]
            draw.text((85, y), line, fill="#475569", font=report_font(25))
            y += 43
            if y > height - 100:
                pages.append(image)
                image, draw, y = new_page(continued=True)
        y += 28
    pages.append(image)
    output.parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(
        output, "PDF", resolution=150.0, save_all=True,
        append_images=pages[1:],
    )
