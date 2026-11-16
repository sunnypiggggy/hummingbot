from datetime import datetime, timezone

import pytest

from live_guard.report_cards import risk_execution_display
from live_guard.trading_status import evaluate_status


NOW = datetime(2026, 11, 16, tzinfo=timezone.utc).timestamp()
PAIR = "ETH-USDT"


def status(rows):
    return evaluate_status(process_running=True, phase="ACTIVE", gates=rows,
                           generated_at="now", strategy="dca", bot="test", pair=PAIR)


def decision(**kwargs):
    return {"status": "HEALTHY", "source_valid": True, "ordinary_entry_allowed": True, "latched": False,
            "protective_exit_required": False, "reason": "within_budget", **kwargs}


def test_legacy_documents_are_unchanged():
    assert risk_execution_display({}, PAIR, {"phase": "ACTIVE"}, now=NOW) == ([], {})


@pytest.mark.parametrize("mode,blocked", [("off", False), ("observe", False), ("enforce", True)])
def test_shadow_never_opens_or_closes_risk_permissions(mode, blocked):
    view = {"mode": mode, "pairs": {PAIR: decision(status="BREACHED", ordinary_entry_allowed=False,
            latched=True, protective_exit_required=True)}, "portfolio": decision()}
    rows, metadata = risk_execution_display(view, PAIR, {}, now=NOW)
    if mode == "off":
        assert not rows and not metadata
        return
    assert status(rows)["final_permissions"] == {"buy_enabled": not blocked, "sell_enabled": not blocked}
    assert metadata["protective_exit"]["required"] is blocked
    assert "authorization" in metadata["protective_exit"]


def test_missing_anchor_fails_closed_without_claiming_authorized_sale():
    rows, metadata = risk_execution_display({"mode": "enforce"}, PAIR, {}, now=NOW)
    assert status(rows)["system_health"] == "FAILED"
    assert status(rows)["final_permissions"] == {"buy_enabled": False, "sell_enabled": False}
    assert metadata["protective_exit"]["required"] is False


@pytest.mark.parametrize("phase", ["ACTIVE", "COOLDOWN", "REENTRY"])
def test_old_exit_error_does_not_survive_recovery(phase):
    recovery = {"phase": phase, "triggered_at": NOW - 100,
                "exit_progress": {"episode_triggered_at": NOW - 100, "blocked_since": NOW - 90,
                                  "critical": True, "status": "critical"}}
    assert risk_execution_display({}, PAIR, recovery, now=NOW) == ([], {})


@pytest.mark.parametrize("elapsed,health", [(5, "HEALTHY"), (11, "DEGRADED"), (61, "FAILED")])
def test_stalled_exit_overrides_healthy_polling_heartbeat(elapsed, health):
    recovery = {"phase": "EXITING", "triggered_at": NOW - 100,
                "exit_progress": {"episode_triggered_at": NOW - 100, "blocked_since": NOW - elapsed,
                                  "status": "blocked", "reason": "legacy_evidence_missing"}}
    rows, metadata = risk_execution_display({}, PAIR, recovery, now=NOW)
    assert rows[0]["health"] == health
    assert metadata["exit_progress"]["elapsed_seconds"] == elapsed
    assert metadata["protective_exit"]["required"] is True


def test_progress_must_belong_to_current_episode():
    recovery = {"phase": "EXITING", "triggered_at": NOW - 100,
                "exit_progress": {"episode_triggered_at": NOW - 200, "blocked_since": NOW - 190,
                                  "critical": True}}
    assert risk_execution_display({}, PAIR, recovery, now=NOW) == ([], {})


def test_manual_cumulative_recovery_never_borrows_a_cooldown_timer():
    from management_bot.risk_display import explanation
    gate = {"mechanism": "cumulative_risk_budget", "state": "LATCHED", "cooldown_until": NOW + 3600}
    robot = {"phase": "COOLDOWN", "recovery": {"cooldown_until": NOW + 3600}}
    cause, condition, eta = explanation(gate, robot, lambda value: value)
    assert "累计" in cause and "人工" in condition
    assert "无自动解除" in eta and "冷却结束" not in eta


def test_pre_upgrade_known_exit_failure_is_visible_without_invented_duration():
    rows, metadata = risk_execution_display({}, PAIR, {"phase": "EXITING", "triggered_at": NOW - 86400,
        "ownership_reconciliation_pending": True}, now=NOW)
    assert rows[0]["health"] == "FAILED"
    assert metadata["exit_progress"]["elapsed_seconds"] is None


def test_unknown_mode_never_becomes_observation_only():
    rows, _ = risk_execution_display({"mode": "enforc"}, PAIR, {}, now=NOW)
    assert rows[0]["health"] == "FAILED" and rows[0]["buy_enabled"] is False


@pytest.mark.parametrize("pairs,portfolio", [
    (None, decision()), ({}, decision()), ({PAIR: decision()}, None),
    ({PAIR: decision(status="UNKNOWN")}, decision()),
    ({PAIR: decision(source_valid=False)}, decision()),
])
def test_both_scope_decisions_must_be_present_and_verified(pairs, portfolio):
    rows, metadata = risk_execution_display({"mode": "enforce", "pairs": pairs, "portfolio": portfolio},
                                             PAIR, {}, now=NOW)
    assert rows[0]["health"] == "FAILED"
    assert status(rows)["final_permissions"] == {"buy_enabled": False, "sell_enabled": False}
    assert metadata["protective_exit"]["required"] is False


def test_current_exit_is_required_even_when_cumulative_source_is_unavailable():
    recovery = {"phase": "EXITING", "triggered_at": NOW - 100,
                "exit_progress": {"episode_triggered_at": NOW - 100, "last_progress_at": NOW - 20,
                                  "status": "pending"}}
    rows, metadata = risk_execution_display({"mode": "enforce"}, PAIR, recovery, now=NOW)
    assert rows[-1]["health"] == "DEGRADED"
    assert metadata["protective_exit"]["required"] is True


def test_review_export_preserves_source_age_and_hash_without_upgrading_evidence():
    from copy import deepcopy
    import hashlib
    import json
    from live_guard.report_cards import runtime_risk_review_export
    runtime = {"updated_at": NOW - 86400, "loaded_source_sha256": "a"*64,
               "continuous_risk_states": {"portfolio": {"latched": True}},
               "portfolio_recovery": {"phase": "LATCHED"}, "ledgers": {"BTC-FDUSD": {
                   "base": "0.001", "open_order_ids": [], "halted": True, "quote": "150"}},
               "unrelated": "not exported"}
    exchange = {"schema": "grid-exchange-orders-v1", "generated_at": NOW - 200, "pairs": {}}
    original = deepcopy((runtime, exchange))
    value = runtime_risk_review_export(runtime, exchange, generated_at="new-export-time", bot="grid-live-fdusd-400")
    assert value["grid"]["source_time"] == NOW - 86400
    assert value["grid"]["exchange_order_snapshot"] == exchange
    assert "native_exit_verification" not in value["grid"]
    assert value["grid"]["runtime_sha256"] == hashlib.sha256(
        json.dumps(runtime, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert "unrelated" not in value["grid"] and "quote" not in value["grid"]["ledgers"]["BTC-FDUSD"]
    value["grid"]["continuous_risk_states"]["portfolio"]["latched"] = False
    assert (runtime, exchange) == original
