import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from live_guard.telegram_notifications import (
    ChannelEventContext,
    MARKDOWN_MESSAGE_PREFIX,
    RuntimeErrorChannel,
    TelegramChannelClient,
    TelegramOutbox,
    append_event,
    build_event,
    dust_metric,
    dust_usdt_display,
    format_event,
    hermes_recovery_prompt,
    phase_display,
    render_mobile_profit_card,
    runtime_error_fingerprint_text,
    runtime_error_lines,
    is_structured_grid_maker_rejection,
    sanitize_runtime_error,
    system_health_display,
    trade_mode_display,
)
from live_guard.telegram_parameter_report import (
    _resolve_report_inputs,
    build_parameter_attachments,
)
from live_guard.dca_live_guard import Guard as DcaGuard
from live_guard.grid_live_guard import Guard as GridGuard
from live_guard.dca_live_report import ParameterReportWorker, UnifiedTelegramReporting


def event(**overrides):
    values = {
        "source": "test", "strategy": "grid", "bot": "grid-btc",
        "pair": "BTC-FDUSD", "mechanism": "v22_weekly_buy_gate",
        "transition": "TRIGGERED", "reason": "risk_off",
        "correlation_id": "source-event-1",
    }
    values.update(overrides)
    return build_event(**values)


def test_model_cutover_lifecycle_events_are_channel_safe():
    titles = {
        "MODEL_CUTOVER_PREWARMED": "候选模型已通过切换前检查",
        "MODEL_CUTOVER_STABLE": "发布切换已确认稳定",
        "MODEL_CUTOVER_PRECHECK_FAILED": "模型切换检查失败",
        "MODEL_FOLD_ACTIVATED": "新一周模型已启用",
        "MODEL_FOLD_HANDOVER_STABLE": "新一周信号已确认",
        "MODEL_RETENTION_PRUNED": "历史模型整理完成",
        "MODEL_RETENTION_FAILED": "历史模型整理未完成",
    }
    for transition, title in titles.items():
        value = event(
            mechanism="parameter_update", transition=transition,
            reason="candidate isolation status",
        )
        message = format_event(value)
        assert title in message.splitlines()[0]
        assert transition not in message


def test_btc_v23_uses_the_trade_exit_and_recovery_notification_lifecycle():
    titles = {
        "TRIGGERED": "触发清仓", "EXITING": "清仓中", "EXIT_COMPLETE": "清仓核验完成",
        "COOLDOWN": "冷却中", "REENTRY": "恢复检查中", "RECOVERED": "恢复检查已完成",
    }
    for strategy, pair in (("grid", "BTC-FDUSD"), ("dca", "BTC-USDT")):
        for transition, title in titles.items():
            payload = event(
                strategy=strategy, pair=pair, mechanism="btc_v23_owned_exit", transition=transition,
                action="risk_reentry_complete" if transition == "RECOVERED" else "cancel_orders_and_flatten",
                reason="v23_btc_owned_exit",
            )
            assert payload["transition"] == transition
            assert payload["mechanism"] == "btc_v23_owned_exit"
            message = format_event(payload)
            assert all(label in message.splitlines()[0] for label in (pair, "BTC v23", title))
            assert all(code not in message for code in (transition, "btc_v23_owned_exit", "v23_btc_owned_exit", "v22"))


def test_grid_model_refresh_separates_data_readiness_from_model_release():
    for details, title in (
        ({}, "模型买入限制已解除"),
        ({"released_models": ["v22"]}, "v22 买入限制已解除"),
        ({"released_models": ["btc_v23"]}, "BTC v23 买入限制已解除"),
        ({"released_models": ["v22", "btc_v23"]}, "v22 和 BTC v23 买入限制已解除"),
        ({"v23_data_restored": True}, "BTC v23 本小时信号已就绪"),
    ):
        value = event(
            action="xgboost_buy_gate_recovered_immediate_refresh", reason="long_risk_gate_clear",
            transition="RECOVERED", details=details, severity="info",
            occurred_at="2026-11-23T01:05:07.004357+00:00",
        )
        message = format_event(value)
        assert message.splitlines()[0] == f"🔵 Grid BTC-FDUSD · {title}"
        assert "2026-11-23 09:05:07 台北时间" in message
        assert "普通交易会继续受限" in message
        assert value["action"] not in message and value["reason"] not in message
        assert value["mechanism"] == "v22_weekly_buy_gate"


def test_report_uses_adjacent_verified_grid_hours_to_label_legacy_events(tmp_path):
    boundary = int(datetime.fromisoformat("2026-11-23T01:00:00+00:00").timestamp())
    effective = boundary + 300
    report = ChannelEventContext(tmp_path / "bots", tmp_path / "dca")
    report.grid_state.parent.mkdir(parents=True)

    def observed(hour, at, v22_id, *, native_hour=None, native_buy=True, v23_buy=True):
        ready = {
            "enabled": True, "healthy": True, "buy_enabled": v23_buy,
            "signal_ts": hour, "generated_at": at - 1, "release_sha256": "a" * 64,
        }
        native = {"signal_ts": native_hour if native_hour is not None else hour,
                  "event_id": v22_id, "v22_buy_enabled": native_buy, "btc_v23": ready}
        report.grid_state.write_text(json.dumps({
            "technical_buy_gate": {"pairs": {"BTC-FDUSD": {"healthy": True, "signal": native}}},
        }), encoding="utf-8")
        os.utime(report.grid_state, (at, at))
        report.observe_grid(now=at)

    payload = event(
        source="grid-live-strategy", transition="RECOVERED", reason="long_risk_gate_clear",
        action="xgboost_buy_gate_recovered_immediate_refresh",
        occurred_at="2026-11-23T01:05:07.004357+00:00", correlation_id="next-hour",
    )
    unresolved = dict(payload)
    report.annotate(unresolved)
    assert "模型买入限制已解除" in format_event(unresolved)

    # v22 can publish the new closed hour before BTC v23 is allowed to act on it.
    observed(boundary - 3600, effective - 20, "next-hour", native_hour=boundary)
    observed(boundary, effective + 12, "next-hour")
    source = tmp_path / "alerts.jsonl"
    append_event(source, payload)
    outbox = TelegramOutbox(tmp_path / "outbox.sqlite")
    assert outbox.ingest(source, event_context=report.annotate) == 1
    queued = outbox.connection.execute("select text from outbox").fetchone()[0]
    outbox.close()
    assert "BTC v23 本小时信号已就绪" in queued
    assert json.loads(source.read_text(encoding="utf-8")) == payload

    observed(boundary - 3600, effective - 20, "previous-hour", v23_buy=False)
    v23_released = dict(payload)
    report.annotate(v23_released)
    assert "BTC v23 买入限制已解除" in format_event(v23_released)
    mismatched = {**payload, "correlation_id": "previous-hour"}
    report.annotate(mismatched)
    assert "模型买入限制已解除" in format_event(mismatched)


def test_report_requires_matching_controller_evidence_for_legacy_dca_permissions(tmp_path):
    report = ChannelEventContext(tmp_path / "bots", tmp_path / "dca")
    report.dca_state.parent.mkdir()
    payload = event(
        source="dca-live-guard", strategy="dca", bot="dca-live-btcusdt-200", pair="BTC-USDT",
        transition="RECOVERED", action="await_remaining_gates",
        occurred_at="2026-11-23T01:05:07+00:00", correlation_id="current-v22-decision",
        details={"effective_buy_enabled": True, "effective_sell_enabled": True,
                 "recovery_phase": "ACTIVE", "execution_applied": True},
    )
    unchecked = dict(payload)
    report.annotate(unchecked)
    assert "实际买卖权限还需查看机器人状态" in format_event(unchecked)

    row = {
        "pair": "BTC-USDT", "v22_event_id": "current-v22-decision", "controller_applied": True,
        "buy_enabled": True, "sell_enabled": True, "reasons": {"recovery_phase": "ACTIVE"},
    }
    report.dca_state.write_text(json.dumps({"gate_aggregate": {"bots": {payload["bot"]: row}}}), encoding="utf-8")
    recorded = datetime.fromisoformat("2026-11-23T01:05:09+00:00").timestamp()
    os.utime(report.dca_state, (recorded, recorded))
    report.annotate(payload)
    assert "普通买入已放行，普通卖出已放行" in format_event(payload)


def test_dca_risk_message_keeps_cumulative_and_trigger_profit_separate(tmp_path):
    context = ChannelEventContext(tmp_path / "bots", tmp_path)
    at = "2026-11-23T03:17:10+00:00"
    stamp = datetime.fromisoformat(at).timestamp()
    common = {"equity_source": "cash_plus_strategy_owned_inventory_mtm_v1",
              "observed_at": stamp, "reconciliation_status": "RECONCILED"}
    context.dca_state.write_text(json.dumps({"bots": {
        "dca-live-btcusdt-200": {"pair": "BTC-USDT", "latest": {
            **common, "raw_pnl_quote": "9.99", "pnl_quote": "-7.62",
        }},
        "dca-live-ethusdt-200": {"pair": "ETH-USDT", "latest": {
            **common, "raw_pnl_quote": "-11.2574", "pnl_quote": "-26.2173",
        }},
    }}), encoding="utf-8")
    common_event = {"source": "dca-live-guard", "strategy": "dca", "bot": "dca-live-ethusdt-200",
                    "pair": "ETH-USDT", "occurred_at": at}
    individual = event(
        **common_event, mechanism="strategy_loss_breaker", trigger_value="-26.2185",
        reason="single bot PnL -26.2185 <= -16 USDT",
    )
    context.annotate(individual)
    message = format_event(individual)
    assert "累计实际盈亏（扣费后含持仓估值） -11.26 USDT" in message
    assert "本轮风控盈亏（触发时） -26.2185 USDT" in message
    assert "亏损限额 16.00 USDT" in message and "触发时净损益" not in message
    portfolio = event(
        **common_event, mechanism="portfolio_loss_breaker", trigger_value="-33.8392",
        reason="combined PnL -33.8392 <= -32 USDT",
    )
    context.annotate(portfolio)
    message = format_event(portfolio)
    assert "累计实际盈亏（组合，扣费后含持仓估值） -1.27 USDT" in message
    assert "本轮风控盈亏（组合，触发时） -33.8392 USDT" in message
    signal = event(**common_event, mechanism="v22_weekly_buy_gate", trigger_value="0.93")
    context.annotate(signal)
    message = format_event(signal)
    assert "本轮风控盈亏（账本时点） -26.2173 USDT" in message
    assert "模型风险概率 93.00%" in message


def test_dca_tail_message_requires_completed_dust_audit_and_covered_no_fill_window(tmp_path):
    context = ChannelEventContext(tmp_path / "bots", tmp_path)
    event_time = "2026-11-23T03:17:17.100565+00:00"
    end = datetime.fromisoformat(event_time).timestamp()
    begin = end - 7
    base = event(
        source="dca-live-guard", strategy="dca", bot="dca-live-ethusdt-200", pair="ETH-USDT",
        mechanism="strategy_loss_breaker", transition="EXIT_COMPLETE", phase_to="COOLDOWN",
        action="recoverable_exit_complete", occurred_at=event_time, correlation_id=str(begin),
    )
    audit = {
        "timestamp": "2026-11-23T03:17:17.100049+00:00", "event": "recoverable_exit_complete",
        "bot": base["bot"], "pair": base["pair"], "recovery": {
            "triggered_at": begin, "exit_completed_at": end - 1, "exit_order_attempts": 0,
            "last_flatten_result": {"status": "dust"}, "execution": {"last_fill": {}},
            "exit_verification": {key: True for key in (
                "order_verified", "trade_verified", "balance_verified", "runtime_verified",
                "residual_below_exchange_minimum",
            )},
        },
    }
    context.dca_audit.write_text(json.dumps(audit) + "\n", encoding="utf-8")
    trades = {"truncated": False, "fills_7d": []}
    report = {
        "window": {"start_at_epoch": begin - 60, "end_at_epoch": end + 4},
        "bots": [{"bot_name": base["bot"], "trading_pair": base["pair"], "database_available": True,
                  "position": {"reconciliation_status": "RECONCILED"}, "trades": trades}],
    }
    for transition in ("EXIT_COMPLETE", "COOLDOWN"):
        result = {**base, "transition": transition}
        context.annotate(result, report=report)
        assert "尾仓核验完成，本次未卖出" in format_event(result)

    stale = {**report, "window": {**report["window"], "end_at_epoch": begin - 1}}
    no_evidence = dict(base)
    context.annotate(no_evidence, report=stale)
    assert "尾仓核验完成，本次未卖出" not in format_event(no_evidence)
    for side in ("BUY", "SELL"):
        trades["fills_7d"] = [{"timestamp": begin + 1, "side": side}]
        filled = dict(base)
        context.annotate(filled, report=report)
        assert "尾仓核验完成，本次未卖出" not in format_event(filled)

    audit["recovery"]["exit_order_attempts"] = 1
    context.dca_audit.write_text(json.dumps(audit) + "\n", encoding="utf-8")
    trades["fills_7d"] = []
    prior_order = dict(base)
    context.annotate(prior_order, report=report)
    assert "尾仓核验完成，本次未卖出" not in format_event(prior_order)


def test_dca_reentry_funding_notice_reads_the_same_failed_budget_check(tmp_path):
    context = ChannelEventContext(tmp_path / "bots", tmp_path)
    at = "2026-11-23T03:17:07.634938+00:00"
    when = datetime.fromisoformat(at).timestamp()
    payload = event(
        source="dca-live-guard", strategy="dca", bot="dca-live-ethusdt-200", pair="",
        mechanism="portfolio_loss_breaker", transition="REENTRY", action="wait_for_reentry_verification",
        reason="重入资金不足，保留已买回库存并等待；普通交易仍关闭",
        occurred_at=at, trigger_value="-33.8392", correlation_id="1795348850.1989594",
    )
    audit = {
        "timestamp": "2026-11-23T03:17:07.633969+00:00", "event": "recoverable_reentry_wait",
        "bot": payload["bot"], "reason": payload["reason"], "recovery": {
            "triggered_at": 1795348850.1989594, "reentry_capital": {
                "observed_at": when - 1, "healthy": True, "buy_ready": False, "reason": "insufficient_quote_budget",
                "free_quote": "364.51415786", "required_quote": "380", "required_with_buffer": "380.760",
            },
        },
    }
    context.dca_audit.write_text(json.dumps(audit) + "\n", encoding="utf-8")
    rendered = dict(payload)
    context.annotate(rendered)
    message = format_event(rendered)
    assert "实际可用 364.51 USDT，所需 380.76 USDT（含缓冲，计划额度 380.00 USDT）" in message
    assert "组合，触发时） -33.8392 USDT" in message
    assert "保留已买回库存" not in message

    different_episode = {**payload, "correlation_id": "1795348900"}
    context.annotate(different_episode)
    assert "当时的可用金额和所需金额待核对" in format_event(different_episode)
    assert "364.51" not in format_event(different_episode)


def test_param_publish_waits_for_delivery_and_does_not_claim_orders_have_changed():
    candidate = event(
        mechanism="parameter_update", transition="PARAMETER_APPROVAL_PENDING",
        action="wait_for_telegram_evidence_delivery",
    )
    assert "回测图送达前，机器人继续使用现有参数" in format_event(candidate)
    published = event(
        mechanism="parameter_update", transition="PARAMETER_ACTIVATED",
        action="publish_pair_parameter_selection",
    )
    message = format_event(published)
    assert "新网格参数已发布" in message and "新参数已启用" not in message


def test_cleared_position_in_latched_phase_never_promises_automatic_reentry():
    value = event(
        mechanism="infrastructure_integrity_breaker", transition="EXIT_COMPLETE", phase_to="LATCHED",
        details={"auto_reentry_enabled": True, "cooldown_until": 1787482112},
    )
    message = format_event(value)
    assert "已确认没有剩余可卖持仓" in message and "等待人工复核" in message
    assert "自动重建" not in message and "最早" not in message


def test_fomc_notice_identifies_known_direction_and_leaves_missing_direction_unknown():
    value = event(
        mechanism="fomc_gate", details={"buy_enabled": False}, action="aggregate_gate_blocks_orders",
    )
    message = format_event(value)
    assert "议息保护下，普通买入受限，普通卖出待确认" in message
    assert "其他风控仍然有效" in message


def test_runtime_error_channel_alerts_once_then_reports_recovery(tmp_path):
    events = tmp_path / "events.jsonl"
    state = tmp_path / "runtime-errors.json"
    channel = RuntimeErrorChannel(
        event_path=events, state_path=state, source="grid-live-guard",
        strategy="grid", bot="grid-live-fdusd-400",
        pair="BTC-FDUSD,ETH-FDUSD",
    )
    assert channel.failure(
        "guard_cycle", ConnectionError("connection reset by peer"),
        trading_impact="automatic retry", now=100,
    )
    assert not channel.failure(
        "guard_cycle", ConnectionError("connection reset by peer"),
        trading_impact="automatic retry", now=102,
    )
    restarted = RuntimeErrorChannel(
        event_path=events, state_path=state, source="grid-live-guard",
        strategy="grid", bot="grid-live-fdusd-400",
        pair="BTC-FDUSD,ETH-FDUSD",
    )
    assert not restarted.failure(
        "guard_cycle", ConnectionError("connection reset by peer"),
        trading_impact="automatic retry", now=104,
    )
    assert restarted.recovered("guard_cycle", now=110)
    assert not restarted.recovered("guard_cycle", now=111)
    rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    assert [row["transition"] for row in rows] == ["ERROR_OCCURRED", "ERROR_RECOVERED"]
    assert rows[1]["details"]["occurrences"] == 3
    assert rows[1]["details"]["duration_seconds"] == 10
    assert "风控检查 · 异常" in format_event(rows[0])
    assert "连接被远端中断" in format_event(rows[0])
    assert "风控检查 · 已恢复" in format_event(rows[1])
    assert "持续 10.0 秒，共记录 3 次" in format_event(rows[1])


def test_timestamped_runtime_log_lines_share_one_error_episode(tmp_path):
    events = tmp_path / "events.jsonl"
    state = tmp_path / "runtime-errors.json"
    channel = RuntimeErrorChannel(
        event_path=events, state_path=state, source="grid-live-guard",
        strategy="grid", bot="grid-live-fdusd-400",
        pair="BTC-FDUSD,ETH-FDUSD",
    )
    first = (
        "2026-08-23T15:32:17.005298890Z 15:32:17 - strategy_v2_base - "
        "Live grid cycle failed: 'infrastructure'"
    )
    second = (
        "2026-08-23T15:32:19.002862618Z 15:32:19 - strategy_v2_base - "
        "Live grid cycle failed: 'infrastructure'"
    )
    assert runtime_error_fingerprint_text(first) == (
        "strategy_v2_base - Live grid cycle failed: 'infrastructure'"
    )
    assert runtime_error_fingerprint_text(first) == runtime_error_fingerprint_text(second)
    assert channel.failure("container_log:grid", first, trading_impact="monitor", now=100)
    assert not channel.failure("container_log:grid", second, trading_impact="monitor", now=102)
    assert channel.recovered("container_log:grid", now=110)
    rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    assert [row["transition"] for row in rows] == ["ERROR_OCCURRED", "ERROR_RECOVERED"]
    assert rows[1]["details"]["occurrences"] == 2
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert saved["schema"] == "runtime-error-channel-v3"


def test_runtime_error_fingerprint_keeps_distinct_failure_reasons():
    prefix = "2026-08-23T15:32:19.002862618Z 15:32:19 - strategy - "
    assert runtime_error_fingerprint_text(prefix + "cycle failed: stale contract") != (
        runtime_error_fingerprint_text(prefix + "cycle failed: insufficient balance")
    )


def test_short_runtime_error_is_suppressed_and_kept_for_four_hour_summary(tmp_path):
    events = tmp_path / "events.jsonl"
    state = tmp_path / "runtime-errors.json"
    channel = RuntimeErrorChannel(
        event_path=events, state_path=state, source="grid-live-guard",
        strategy="grid", bot="grid-live-fdusd-400",
        pair="BTC-FDUSD,ETH-FDUSD",
    )
    assert not channel.failure(
        "guard_cycle", ConnectionError("remote end closed connection"),
        trading_impact="automatic retry", now=100, notify_after_seconds=6,
    )
    assert not channel.failure(
        "guard_cycle", ConnectionError("remote end closed connection"),
        trading_impact="automatic retry", now=104, notify_after_seconds=6,
    )
    assert not channel.recovered("guard_cycle", now=105)
    assert not events.exists()
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert saved["history"][-1]["suppressed_as_transient"] is True
    assert saved["history"][-1]["occurrences"] == 2
    assert saved["history"][-1]["duration_seconds"] == 5


def test_runtime_error_alerts_only_after_delay_then_reports_recovery(tmp_path):
    events = tmp_path / "events.jsonl"
    channel = RuntimeErrorChannel(
        event_path=events, state_path=tmp_path / "state.json",
        source="grid-live-guard", strategy="grid", bot="grid",
        pair="BTC-FDUSD,ETH-FDUSD",
    )
    assert not channel.failure(
        "guard_cycle", "api unavailable", trading_impact="retry",
        now=200, notify_after_seconds=6,
    )
    assert channel.failure(
        "guard_cycle", "api unavailable", trading_impact="retry",
        now=206, notify_after_seconds=6,
    )
    assert channel.recovered("guard_cycle", now=208)
    rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    assert [row["transition"] for row in rows] == ["ERROR_OCCURRED", "ERROR_RECOVERED"]
    assert rows[0]["details"]["notification_delay_seconds"] == 6
    assert rows[0]["details"]["occurrences"] == 2


def test_internal_get_retry_is_recorded_without_telegram_event(tmp_path):
    state = tmp_path / "state.json"
    events = tmp_path / "events.jsonl"
    channel = RuntimeErrorChannel(
        event_path=events, state_path=state, source="grid-live-guard",
        strategy="grid", bot="grid", pair="BTC-FDUSD,ETH-FDUSD",
    )
    channel.record_transient_recovery(
        "guard_cycle", "RemoteDisconnected", occurrences=1,
        duration_seconds=0.2, now=300,
    )
    assert not events.exists()
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert saved["history"][-1]["alert_sent"] is False
    assert saved["history"][-1]["suppressed_as_transient"] is True


def test_four_hour_report_counts_only_recent_suppressed_grid_recoveries(tmp_path):
    reporting = UnifiedTelegramReporting.__new__(UnifiedTelegramReporting)
    reporting.grid_state = tmp_path
    now = datetime.fromtimestamp(20_000, timezone.utc)
    (tmp_path / "runtime_error_state.json").write_text(json.dumps({
        "history": [
            {"component": "guard_read:binance_public", "recovered_at": 19_000,
             "occurrences": 2, "summary": "recent", "suppressed_as_transient": True},
            {"component": "guard_read:binance_public", "recovered_at": 1_000,
             "occurrences": 5, "summary": "old", "suppressed_as_transient": True},
            {"component": "report_cycle", "recovered_at": 19_500,
             "occurrences": 3, "summary": "other", "suppressed_as_transient": True},
            {"component": "guard_read:hummingbot_api", "recovered_at": 19_800,
             "occurrences": 1, "summary": "alerted", "suppressed_as_transient": False},
            {"component": "trade_sync:order-1", "recovered_at": 19_900,
             "duration_seconds": 142, "occurrences": 1,
             "summary": "myTrades 500", "suppressed_as_transient": False},
        ]
    }), encoding="utf-8")
    summary = reporting._grid_transport_summary(now)
    assert summary["recovered_episodes"] == 1
    assert summary["retry_attempts"] == 2
    assert summary["last_reason"] == "recent"
    assert summary["trade_sync_recovered"] == 1
    assert summary["trade_sync_longest_recovery_seconds"] == 142
    assert summary["trade_sync_pending"] == 0


def test_management_runtime_error_snapshot_contains_only_active_episodes(tmp_path):
    reporting = UnifiedTelegramReporting.__new__(UnifiedTelegramReporting)
    reporting.grid_state = tmp_path / "grid"
    reporting.dca_state = tmp_path / "dca"
    reporting.output = tmp_path / "dca" / "telegram"
    reporting.grid_state.mkdir()
    reporting.dca_state.mkdir()
    reporting.output.mkdir()
    (reporting.grid_state / "runtime_error_state.json").write_text(json.dumps({
        "components": {
            "active": {"active": True, "summary": "HTTP 500", "occurrences": 2},
            "recovered": {"active": False, "summary": "old error", "occurrences": 7},
        }
    }), encoding="utf-8")
    payload = reporting._publish_current_runtime_errors(datetime.now(timezone.utc))
    assert [row["component"] for row in payload["errors"]] == ["active"]
    saved = json.loads((reporting.output / "current_runtime_errors.json").read_text(
        encoding="utf-8"
    ))
    assert saved["errors"][0]["summary"] == "HTTP 500"
    assert "old error" not in json.dumps(saved)


def test_runtime_order_error_recovers_only_after_quiet_window(tmp_path):
    channel = RuntimeErrorChannel(
        event_path=tmp_path / "events.jsonl", state_path=tmp_path / "state.json",
        source="strategy", strategy="dca", bot="dca", pair="ETH-USDT",
    )
    channel.failure("order_submission", "balance insufficient", trading_impact="rejected", now=10)
    assert not channel.recover_if_quiet("order_submission", quiet_seconds=300, now=309)
    assert channel.recover_if_quiet("order_submission", quiet_seconds=300, now=310)


def test_runtime_error_is_redacted_and_truncated():
    raw = (
        "GET https://api.telegram.org/bot123456:SECRET/sendMessage?signature=abc "
        "api_key=visible password=hunter2 token=secret " + "x" * 1000
    )
    value = sanitize_runtime_error(raw)
    assert "123456:SECRET" not in value
    assert "visible" not in value
    assert "hunter2" not in value
    assert "token=secret" not in value
    assert "[REDACTED]" in value
    assert len(value) <= 600


def test_runtime_error_notification_failure_never_breaks_producer(tmp_path):
    channel = RuntimeErrorChannel(
        event_path=tmp_path / "directory", state_path=tmp_path / "state.json",
        source="test", strategy="dca", bot="bot", pair="BTC-USDT",
    )
    channel.event_path.mkdir()
    assert not channel.failure(
        "cycle", RuntimeError("boom"), trading_impact="none", now=10
    )


def test_outbox_health_exposes_sanitized_delivery_retry(tmp_path):
    outbox = TelegramOutbox(tmp_path / "outbox.sqlite", channel_id="channel")
    outbox.enqueue(event_id="event", kind="message", text="alert")
    outbox.connection.execute(
        "UPDATE outbox SET attempts=2,last_error=? WHERE event_id='event'",
        ("token=very-secret transport timeout",),
    )
    outbox.connection.commit()
    health = outbox.health()
    assert health["retrying"] == 1
    assert health["max_attempts"] == 2
    assert "very-secret" not in health["last_error"]
    outbox.close()


def test_runtime_log_filter_selects_errors_and_redacts_secrets():
    lines = [
        "2026-08-13 INFO strategy started successfully",
        "2026-08-13 ERROR order rejected token=secret balance insufficient",
        "2026-08-13 client_order_tracker Order abc has failed at Binance",
        "2026-08-13 INFO validation completed with 0 errors",
    ]
    found = runtime_error_lines(lines)
    assert len(found) == 2
    assert "order rejected" in found[0]
    assert "secret" not in found[0]


def test_grid_maker_cross_rejection_is_owned_by_structured_layer_channel():
    line = (
        'client_order_tracker - Order x-grid has failed. HTTP 400 '
        'Error: {"code":-2010,"msg":"Order would immediately match and take."}'
    )
    assert runtime_error_lines([line]) == [line]
    assert is_structured_grid_maker_rejection(line)
    assert not is_structured_grid_maker_rejection(
        'Order x-grid has failed: {"code":-2010,"msg":"Account has insufficient balance"}'
    )


def test_correlated_event_id_is_stable_across_guard_cycles():
    first = event(occurred_at="2026-08-08T00:00:00+00:00")
    second = event(occurred_at="2026-08-08T00:00:02+00:00")
    assert first["event_id"] == second["event_id"]
    assert first["occurred_at"] != second["occurred_at"]


def test_inventory_message_uses_actual_active_runtime_instead_of_latched_claim():
    value = event(
        strategy="account", bot="shared-binance-spot", pair="BTC-USDT",
        mechanism="account_inventory",
        transition="INVENTORY_UNATTRIBUTED_DETECTED",
        correlation_id="inventory-episode-btc",
        details={
            "inventory_phase": "DETECTED",
            "confirmation": {"cycles": 1, "confirmed": False},
            "runtime": {
                "trading_normal": True,
                "active_order_count": 24,
                "robots": {
                    "grid-live-fdusd-400": {"phase": "ACTIVE", "running": True},
                    "dca-live-btcusdt-200": {"phase": "ACTIVE", "running": True},
                    "dca-live-ethusdt-200": {"phase": "ACTIVE", "running": True},
                },
            },
        },
    )
    message = format_event(value)
    assert "事件发生时，机器人交易正常" in message
    assert "24 笔活动挂单" in message
    assert "LATCHED" not in message and "ACTIVE" not in message


def test_inventory_dust_classified_is_supported_and_explains_no_trade():
    value = event(
        strategy="account", bot="shared-binance-spot", pair="ETH-USDT",
        mechanism="account_inventory", transition="INVENTORY_DUST_CLASSIFIED",
        reason="unattributed_inventory_below_exchange_minimum",
        action="record_dust_no_order", correlation_id="inventory-episode-eth",
        details={
            "inventory_phase": "DUST", "quantity": "0.0022",
            "tradable_quantity": "0.0022", "estimated_notional": "4.24",
            "minimum_notional": "5", "dust_reason": "below_minimum_notional",
            "runtime": {"trading_normal": True, "robots": {}},
        },
    )
    message = format_event(value)
    assert "小额余额已登记" in message
    assert "未提交卖单" in message
    assert "4.24 USDT" in message and "最低单笔 5 USDT" in message
    assert "Dust" not in message and "record_dust_no_order" not in message


def test_inventory_deficit_message_uses_shortage_fields_not_dust_fields():
    value = event(
        strategy="account", bot="shared-binance-spot", pair="ETH-USDT",
        mechanism="account_inventory", transition="INVENTORY_OWNERSHIP_DEFICIT",
        reason="confirmed_strategy_ownership_exceeds_exchange_balance",
        action="fail_closed_no_liquidation", correlation_id="deficit-eth",
        details={
            "inventory_phase": "RECOVERED",
            "ownership_deficit": "0.0048",
            "deficit_quantity": "0.0048",
            "deficit_estimated_notional": "9.14",
            "tradable_quantity": "0",
            "minimum_notional": "5",
            "dust_reason": "rounded_quantity_zero",
            "confirmation": {"cycles": 0, "confirmed": False},
            "deficit_confirmation": {"cycles": 3, "confirmed": True},
            "runtime": {"trading_normal": False, "robots": {}},
        },
    )
    message = format_event(value)
    assert "差额 0.0048 ETH，估值约 9.14 USDT" in message
    assert "连续核对 3/3 次，已确认" in message
    assert "暂停这项余额卖出" in message
    assert "交易所最低单笔" not in message and "RECOVERED" not in message


def test_outbox_ingestion_and_restart_are_idempotent():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "events.jsonl"
        append_event(source, event())
        append_event(source, event())
        outbox = TelegramOutbox(root / "outbox.sqlite")
        assert outbox.ingest(source) == 1
        assert outbox.ingest(source) == 0
        assert outbox.health()["pending"] == 1
        outbox.close()
        restarted = TelegramOutbox(root / "outbox.sqlite")
        assert restarted.ingest(source) == 0
        assert restarted.health()["pending"] == 1
        restarted.close()


def test_outbox_maintenance_downsamples_history_and_never_deletes_pending(tmp_path):
    now = 2_000_000_000.0
    outbox = TelegramOutbox(
        tmp_path / "outbox.sqlite", channel_id="channel",
        max_bytes=8 * 1024 * 1024, profit_retention_days=370,
        profit_high_resolution_days=8, sent_retention_days=90,
        maintenance_seconds=3600,
    )
    old = now - 10 * 86400
    for offset in (0, 60, 120, 180):
        outbox.connection.execute(
            "INSERT INTO profit_snapshot VALUES (?,?,?,?,?,?,?)",
            ("grid", "BTC-FDUSD", old + offset, 1, 201, 0, "x" * 2000),
        )
    outbox.enqueue(event_id="pending", kind="message", text="must survive")
    outbox.enqueue(event_id="old-sent", kind="message", text="old audit")
    outbox.connection.execute(
        "UPDATE outbox SET status='sent',sent_at=? WHERE event_id='old-sent'",
        (now - 100 * 86400,),
    )
    outbox.connection.commit()

    report = outbox.maintain(force=True, now=now)

    assert outbox.connection.execute(
        "SELECT COUNT(*) FROM profit_snapshot"
    ).fetchone()[0] == 1
    assert outbox.connection.execute(
        "SELECT LENGTH(payload_json) FROM profit_snapshot"
    ).fetchone()[0] < 512
    assert outbox.connection.execute(
        "SELECT status FROM outbox WHERE event_id='pending'"
    ).fetchone()[0] == "pending"
    assert outbox.connection.execute(
        "SELECT COUNT(*) FROM outbox WHERE event_id='old-sent'"
    ).fetchone()[0] == 0
    assert report["deleted_downsampled_snapshots"] == 3
    outbox.close()


def test_outbox_size_limit_compacts_legacy_payloads_and_is_exposed_in_health(tmp_path):
    path = tmp_path / "outbox.sqlite"
    outbox = TelegramOutbox(
        path, max_bytes=8 * 1024 * 1024,
        profit_high_resolution_days=1, maintenance_seconds=60,
    )
    now = time.time()
    payload = "z" * 8192
    for index in range(1_500):
        outbox.connection.execute(
            "INSERT INTO profit_snapshot VALUES (?,?,?,?,?,?,?)",
            ("grid", "ETH-FDUSD", now - index * 60, 1, 201, 0, payload),
        )
    outbox.connection.commit()

    report = outbox.maintain(force=True, now=now)
    health = outbox.health()

    assert report["compacted_payloads"] == 1_500
    assert health["database"]["max_bytes"] == 8 * 1024 * 1024
    assert health["database"]["within_limit"] is True
    assert health["database"]["size_bytes"] <= 8 * 1024 * 1024
    outbox.close()


class FakeResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"ok": True, "result": {"message_id": 7}}


class FakeSession:
    def __init__(self):
        self.urls = []

    def post(self, url, **kwargs):
        self.urls.append(url)
        return FakeResponse()


def test_notification_client_only_uses_one_way_send_apis():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        token = root / "token"
        token.write_text("notify-token", encoding="utf-8")
        photo = root / "card.png"
        photo.write_bytes(b"png")
        session = FakeSession()
        client = TelegramChannelClient(token, "-100123", session=session)
        client.send_message("hello")
        client.send_file(photo, kind="photo")
        client.send_file(photo, kind="document")
        assert [url.rsplit("/", 1)[-1] for url in session.urls] == [
            "sendMessage", "sendPhoto", "sendDocument",
        ]
        assert all("getUpdates" not in url for url in session.urls)


def test_profit_report_is_sent_as_telegram_markdown():
    class MarkdownSession:
        def __init__(self):
            self.data = None

        def post(self, url, **kwargs):
            self.data = kwargs["data"]
            return FakeResponse()

    report = build_event(
        source="test", strategy="grid+dca", bot="4 robots",
        pair="BTC-FDUSD", mechanism="profit_report",
        transition="PROFIT_REPORT", reason="scheduled",
        details={
            "slot": "2026-08-09T12:00:00+08:00",
            "robots": [{
                "strategy": "grid", "pair": "BTC-FDUSD", "quote_asset": "FDUSD",
                "profit": {
                    "four_hour_mtm_quote": None,
                    "twenty_four_hour_mtm_quote": None,
                    "seven_day_mtm_quote": None,
                    "all_time_mtm_quote": 7.665,
                },
                "runtime_transport": {"recovered_episodes": 2},
            }],
        },
    )
    text = format_event(report)
    assert text.startswith(MARKDOWN_MESSAGE_PREFIX)
    assert "*Grid · BTC-FDUSD*" in text
    assert "- 累计 `+7.6650 FDUSD`" in text
    assert "Guard只读连接自动恢复" not in text
    assert "成交同步延迟" not in text
    with tempfile.TemporaryDirectory() as directory:
        token = Path(directory) / "token"
        token.write_text("notify-token", encoding="utf-8")
        session = MarkdownSession()
        TelegramChannelClient(token, "-100123", session=session).send_message(text)
        assert session.data["parse_mode"] == "Markdown"
        assert MARKDOWN_MESSAGE_PREFIX not in session.data["text"]


def test_telegram_transport_error_never_leaks_bot_token():
    class FailingSession:
        def post(self, url, **kwargs):
            raise requests.Timeout(f"timeout for {url}")

    with tempfile.TemporaryDirectory() as directory:
        token = Path(directory) / "token"
        token.write_text("super-secret-notify-token", encoding="utf-8")
        client = TelegramChannelClient(token, "-100123", session=FailingSession())
        try:
            client.send_message("hello")
        except RuntimeError as exc:
            assert "super-secret-notify-token" not in str(exc)
        else:
            raise AssertionError("transport failure should raise")


def test_send_failure_is_persisted_for_exponential_retry_without_trade_exception():
    class FailingClient:
        def send_message(self, text):
            raise TimeoutError("telegram timeout")

    with tempfile.TemporaryDirectory() as directory:
        outbox = TelegramOutbox(Path(directory) / "outbox.sqlite", channel_id="-100123")
        outbox.enqueue(event_id="event-1", kind="message", text="alert")
        assert outbox.drain(FailingClient(), now=10**12) == 0
        row = outbox.connection.execute(
            "SELECT status,attempts,last_error,next_attempt FROM outbox"
        ).fetchone()
        assert row[0] == "pending" and row[1] == 1
        assert "TimeoutError" in row[2] and row[3] > 0
        outbox.close()


def test_beijing_slot_only_sends_current_period_once():
    with tempfile.TemporaryDirectory() as directory:
        outbox = TelegramOutbox(Path(directory) / "outbox.sqlite")
        now = datetime(2026, 8, 8, 1, 59, tzinfo=timezone.utc)  # 09:59 BJT
        due, slot = outbox.slot_due(now=now)
        assert due and slot.startswith("2026-08-08T08:00:00")
        outbox.mark_slot(slot)
        assert outbox.slot_due(now=now) == (False, slot)
        outbox.close()


def test_mobile_card_is_one_robot_native_1600_png():
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "grid_btc.png"
        render_mobile_profit_card({
            "strategy": "grid", "pair": "BTC-FDUSD", "quote_asset": "FDUSD",
            "generated_at_bjt": "2026-08-08T12:00:00+08:00", "data_age_seconds": 3,
            "profit": {"four_hour_mtm_quote": 1, "twenty_four_hour_mtm_quote": 2,
                       "seven_day_mtm_quote": -1, "all_time_mtm_quote": 8},
            "equity": 208, "peak_equity": 210, "drawdown_pct": 0.95,
            "owned_base": "0.002", "fees_quote": 0, "buys": 3, "sells": 2,
            "owned_inventory_mtm_quote": "0.4435",
            "tradable_risk_exposure_quote": 0,
            "ordinary_trade_count": 5, "risk_exit_trades": 1,
            "phase": "ACTIVE", "v22_gate": "放行", "fomc_gate": "放行",
            "active_runtime": {"orders": 4},
            "trading_status": {
                "system_health": "HEALTHY", "trade_mode": "NORMAL",
                "trading_normal": True, "phase": "ACTIVE",
                "final_permissions": {"buy_enabled": True, "sell_enabled": True},
                "runtime_generation": "a" * 64, "release_sha256": "b" * 64,
                "model_week": 38, "cutover_phase": "ACTIVE",
                "gate_statuses": [{
                    "mechanism": "v22_weekly_buy_gate", "label": "v22周度BUY门",
                    "enabled": True, "applicable": True, "health": "HEALTHY",
                    "state": "RISK_ON", "buy_enabled": True, "sell_enabled": True,
                    "reason": "long_risk_gate_clear",
                }],
            },
            "equity_series": [200, 203, 208], "drawdown_series": [0, 1, 0.95],
        }, output)
        with Image.open(output) as image:
            assert image.width == 1600 and image.height >= 2000
            assert image.format == "PNG"


def test_mobile_card_inventory_values_accept_quote_assets_zero_and_bad_values(tmp_path):
    base = {
        "strategy": "dca", "pair": "BTC-USDT",
        "generated_at_bjt": "2026-08-30T12:00:00+08:00", "data_age_seconds": 1,
        "profit": {}, "equity": 200, "peak_equity": 200, "drawdown_pct": 0,
        "owned_base": "0.000005682327138578196897323272",
        "fees_quote": 0, "buys": 0, "sells": 1,
        "ordinary_trade_count": 0, "risk_exit_trades": 1,
        "phase": "COOLDOWN", "active_runtime": {},
        "trading_status": {
            "system_health": "HEALTHY", "trade_mode": "COOLDOWN",
            "trading_normal": False, "phase": "COOLDOWN",
            "final_permissions": {"buy_enabled": False, "sell_enabled": False},
            "gate_statuses": [],
        },
    }
    cases = [
        ("USDT", "0.4435", "0"),
        ("FDUSD", 0, None),
        ("USDT", "not-a-number", "NaN"),
    ]
    for index, (quote_asset, owned, tradable) in enumerate(cases):
        report = dict(base)
        report.update({
            "quote_asset": quote_asset,
            "owned_inventory_mtm_quote": owned,
            "tradable_risk_exposure_quote": tradable,
        })
        output = tmp_path / f"card-{index}.png"
        render_mobile_profit_card(report, output)
        with Image.open(output) as image:
            assert image.width == 1600 and image.height >= 2000


def test_profit_png_failure_does_not_block_event_ingest_or_mark_slot(tmp_path):
    class FakeOutbox:
        def __init__(self):
            self.marked = False
            self.ingested = []
            self.drains = 0

        def slot_due(self, *, now=None):
            return not self.marked, "2026-08-30T20:00:00+08:00"

        def mark_slot(self, slot):
            self.marked = True

        def ingest(self, source, attachment_builder=None, event_context=None):
            self.ingested.append(Path(source))

        def drain(self, client):
            self.drains += 1
            return 0

        def health(self):
            return {"pending": 0, "retrying": 0, "max_attempts": 0}

    class FakeWorker:
        schedule = staticmethod(lambda event: [])

        @staticmethod
        def poll():
            return {"active": False}

        @staticmethod
        def finalize_delivery_receipts():
            return 0

    class FakePublisher:
        @staticmethod
        def publish(statuses, now=None):
            return {"catalog_sha256": "a" * 64}

    reporting = UnifiedTelegramReporting.__new__(UnifiedTelegramReporting)
    reporting.enabled = True
    reporting.profit_enabled = True
    reporting.client = object()
    reporting.events = tmp_path / "events.jsonl"
    reporting.dca_state = tmp_path
    reporting.output = tmp_path / "telegram"
    reporting.inventory_status_path = tmp_path / "inventory" / "account_inventory_status.json"
    reporting.grid_state = tmp_path / "grid"
    reporting.bots_path = tmp_path / "bots"
    reporting.channel_event_context = ChannelEventContext(reporting.bots_path, reporting.dca_state)
    reporting.outbox = FakeOutbox()
    reporting.parameter_worker = FakeWorker()
    reporting.management_parameters = FakePublisher()
    reporting.update_snapshots = lambda report, now: [{"trading_status": {}}]
    reporting._publish_current_runtime_errors = lambda now: {"errors": []}
    attempts = []

    def queue(robots, slot, now):
        attempts.append(slot)
        if len(attempts) == 1:
            raise RuntimeError("png render failed")

    reporting._queue_profit_report = queue
    now = datetime(2026, 8, 30, 12, 0, tzinfo=timezone.utc)
    first = reporting.cycle({}, now=now)
    assert first["profit_report_error"] == "RuntimeError: png render failed"
    assert reporting.outbox.marked is False
    assert reporting.outbox.drains == 1
    assert len(reporting.outbox.ingested) >= 2

    second = reporting.cycle({}, now=now)
    assert second["profit_report_error"] == ""
    assert reporting.outbox.marked is True
    third = reporting.cycle({}, now=now)
    assert third["profit_report_error"] == ""
    assert attempts == [
        "2026-08-30T20:00:00+08:00",
        "2026-08-30T20:00:00+08:00",
    ]


def test_mobile_card_dust_text_only_contains_usdt_valuation():
    value = dust_usdt_display({
        "quantity": "0.002160779092935063",
        "estimated_notional": "3.983318",
    })
    assert value == "约 3.9833 USDT"
    assert "ETH" not in value
    assert "0.002160" not in value


def test_mobile_card_status_and_phase_are_clear_chinese():
    assert system_health_display("HEALTHY") == "健康"
    assert system_health_display("FAILED") == "故障"
    assert trade_mode_display("NORMAL") == "正常交易"
    assert trade_mode_display("REENTRY") == "等待重入，暂停交易"
    assert phase_display("ACTIVE") == "正常交易"
    assert phase_display("LATCHED") == "已锁存"


def test_every_robot_card_has_asset_scoped_dust_row():
    assert dust_metric("ETH-FDUSD", {
        "quantity": "0.002160779092935063",
        "estimated_notional": "3.983318",
    }) == ("共享账户 ETH Dust", "约 3.9833 USDT")
    assert dust_metric("BTC-USDT", None) == ("共享账户 BTC Dust", "无")


def test_grid_parameter_report_requires_hash_bound_six_png_evidence(monkeypatch):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        evidence = root / "grid-evidence"
        evidence.mkdir()
        parameter_sha = "a" * 64
        images = []
        for pair in ("BTC-FDUSD", "ETH-FDUSD"):
            for window in ("360d", "2026_jan_feb", "2026_may_june"):
                path = evidence / f"{pair}_{window}.png"
                Image.new("RGB", (1440, 2400), "white").save(path)
                import hashlib
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                images.append({"pair": pair, "window": window, "path": path.name,
                               "sha256": digest})
        (evidence / "grid_parameter_evidence_manifest.json").write_text(json.dumps({
            "schema": "grid-parameter-mobile-evidence-v1",
            "parameter_sha256": parameter_sha,
            "evidence_complete": True,
            "images": images,
        }), encoding="utf-8")
        monkeypatch.setenv("GRID_PARAMETER_EVIDENCE_ROOT", str(evidence))
        value = event(
            mechanism="parameter_update", transition="PARAMETER_ACTIVATED",
            parameter_sha256=parameter_sha,
            details={"report_request": "grid_360d", "candidate": {"levels": 10}},
        )
        attachments = build_parameter_attachments(
            value, release_root=root / "release", output_root=root / "out",
        )
        assert len(attachments) == 6
        assert sum(item["kind"] == "photo" for item in attachments) == 6
        assert {item["kind"] for item in attachments} == {"photo"}
        assert all(item["evidence_complete"] is True for item in attachments)
        assert all(Path(item["path"]).is_file() for item in attachments)


def test_v22_parameter_report_is_twelve_pngs_without_documents(tmp_path):
    release = ROOT / "release_packages" / "ethbtc-forced-exit"
    value = event(
        mechanism="parameter_update",
        transition="MODEL_APPROVAL_PENDING",
        strategy="grid+dca",
        model_sha256="a" * 64,
        details={"report_request": "v22_png_windows"},
    )
    attachments = build_parameter_attachments(
        value, release_root=release, output_root=tmp_path / "out",
    )
    assert len(attachments) == 12
    assert {item["kind"] for item in attachments} == {"photo"}
    assert all(Path(item["path"]).is_file() for item in attachments)
    captions = "\n".join(str(item["caption"]) for item in attachments)
    assert "过去360天" in captions
    assert "2026年1–2月" in captions
    assert "2026年5–6月" in captions


def test_pending_weekly_candidate_uses_family_replay_evidence(tmp_path):
    release_sha = "c" * 64
    family = tmp_path / "ethbtc-forced-exit"
    candidate = family / "releases" / release_sha
    (candidate / "shadow_package").mkdir(parents=True)
    (candidate / "shadow_package" / "shadow_lock.json").write_text(
        json.dumps({"effective_start": 123}), encoding="utf-8",
    )
    evidence = family / "evidence"
    evidence.mkdir(parents=True)
    for name in ("summary.json", "audit_series.csv.gz", "risk_intervals.csv"):
        (evidence / name).write_bytes(b"evidence")

    identity_root, evidence_root = _resolve_report_inputs(
        family, {"release_sha256": release_sha},
    )

    assert identity_root == candidate
    assert evidence_root == family


def test_evidence_receipt_is_written_only_after_all_photos_are_sent(tmp_path):
    outbox = TelegramOutbox(tmp_path / "outbox.sqlite", channel_id="-100-test")
    worker = ParameterReportWorker(
        root=tmp_path / "telegram", release_root=tmp_path / "release", outbox=outbox,
    )
    event_id = "e" * 64
    attachments = []
    for index in range(12):
        path = tmp_path / f"photo-{index}.png"
        path.write_bytes(f"photo-{index}".encode())
        import hashlib
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        attachments.append({"path": str(path), "kind": "photo", "sha256": digest,
                            "evidence_complete": True})
        outbox.enqueue(event_id=event_id, kind="photo", text=str(index),
                       file_path=path, file_sha256=digest)
    outbox.enqueue(event_id=event_id, kind="message", text="approval")
    marker = worker.jobs / f"{event_id}.done"
    marker.write_text(json.dumps({
        "event_id": event_id, "release_sha256": "c" * 64,
        "model_sha256": "b" * 64, "parameter_sha256": "",
        "report_request": "v22_png_windows", "attachments": attachments,
    }), encoding="utf-8")
    assert worker.finalize_delivery_receipts() == 0
    outbox.connection.execute(
        "UPDATE outbox SET status='sent',sent_at=1,telegram_message_id='42' WHERE event_id=?",
        (event_id,),
    )
    outbox.connection.commit()
    assert worker.finalize_delivery_receipts() == 1
    receipt = json.loads((
        worker.receipts / f"{'c' * 64}.json"
    ).read_text(encoding="utf-8"))
    assert receipt["expected_photo_count"] == 12
    assert len(receipt["photo_sha256"]) == 12
    assert receipt["delivery_receipt_sha256"]
    worker.executor.shutdown(wait=True)
    outbox.close()


def test_latched_prompt_contains_binding_but_no_secret_or_command():
    value = event(
        mechanism="infrastructure_integrity_breaker", transition="LATCHED",
        release_sha256="a" * 64, model_sha256="b" * 64,
        requires_manual_action=True, phase_to="LATCHED",
    )
    prompt = hermes_recovery_prompt(value)
    assert value["event_id"] in prompt
    assert "请先核对清仓、挂单、资金归属" in prompt and "一次性恢复审批" in prompt
    assert "Token" not in prompt and "reset --" not in prompt


def test_grid_integrity_failure_uses_stable_event_id_across_contract_refreshes(tmp_path):
    guard = GridGuard.__new__(GridGuard)
    guard.notification_path = tmp_path / "events.jsonl"
    details = {
        "runtime_healthy": False,
        "reason": "fail_closed:no signed weekly model covers BTC-FDUSD",
        "gate": {"generated_at": "first", "release_sha256": "a" * 64,
                 "model_sha256": "b" * 64, "pairs": {}},
    }
    guard._emit_notification("grid_xgboost_risk_gate_transition", details)
    details["gate"]["generated_at"] = "second"
    guard._emit_notification("grid_xgboost_risk_gate_transition", details)
    rows = [json.loads(line) for line in guard.notification_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["event_id"] == rows[1]["event_id"]


def test_grid_log_scanner_suppresses_structured_maker_crossing_duplicate(tmp_path):
    class DockerLogs:
        def logs_since(self, _name, _since):
            return [
                'client_order_tracker - Order x-grid has failed. HTTP 400 '
                'Error: {"code":-2010,"msg":"Order would immediately match and take."}'
            ]

    class ErrorRecorder:
        def __init__(self):
            self.failures = []
            self.recoveries = []

        def failure(self, *args, **kwargs):
            self.failures.append((args, kwargs))

        def recovered(self, *args, **kwargs):
            self.recoveries.append((args, kwargs))

        def recover_if_quiet(self, *args, **kwargs):
            self.recoveries.append((args, kwargs))

    guard = GridGuard.__new__(GridGuard)
    guard.emergency_docker = DockerLogs()
    guard.runtime_log_cursors = {"grid-live-fdusd-400": 1.0}
    guard.runtime_log_cursor_path = tmp_path / "cursor.json"
    guard.runtime_errors = ErrorRecorder()

    guard._scan_runtime_logs()

    assert guard.runtime_errors.failures == []
    assert guard.runtime_log_cursor_path.exists()


def test_grid_trade_sync_500_recovers_immediately_on_same_order_fill(tmp_path):
    order_id = "x-MG43PCSNBBCFD65a1ac3175a41c707"

    class DockerLogs:
        batches = [
            [
                "14:00:06 - BinanceExchange - Failed to fetch trade updates for order "
                f"{order_id}. Error: GET /api/v3/myTrades. HTTP status is 500. Error: N/A"
            ],
            [
                "14:02:26 - client_order_tracker - The BUY order "
                f"{order_id} amounting to 0.00014/0.00014 BTC has been filled at 78866 FDUSD."
            ],
        ]

        def logs_since(self, _name, _since):
            return self.batches.pop(0)

    guard = GridGuard.__new__(GridGuard)
    guard.emergency_docker = DockerLogs()
    guard.runtime_log_cursors = {"grid-live-fdusd-400": 1.0}
    guard.runtime_log_cursor_path = tmp_path / "cursor.json"
    guard.state_path = tmp_path / "guard-state.json"
    guard.state = {}
    events = tmp_path / "events.jsonl"
    guard.runtime_errors = RuntimeErrorChannel(
        event_path=events, state_path=tmp_path / "runtime-errors.json",
        source="grid-live-guard", strategy="grid",
        bot="grid-live-fdusd-400", pair="BTC-FDUSD,ETH-FDUSD",
    )
    with patch("live_guard.grid_live_guard.time.time", return_value=100.0) as clock:
        guard._scan_runtime_logs()
        clock.return_value = 242.0
        guard._scan_runtime_logs()

    rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    trade_rows = [
        row for row in rows
        if row.get("details", {}).get("component") == f"trade_sync:{order_id}"
    ]
    assert [row["transition"] for row in trade_rows] == [
        "ERROR_OCCURRED", "ERROR_RECOVERED",
    ]
    assert trade_rows[-1]["details"]["duration_seconds"] == 142
    assert trade_rows[-1]["details"]["trading_status"].startswith("订单最终状态已")
    assert guard.state["trade_sync_pending"] == {}
    assert not any(
        row.get("details", {}).get("component") == "container_log:grid-live-fdusd-400"
        for row in rows
    )


def test_risk_event_message_leads_with_trade_impact_and_hides_internal_codes():
    value = event(
        strategy="grid", mechanism="strategy_drawdown_breaker",
        transition="TRIGGERED", reason="drawdown 3.01% >= 3.00%",
        action="cancel_orders_and_flatten",
    )
    message = format_event(value)
    headline, impact, measurement, *_ = message.splitlines()
    assert "单交易对回撤保护" in headline
    assert "暂停普通交易" in impact and "卖出该策略可交易的归属持仓" in impact
    assert "触发时回撤 3.01%" in measurement
    assert all(value[field] not in message for field in ("mechanism", "transition", "reason", "action"))


def test_grid_drawdown_exit_message_has_threshold_cooldown_dust_and_reentry_conditions():
    value = event(
        strategy="grid", pair="ETH-FDUSD",
        mechanism="strategy_drawdown_breaker", transition="COOLDOWN",
        reason="drawdown=3.03%", trigger_value="0.0303437469709546",
        threshold="0.03", phase_to="COOLDOWN", action="risk_exit_complete",
        details={
            "cooldown_until": 1787482112,
            "remaining_dust_base": "0.00009420",
            "remaining_dust_quote": "0.225644706",
            "quote_asset": "FDUSD",
            "auto_reentry_enabled": True,
            "healthy_cycles_required": 3,
        },
    )
    message = format_event(value)
    assert "触发时回撤 3.03%，阈值 3.00%" in message
    assert "最早 2026-08-23 18:48:32 台北时间可检查恢复条件" in message
    assert "小额持仓 0.00009420 ETH，估值约 0.2256 FDUSD" in message
    assert "各项风控放行并通过连续 3 次检查后，才会自动重建持仓" in message


def test_capital_budget_alert_explains_that_trading_is_not_blocked():
    message = format_event({
        "mechanism": "capital_budget_gate",
        "strategy": "dca",
        "transition": "TRIGGERED",
        "reason": "insufficient_quote_budget",
        "details": {"free_quote": "18.68", "required_quote": "190"},
    })
    assert "这条资金提醒不影响买卖权限" in message
    assert "可用 18.68 USDT，计划预算 190 USDT" in message


def test_recovered_explanation_never_claims_all_gates_are_open():
    value = event(
        strategy="dca", mechanism="v22_weekly_buy_gate",
        transition="RECOVERED", reason="weekly signal returned risk-on",
        phase_from="REENTRY", phase_to="ACTIVE",
        details={
            "buy_enabled": True,
            "effective_buy_enabled": True,
            "effective_sell_enabled": True,
            "recovery_phase": "ACTIVE",
            "execution_applied": True,
            "controller_update_status": "applied",
        },
    )
    message = format_event(value)
    assert "v22 已解除新增买入限制" in message
    assert "普通买入已放行，普通卖出已放行" in message
    assert "交易正常" not in message


def test_dca_v22_recovered_but_another_gate_still_blocks_buy_is_explicit():
    value = event(
        strategy="dca", mechanism="v22_weekly_buy_gate",
        transition="RECOVERED", reason="long_risk_gate_clear",
        phase_from="RISK_OFF", phase_to="RISK_ON",
        details={
            "buy_enabled": True,
            "effective_buy_enabled": False,
            "effective_sell_enabled": True,
            "recovery_phase": "ACTIVE",
            "execution_applied": True,
            "controller_update_status": "unchanged",
        },
    )
    message = format_event(value)
    assert "v22 已解除新增买入限制" in message
    assert "普通买入受限，普通卖出已放行" in message
    cooldown = {**value, "details": {**value["details"], "recovery_phase": "COOLDOWN"}}
    assert "普通交易仍在暂停" in format_event(cooldown)
    unapplied = {**value, "details": {**value["details"], "execution_applied": False}}
    assert "当前买卖权限待核实" in format_event(unapplied)
    assert "普通卖出已放行" not in format_event(unapplied)


def test_dca_v22_legacy_event_without_aggregate_state_does_not_guess():
    value = event(
        strategy="dca", mechanism="v22_weekly_buy_gate",
        transition="RECOVERED", reason="long_risk_gate_clear",
    )
    message = format_event(value)
    assert "v22 已解除新增买入限制" in message
    assert "实际买卖权限还需查看机器人状态" in message


def test_dca_v22_producer_preserves_aggregate_and_controller_state():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "events.jsonl"
        guard = DcaGuard.__new__(DcaGuard)
        guard.notification_path = path
        guard._emit_notification("v22_gate_transition", {
            "bot": "dca-live-btcusdt-200",
            "pair": "BTC-USDT",
            "buy_enabled": True,
            "sell_enabled": True,
            "effective_buy_enabled": False,
            "effective_sell_enabled": True,
            "recovery_phase": "COOLDOWN",
            "execution_applied": True,
            "controller_update_status": "unchanged",
            "reason": "long_risk_gate_clear",
            "correlation_id": "v22-btc-event",
        })
        value = json.loads(path.read_text(encoding="utf-8"))
        assert value["phase_from"] == "RISK_OFF"
        assert value["phase_to"] == "RISK_ON"
        assert value["details"]["effective_buy_enabled"] is False
        assert value["details"]["effective_sell_enabled"] is True
        assert value["details"]["recovery_phase"] == "COOLDOWN"
        assert value["details"]["execution_applied"] is True


def test_hourly_v22_event_id_refresh_is_not_a_state_transition():
    dca_source = (ROOT / "live_guard" / "dca_live_guard.py").read_text(encoding="utf-8")
    grid_source = (ROOT / "live_guard" / "grid_live_guard.py").read_text(encoding="utf-8")
    changed_block = dca_source.split("v22_changed = (", 1)[1].split(
        "controller_result", 1
    )[0]
    assert "v22_buy_enabled" in changed_block
    assert "v22_event_id" not in changed_block
    assert "previous_risk_off" in grid_source
    assert "previous_event_ids" not in grid_source


def test_integrity_latched_explanation_requires_manual_recovery():
    value = event(
        mechanism="infrastructure_integrity_breaker", transition="LATCHED",
        reason="contract hash mismatch", requires_manual_action=True,
    )
    message = format_event(value)
    assert "运行安全检查" in message
    assert "运行文件与核准版本的校验结果不一致" in message
    assert "需要人工复核并批准恢复" in message
    assert f"检查恢复事件 {value['event_id']}" in message


def test_dca_recovery_lifecycle_emits_each_transition_and_manual_reentry_prompt():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "events.jsonl"
        guard = DcaGuard.__new__(DcaGuard)
        guard.notification_path = path
        guard.auto_reentry_enabled = False
        guard.state = {"v22_observation": {
            "release_sha256": "a" * 64, "model_sha256": "b" * 64,
        }}
        recovery = {
            "phase": "EXITING", "mechanism": "strategy_loss_breaker",
            "reason": "loss", "triggered_at": 100, "trigger_value": "-16",
        }
        guard._emit_notification("recoverable_breaker_triggered", {
            "bot": "dca-live-btcusdt-200", "pair": "BTC-USDT",
            "recovery": recovery,
        })
        cooldown = {**recovery, "phase": "COOLDOWN"}
        guard._emit_notification("recoverable_exit_complete", {
            "bot": "dca-live-btcusdt-200", "pair": "BTC-USDT",
            "recovery": cooldown,
        })
        reentry = {**recovery, "phase": "REENTRY"}
        guard._emit_notification("recoverable_reentry_ready", {
            "bot": "dca-live-btcusdt-200", "pair": "BTC-USDT",
            "recovery": reentry,
        })
        values = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert [value["transition"] for value in values] == [
            "TRIGGERED", "EXITING", "EXIT_COMPLETE", "COOLDOWN", "REENTRY",
        ]
        assert values[-1]["requires_manual_action"] is True
