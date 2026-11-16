"""Scheduled cards stay concise while retaining full archived diagnostics."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw

from live_guard import dca_live_report as reporting
from live_guard import telegram_notifications as notifications
from live_guard.trading_status import evaluate_status, gate_row


def card():
    return {
        "strategy": "grid", "pair": "BTC-FDUSD", "quote_asset": "FDUSD",
        "generated_at_bjt": "2026-11-16T20:00:00+08:00", "data_age_seconds": 2,
        "profit": {"four_hour_mtm_quote": 1.2, "twenty_four_hour_mtm_quote": -2.3,
                   "seven_day_mtm_quote": None, "all_time_mtm_quote": 4.5},
        "equity": 204.5, "cash_balance_quote": 104.5, "owned_base": "0.001234567891", "owned_inventory_mtm_quote": 100,
        "tradable_risk_exposure_quote": 100, "fees_quote": 0, "drawdown_pct": 1.2,
        "equity_series": [200, 202, 201, 204.5], "drawdown_series": [0, 1, 2, 1.2],
        "trading_status": {"system_health": "HEALTHY", "trade_mode": "NORMAL", "phase": "ACTIVE",
                           "trading_normal": True, "final_permissions": {"buy_enabled": True, "sell_enabled": True},
                           "runtime_generation": "debug-generation", "release_sha256": "debug-hash",
                           "gate_statuses": [{"mechanism": "v22_weekly_buy_gate", "label": "v22周度BUY门", "enabled": True,
                                              "applicable": True, "health": "HEALTHY", "state": "RISK_ON",
                                              "buy_enabled": True, "sell_enabled": True, "reason": "model_clear"}]},
    }


def drawn_text(monkeypatch):
    captured = []
    actual = ImageDraw.ImageDraw.text
    def draw(self, point, text, *args, **kwargs):
        captured.append((point, str(text), kwargs.get("font")))
        return actual(self, point, text, *args, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", draw)
    return captured


def test_short_canonical_blockers_keep_healthy_risk_off_separate_from_missing_data():
    status = card()["trading_status"]
    status["gate_statuses"][0].update(state="RISK_OFF", buy_enabled=False)
    status["blockers"] = [{"mechanism": "v22_weekly_buy_gate", "reason": "long_risk_off"}]
    assert notifications.profit_card_blocker_text(status) == "当前模型限制新买入"
    status["gate_statuses"][0]["health"] = "FAILED"
    assert notifications.profit_card_blocker_text(status) == "模型数据待核验"
    assert notifications.gate_state_display("EXITING") == "清仓中"
    assert notifications.gate_state_display("ALERT_ONLY") == "仅告警"


def test_card_keeps_full_mechanisms_without_explanations_debug_or_duplicate_phase(monkeypatch, tmp_path):
    report = card()
    report["data_age_seconds"] = 18.361674070358276
    before = deepcopy(report)
    captured = drawn_text(monkeypatch)
    output = tmp_path / "card.png"
    notifications.render_mobile_profit_card(report, output)
    all_text = "\n".join(row[1] for row in captured)
    for value in ("debug-generation", "debug-hash", "运行代次", "恢复状态", "阶段：", "model_clear", "阈值", "原因"):
        assert value not in all_text
    assert "完整机制状态" in all_text and "v22周度BUY门" in all_text
    for value in ("正常交易", "普通订单", "最近4小时", "最近24小时", "最近7天", "上线以来", "归属现金", "可成交持仓市值", "费用", "FDUSD", "无可信数据"):
        assert value in all_text
    assert report == before
    assert "0.00123457 BTC" in all_text and "+0.0000 FDUSD" not in all_text
    assert "北京时间 2026-11-16 20:00" in all_text and "+08:00" not in all_text
    assert "源数据年龄：18.4 秒" in all_text and "18.361674070358276" not in all_text
    with Image.open(output) as image:
        assert image.width == 1600 and image.height >= 2000 and image.format == "PNG"
        assert all(getattr(font, "size", 30) >= 30 for _, _, font in captured)


def test_invalid_source_age_is_unknown_instead_of_a_synthetic_zero(monkeypatch, tmp_path):
    captured = drawn_text(monkeypatch)
    for index, age in enumerate((None, float("nan"), float("inf"), -1)):
        report = card()
        report["data_age_seconds"] = age
        captured.clear()
        notifications.render_mobile_profit_card(report, tmp_path / f"age-{index}.png")
        assert "源数据年龄：无可信数据" in [text for _, text, _ in captured]


def test_all_mechanisms_beyond_thirteen_wrap_without_clipping_or_false_alert_block(monkeypatch, tmp_path):
    report = card()
    rows = [gate_row(f"test_{index}", state="ALLOW", reason="do_not_print_algorithm_threshold_123")
            for index in range(16)]
    for index, row in enumerate(rows):
        row["label"] = f"完整机制{index:02d}"
    rows[0] = gate_row("alert", state="ALERT_ONLY", buy_enabled=True, sell_enabled=True, health="HEALTHY")
    rows[0]["label"] = "仅告警但不阻止"
    rows[1] = gate_row("disabled", enabled=False)
    rows[2] = gate_row("not_applicable", applicable=False)
    rows[-1].update(label="长机制名称必须完整显示不裁切" * 3, state="LONG_STATE_REQUIRES_WRAPPING")
    report["trading_status"]["gate_statuses"] = rows
    before = deepcopy(report)
    captured = drawn_text(monkeypatch)
    output = tmp_path / "all-gates.png"
    colors = []
    actual = ImageDraw.ImageDraw.text
    def capture_color(self, point, value, *args, **kwargs):
        if str(value) == "仅告警": colors.append(kwargs.get("fill"))
        return actual(self, point, value, *args, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture_color)
    notifications.render_mobile_profit_card(report, output)
    text = "".join(value for _, value, _ in captured)
    assert all(row["label"] in text for row in rows)
    assert "LONG_STATE_REQUIRES_WRAPPING" in text
    assert "do_not_print_algorithm_threshold_123" not in text
    assert "仅告警" in text and "关闭" in text and "N/A" in text
    assert colors == ["#64748b"]
    assert report == before
    with Image.open(output) as image:
        assert image.width == 1600 and image.height > 3000
        scratch = ImageDraw.Draw(image)
        for (x, y), value, font in captured:
            box = scratch.textbbox((x, y), value, font=font)
            assert box[2] <= image.width - 40 and box[3] < image.height
            assert getattr(font, "size", 30) >= 30


def test_same_exit_episode_has_one_short_reason_without_algorithm_or_threshold():
    status = {"phase": "EXITING", "trade_mode": "STOPPED", "recovery": {"mechanism": "portfolio_drawdown_breaker"},
              "blockers": [{"mechanism": "portfolio_drawdown_breaker", "reason": "drawdown=6.23% >= 6%"},
                           {"mechanism": "recovery_phase_gate", "reason": "drawdown=6.23% >= 6%"}]}
    text = notifications.profit_card_blocker_text(status)
    assert text == "组合回撤后暂停交易"
    assert "6%" not in text and "EXITING" not in text


def test_exit_progress_and_unknown_english_diagnostics_use_short_chinese():
    assert notifications.profit_card_blocker_text({"blockers": [
        {"mechanism": "exit_execution_gate", "reason": "ownership_reconciliation_pending"},
    ]}) == "保护性退出待核验"
    assert notifications.profit_card_blocker_text({"blockers": [
        {"mechanism": "inventory_ownership_gate", "reason": "unknown_internal_error_with_path"},
    ]}) == "当前交易资料待核验"


def test_inconsistent_failed_source_never_displays_normal_trading(monkeypatch, tmp_path):
    report = card()
    report["trading_status"]["system_health"] = "FAILED"
    captured = drawn_text(monkeypatch)
    notifications.render_mobile_profit_card(report, tmp_path / "failed.png")
    assert "交易异常" in [text for _, text, _ in captured]
    assert "正常交易" not in [text for _, text, _ in captured]


def test_owned_quantity_rounds_only_for_display_and_missing_is_never_zero():
    assert notifications._profit_absolute("0.001234567891", " BTC", places=8) == "0.00123457 BTC"
    assert notifications._profit_absolute("0.000000001", " BTC", places=8) == "<0.00000001 BTC"
    assert notifications._profit_absolute(None, " BTC", places=8) == "无可信数据"
    assert notifications._profit_absolute("NaN", " BTC", places=8) == "无可信数据"
    assert notifications._profit_absolute(0, " BTC", places=8) == "0.00000000 BTC"


def test_explicit_dca_long_only_contract_does_not_advertise_ordinary_sell(monkeypatch, tmp_path):
    report = card()
    report.update(strategy="dca", pair="BTC-USDT", quote_asset="USDT")
    report["trading_status"] = evaluate_status(
        process_running=True, phase="ACTIVE", strategy="dca", bot="dca-test", pair="BTC-USDT",
        generated_at="2026-11-16T20:00:00+08:00",
        gates=[gate_row("strategy_mode_gate", state="LONG_ONLY", buy_enabled=True, sell_enabled=True,
                        reason="ordinary_sell_creation_disabled_protective_exits_allowed")],
    )
    assert report["trading_status"]["final_permissions"]["sell_enabled"] is True
    before = deepcopy(report)
    captured = drawn_text(monkeypatch)
    notifications.render_mobile_profit_card(report, tmp_path / "long-only.png")
    text = "\n".join(value for _, value, _ in captured)
    assert "SELL 不创建" in text and "SELL 允许" not in text
    assert "保护性卖出：权限保留" in text
    assert report == before
    captured.clear()
    report["trading_status"]["gate_statuses"] = []
    notifications.render_mobile_profit_card(report, tmp_path / "unspecified-dca.png")
    assert "SELL 允许" in "\n".join(value for _, value, _ in captured)
    captured.clear()
    report.update(strategy="grid", long_only_enabled=True)
    notifications.render_mobile_profit_card(report, tmp_path / "grid.png")
    assert "SELL 允许" in "\n".join(value for _, value, _ in captured)


def test_long_unknown_reason_wraps_completely_and_extends_canvas(monkeypatch, tmp_path):
    report = card()
    reason = "当前订单归属记录仍待核验，" * 70 + "保留末尾具体原因"
    report["trading_status"].update(trading_normal=False, trade_mode="BOTH_BLOCKED", system_health="FAILED",
                                   blockers=[{"mechanism": "inventory_ownership_gate", "reason": reason}])
    captured = drawn_text(monkeypatch)
    output = tmp_path / "long.png"
    notifications.render_mobile_profit_card(report, output)
    assert reason in "".join(text for _, text, _ in captured)
    with Image.open(output) as image:
        assert image.height > 2000
        scratch = ImageDraw.Draw(image)
        for (x, y), text, font in captured:
            box = scratch.textbbox((x, y), text, font=font)
            assert box[2] <= image.width - 40 and box[3] < image.height


def test_new_scheduled_batch_uses_four_original_png_documents_and_keeps_full_json(monkeypatch, tmp_path):
    runtime = reporting.UnifiedTelegramReporting.__new__(reporting.UnifiedTelegramReporting)
    runtime.output, runtime.events = tmp_path / "output", tmp_path / "events.jsonl"
    runtime.outbox = SimpleNamespace(profit_history=lambda *args: [])
    def render(report, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1600, 2000), "white").save(path, "PNG")
    monkeypatch.setattr(reporting, "render_mobile_profit_card", render)
    robots = []
    for strategy, quote in (("grid", "FDUSD"), ("dca", "USDT")):
        for asset in ("BTC", "ETH"):
            item = card()
            item.update(strategy=strategy, pair=f"{asset}-{quote}", quote_asset=quote)
            robots.append(item)
    runtime._queue_profit_report(robots, "2026-11-16T20:00:00+08:00", datetime(2026, 11, 16, 12, tzinfo=timezone.utc))
    event = json.loads(runtime.events.read_text(encoding="utf-8"))
    assert len(event["attachments"]) == 4
    assert all(row["kind"] == "document" and row["caption"] == "" for row in event["attachments"])
    assert all(row["trading_status"]["runtime_generation"] == "debug-generation" for row in event["details"]["robots"])
    assert all(row["trading_status"]["gate_statuses"] for row in event["details"]["robots"])


def test_document_transport_sends_exact_png_bytes_and_legacy_photo_still_works(tmp_path):
    image = tmp_path / "card.png"
    Image.new("RGB", (1600, 2000), "white").save(image, "PNG")
    token = tmp_path / "token"
    token.write_text("fake-test-token")
    sent = []
    class Session:
        def post(self, url, *, data, files, timeout):
            key = next(iter(files))
            sent.append((url.rsplit("/", 1)[-1], key, files[key][1].read()))
            return SimpleNamespace(status_code=200, json=lambda: {"ok": True, "result": {"message_id": 1}})
    client = notifications.TelegramChannelClient(token, "fake-channel", session=Session())
    client.send_file(image, kind="document")
    client.send_file(image, kind="photo")
    assert sent == [("sendDocument", "document", image.read_bytes()), ("sendPhoto", "photo", image.read_bytes())]


def test_scheduled_event_through_real_outbox_sends_four_documents_without_captions(monkeypatch, tmp_path):
    runtime = reporting.UnifiedTelegramReporting.__new__(reporting.UnifiedTelegramReporting)
    runtime.output, runtime.events = tmp_path / "output", tmp_path / "events.jsonl"
    outbox = notifications.TelegramOutbox(tmp_path / "outbox.sqlite", channel_id="fake-channel")
    runtime.outbox = outbox
    robots = []
    for strategy, quote in (("grid", "FDUSD"), ("dca", "USDT")):
        for asset in ("BTC", "ETH"):
            item = card()
            item.update(strategy=strategy, pair=f"{asset}-{quote}", quote_asset=quote)
            robots.append(item)
    def render(report, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        index = next(i for i, row in enumerate(robots) if row["strategy"] == report["strategy"] and row["pair"] == report["pair"])
        Image.new("RGB", (16, 20), (index * 50, 100, 200)).save(path, "PNG")
    monkeypatch.setattr(reporting, "render_mobile_profit_card", render)
    monkeypatch.setattr(notifications.time, "sleep", lambda _: None)
    sent = []
    class Session:
        def post(self, url, *, data, files, timeout):
            method = url.rsplit("/", 1)[-1]
            if files:
                sent.append((method, data["caption"], next(iter(files)), next(iter(files.values()))[1].read()))
            return SimpleNamespace(status_code=200, json=lambda: {"ok": True, "result": {"message_id": 1}})
    token = tmp_path / "token"
    token.write_text("fake-test-token")
    client = notifications.TelegramChannelClient(token, "fake-channel", session=Session())
    try:
        runtime._queue_profit_report(robots, "2026-11-16T16:00:00+08:00", datetime(2026, 11, 16, 8, tzinfo=timezone.utc))
        assert outbox.ingest(runtime.events) == 5
        rows = outbox.connection.execute("SELECT kind,text,file_path FROM outbox WHERE kind!='message' ORDER BY id").fetchall()
        assert len(rows) == 4 and all(kind == "document" and caption == "" for kind, caption, _ in rows)
        assert outbox.drain(client) == 5
        assert len(sent) == 4 and all(method == "sendDocument" and caption == "" and key == "document" for method, caption, key, _ in sent)
        assert [payload for _, _, _, payload in sent] == [Path(path).read_bytes() for _, _, path in rows]
        assert outbox.connection.execute("SELECT COUNT(*) FROM outbox WHERE status='sent'").fetchone()[0] == 5
    finally:
        outbox.close()


def test_missing_and_none_captions_keep_legacy_fallback_while_explicit_text_survives(tmp_path):
    attachments = []
    for index, caption in enumerate(({}, {"caption": None}, {"caption": "explicit caption"})):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", (16, 20), (index * 50, 100, 200)).save(path, "PNG")
        attachments.append({"path": str(path), "kind": "document", **caption})
    event = notifications.build_event(source="test-report", strategy="grid", bot="test-bot", pair="BTC-FDUSD",
        mechanism="profit_report", transition="PROFIT_REPORT", reason="test", attachments=attachments)
    source = tmp_path / "events.jsonl"
    notifications.append_event(source, event)
    outbox = notifications.TelegramOutbox(tmp_path / "outbox.sqlite", channel_id="fake-channel")
    try:
        outbox.ingest(source)
        captions = [row[0] for row in outbox.connection.execute("SELECT text FROM outbox WHERE kind='document' ORDER BY id")]
        assert captions == ["BTC-FDUSD 附件 1", "BTC-FDUSD 附件 2", "explicit caption"]
    finally:
        outbox.close()
