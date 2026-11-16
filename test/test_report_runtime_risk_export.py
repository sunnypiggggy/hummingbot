"""Read the same Guard observation even while the producer/Guard keep advancing."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json

import pytest

from live_guard.dca_live_report import UnifiedTelegramReporting
from management_bot.clients import ContractReader

NOW = 2_000_000_000.0
BOT = "grid-live-fdusd-400"
PAIRS = ("BTC-FDUSD", "ETH-FDUSD")
TIME = datetime.fromtimestamp(NOW, timezone.utc)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def seal(guard):
    evidence = guard["bots"][BOT]["runtime_risk_evidence"]
    evidence["evidence_sha256"] = digest({k: v for k, v in evidence.items() if k != "evidence_sha256"})


def documents():
    raw_digest = "a" * 64
    receipt = {"status": "unchanged"}
    risk = {"continuous_risk": {"schema": "continuous-risk-view-v1", "mode": "off"},
        "continuous_risk_states": {}, "portfolio_recovery": {"phase": "ACTIVE"},
        "pair_recovery": {pair: {"phase": "ACTIVE"} for pair in PAIRS},
        "ledgers": {pair: {"base": "0.01", "open_order_ids": [], "halted": False} for pair in PAIRS}}
    evidence = {"schema": "grid-guard-runtime-risk-evidence-v1", "bot": BOT, "runtime_schema_version": 13,
        "runtime_sha256": raw_digest, "accounting_view_sha256": raw_digest, "source_time": NOW - 2,
        "observed_at": NOW, "flatten_fill_reconciliation": receipt, "risk": risk,
        "exchange_order_snapshot": {"schema": "grid-exchange-orders-v1", "account_fingerprint": "test-account",
            "pairs": {pair: {"sampled_at": NOW - 1, "orders": []} for pair in PAIRS}}}
    guard = {"last_success_at": NOW, "bots": {BOT: {"tripped": False, "runtime_risk_evidence": evidence,
        "latest": {"observed_at": NOW, "runtime_state_sha256": raw_digest, "flatten_fill_reconciliation": receipt,
                   "pairs": {pair: {"owned_base": "0.01"} for pair in PAIRS}}}}}
    inventory = {"generated_at": NOW, "sources_healthy": True, "account_fingerprint": "test-account",
        "runtime": {"robots": {BOT: {"running": True}}},
        "assets": {pair.split("-")[0]: {"ownership_deficit": "0", "owners": {"grid:" + BOT: "0.01"}} for pair in PAIRS}}
    seal(guard)
    return guard, inventory


def test_valid_capture_preserves_source_and_input_and_existing_reader(monkeypatch):
    guard, inventory = documents()
    original = deepcopy((guard, inventory))
    value = UnifiedTelegramReporting._captured_grid_risk_export(guard, inventory, TIME)
    assert value["schema"] == "runtime-risk-review-v1"
    assert value["grid"]["runtime_sha256"] == guard["bots"][BOT]["latest"]["runtime_state_sha256"]
    assert value["grid"]["source_time"] == NOW - 2
    monkeypatch.setattr("management_bot.clients.time.time", lambda: NOW)
    source = {"sources": {"grid": guard, "inventory": inventory, "runtime_risk": value}, "errors": [], "runtime_risk_required": True}
    assert ContractReader.resume_allowed("grid", source)[0] is True
    value["grid"]["ledgers"][PAIRS[0]]["base"] = "99"
    assert (guard, inventory) == original


@pytest.mark.parametrize("failure", ["missing", "hash", "digest", "owner", "observed", "stale", "source_stale", "running", "orders", "account", "mode"])
def test_malformed_or_cross_source_capture_rejects(failure):
    guard, inventory = documents()
    captured = guard["bots"][BOT]["runtime_risk_evidence"]
    if failure == "missing":
        del guard["bots"][BOT]["runtime_risk_evidence"]
    elif failure == "hash":
        captured["risk"]["ledgers"][PAIRS[0]]["base"] = "0.02"
    else:
        if failure == "digest": captured["runtime_sha256"] = "b" * 64
        if failure == "owner": inventory["assets"]["BTC"]["owners"]["grid:" + BOT] = "0.02"
        if failure == "observed": captured["observed_at"] = NOW - 1
        if failure == "stale": captured["observed_at"] = guard["bots"][BOT]["latest"]["observed_at"] = NOW - 91
        if failure == "source_stale": captured["source_time"] = NOW - 91
        if failure == "running": inventory["runtime"]["robots"][BOT]["running"] = "False"
        if failure == "orders": captured["exchange_order_snapshot"]["pairs"][PAIRS[0]]["sampled_at"] = NOW + 6
        if failure == "account": captured["exchange_order_snapshot"]["account_fingerprint"] = "foreign-account"
        if failure == "mode": captured["risk"]["continuous_risk"] = {}
        seal(guard)
    with pytest.raises((KeyError, ValueError, TypeError, ArithmeticError)):
        UnifiedTelegramReporting._captured_grid_risk_export(guard, inventory, TIME)


def test_stopped_raw_time_remains_frozen_with_fresh_guard_evidence():
    guard, inventory = documents()
    captured = guard["bots"][BOT]["runtime_risk_evidence"]
    captured["source_time"] = NOW - 86400
    inventory["runtime"]["robots"][BOT]["running"] = False
    seal(guard)
    value = UnifiedTelegramReporting._captured_grid_risk_export(guard, inventory, TIME)
    assert value["grid"]["source_time"] == NOW - 86400
    assert value["grid"]["guard_observed_at"] == NOW


def test_guard_cycle_phase_does_not_add_a_global_thirty_second_order_gate():
    guard, inventory = documents()
    captured = guard["bots"][BOT]["runtime_risk_evidence"]
    captured["observed_at"] = guard["bots"][BOT]["latest"]["observed_at"] = NOW - 54
    captured["source_time"] = NOW - 55
    guard["last_success_at"] = NOW - 54
    for row in captured["exchange_order_snapshot"]["pairs"].values(): row["sampled_at"] = NOW - 60
    seal(guard)
    value = UnifiedTelegramReporting._captured_grid_risk_export(guard, inventory, TIME)
    assert value["grid"]["guard_observed_at"] == NOW - 54
    assert value["grid"]["exchange_order_snapshot"]["pairs"][PAIRS[0]]["sampled_at"] == NOW - 60


def test_slow_cycle_validates_at_actual_export_time_without_refreshing_sources():
    guard, inventory = documents()
    captured = guard["bots"][BOT]["runtime_risk_evidence"]
    guard["last_success_at"] = inventory["generated_at"] = NOW + 8
    captured["observed_at"] = guard["bots"][BOT]["latest"]["observed_at"] = NOW + 8
    captured["source_time"] = NOW + 7
    for row in captured["exchange_order_snapshot"]["pairs"].values(): row["sampled_at"] = NOW + 8
    seal(guard)
    with pytest.raises(ValueError):
        UnifiedTelegramReporting._captured_grid_risk_export(guard, inventory, TIME)
    value = UnifiedTelegramReporting._captured_grid_risk_export(guard, inventory, TIME, validation_now=NOW + 10)
    assert value["generated_at"] == TIME.isoformat()
    assert value["grid"]["source_time"] == NOW + 7 and value["grid"]["guard_observed_at"] == NOW + 8


def test_folded_accounting_digest_is_bound_without_claiming_raw_hash_changed():
    guard, inventory = documents()
    captured = guard["bots"][BOT]["runtime_risk_evidence"]
    captured["accounting_view_sha256"] = "b" * 64
    receipt = {"status": "applied", "raw_sha256": "a" * 64, "view_sha256": "b" * 64}
    captured["flatten_fill_reconciliation"] = guard["bots"][BOT]["latest"]["flatten_fill_reconciliation"] = receipt
    seal(guard)
    value = UnifiedTelegramReporting._captured_grid_risk_export(guard, inventory, TIME)
    assert value["grid"]["runtime_sha256"] == "a" * 64
    assert value["grid"]["accounting_view_sha256"] == "b" * 64


def test_export_uses_one_guard_read_despite_real_file_hash_churn(tmp_path, monkeypatch):
    guard, inventory = documents()
    reporter = UnifiedTelegramReporting.__new__(UnifiedTelegramReporting)
    reporter.output = tmp_path / "output"
    reporter.grid_state, reporter.dca_state = tmp_path / "grid", tmp_path / "dca"
    reporter.inventory_status_path = tmp_path / "inventory.json"
    for path in (reporter.grid_state, reporter.dca_state): path.mkdir()
    path = reporter.grid_state / "guard_state.json"
    path.write_text(json.dumps(guard))
    (reporter.dca_state / "guard_state.json").write_text(json.dumps({"last_success_at": NOW, "bots": {}}))
    reporter.inventory_status_path.write_text(json.dumps(inventory))
    original_load = reporter._load
    reads = []
    def advancing(source):
        reads.append(source)
        value = original_load(source)
        if source == path:
            newer = deepcopy(guard)
            newer["bots"][BOT]["latest"]["runtime_state_sha256"] = "c" * 64
            path.write_text(json.dumps(newer))
        return value
    reporter._load = advancing
    # This deliberately poisoned old cache must never become an export fallback.
    reporter._grid_runtime_risk_source = ({"updated_at": NOW + 1}, {})
    monkeypatch.setattr("management_bot.clients.time.time", lambda: NOW)
    reporter._export_guard_contracts(TIME)
    exported = reporter.output / "guard_contracts"
    runtime = json.loads((exported / "runtime_risk.json").read_text())
    exported_guard = json.loads((exported / "grid_guard_state.json").read_text())
    assert reads.count(path) == 1
    assert runtime["grid"]["runtime_sha256"] == exported_guard["bots"][BOT]["latest"]["runtime_state_sha256"] == "a" * 64
    assert json.loads(path.read_text())["bots"][BOT]["latest"]["runtime_state_sha256"] == "c" * 64
    monkeypatch.setattr("management_bot.clients.time.time", lambda: NOW)
    reader = ContractReader(exported / "grid_guard_state.json", exported / "dca_guard_state.json",
                            exported / "account_inventory_status.json", exported / "runtime_risk.json")
    assert ContractReader.resume_allowed("grid", reader.snapshot())[0] is True
    # Missing capture must replace the prior valid document with an invalid one.
    del guard["bots"][BOT]["runtime_risk_evidence"]
    path.write_text(json.dumps(guard))
    reporter._load = original_load
    reporter._export_guard_contracts(TIME)
    assert json.loads((exported / "runtime_risk.json").read_text())["unavailable"] is True
    assert ContractReader.resume_allowed("grid", reader.snapshot())[0] is False
