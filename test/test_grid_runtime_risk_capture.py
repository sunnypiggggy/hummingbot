"""Read-only evidence must leave every financial snapshot field unchanged."""
from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from live_guard import grid_live_guard as module

NOW = 2_000_000_000.0
BOT = "grid-live-fdusd-400"
PAIRS = ("BTC-FDUSD", "ETH-FDUSD")


@pytest.fixture
def observation(tmp_path, monkeypatch):
    guard = module.Guard.__new__(module.Guard)
    guard.state = {"bots": {BOT: {"tripped": False}}}
    database = tmp_path / "grid.sqlite"
    database.write_bytes(b"read-only database identity")
    runtime = {"schema_version": 13, "updated_at": NOW - 2,
        "continuous_risk": {"schema": "continuous-risk-view-v1", "mode": "off"},
        "portfolio_recovery": {"phase": "REENTRY", "triggered_at": NOW - 100, "mechanism": "test", "scope": "portfolio"},
        "pair_recovery": {pair: {"phase": "ACTIVE"} for pair in PAIRS},
        "ledgers": {pair: {"base": "0.01", "initial_base": "0.01", "quote": "170", "fees_quote": "1", "open_order_ids": []}
                    for pair in PAIRS}}
    path = tmp_path / "live_grid_runtime_state.json"
    path.write_text(json.dumps(runtime))
    (tmp_path / "grid_exchange_order_snapshot.json").write_text(json.dumps({
        "schema": "grid-exchange-orders-v1", "account_fingerprint": "test-account",
        "pairs": {pair: {"sampled_at": NOW - 1, "orders": []} for pair in PAIRS}}))
    guard.database = Mock(return_value=database)
    guard.price = Mock(side_effect=lambda pair: Decimal("82000" if pair.startswith("BTC") else "2400"))
    guard.emergency_exchange = Mock()
    guard.emergency_docker = Mock()
    guard.audit = Mock()
    monkeypatch.setattr(module.time, "time", lambda: NOW)
    return guard, runtime, path


def test_capture_does_not_change_full_financial_snapshot_or_requests(observation):
    guard, runtime, path = observation
    before_state = deepcopy(guard.state)
    original_bytes = path.read_bytes()
    values = guard.snapshot("FDUSD")
    expected_pairs = {}
    for pair in PAIRS:
        mark = Decimal("82000" if pair.startswith("BTC") else "2400")
        equity = Decimal("170") + Decimal("0.01") * mark
        expected_pairs[pair] = {"pnl": str(equity - module.budget_for_quote("FDUSD").pair_budget),
            "equity": str(equity), "quote_balance": "170", "owned_base": "0.01", "net_base": "0.00",
            "fees_quote": "1", "mark": str(mark), "equity_source": "grid_runtime_pair_ledger_v1", "runtime_schema_version": 13}
    assert values == {"pnl": str(sum(Decimal(row["pnl"]) for row in expected_pairs.values())),
        "pairs": expected_pairs, "database": str(path.with_name("grid.sqlite")), "updated_at": NOW, "observed_at": NOW,
        "database_event_at": path.with_name("grid.sqlite").stat().st_mtime, "runtime_state": str(path),
        "runtime_state_sha256": module.canonical_sha256(runtime), "flatten_fill_reconciliation": {"status": "unchanged"},
        "recovery_episodes": {"PORTFOLIO": {"triggered_at": NOW - 100, "mechanism": "test", "scope": "portfolio"},
                              **{pair: {} for pair in PAIRS}}}
    assert "runtime_risk_evidence" not in values
    assert guard.state == before_state and path.read_bytes() == original_bytes
    assert guard.price.call_count == 2
    assert guard.emergency_exchange.mock_calls == [] and guard.emergency_docker.mock_calls == []
    guard.audit.assert_not_called()
    bot = guard.state["bots"][BOT]
    guard._bind_runtime_risk_evidence(BOT, bot, values)
    capture = bot["runtime_risk_evidence"]
    assert capture["runtime_sha256"] == values["runtime_state_sha256"]
    assert capture["observed_at"] == values["observed_at"]
    assert capture["source_time"] == runtime["updated_at"]
    assert capture["evidence_sha256"] == module.canonical_sha256({k: v for k, v in capture.items() if k != "evidence_sha256"})


def test_capture_uses_same_reconciled_view_without_rewriting_raw(observation, monkeypatch):
    guard, runtime, path = observation
    view = deepcopy(runtime)
    view["ledgers"][PAIRS[0]]["base"] = "0.000001"
    receipt = {"status": "applied", "raw_sha256": module.canonical_sha256(runtime),
               "view_sha256": module.canonical_sha256(view)}
    monkeypatch.setattr(module, "flatten_candidates", lambda _: {"candidate": True})
    monkeypatch.setattr(module, "read_grid_accounting_view", lambda *a, **k: (view, receipt))
    guard.emergency_docker.matching_containers.return_value = []
    original_bytes = path.read_bytes()
    values = guard.snapshot("FDUSD")
    guard._bind_runtime_risk_evidence(BOT, guard.state["bots"][BOT], values)
    capture = guard.state["bots"][BOT]["runtime_risk_evidence"]
    assert capture["risk"]["ledgers"][PAIRS[0]]["base"] == values["pairs"][PAIRS[0]]["owned_base"] == "0.000001"
    assert capture["runtime_sha256"] == module.canonical_sha256(runtime)
    assert capture["accounting_view_sha256"] == module.canonical_sha256(view)
    assert capture["flatten_fill_reconciliation"] == values["flatten_fill_reconciliation"]
    assert path.read_bytes() == original_bytes
    guard.emergency_exchange.market_order.assert_not_called()


def test_unavailable_order_evidence_never_changes_protection_snapshot(observation):
    guard, _, path = observation
    before = guard.snapshot("FDUSD")
    path.with_name("grid_exchange_order_snapshot.json").write_text("invalid JSON")
    after = guard.snapshot("FDUSD")
    assert after == before
    assert guard._runtime_risk_captures[BOT]["exchange_order_snapshot"] == {}
    guard.emergency_exchange.market_order.assert_not_called()


def test_binding_rejects_other_observation_and_does_not_mutate_capture(observation):
    guard, _, _ = observation
    values = guard.snapshot("FDUSD")
    bot = guard.state["bots"][BOT]
    guard._bind_runtime_risk_evidence(BOT, bot, values)
    bot["runtime_risk_evidence"]["risk"]["ledgers"][PAIRS[0]]["base"] = "99"
    assert guard._runtime_risk_captures[BOT]["risk"]["ledgers"][PAIRS[0]]["base"] == "0.01"
    guard._bind_runtime_risk_evidence(BOT, bot, {**values, "observed_at": NOW + 1})
    assert "runtime_risk_evidence" not in bot
    assert bot["tripped"] is False
