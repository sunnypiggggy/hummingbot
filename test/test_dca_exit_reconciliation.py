"""Legacy exit proofs are observational; stalled protective exits stay visible."""
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
import json
import sqlite3
from unittest.mock import Mock, patch
import importlib

import pytest


@pytest.fixture
def case():
    # Reuse the real loopback exchange, temporary owner ledger and Guard setup.
    from test.test_dca_exit_identity import DcaExitIdentityTest
    value = DcaExitIdentityTest(methodName="runTest")
    value.setUp()
    try:
        yield value
    finally:
        value.doCleanups()


def constants():
    from test.test_dca_exit_identity import BOT, PAIR, AMOUNT
    return BOT, PAIR, AMOUNT


def old_accounted(case, *, source="adjustment", metadata_after_epoch=False):
    bot, pair, amount = constants()
    job, client, order = case.old_job(completed=True)
    at = case.now - 10000
    order.update(symbol=pair.replace("-", ""), type="MARKET", origQty=str(amount),
                 time=int(at * 1000), updateTime=int((at + 1) * 1000))
    metrics = case.guard._emergency_fill_metrics(pair, "SELL", order)
    if source == "adjustment":
        case.guard.state["bots"][bot]["emergency_adjustments"].append({
            "pair": pair, "side": "SELL", "client_order_id": client, "order_id": order["orderId"],
            "recorded_at": datetime.fromtimestamp(at + 2, timezone.utc).isoformat(),
            "executed_qty": order["executedQty"], "cummulative_quote_qty": order["cummulativeQuoteQty"], **metrics,
        })
    elif source == "normal":
        with closing(sqlite3.connect(case.database)) as db, db:
            db.execute("ALTER TABLE TradeFill ADD COLUMN order_id TEXT")
            fill = order["fills"][0]
            db.execute("INSERT INTO TradeFill VALUES(?,?,?,?,?,?,?,?,?)", (
                "SELL", 80_000_000_000, int(amount * 1_000_000),
                int(Decimal(fill["commission"]) * 1_000_000), at * 1000,
                json.dumps({"percent": "0", "flat_fees": [{"token": "USDT", "amount": fill["commission"]}]}),
                pair, fill["tradeId"], client,
            ))
    elif source == "economic":
        case.ledger.record_economic_fills(job, order, side="SELL")
    # Subsequent, durably booked risk exposure is distinct from the old SELL.
    with closing(sqlite3.connect(case.database)) as db, db:
        columns = [row[1] for row in db.execute("PRAGMA table_info(TradeFill)")]
        values = ["BUY", 80_000_000_000, int(amount * 1_000_000), 0, case.now - 100,
                  '{"percent":0,"flat_fees":[]}', pair, "later-normal-buy"]
        if "order_id" in columns:
            values.append("later-normal-buy")
        db.execute("INSERT INTO TradeFill VALUES(" + ",".join("?" for _ in values) + ")", values)
    if metadata_after_epoch:
        with closing(sqlite3.connect(case.ledger.database_path)) as db, db:
            db.execute("UPDATE liquidation_jobs SET updated_at=? WHERE job_id=?", (case.now, job))
            db.execute("UPDATE liquidation_attempts SET updated_at=? WHERE job_id=?", (case.now, job))
    return job, client, order


def proof_events(case):
    with closing(sqlite3.connect(case.ledger.database_path)) as db:
        return db.execute("SELECT event_id,kind,payload FROM events WHERE kind='dca-historical-exit-accounted-v1'").fetchall()


@pytest.mark.parametrize("source", ["adjustment", "normal", "economic"])
def test_legacy_same_quantity_with_existing_accounting_is_proved_without_rebooking(case, source):
    bot, pair, amount = constants()
    job, client, order = old_accounted(case, source=source, metadata_after_epoch=True)
    original_job, attempts = case.ledger.get_job(job), case.ledger.attempts(job)
    original_facts = case.ledger.economic_fills(f"dca:{bot}")
    original_adjustments = deepcopy(case.guard.state["bots"][bot]["emergency_adjustments"])
    before = case.snapshot()
    epoch = Decimal(str(case.guard.state["bots"][bot]["recovery"]["triggered_at"]))
    case.guard._prove_historical_exit(bot, pair, original_job, attempts, epoch)
    case.guard._prove_historical_exit(bot, pair, original_job, attempts, epoch)
    after = case.snapshot()
    assert all(after[key] == before[key] for key in ("owned_base", "quote_cashflow", "fees_quote", "net_base", "pnl_quote"))
    assert len(proof_events(case)) == 1
    assert json.loads(proof_events(case)[0][2])["financial_delta"] == "0"
    assert case.ledger.get_job(job) == original_job
    assert case.ledger.attempts(job) == attempts
    assert case.ledger.economic_fills(f"dca:{bot}") == original_facts
    assert case.guard.state["bots"][bot]["emergency_adjustments"] == original_adjustments
    case.process()
    assert len(case.exchange.posts) == 1
    assert case.exchange.posts[0]["client_id"] != client
    assert Decimal(case.exchange.posts[0]["amount"]) == amount
    case.process()
    assert case.guard.state["bots"][bot]["recovery"]["phase"] == "COOLDOWN"
    assert len(case.exchange.posts) == 1


@pytest.mark.parametrize("change", ["current_order", "wrong_pair", "wrong_side", "wrong_client", "missing_time",
                                    "bad_quantity", "duplicate_trade", "third_fee", "accounting_mismatch", "unavailable"])
def test_incomplete_or_current_episode_evidence_never_authorizes_new_sell(case, change):
    bot, pair, _ = constants()
    job, client, order = old_accounted(case)
    if change == "current_order":
        order["updateTime"] = int(case.now * 1000)
    elif change == "wrong_pair": order["symbol"] = "ETHUSDT"
    elif change == "wrong_side": order["side"] = "BUY"
    elif change == "wrong_client": order["clientOrderId"] = "different-original-order"
    elif change == "missing_time": order.pop("time")
    elif change == "bad_quantity": order["executedQty"] = ".002"
    elif change == "duplicate_trade": order["fills"].append(deepcopy(order["fills"][0]))
    elif change == "third_fee": order["fills"][0]["commissionAsset"] = "BNB"
    elif change == "accounting_mismatch": case.guard.state["bots"][bot]["emergency_adjustments"][0]["fee_quote"] = "0"
    elif change == "unavailable": case.exchange.orders.pop(client)
    before = case.ledger.get_job(job)
    with pytest.raises(RuntimeError, match="legacy liquidation requires risk-episode reconciliation"):
        case.guard._flatten(case.publish(), bot)
    assert not case.exchange.posts
    assert case.ledger.get_job(job) == before
    assert not proof_events(case)


def test_original_get_timeout_keeps_same_job_and_never_submits(case):
    bot, _, _ = constants()
    job, _, _ = old_accounted(case)
    case.guard.emergency_exchange.order_by_client_id = Mock(side_effect=TimeoutError("simulated GET timeout"))
    with pytest.raises(RuntimeError, match="legacy liquidation requires risk-episode reconciliation"):
        case.guard._flatten(case.publish(), bot)
    assert case.ledger.get_job(job)["status"] == "COMPLETED"
    assert not case.exchange.posts


def test_immutable_receipt_conflict_rolls_back_instead_of_replacing_evidence(case):
    assert case.ledger.record_event_once("proof-key", "historical-proof", {"cash_delta": "0"})
    assert not case.ledger.record_event_once("proof-key", "historical-proof", {"cash_delta": "0"})
    with pytest.raises(RuntimeError, match="immutable inventory event"):
        case.ledger.record_event_once("proof-key", "historical-proof", {"cash_delta": "1"})
    with closing(sqlite3.connect(case.ledger.database_path)) as db:
        assert json.loads(db.execute("SELECT payload FROM events WHERE event_id='proof-key'").fetchone()[0])["cash_delta"] == "0"


def test_changed_job_before_proof_commit_is_rejected_without_financial_mutation(case):
    bot, pair, _ = constants()
    job, _, _ = old_accounted(case)
    saved, attempts = case.ledger.get_job(job), case.ledger.attempts(job)
    with closing(sqlite3.connect(case.ledger.database_path)) as db, db:
        db.execute("UPDATE liquidation_jobs SET updated_at=updated_at+1 WHERE job_id=?", (job,))
    with pytest.raises(RuntimeError, match="evidence changed before journal commit"):
        case.guard._prove_historical_exit(bot, pair, saved, attempts,
            Decimal(str(case.guard.state["bots"][bot]["recovery"]["triggered_at"])))
    assert not proof_events(case)
    assert not case.exchange.posts
    assert not case.ledger.economic_fills(f"dca:{bot}")


def test_restart_revalidates_original_gets_and_reuses_immutable_receipt(case):
    bot, pair, _ = constants()
    job, client, _ = old_accounted(case)
    epoch = Decimal(str(case.guard.state["bots"][bot]["recovery"]["triggered_at"]))
    case.guard._prove_historical_exit(bot, pair, case.ledger.get_job(job), case.ledger.attempts(job), epoch)
    evidence = proof_events(case)
    case.guard.inventory_ledger = type(case.ledger)(case.root / "shared")
    case.guard.state = json.loads(json.dumps(case.guard.state))
    case.guard._prove_historical_exit(bot, pair, case.ledger.get_job(job), case.ledger.attempts(job), epoch)
    assert proof_events(case) == evidence
    assert case.exchange.read_ids.count(client) == 2
    assert not case.exchange.posts


def invoke(case, now):
    bot, _, _ = constants()
    with patch.object(importlib.import_module(case.guard.__class__.__module__).time, "monotonic", return_value=0):
        case.guard._process_recoverable(bot, case.publish(), macro={"healthy": True, "buy_enabled": True, "sell_enabled": True},
                                       technical={"buy_enabled": False, "execution_authorized": True}, now=now)
    return case.guard.state["bots"][bot]["recovery"]


@pytest.mark.parametrize("branch", ["legacy", "runtime", "reentry"])
def test_all_early_exit_returns_get_ten_and_sixty_second_supervision(case, branch):
    bot, _, _ = constants()
    recovery = case.guard.state["bots"][bot]["recovery"]
    recovery["triggered_at"] = case.now - 70
    if branch == "legacy": case.old_job(current=True, completed=True)
    elif branch == "runtime": case.guard._exit_runtime_status = Mock(side_effect=RuntimeError("runtime untrusted"))
    elif branch == "reentry": case.guard._settle_reentry_before_exit = lambda *a: False
    state = invoke(case, case.now)
    progress = state["exit_progress"]
    assert state["phase"] == "EXITING"
    assert progress["episode_triggered_at"] == recovery["triggered_at"]
    assert progress["status"] == "critical" and progress["critical"] and progress["manual_action_required"]
    assert progress["last_progress_at"] == recovery["triggered_at"]
    assert progress["next_retry_at"] == case.now + 2
    audits = [call.args[0] for call in case.guard._audit.call_args_list]
    assert audits.count("recoverable_exit_progress_stalled") == 1
    assert audits.count("recoverable_exit_manual_intervention") == 1
    spy = Mock(wraps=case.guard._process_recoverable_step)
    case.guard._process_recoverable_step = spy
    invoke(case, case.now + 1)
    assert spy.call_count == 0
    state = invoke(case, case.now + 2)
    assert spy.call_count == 1
    assert state["exit_progress"]["next_retry_at"] == case.now + 7
    assert len([c for c in case.guard._audit.call_args_list if c.args[0].startswith("recoverable_exit_")]) == 2
    assert not case.exchange.posts


def test_new_episode_ignores_old_progress_and_retry_count_is_not_economic_progress(case):
    bot, pair, _ = constants()
    state = case.guard.state["bots"][bot]["recovery"]
    state.update(triggered_at=case.now - 1, exit_progress={"episode_triggered_at": 1, "last_progress_at": 1,
                                                        "next_retry_at": case.now + 1000})
    def no_progress(*args, **kwargs):
        state["exit_attempts"] = state.get("exit_attempts", 0) + 1
        state["ownership_reconciliation_pending"] = True
    case.guard._process_recoverable_step = no_progress
    state = invoke(case, case.now)
    assert state["exit_attempts"] == 1 and state["exit_progress"]["status"] == "pending"
    state = invoke(case, case.now + 10)
    assert state["exit_progress"]["status"] == "blocked" and not state["exit_progress"]["critical"]
    assert state["exit_progress"]["last_progress_at"] == case.now - 1
    # An observed decrease in owned residual inventory is real progress.
    state["remaining_base"] = {pair: "0.0005"}
    state = invoke(case, case.now + 61)
    assert state["exit_progress"]["last_progress_at"] == case.now + 61
    assert not state["exit_progress"]["critical"]
    state.update(phase="COOLDOWN", exit_completed_at=case.now + 62)
    case.guard._supervise_exit_progress(bot, case.publish(), case.now + 62, attempted=False)
    assert state["exit_progress"]["status"] == "complete"
    assert not state["exit_progress"]["manual_action_required"]


def test_backoff_does_not_postpone_initial_or_sixty_second_takeover_boundary(case):
    bot, _, _ = constants()
    state = case.guard.state["bots"][bot]["recovery"]
    state["triggered_at"] = case.now
    case.guard._process_recoverable_step = Mock()
    invoke(case, case.now + .1)
    invoke(case, case.now + 2.1)
    assert state["exit_progress"]["next_retry_at"] == case.now + 3
    # A pre-existing retry wait must not suppress the existing 60s secure stop.
    state.update(executor_takeover_stage="waiting_for_hummingbot_exit")
    state["exit_progress"]["next_retry_at"] = case.now + 100
    case.guard._process_recoverable_step.reset_mock()
    invoke(case, case.now + 60)
    assert case.guard._process_recoverable_step.call_count == 1
    assert state["exit_progress"]["manual_action_required"]


def test_blocking_step_elapsed_time_counts_towards_exit_deadline(case):
    bot, _, _ = constants()
    case.guard.state["bots"][bot]["recovery"]["triggered_at"] = case.now
    case.guard._process_recoverable_step = Mock()
    snapshot = case.publish()
    with patch.object(importlib.import_module(case.guard.__class__.__module__).time, "monotonic", side_effect=[10, 75]):
        case.guard._process_recoverable(bot, snapshot, macro={}, technical={}, now=case.now)
    progress = case.guard.state["bots"][bot]["recovery"]["exit_progress"]
    assert progress["no_progress_seconds"] == 65
    assert progress["critical"] and progress["manual_action_required"]


def test_severe_risk_extends_recovery_without_changing_exit_identity(case):
    bot, pair, _ = constants()
    state = case.guard.state["bots"][bot]["recovery"]
    state.update(scope="position", mechanism="position_protection", phase="COOLDOWN",
                 exit_completed_at=case.now - 100, cooldown_until=case.now + 1700)
    identity = {key: state[key] for key in ("triggered_at", "mechanism", "scope")}
    before_ids = deepcopy(state.get("reentry", {}))
    for scope, mechanism in (("strategy", "strategy_loss_breaker"), ("portfolio", "portfolio_loss_breaker"),
                              ("position", "position_protection"), ("portfolio", "portfolio_loss_breaker")):
        case.guard._trigger_recoverable(bot, case.snapshot(), scope=scope, mechanism=mechanism, trigger_value="-40", reason="simulated")
    state = case.guard.state["bots"][bot]["recovery"]
    assert {key: state[key] for key in identity} == identity
    assert state.get("reentry") == before_ids
    assert state["recovery_constraints"]["scope"] == "portfolio"
    assert state["cooldown_until"] == case.now - 100 + 43200
    assert len([c for c in case.guard._audit.call_args_list if c.args[0] == "recoverable_risk_constraint_escalated"]) == 2
    assert not case.exchange.posts


def test_escalated_portfolio_legs_form_one_cohort_without_relabelling_identity(case):
    from scripts.dca_live_common import LIVE_PAIRS
    names = [spec.bot_name for spec in LIVE_PAIRS.values()]
    for index, name in enumerate(names):
        case.guard.state["bots"][name] = {"recovery": {"phase": "REENTRY", "scope": "position" if index == 0 else "portfolio",
            "mechanism": "position_protection" if index == 0 else "portfolio_drawdown_breaker", "triggered_at": index + 100,
            **({"recovery_constraints": {"scope": "portfolio", "mechanism": "portfolio_loss_breaker"}} if index == 0 else {})}}
    batch = case.guard._ensure_reentry_batch(names[0])
    assert batch and all(case.guard.state["bots"][n]["recovery"]["reentry_batch"] == batch for n in names)
    assert case.guard.state["bots"][names[0]]["recovery"]["scope"] == "position"
    assert case.guard.state["bots"][names[0]]["recovery"]["triggered_at"] == 100
    assert not case.exchange.posts


def test_integrity_fault_during_existing_exit_is_durable_and_keeps_original_intent(case):
    bot, pair, _ = constants()
    guard = case.guard
    before = deepcopy(guard.state["bots"][bot]["recovery"])
    before.update(reentry={"order_id": "existing-reentry", "state": "UNKNOWN"},
                  recovery_constraints={"scope": "portfolio", "mechanism": "portfolio_loss_breaker",
                                        "manual_budget_review_required": True})
    guard.state["bots"][bot]["recovery"] = deepcopy(before)
    guard.state_path = case.root / "guard.json"
    guard._save = type(guard)._save.__get__(guard)
    events = []
    def audit(name, **details):
        saved = json.loads(guard.state_path.read_text())["bots"][bot]["recovery"]
        assert saved["latch_after_exit"] is True
        assert saved["recovery_constraints"]["requires_manual_integrity_review"] is True
        events.append((name, details))
    guard._audit = audit
    guard._latch_integrity_failure(bot, case.snapshot(), "signed model hash mismatch")
    state = guard.state["bots"][bot]["recovery"]
    assert {key: state[key] for key in before if key != "recovery_constraints"} == {
        key: value for key, value in before.items() if key != "recovery_constraints"}
    assert state["recovery_constraints"] == {**before["recovery_constraints"], "requires_manual_integrity_review": True}
    assert state["integrity_escalation"]["reason"] == "signed model hash mismatch"
    first = deepcopy(state["integrity_escalation"])
    checkpoint = guard.state_path.read_bytes()
    guard._latch_integrity_failure(bot, case.snapshot(), "signed model hash mismatch")
    assert checkpoint == guard.state_path.read_bytes() and len(events) == 1
    guard._latch_integrity_failure(bot, case.snapshot(), "macro signature mismatch")
    state = guard.state["bots"][bot]["recovery"]
    assert state["integrity_escalation"]["reason"] == first["reason"]
    assert state["integrity_escalation"]["observed_at"] == first["observed_at"]
    assert state["integrity_escalation"]["reasons"] == ["signed model hash mismatch", "macro signature mismatch"]
    guard._latch_integrity_failure(bot, case.snapshot(), "signed model hash mismatch")
    assert len(events) == 2 and not case.exchange.posts


def test_failed_integrity_escalation_checkpoint_retries_without_audit_or_economic_action(case):
    bot, _, _ = constants()
    guard = case.guard
    before = deepcopy(guard.state["bots"][bot]["recovery"])
    guard._save = Mock(side_effect=OSError("simulated checkpoint write failure"))
    with pytest.raises(OSError):
        guard._latch_integrity_failure(bot, case.snapshot(), "signed model hash mismatch")
    assert guard.state["bots"][bot]["recovery"] == before
    guard._audit.assert_not_called()
    guard._save = Mock()
    guard._latch_integrity_failure(bot, case.snapshot(), "signed model hash mismatch")
    assert guard.state["bots"][bot]["recovery"]["latch_after_exit"] is True
    guard._save.assert_called_once()
    guard._audit.assert_called_once()
    assert not case.exchange.posts


def test_already_latched_integrity_fault_stays_idempotent(case):
    bot, _, _ = constants()
    guard = case.guard
    guard.state["bots"][bot]["recovery"]["phase"] = "LATCHED"
    before = deepcopy(guard.state)
    guard._latch_integrity_failure(bot, case.snapshot(), "signed model hash mismatch")
    assert guard.state == before
    guard._save.assert_not_called()
    guard._audit.assert_not_called()
    assert not case.exchange.posts
