from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from scripts.btc_v23_weekly_manager import (
    ANCHOR, AUTHORIZATION, AUTOMATIC_DECISION, AUTOMATIC_MODE, CHECKS, DECISION, EVIDENCE, HOUR, MODEL_TYPE,
    POINTER, PRICE_CONFIRMED_METHOD, REVIEW_IMAGES, TELEGRAM_DELIVERY,
    REVIEW_LEAD, TRAINING_LEAD, WEEK, WeeklyManager, next_boundary, promote, sha256_file, train,
)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")


@pytest.fixture
def weekly(tmp_path):
    legacy = tmp_path / "fixed"
    policy = {"max_hours_since_confirmed_break": 120, "recovery_hours": 48}
    write(legacy / "manifest.json", {"fixture": "fixed production", "policy": policy})
    original = sha256_file(legacy / "manifest.json")
    instant = [ANCHOR - 4 * HOUR]
    manager = WeeklyManager(tmp_path / "work", tmp_path / "public", tmp_path / "runtime",
                            legacy, 42, legacy_sha256=original, clock=lambda: instant[0])

    def candidate(*, failed=None, price_confirmed=False, **overrides):
        stage = tmp_path / ("confirmed-candidate" if price_confirmed else "test-candidate")
        stage.mkdir(exist_ok=True)
        values = {name: name != failed for name in CHECKS}
        evidence = dict(schema=EVIDENCE, source_pair="BTC-FDUSD", feature_sources=["BTC-FDUSD"],
                        source_pairs={"grid": "BTC-FDUSD", "dca": "BTC-USDT"},
                        holdout_mode="weekly_asof_walk_forward", reference_release_sha256=original,
                        training_as_of=ANCHOR - TRAINING_LEAD, market_through=ANCHOR - TRAINING_LEAD,
                        effective_week=ANCHOR,
                        checks=values, passed=all(values.values()), metrics=[{"strategy": "grid"}],
                        protection=[{"episode": "2026-11"}])
        for name in (
            "BTCFDUSD_1h.csv.gz", "weak.ubj", "backstop.ubj", "weak_history.csv.gz",
            "backstop_history.csv.gz", "evidence_flags.csv.gz", "training_folds.json",
        ):
            (stage / name).write_bytes(name.encode())
        evidence["market_sha256"] = sha256_file(stage / "BTCFDUSD_1h.csv.gz")
        manifest = dict(schema="btc-v23-guard/1", source_pair="BTC-FDUSD", action="liquidate_owned",
                        models={"weak": {}, "backstop": {}}, policy=policy)
        if price_confirmed:
            anchor = {"schema": "btc-v23-protection-anchor/1", "anchor_release_sha256": original}
            evidence.update(training_method=PRICE_CONFIRMED_METHOD, weekly_protection_anchor=anchor)
            manifest.update(weekly_protection_anchor=anchor, policy={**policy, "weak_release_mode": "stable-or-rebound"})
            shutil.copyfile(legacy / "manifest.json", stage / "anchor_manifest.json")
        write(stage / "weekly_evidence.json", {**evidence, **overrides})
        files = {path.name: sha256_file(path) for path in stage.iterdir() if path.name != "manifest.json"}
        write(stage / "manifest.json", {**manifest, "files": files})
        return stage

    return manager, instant, original, candidate


def create_decision(manager, state, override=None):
    pending = state["candidate_release_sha256"]
    decision = dict(schema=DECISION, model_type=MODEL_TYPE, release_sha256=pending,
                    baseline_release_sha256=state["baseline_release_sha256"],
                    approval_request_sha256=state["approval_request_sha256"], decision="approve",
                    telegram_user_id="42", telegram_chat_id="42",
                    decided_at=int(manager.clock()), telegram_update_id="8", telegram_callback_query_id="confirm")
    path = manager.decisions / f"{pending}.json"
    write(path, {**decision, **(override or {})})
    return path


@pytest.fixture
def automatic_weekly(weekly):
    manager, instant, original, candidate = weekly
    manager.default_approval = True
    instant[0] = ANCHOR - TRAINING_LEAD + 10 * 60

    def start_review():
        package = candidate(price_confirmed=True)
        release = sha256_file(package / "manifest.json")
        charts = package.parent / "review_png"
        charts.mkdir()
        images = []
        for name in sorted(REVIEW_IMAGES):
            image = charts / name
            image.write_bytes(bytes.fromhex("89504e470d0a1a0a") + name.encode())
            images.append({"path": f"/charts/{name}", "sha256": sha256_file(image)})
        write(charts / "report.json", {"release_sha256": release, "slippage_bps": 2, "images": images})
        return manager.publish_candidate(package, ANCHOR)

    return manager, instant, original, start_review


def deliver_review(manager, state):
    release = state["candidate_release_sha256"]
    request = json.loads((manager.requests / f"approval-request-{release}.json").read_bytes())
    attachments = {row["path"]: row["sha256"] for row in request["attachments"]}
    evidence = attachments.pop(f"{release}/weekly_evidence.json")
    receipt = manager.decisions / "deliveries" / f"{release}.json"
    write(receipt, dict(schema=TELEGRAM_DELIVERY, release_sha256=release,
                        approval_request_sha256=state["approval_request_sha256"], evidence_sha256=evidence,
                        delivered_at=state["review_started_at"] + 60, png_sha256=attachments))
    return receipt


def test_automatic_review_waits_twelve_hours_then_creates_bound_preapproval(automatic_weekly):
    manager, instant, original, start_review = automatic_weekly
    state = start_review()
    release = state["candidate_release_sha256"]
    assert state["default_decision"] == "approve"
    assert state["review_deadline"] - state["review_started_at"] == 12 * HOUR
    delivery = deliver_review(manager, state)
    instant[0] = state["review_deadline"] - 1
    assert manager.review(ANCHOR) == state
    instant[0] += 1
    approved = manager.review(ANCHOR)
    assert approved["phase"] == "APPROVED_PENDING_PREWARM"
    assert approved["approval_mode"] == AUTOMATIC_MODE
    assert manager.review(ANCHOR) == approved
    target = manager.work / "authorizations"
    proof = target / f"{release}.auto-decision.json"
    assert json.loads(proof.read_bytes())["schema"] == AUTOMATIC_DECISION
    receipt = json.loads((target / f"{release}.json").read_bytes())
    assert receipt["decision_sha256"] == sha256_file(proof)
    assert receipt["evidence_delivery_sha256"] == sha256_file(delivery)
    assert receipt["activate_not_before"] == ANCHOR
    assert manager.active()[0] == original


@pytest.mark.parametrize("problem", ["no_delivery", "wrong_request", "bad_png", "bad_release", "missed_boundary"])
def test_automatic_review_checks_exact_delivery_and_package(automatic_weekly, problem):
    manager, instant, original, start_review = automatic_weekly
    state = start_review()
    release = state["candidate_release_sha256"]
    if problem != "no_delivery":
        receipt = deliver_review(manager, state)
        if problem == "wrong_request":
            write(receipt, {**json.loads(receipt.read_bytes()), "approval_request_sha256": "f" * 64})
        elif problem == "bad_png":
            (manager.evidence / "november" / "v23" / release / "nov12_grid_btc.png").write_bytes(b"changed")
        elif problem == "bad_release":
            (manager.work / "releases" / release / "weak.ubj").write_bytes(b"changed")
    instant[0] = ANCHOR if problem == "missed_boundary" else state["review_deadline"]
    result = manager.review(ANCHOR)
    assert result["phase"] == ("EXPIRED" if problem == "missed_boundary" else "AWAITING_APPROVAL")
    assert not list((manager.work / "authorizations").glob("*.json"))
    assert manager.active()[0] == original


@pytest.mark.parametrize("already_auto_approved", [False, True])
def test_operator_veto_has_priority_over_automatic_approval(automatic_weekly, already_auto_approved):
    manager, instant, original, start_review = automatic_weekly
    state = start_review()
    deliver_review(manager, state)
    instant[0] = state["review_deadline"]
    if already_auto_approved:
        assert manager.review(ANCHOR)["approval_mode"] == AUTOMATIC_MODE
    create_decision(manager, state, {"decided_at": state["review_deadline"] - 1, "decision": "reject"})
    assert manager.review(ANCHOR)["phase"] == "REJECTED"
    assert manager.active()[0] == original


def test_too_late_for_twelve_hour_default_keeps_manual_review(automatic_weekly):
    manager, instant, _, start_review = automatic_weekly
    instant[0] = ANCHOR - 8 * HOUR
    state = start_review()
    assert state["default_decision"] == "manual"
    instant[0] = state["review_deadline"]
    assert manager.review(ANCHOR)["phase"] == "EXPIRED"


def test_week_boundaries_follow_taipei_sunday_2300():
    assert next_boundary(ANCHOR - 1) == ANCHOR
    assert next_boundary(ANCHOR) == ANCHOR + WEEK
    assert next_boundary(ANCHOR + WEEK - 1) == ANCHOR + WEEK


def test_failed_candidate_has_inspectable_evidence_but_no_approval(weekly):
    manager, _, original, candidate = weekly
    state = manager.publish_candidate(candidate(failed="november_grid_protection"), ANCHOR)
    assert state["phase"] == "VALIDATION_FAILED"
    attachment, = state["attachments"]
    assert sha256_file(manager.evidence / attachment["path"]) == attachment["sha256"]
    assert state["failed_checks"] == ["november_grid_protection"]
    assert not list(manager.requests.glob("approval-request-*.json"))
    assert manager.review(ANCHOR)["phase"] == "VALIDATION_FAILED"
    assert manager.active()[0] == original


@pytest.mark.parametrize("changes", [
    {"feature_sources": ["BTC-FDUSD", "ETH-FDUSD"]},
    {"source_pairs": {"grid": "ETH-FDUSD", "dca": "BTC-USDT"}},
    {"training_as_of": ANCHOR - TRAINING_LEAD + HOUR},
    {"market_through": ANCHOR},
    {"reference_release_sha256": "c" * 64},
    {"checks": {key: True for key in CHECKS if key != "november_dca_protection"}},
])
def test_evidence_scope_cutoff_or_missing_coverage_is_rejected(weekly, changes):
    manager, _, original, candidate = weekly
    with pytest.raises(ValueError):
        manager.publish_candidate(candidate(**changes), ANCHOR)
    assert manager.active()[0] == original
    assert not list(manager.requests.glob("approval-request-*.json"))


def test_no_default_approval_and_manual_decision_expires(weekly):
    manager, instant, original, candidate = weekly
    state = manager.publish_candidate(candidate(), ANCHOR)
    assert manager.review(ANCHOR) == state
    instant[0] = ANCHOR - REVIEW_LEAD
    assert manager.review(ANCHOR)["phase"] == "EXPIRED"
    assert not list((manager.work / "authorizations").glob("*.json"))
    assert manager.active()[0] == original


def test_passing_recovery_candidate_replaces_only_pinned_undecided_review(weekly):
    manager, _, original, candidate = weekly
    initial = manager.publish_candidate(candidate(), ANCHOR)
    old_release = initial["candidate_release_sha256"]
    old_request = manager.requests / f"approval-request-{old_release}.json"
    old_bytes = old_request.read_bytes()
    expected = initial["approval_request_sha256"]
    passing = candidate(price_confirmed=True)
    with pytest.raises(ValueError, match="no longer matches"):
        manager.publish_candidate(passing, ANCHOR, replace_request_sha256="a" * 64)
    with pytest.raises(ValueError, match="Only passing"):
        failed = candidate(price_confirmed=True, failed="historical_dca_noninferior")
        manager.publish_candidate(failed, ANCHOR, replace_request_sha256=expected)
    assert manager.state(ANCHOR) == initial
    result = manager.publish_candidate(candidate(price_confirmed=True), ANCHOR, replace_request_sha256=expected)
    assert result["phase"] == "AWAITING_APPROVAL"
    assert result["supersedes_candidate_release_sha256"] == old_release
    assert result["candidate_release_sha256"] != old_release
    assert old_request.read_bytes() == old_bytes
    history, = (manager.work / "state-history" / str(ANCHOR)).glob("*.json")
    assert json.loads(history.read_bytes()) == initial
    assert manager.active()[0] == original


def test_old_manual_decision_or_unreviewed_rule_blocks_replacement(weekly):
    manager, _, _, candidate = weekly
    initial = manager.publish_candidate(candidate(), ANCHOR)
    digest = initial["approval_request_sha256"]
    altered = candidate(price_confirmed=True)
    package = altered / "manifest.json"
    value = json.loads(package.read_bytes())
    value["policy"]["recovery_hours"] = 1
    write(package, value)
    with pytest.raises(ValueError, match="outside the reviewed recovery rule"):
        manager.publish_candidate(altered, ANCHOR, replace_request_sha256=digest)
    create_decision(manager, initial)
    with pytest.raises(ValueError, match="operator decision"):
        manager.publish_candidate(candidate(price_confirmed=True), ANCHOR, replace_request_sha256=digest)
    assert manager.state(ANCHOR) == initial


@pytest.mark.parametrize("changes", [
    {"release_sha256": "a" * 64},
    {"approval_request_sha256": "b" * 64},
    {"telegram_user_id": "7"},
    {"telegram_chat_id": "15"},
    {"model_type": "v22_weekly_buy_gate"},
    {"decided_at": ANCHOR - REVIEW_LEAD},
])
def test_wrong_actor_hash_or_window_cannot_authorize(weekly, changes):
    manager, _, original, candidate = weekly
    state = manager.publish_candidate(candidate(), ANCHOR)
    create_decision(manager, state, changes)
    with pytest.raises(ValueError):
        manager.review(ANCHOR)
    assert not list((manager.work / "authorizations").glob("*.json"))
    assert manager.active()[0] == original


def test_changed_artifacts_and_tampered_approval_documents_are_rechecked(weekly):
    manager, _, _, candidate = weekly
    state = manager.publish_candidate(candidate(), ANCHOR)
    release = state["candidate_release_sha256"]
    create_decision(manager, state)
    (manager.work / "releases" / release / "weak.ubj").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        manager.review(ANCHOR)


def test_manual_approval_is_idempotent_and_cutover_waits_for_boundary(weekly, monkeypatch):
    manager, instant, original, candidate = weekly
    stage = candidate()
    state = manager.publish_candidate(stage, ANCHOR)
    assert manager.publish_candidate(stage, ANCHOR) == state
    decision = create_decision(manager, state)
    approved = manager.review(ANCHOR)
    assert approved["phase"] == "APPROVED_PENDING_PREWARM"
    assert manager.review(ANCHOR) == approved
    digest = approved["candidate_release_sha256"]
    authorization = json.loads((manager.work / "authorizations" / f"{digest}.json").read_text())
    assert authorization["schema"] == AUTHORIZATION
    assert authorization["decision_sha256"] == sha256(decision.read_bytes()).hexdigest()
    assert authorization["activate_not_before"] == ANCHOR
    actions = []

    def simulate_cutover(command, **options):
        from types import SimpleNamespace

        actions.append(command[-1])
        if command[-1] == "activate":
            write(manager.runtime / "active.json", {"schema": POINTER, "release_sha256": digest})
            return SimpleNamespace(returncode=0, stdout='{"status":"ACTIVE"}')
        return SimpleNamespace(returncode=0, stdout='{"status":"WARMING"}' if len(actions) == 1 else '{"status":"READY"}')

    monkeypatch.setattr("scripts.btc_v23_weekly_manager.subprocess.run", simulate_cutover)
    assert promote(manager, approved, {"cutover": ["approved-runtime-driver"]}) == approved
    prepared = promote(manager, approved, {"cutover": ["approved-runtime-driver"]})
    assert actions == ["prepare", "prepare"] and prepared["phase"] == "PREWARMED_PENDING_ACTIVATION"
    assert manager.active()[0] == original
    instant[0] = ANCHOR
    assert promote(manager, prepared, {"cutover": ["approved-runtime-driver"]})["phase"] == "ACTIVE"
    assert actions == ["prepare", "prepare", "activate"]


def test_explicit_rejection_preserves_active_release(weekly):
    manager, _, original, candidate = weekly
    state = manager.publish_candidate(candidate(), ANCHOR)
    create_decision(manager, state, {"decision": "reject", "reason": "未通过人工复核"})
    assert manager.review(ANCHOR)["phase"] == "REJECTED"
    assert manager.active()[0] == original
    assert not list((manager.work / "authorizations").glob("*.json"))


def test_explicit_retry_preserves_old_replay_and_only_passing_result_requests_review(weekly):
    manager, _, original, candidate = weekly
    initial = manager.publish_candidate(candidate(failed="november_grid_protection"), ANCHOR)
    first = initial["candidate_release_sha256"]
    first_attachment, = initial["attachments"]
    first_evidence = (manager.evidence / first_attachment["path"]).read_bytes()

    second_package = candidate(failed="historical_dca_noninferior")
    with pytest.raises(ValueError):
        manager.publish_candidate(second_package, ANCHOR)
    second = manager.publish_candidate(second_package, ANCHOR, retry=True)
    assert second["phase"] == "VALIDATION_FAILED"
    assert second["candidate_release_sha256"] != first
    assert not list(manager.requests.glob("approval-request-*.json"))

    passing = manager.publish_candidate(candidate(), ANCHOR, retry=True)
    assert passing["phase"] == "AWAITING_APPROVAL"
    release = passing["candidate_release_sha256"]
    request, = manager.requests.glob("approval-request-*.json")
    assert request.name == f"approval-request-{release}.json"
    assert json.loads(request.read_text())["default_decision"] == "manual"
    assert (manager.evidence / first_attachment["path"]).read_bytes() == first_evidence
    assert (manager.work / "releases" / first / "weekly_evidence.json").read_bytes() == first_evidence
    history = manager.work / "state-history" / str(ANCHOR)
    assert {json.loads(path.read_bytes())["candidate_release_sha256"] for path in history.iterdir()} == {
        first, second["candidate_release_sha256"],
    }
    assert manager.active()[0] == original
    assert not (manager.work / "authorizations").exists()


@pytest.mark.parametrize("phase", [
    "SCHEDULED", "TRAINING", "AWAITING_APPROVAL", "APPROVED_PENDING_PREWARM",
    "PREWARMED_PENDING_ACTIVATION", "REJECTED", "ACTIVE", "EXPIRED",
])
def test_retry_cannot_replace_an_inflight_review_or_a_completed_decision(weekly, monkeypatch, phase):
    manager, _, original, candidate = weekly
    state = manager.schedule(ANCHOR, phase)
    monkeypatch.setattr("scripts.btc_v23_weekly_manager.lease", lambda _: mock_lease())
    with pytest.raises(ValueError):
        manager.publish_candidate(candidate(), ANCHOR, retry=True)
    with pytest.raises(ValueError, match="Only a failed weekly result"):
        train(manager, {}, ANCHOR, retry=True)
    assert manager.state(ANCHOR) == state
    assert manager.active()[0] == original


@contextmanager
def mock_lease():
    yield


def test_retry_training_has_its_own_directory_and_result_owner(weekly, monkeypatch):
    manager, _, original, candidate = weekly
    initial = manager.publish_candidate(candidate(failed="historical_grid_noninferior"), ANCHOR)
    first_run = manager.work / "research" / str(ANCHOR)
    first_run.mkdir(parents=True)
    (first_run / "old.csv").write_bytes(b"prior research")
    first_log = first_run.with_suffix(".log")
    first_log.write_bytes(b"prior log")
    passing = candidate()
    commands = []

    def replay(command, **options):
        commands.append(command)
        path = Path(command[command.index("--output") + 1])
        in_progress = manager.state(ANCHOR)
        assert in_progress["phase"] == "TRAINING"
        assert manager.work / in_progress["research_attempt"] == path
        assert path != first_run
        with pytest.raises(ValueError, match="training attempt owns"):
            manager.publish_candidate(passing, ANCHOR)
        with pytest.raises(ValueError, match="no longer owns"):
            manager.publish_candidate(passing, ANCHOR, research_attempt="another run")
        shutil.copytree(passing, path / "release")

    monkeypatch.setattr("scripts.btc_v23_weekly_manager.lease", lambda _: mock_lease())
    monkeypatch.setattr("scripts.btc_v23_weekly_manager.subprocess.run", replay)
    settings = {"trainer": ["regular"], "retry_trainer": ["oci", "--fixed-recipe"], "replay_source": "frozen"}
    assert train(manager, settings, ANCHOR) == initial
    result = train(manager, settings, ANCHOR, retry=True)
    assert result["phase"] == "AWAITING_APPROVAL"
    assert commands[0][:2] == ["oci", "--fixed-recipe"]
    assert (manager.work / result["research_attempt"] / "release").is_dir()
    assert (first_run / "old.csv").read_bytes() == b"prior research"
    assert first_log.read_bytes() == b"prior log"
    assert manager.active()[0] == original
    assert not (manager.work / "authorizations").exists()


def test_failed_retry_and_expired_review_keep_old_state_history(weekly, monkeypatch):
    manager, instant, original, candidate = weekly
    first = manager.publish_candidate(candidate(failed="november_grid_protection"), ANCHOR)

    def broken_replay(*args, **options):
        raise subprocess.CalledProcessError(1, "oci")

    monkeypatch.setattr("scripts.btc_v23_weekly_manager.lease", lambda _: mock_lease())
    monkeypatch.setattr("scripts.btc_v23_weekly_manager.subprocess.run", broken_replay)
    with pytest.raises(subprocess.CalledProcessError):
        train(manager, {"trainer": ["oci"], "replay_source": "frozen"}, ANCHOR, retry=True)
    failed = manager.state(ANCHOR)
    assert failed["phase"] == "TRAINING_FAILED"
    snapshot, = (manager.work / "state-history" / str(ANCHOR)).glob("*.json")
    assert json.loads(snapshot.read_bytes()) == first
    assert not list(manager.requests.glob("approval-request-*.json"))
    assert manager.active()[0] == original
    instant[0] = ANCHOR - REVIEW_LEAD
    with pytest.raises(ValueError, match="review window has closed"):
        train(manager, {}, ANCHOR, retry=True)
    assert manager.state(ANCHOR) == failed


def test_waiting_retry_refuses_to_replace_another_finished_attempt(weekly, monkeypatch):
    manager, _, _, candidate = weekly
    manager.publish_candidate(candidate(failed="november_grid_protection"), ANCHOR)
    replacement = candidate(failed="november_dca_protection")

    @contextmanager
    def edited_while_waiting(path):
        if path.name == "training.lock":
            manager.publish_candidate(replacement, ANCHOR, retry=True)
        yield

    monkeypatch.setattr("scripts.btc_v23_weekly_manager.lease", edited_while_waiting)
    with pytest.raises(ValueError, match="changed while waiting"):
        train(manager, {}, ANCHOR, retry=True)
    assert manager.state(ANCHOR)["failed_checks"] == ["november_dca_protection"]
