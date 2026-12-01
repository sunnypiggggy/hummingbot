"""BTC-only weekly research, manual TG approval and guarded promotion."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

try:
    from .ethbtc_forced_exit_contract import atomic_json, sha256_file
except ImportError:
    from ethbtc_forced_exit_contract import atomic_json, sha256_file


WEEK = 7 * 86400
HOUR = 3600
ANCHOR = int(datetime(2026, 11, 29, 15, tzinfo=timezone.utc).timestamp())
TRAINING_LEAD = 16 * HOUR
REVIEW_LEAD = 30 * 60
DEFAULT_REVIEW_HOURS = 12
SOURCE = "BTC-FDUSD"
MODEL_TYPE = "btc_v23_weekly"
REQUEST = "btc-v23-weekly-approval-request/1"
DECISION = "btc-v23-weekly-review-decision/1"
AUTHORIZATION = "btc-v23-weekly-authorization/1"
AUTOMATIC_DECISION = "btc-v23-weekly-auto-decision/1"
TELEGRAM_DELIVERY = "btc-v23-weekly-telegram-evidence-delivery/1"
AUTOMATIC_MODE = "automatic_default"
EVIDENCE = "btc-v23-weekly-evidence/1"
POINTER = "btc-v23-weekly-active/1"
RETRYABLE_PHASES = {"TRAINING_FAILED", "VALIDATION_FAILED"}
PRICE_CONFIRMED_METHOD = "hold-until-price-confirmed"
PRICE_CONFIRMED_MODE = "stable-or-rebound"
REVIEW_IMAGES = {f"{window}_{strategy}_btc.png" for window in ("nov12", "nov18")
                 for strategy in ("grid", "dca")}
CHECKS = (
    "causal_weekly_training", "runtime_release_verified", "execution_safety",
    "historical_grid_noninferior", "historical_dca_noninferior",
    "october_grid_protection", "november_grid_protection", "november_dca_protection",
)


def next_boundary(now: int) -> int:
    return ANCHOR + ((now - ANCHOR) // WEEK + 1) * WEEK


def digest_id(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Invalid release or evidence digest")
    return value


def timestamp(value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("Invalid timestamp")
    return value


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Invalid {path.name} object")
    return value


def verify_candidate(package: Path, reference: str, as_of: int, now: int,
                     reference_manifest: dict) -> tuple[str, dict]:
    manifest_path = package / "manifest.json"
    if package.is_symlink() or manifest_path.is_symlink():
        raise ValueError("Candidate uses a symbolic link")
    manifest = read_json(manifest_path)
    if (manifest["schema"], manifest["source_pair"], manifest["action"]) != (
        "btc-v23-guard/1", SOURCE, "liquidate_owned",
    ):
        raise ValueError("Candidate scope or action changed")
    if manifest.get("profiles") != reference_manifest.get("profiles"):
        raise ValueError("A weekly fit cannot change the production exit profiles")
    files = manifest["files"]
    evidence_name = "weekly_evidence.json"
    required = {"BTCFDUSD_1h.csv.gz", "weak.ubj", "backstop.ubj", "weak_history.csv.gz",
                "backstop_history.csv.gz", "evidence_flags.csv.gz", "training_folds.json", evidence_name}
    if not isinstance(files, dict) or not required <= files.keys():
        raise ValueError("Candidate is missing its release files")
    if set(manifest["models"]) != {"weak", "backstop"}:
        raise ValueError("Candidate has an unexpected model family")
    for name, identity in files.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError("Invalid candidate file name")
        path = package / name
        if path.is_symlink() or sha256_file(path) != digest_id(identity):
            raise ValueError("Candidate file integrity check failed")
    evidence = read_json(package / evidence_name)
    if (evidence["schema"], evidence["source_pair"], evidence["feature_sources"],
        evidence["source_pairs"], evidence["holdout_mode"], evidence["reference_release_sha256"]) != (
        EVIDENCE, SOURCE, [SOURCE], {"grid": SOURCE, "dca": "BTC-USDT"},
        "weekly_asof_walk_forward", reference,
    ):
        raise ValueError("Candidate evidence has a different BTC reference or data scope")
    through = timestamp(evidence["market_through"])
    if (timestamp(evidence["training_as_of"]) != as_of or through != as_of or as_of > now
            or evidence.get("effective_week") != as_of + TRAINING_LEAD):
        raise ValueError("Candidate data cutoff does not match the weekly training job")
    if evidence.get("market_sha256") != files["BTCFDUSD_1h.csv.gz"]:
        raise ValueError("Backtest evidence does not identify the frozen BTC market input")
    method = evidence.get("training_method")
    expected_policy = reference_manifest.get("policy")
    if method == PRICE_CONFIRMED_METHOD:
        if (not isinstance(expected_policy, dict)
                or type(expected_policy.get("max_hours_since_confirmed_break")) is not int
                or expected_policy["max_hours_since_confirmed_break"] <= 0):
            raise ValueError("Price-confirmed recovery requires the incumbent weak-protection timer")
        expected_policy = {**expected_policy, "weak_release_mode": PRICE_CONFIRMED_MODE}
    if manifest.get("policy") != expected_policy:
        raise ValueError("Candidate changed the production policy outside the reviewed recovery rule")
    anchor = manifest.get("weekly_protection_anchor")
    if anchor is not None or method in ("preserve-protection", PRICE_CONFIRMED_METHOD):
        prior_anchor = reference_manifest.get("weekly_protection_anchor")
        expected_anchor = dict(schema="btc-v23-protection-anchor/1", anchor_release_sha256=reference)
        if prior_anchor is not None:
            expected_anchor["anchor_release_sha256"] = digest_id(prior_anchor["anchor_release_sha256"])
        if (anchor != expected_anchor or evidence.get("weekly_protection_anchor") != anchor
                or files.get("anchor_manifest.json") != expected_anchor["anchor_release_sha256"]
                or method not in ("preserve-protection", PRICE_CONFIRMED_METHOD)):
            raise ValueError("Backtest and runtime do not pin the incumbent BTC protection")
    values = evidence["checks"]
    if not isinstance(values, dict) or not set(CHECKS) <= values.keys() or any(type(v) is not bool for v in values.values()):
        raise ValueError("Candidate lacks one or more explicit validation results")
    if type(evidence["passed"]) is not bool or evidence["passed"] != all(values.values()):
        raise ValueError("Candidate decision does not agree with the validation results")
    if not isinstance(evidence["metrics"], (list, dict)) or not evidence["metrics"] or not evidence["protection"]:
        raise ValueError("Candidate is missing economic and protection evidence")
    return sha256_file(manifest_path), evidence


class WeeklyManager:
    def __init__(self, work: Path, approvals: Path, runtime: Path, legacy_release: Path, admin_user_id: int,
                 *, legacy_sha256: str | None = None, default_approval: bool = False, clock=time.time):
        self.work = work
        self.requests = approvals / "weekly"
        self.decisions = approvals / "decisions"
        self.evidence = approvals / "evidence"
        self.runtime = runtime
        self.legacy = legacy_release
        self.legacy_sha256 = legacy_sha256
        self.default_approval = default_approval
        self.admin_id = str(admin_user_id)
        self.clock = clock
        if admin_user_id <= 0:
            raise ValueError("An authorized Telegram operator is required")
        work.mkdir(mode=0o700, parents=True, exist_ok=True)
        for path in (self.requests, self.evidence):
            path.mkdir(mode=0o755, parents=True, exist_ok=True)
            os.chmod(path, 0o755)

    def active(self) -> tuple[str, Path]:
        pointer = self.runtime / "active.json"
        if pointer.is_symlink():
            raise ValueError("Live pointer is not an ordinary file")
        if not pointer.exists():
            actual = sha256_file(self.legacy / "manifest.json")
            if self.legacy_sha256 is not None and actual != digest_id(self.legacy_sha256):
                raise ValueError("The fixed production reference differs from its approved digest")
            return actual, self.legacy
        live = read_json(pointer)
        if live["schema"] != POINTER:
            raise ValueError("Live BTC v23 pointer identity is invalid")
        release = digest_id(live["release_sha256"])
        path = self.work / "releases" / release
        if sha256_file(path / "manifest.json") != release:
            raise ValueError("Current release differs from the runtime pointer")
        return release, path

    def state(self, boundary: int) -> dict:
        path = self.work / f"week-{boundary}.json"
        return read_json(path) if path.exists() else {}

    def publish_state(self, state: dict) -> dict:
        atomic_json(self.work / f"week-{state['activation_boundary']}.json", state)
        atomic_json(self.work / "current-week.json", {"activation_boundary": state["activation_boundary"]})
        self._public_json(self.requests / "automation_state.json", state)
        return state

    @staticmethod
    def _public_json(path: Path, payload: dict) -> None:
        atomic_json(path, payload)
        os.chmod(path, 0o644)

    def schedule(self, boundary: int, phase: str, **fields) -> dict:
        baseline, _ = self.active()
        state = dict(schema="btc-v23-weekly-state/1", model_type=MODEL_TYPE, phase=phase,
                     baseline_release_sha256=baseline, activation_boundary=boundary,
                     candidate_effective_end=boundary + WEEK, review_deadline=boundary - REVIEW_LEAD)
        return self.publish_state({**state, **fields})

    def archive_state(self, state: dict) -> None:
        """Retain the previously visible weekly result before replacement."""
        identity = sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        path = self.work / "state-history" / str(state["activation_boundary"]) / f"{identity}.json"
        if not path.exists():
            atomic_json(path, state)

    def _require_undecided_request(self, state: dict, request_sha256: str) -> str:
        if state.get("phase") != "AWAITING_APPROVAL" or state.get("approval_request_sha256") != digest_id(request_sha256):
            raise ValueError("The pending request no longer matches the requested replacement")
        release = digest_id(state.get("candidate_release_sha256"))
        request = self.requests / f"approval-request-{release}.json"
        if request.is_symlink() or sha256_file(request) != request_sha256:
            raise ValueError("The pending approval request changed")
        if any(path.exists() or path.is_symlink() for path in (
            self.decisions / f"{release}.json", self.work / "authorizations" / f"{release}.json",
        )):
            raise ValueError("A pending request with an operator decision cannot be replaced")
        return release

    def publish_candidate(self, package: Path, boundary: int, *, retry: bool = False,
                          research_attempt: str | None = None, replace_request_sha256: str | None = None) -> dict:
        now = int(self.clock())
        if boundary != next_boundary(now) or not boundary - TRAINING_LEAD <= now < boundary - REVIEW_LEAD:
            raise ValueError("The weekly review window has closed")
        current = self.state(boundary)
        phase = current.get("phase")
        replaced = None
        if replace_request_sha256 is not None:
            if retry or research_attempt is not None:
                raise ValueError("Replacement is only allowed for a completed isolated replay")
            replaced = self._require_undecided_request(current, replace_request_sha256)
        if research_attempt is not None:
            if phase != "TRAINING" or current.get("research_attempt") != research_attempt:
                raise ValueError("This training attempt no longer owns the weekly result")
        elif phase == "TRAINING":
            raise ValueError("A training attempt owns the weekly result")
        elif retry and phase not in RETRYABLE_PHASES:
            raise ValueError("Only a failed weekly result may be retried")
        baseline, current_release = self.active()
        reference = read_json(current_release / "manifest.json")
        as_of = boundary - TRAINING_LEAD
        release, evidence = verify_candidate(package, baseline, as_of, now, reference)
        if current.get("candidate_release_sha256") == release:
            return current
        if replaced and (not evidence["passed"] or evidence.get("training_method") != PRICE_CONFIRMED_METHOD):
            raise ValueError("Only passing price-confirmed recovery evidence can replace the pending request")
        if research_attempt is None and not retry and not replaced and phase not in {None, "SCHEDULED"}:
            raise ValueError("A different candidate already has a decision or review for this week")
        releases = self.work / "releases"
        releases.mkdir(mode=0o700, exist_ok=True)
        stored = releases / release
        if not stored.exists():
            with tempfile.TemporaryDirectory(dir=releases, prefix=".publish-") as local:
                stage = Path(local) / "release"
                stage.mkdir()
                # The work tree remains private. Docker mounts this leaf directly
                # into the unprivileged, read-only signal publisher.
                os.chmod(stage, 0o755)
                names = read_json(package / "manifest.json")["files"]
                for name in (*names, "manifest.json"):
                    shutil.copyfile(package / name, stage / name)
                    os.chmod(stage / name, 0o644)
                if verify_candidate(stage, baseline, as_of, now, reference)[0] != release:
                    raise ValueError("Copied candidate changed during publication")
                os.replace(stage, stored)
        if verify_candidate(stored, baseline, as_of, now, reference)[0] != release:
            raise ValueError("Candidate in the release store differs")
        attach, attachment_digest = self.publish_attachment(release, stored / "weekly_evidence.json")
        if retry or replaced:
            self.archive_state(current)
        provenance = {"research_attempt": research_attempt} if research_attempt is not None else {}
        if replaced:
            provenance["supersedes_candidate_release_sha256"] = replaced
        if not evidence["passed"]:
            return self.schedule(boundary, "VALIDATION_FAILED", candidate_release_sha256=release,
                                 failed_checks=[k for k, v in evidence["checks"].items() if not v],
                                 attachments=[{"path": attach, "sha256": attachment_digest}],
                                 last_error="候选未通过历史表现或下跌保护验收，当前模型继续运行。", **provenance)
        attachments = [{"path": attach, "sha256": attachment_digest}]
        deadline = boundary - REVIEW_LEAD
        default_decision = "manual"
        if self.default_approval:
            attachments += self.publish_review_images(release, attachment_digest, package.parent / "review_png")
            if now + DEFAULT_REVIEW_HOURS * HOUR <= deadline:
                deadline = now + DEFAULT_REVIEW_HOURS * HOUR
                default_decision = "approve"
        request = dict(schema=REQUEST, model_type=MODEL_TYPE, release_sha256=release,
                       baseline_release_sha256=baseline, source_pair=SOURCE, review_started_at=now,
                       review_deadline=deadline, activation_boundary=boundary,
                       candidate_effective_end=boundary + WEEK, default_decision=default_decision,
                       checks=evidence["checks"], attachments=attachments)
        file = self.requests / f"approval-request-{release}.json"
        if replaced:
            if int(self.clock()) >= boundary - REVIEW_LEAD:
                raise ValueError("The weekly review window closed during publication")
            self._require_undecided_request(self.state(boundary), replace_request_sha256)
        self._public_json(file, request)
        return self.schedule(boundary, "AWAITING_APPROVAL", candidate_release_sha256=release,
                             approval_request_sha256=sha256_file(file), review_started_at=now,
                             review_deadline=deadline, default_decision=default_decision,
                             **provenance)

    def publish_review_images(self, release: str, evidence_sha: str, chart_root: Path) -> list[dict]:
        """Publish the audited November PNG set without changing the sealed release."""
        report = read_json(chart_root / "report.json")
        rows = report.get("images")
        if (report.get("release_sha256") != release or report.get("slippage_bps") != 2
                or not isinstance(rows, list) or len(rows) != len(REVIEW_IMAGES)):
            raise ValueError("Review chart report does not identify this candidate")
        hashes = {Path(row["path"]).name: digest_id(row["sha256"]) for row in rows}
        if set(hashes) != REVIEW_IMAGES:
            raise ValueError("Review requires the four bound November backtest PNGs")
        collection = Path("november") / "v23" / release
        parent = (self.evidence / collection).parent
        parent.mkdir(parents=True, mode=0o755, exist_ok=True)
        os.chmod(parent.parent, 0o755)
        os.chmod(parent, 0o755)
        destination = parent / release
        manifest = dict(schema="model-november-backtest-png/1", model="v23", release_sha256=release,
                        evidence_sha256=evidence_sha, slippage_bps=2, images=hashes)
        with tempfile.TemporaryDirectory(prefix=".publish-review-", dir=parent) as temporary:
            staged = Path(temporary) / release
            staged.mkdir()
            staged.chmod(0o755)
            for name, expected in hashes.items():
                source = chart_root / name
                if source.is_symlink() or sha256_file(source) != expected:
                    raise ValueError("A November review PNG failed its integrity check")
                with source.open("rb") as stream:
                    if stream.read(8) != bytes.fromhex("89504e470d0a1a0a"):
                        raise ValueError("The review evidence is not a PNG")
                shutil.copyfile(source, staged / name)
                os.chmod(staged / name, 0o644)
            self._public_json(staged / "manifest.json", manifest)
            if destination.exists():
                if (read_json(destination / "manifest.json") != manifest
                        or any(sha256_file(destination / name) != sha for name, sha in hashes.items())):
                    raise ValueError("An existing review chart collection differs from this candidate")
            else:
                os.replace(staged, destination)
        return [{"path": (collection / name).as_posix(), "sha256": hashes[name]} for name in sorted(hashes)]

    def publish_attachment(self, release: str, stored: Path) -> tuple[str, str]:
        relative = f"{release}/weekly_evidence.json"
        output = self.evidence / relative
        output.parent.mkdir(mode=0o755, exist_ok=True)
        os.chmod(output.parent, 0o755)
        raw = stored.read_bytes()
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temp:
            temporary = Path(temp.name)
            temp.write(raw)
            temp.flush()
            os.fsync(temp.fileno())
        try:
            os.chmod(temporary, 0o644)
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
        return relative, sha256(raw).hexdigest()

    def _bound_request(self, state: dict, release: str, baseline: str) -> dict:
        path = self.requests / f"approval-request-{release}.json"
        if path.is_symlink() or sha256_file(path) != state["approval_request_sha256"]:
            raise ValueError("The review request differs from the published hash")
        request = read_json(path)
        if ((request.get("schema"), request.get("model_type"), request.get("source_pair"),
                request.get("release_sha256"), request.get("baseline_release_sha256"))
                != (REQUEST, MODEL_TYPE, SOURCE, release, baseline)
                or any(request.get(key) != state[key] for key in (
                    "review_started_at", "review_deadline", "activation_boundary", "candidate_effective_end",
                ))
                or request.get("default_decision", "manual") != state.get("default_decision", "manual")):
            raise ValueError("The review request has inconsistent identity or timing")
        return request

    def _delivery_sha(self, release: str, request: dict, request_sha: str, evidence_sha: str, now: int) -> str:
        signed_evidence = f"{release}/weekly_evidence.json"
        prefix = f"november/v23/{release}/"
        paths = {f"{prefix}{name}" for name in REVIEW_IMAGES}
        if len(request["attachments"]) != len(paths) + 1:
            raise ValueError("Missing BTC v23 Telegram review attachments")
        attachments = {item["path"]: digest_id(item["sha256"]) for item in request["attachments"]}
        if attachments.keys() != paths | {signed_evidence} or attachments.pop(signed_evidence) != evidence_sha:
            raise ValueError("Telegram attachments differ from the candidate")
        for item, expected in {**attachments, signed_evidence: evidence_sha}.items():
            path = self.evidence / item
            if path.resolve(strict=True) != path or sha256_file(path) != expected:
                raise ValueError("A Telegram attachment has changed")
        receipt = self.decisions / "deliveries" / f"{release}.json"
        if receipt.resolve(strict=True) != receipt:
            raise ValueError("Invalid Telegram delivery receipt path")
        raw = receipt.read_bytes()
        recorded = json.loads(raw)
        if (not isinstance(recorded, dict) or recorded.get("schema") != TELEGRAM_DELIVERY
                or recorded.get("release_sha256") != release or recorded.get("approval_request_sha256") != request_sha
                or recorded.get("evidence_sha256") != evidence_sha or recorded.get("png_sha256") != attachments
                or not request["review_started_at"] <= timestamp(recorded.get("delivered_at"))
                <= min(request["review_deadline"] - 1, now)):
            raise ValueError("Telegram has no verified delivery for this review window")
        return sha256(raw).hexdigest()

    def _automatic_approval(self, state: dict, request: dict, now: int, evidence_sha: str) -> dict:
        release = request["release_sha256"]
        request_sha = state["approval_request_sha256"]
        target = self.work / "authorizations" / f"{release}.auto-decision.json"
        delivery_sha = self._delivery_sha(release, request, request_sha, evidence_sha, now)
        decision = dict(
            schema=AUTOMATIC_DECISION, release_sha256=release, baseline_release_sha256=request["baseline_release_sha256"],
            approval_request_sha256=request_sha, evidence_sha256=evidence_sha, evidence_delivery_sha256=delivery_sha,
            review_started_at=request["review_started_at"], review_deadline=request["review_deadline"],
            activation_boundary=request["activation_boundary"], default_decision="approve",
        )
        # A restart between the receipt write and state publication retains the original check time.
        observed = int(self.clock())
        if not request["review_deadline"] <= observed < request["activation_boundary"]:
            raise ValueError("The automatic approval window has ended")
        if target.exists():
            existing = read_json(target)
            approved_at = timestamp(existing.pop("approved_at", None))
            if existing != decision or not request["review_deadline"] <= approved_at <= observed:
                raise ValueError("Existing automatic decision differs from the verified review")
        else:
            approved_at = observed
            atomic_json(target, {**decision, "approved_at": approved_at})
        return dict(approval_mode=AUTOMATIC_MODE, approved_at=approved_at,
                    decision_sha256=sha256_file(target), evidence_delivery_sha256=delivery_sha)

    def _operator_decision(self, path: Path, state: dict, release: str, baseline: str, now: int) -> tuple[dict, bytes]:
        if path.is_symlink():
            raise ValueError("Invalid operator decision file")
        body = path.read_bytes()
        decision = json.loads(body)
        if not isinstance(decision, dict):
            raise ValueError("Invalid manual decision object")
        decided = timestamp(decision.get("decided_at"))
        if (decision.get("schema") != DECISION or decision.get("model_type") != MODEL_TYPE
                or decision.get("release_sha256") != release or decision.get("baseline_release_sha256") != baseline
                or decision.get("telegram_user_id") != self.admin_id or decision.get("telegram_chat_id") != self.admin_id
                or decision.get("approval_request_sha256") != state["approval_request_sha256"]
                or decision.get("decision") not in {"approve", "reject"}
                or not state["review_started_at"] <= decided < state["review_deadline"] or decided > now):
            raise ValueError("Operator, evidence or review-window verification failed")
        return decision, body

    def review(self, boundary: int) -> dict:
        state = self.state(boundary)
        now = int(self.clock())
        phase = state.get("phase")
        if phase not in {"AWAITING_APPROVAL", "APPROVED_PENDING_PREWARM", "PREWARMED_PENDING_ACTIVATION"}:
            return state
        release = digest_id(state["candidate_release_sha256"])
        baseline, current_release = self.active()
        if baseline == release and phase != "AWAITING_APPROVAL":
            return self.publish_state({**state, "phase": "ACTIVE"})
        if baseline != state["baseline_release_sha256"]:
            return self.publish_state({**state, "phase": "SUPERSEDED"})
        decision_file = self.decisions / f"{release}.json"
        if phase != "AWAITING_APPROVAL":
            if state.get("approval_mode") == AUTOMATIC_MODE and (decision_file.exists() or decision_file.is_symlink()):
                self._bound_request(state, release, baseline)
                decision, _ = self._operator_decision(decision_file, state, release, baseline, now)
                if decision["decision"] == "reject":
                    return self.publish_state({**state, "phase": "REJECTED"})
            if now >= boundary + HOUR:
                return self.publish_state({**state, "phase": "EXPIRED"})
            return state
        if decision_file.is_symlink():
            raise ValueError("Invalid operator decision file")
        automatic = not decision_file.exists()
        if automatic and now < state["review_deadline"]:
            return state
        if automatic and (not self.default_approval or state.get("default_decision") != "approve" or now >= boundary):
            return self.publish_state({**state, "phase": "EXPIRED"})
        request = self._bound_request(state, release, baseline)
        if automatic and (request["review_deadline"] != request["review_started_at"] + DEFAULT_REVIEW_HOURS * HOUR
                          or request["review_deadline"] > boundary - REVIEW_LEAD):
            raise ValueError("The automatic approval request lacks a full review window")
        if not automatic:
            decision, decision_body = self._operator_decision(decision_file, state, release, baseline, now)
            if decision["decision"] == "reject":
                return self.publish_state({**state, "phase": "REJECTED"})
        package = self.work / "releases" / release
        target = self.work / "authorizations" / f"{release}.json"
        try:
            checked, evidence = verify_candidate(package, baseline, boundary - TRAINING_LEAD, now,
                                                 read_json(current_release / "manifest.json"))
            if (checked != release or not evidence["passed"] or request["checks"] != evidence["checks"]
                    or now >= boundary + HOUR):
                raise ValueError("Approved candidate no longer passes activation checks")
            evidence_sha = sha256_file(package / "weekly_evidence.json")
            target.parent.mkdir(mode=0o700, exist_ok=True)
            if automatic:
                approval = self._automatic_approval(state, request, now, evidence_sha)
            else:
                approval = dict(approved_at=decision["decided_at"], decision_sha256=sha256(decision_body).hexdigest())
        except (OSError, ValueError, KeyError, TypeError):
            if not automatic:
                raise
            error = "自动审批等待候选完整性、回测门槛或 Telegram 证据送达复核通过。"
            return state if state.get("last_error") == error else self.publish_state({**state, "last_error": error})
        # The operator's decision has priority if it arrived during revalidation.
        if automatic and (decision_file.exists() or decision_file.is_symlink()):
            return self.review(boundary)
        auth = dict(schema=AUTHORIZATION, release_sha256=release, baseline_release_sha256=baseline,
                    approval_request_sha256=state["approval_request_sha256"], evidence_sha256=evidence_sha,
                    activate_not_before=boundary, activate_before=boundary + HOUR, **approval)
        if target.exists() and read_json(target) != auth:
            raise ValueError("Existing authorization differs from the verified decision")
        atomic_json(target, auth)
        updated = {**state, "phase": "APPROVED_PENDING_PREWARM", "approved_at": approval["approved_at"]}
        updated.pop("last_error", None)
        if automatic:
            updated["approval_mode"] = AUTOMATIC_MODE
        return self.publish_state(updated)


@contextmanager
def lease(path: Path):
    """CLI workers use distinct training and publication locks on the OCI host."""
    import fcntl

    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def train(manager: WeeklyManager, settings: dict, boundary: int, *, retry: bool = False) -> dict:
    observed = manager.state(boundary)
    allowed = RETRYABLE_PHASES if retry else {None, "SCHEDULED"}
    with lease(manager.work / "training.lock"):
        with lease(manager.work / "publication.lock"):
            current = manager.state(boundary)
            if retry and current != observed:
                raise ValueError("The weekly result changed while waiting for the training lock")
            now = int(manager.clock())
            if not boundary - TRAINING_LEAD <= now < boundary - REVIEW_LEAD:
                if retry:
                    raise ValueError("The weekly review window has closed")
                return current
            if current.get("phase") not in allowed:
                if retry:
                    raise ValueError("Only a failed weekly result may be retried")
                return current
            command = settings.get("retry_trainer", settings.get("trainer")) if retry else settings.get("trainer")
            if not isinstance(command, list) or not command or any(not isinstance(item, str) for item in command):
                raise ValueError("Invalid fixed trainer command")
            baseline, package = manager.active()
            runs = manager.work / "research"
            runs.mkdir(mode=0o700, exist_ok=True)
            if retry:
                manager.archive_state(current)
                attempt_root = Path(tempfile.mkdtemp(prefix=f"{boundary}-retry-", dir=runs))
                run = attempt_root / "run"
                log = attempt_root / "training.log"
            else:
                run = runs / str(boundary)
                log = runs / f"{boundary}.log"
            attempt = run.relative_to(manager.work).as_posix()
            manager.schedule(boundary, "TRAINING", research_attempt=attempt)
        try:
            with log.open("xb") as output:
                subprocess.run(command + ["--reference-release", str(package), "--reference-sha256", baseline,
                                           "--replay-source", settings["replay_source"],
                                           "--as-of", str(boundary - TRAINING_LEAD), "--output", str(run)],
                               stdout=output, stderr=subprocess.STDOUT, check=True,
                               timeout=max(1, boundary - REVIEW_LEAD - now))
            with lease(manager.work / "publication.lock"):
                return manager.publish_candidate(run / "release", boundary, research_attempt=attempt)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            with lease(manager.work / "publication.lock"):
                current = manager.state(boundary)
                if current.get("phase") == "TRAINING" and current.get("research_attempt") == attempt:
                    manager.schedule(boundary, "TRAINING_FAILED", research_attempt=attempt,
                                     last_error="本周训练或回测证据未完成校验，当前模型继续运行。")
            raise


def promote(manager: WeeklyManager, state: dict, settings: dict) -> dict:
    if state.get("phase") not in {"APPROVED_PENDING_PREWARM", "PREWARMED_PENDING_ACTIVATION"}:
        return state
    prefix = settings.get("cutover")
    if not prefix:
        return state
    if not isinstance(prefix, list) or any(not isinstance(item, str) for item in prefix):
        raise ValueError("Invalid fixed cutover command")
    release = digest_id(state["candidate_release_sha256"])
    boundary = int(state["activation_boundary"])
    command = prefix + ["--release", str(manager.work / "releases" / release),
                        "--authorization", str(manager.work / "authorizations" / f"{release}.json"),
                        "--active-release-sha256", state["baseline_release_sha256"], "--runtime-root", str(manager.runtime)]
    # A blocked or unhealthy prewarm or activation leaves the current release untouched.
    if state["phase"] == "APPROVED_PENDING_PREWARM":
        prepared = subprocess.run([*command, "prepare"], timeout=90, capture_output=True, text=True)
        if prepared.returncode != 0 or json.loads(prepared.stdout).get("status") != "READY":
            return state
        state = manager.publish_state({**state, "phase": "PREWARMED_PENDING_ACTIVATION"})
    if manager.clock() >= boundary:
        result = subprocess.run([*command, "activate"], timeout=90, capture_output=True, text=True)
        if result.returncode == 0 and json.loads(result.stdout).get("status") == "ACTIVE" and manager.active()[0] == release:
            return manager.publish_state({**state, "phase": "ACTIVE"})
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("action", choices=("train", "ingest", "review"))
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--retry", action="store_true", help="Replace a failed result within its review window")
    parser.add_argument("--replace-pending-request", help="Expected request SHA256 for an undecided candidate")
    options = parser.parse_args()
    if options.retry and options.action == "review":
        parser.error("--retry requires train or ingest")
    if options.replace_pending_request is not None and (options.action != "ingest" or options.retry):
        parser.error("--replace-pending-request requires ingest without --retry")
    os.umask(0o077)
    config = read_json(options.config)
    default_approval = config.get("default_approval", False)
    if type(default_approval) is not bool:
        parser.error("default_approval must be a boolean")
    manager = WeeklyManager(Path(config["work_root"]), Path(config["approval_root"]), Path(config["runtime_root"]),
                            Path(config["legacy_release"]), int(config["admin_user_id"]),
                            legacy_sha256=digest_id(config["legacy_release_sha256"]), default_approval=default_approval)
    now = int(manager.clock())
    boundary = next_boundary(now)
    if options.action == "train":
        result = train(manager, config, boundary, retry=options.retry)
    else:
        with lease(manager.work / "publication.lock"):
            if options.action == "ingest":
                if options.candidate is None:
                    parser.error("ingest requires --candidate")
                result = manager.publish_candidate(options.candidate, boundary, retry=options.retry,
                                                   replace_request_sha256=options.replace_pending_request)
            else:
                prior = manager.work / "current-week.json"
                if prior.exists():
                    previous_boundary = timestamp(read_json(prior)["activation_boundary"])
                    current = manager.review(previous_boundary)
                    if (current.get("phase") in {"AWAITING_APPROVAL", "APPROVED_PENDING_PREWARM", "PREWARMED_PENDING_ACTIVATION"}
                            or (current and now < boundary - TRAINING_LEAD)):
                        boundary = previous_boundary
                result = manager.review(boundary)
                if not result:
                    result = manager.schedule(boundary, "SCHEDULED")
                result = promote(manager, result, config)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
