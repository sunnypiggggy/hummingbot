from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

from management_bot.november_charts import FILENAMES


MODEL_TYPE = "btc_v23_weekly"
REQUEST_SCHEMA = "btc-v23-weekly-approval-request/1"
DECISION_SCHEMA = "btc-v23-weekly-review-decision/1"
STATE_SCHEMA = "btc-v23-weekly-state/1"
DELIVERY_SCHEMA = "btc-v23-weekly-telegram-evidence-delivery/1"
SOURCE_PAIR = "BTC-FDUSD"
AUTO_DEFAULT_DECISION = "approve"
AUTOMATIC_APPROVAL_MODE = "automatic_default"
WEEK_SECONDS = 7 * 24 * 3600
ATTACHMENT_TYPES = {".html", ".jpeg", ".jpg", ".json", ".pdf", ".png"}
FILES_PER_PAGE = 8
PHASE_LABELS = {
    "AWAITING_APPROVAL": "待人工审批",
    "DEFAULT_APPROVAL_PENDING": "审核截止，等待后台复核",
    "APPROVED": "已批准，待预热核验",
    "APPROVED_PENDING_PREWARM": "已批准，待预热核验",
    "PREWARMED_PENDING_ACTIVATION": "预热通过，等待周界",
    "APPROVED_PENDING_ACTIVATION": "已批准，等待周界",
    "REJECTED": "已拒绝",
    "ACTIVE": "已切换",
    "EXPIRED": "审批窗口已结束",
    "WITHDRAWN": "候选已撤回",
    "SUPERSEDED": "当前实盘基准已更新，该候选已失效",
    "BLOCKED": "候选验证未通过",
    "VALIDATION_FAILED": "候选验证未通过",
    "FAILED": "候选生成或验证失败",
    "BUILDING": "正在训练与回放",
    "TRAINING": "正在训练与回放",
    "TRAINING_FAILED": "本周训练或回放失败",
    "SCHEDULED": "等待下一个训练窗口",
    "WAITING_FOR_RESEARCH": "等待训练与回放证据",
    "WAITING_FOR_DATA": "等待完整 BTC 行情",
}
CHECK_LABELS = {
    "causal_weekly_training": "训练时点与数据来源",
    "runtime_release_verified": "实盘发布包校验",
    "execution_safety": "退出与恢复执行校验",
    "historical_grid_noninferior": "Grid 历史表现",
    "historical_dca_noninferior": "DCA 历史表现",
    "october_grid_protection": "Grid 10 月保护",
    "november_grid_protection": "Grid 11 月主跌保护",
    "november_dca_protection": "DCA 11 月主跌保护",
}


def _sha_id(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _payload(path):
    data = path.read_bytes()
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("BTC v23 审批合同格式无效")
    return value, hashlib.sha256(data).hexdigest()


def _attachment_rows(rows):
    return (
        isinstance(rows, list) and bool(rows)
        and all(isinstance(a, dict) and isinstance(a.get("path"), str)
                and _sha_id(a.get("sha256")) for a in rows)
        and len({a["path"] for a in rows}) == len(rows)
    )


class BTCV23ApprovalStore:
    """Read the BTC v23 review contract and publish its first operator decision."""

    def __init__(self, request_root: Path, evidence_root: Path, decision_root: Path):
        self.request_root = request_root
        self.evidence_root = evidence_root
        self.decision_root = decision_root

    def _state(self) -> tuple[dict, str]:
        try:
            state, digest = _payload(self.request_root / "automation_state.json")
            if (
                state.get("schema") == STATE_SCHEMA and state.get("model_type") == MODEL_TYPE
                and isinstance(state.get("phase"), str)
            ):
                return state, digest
        except (OSError, ValueError):
            pass
        return {}, ""

    def state(self) -> dict:
        return self._state()[0]

    def candidate(self, candidate_id: str | None = None, *, now: int | None = None) -> dict | None:
        state = self.state()
        release = state.get("candidate_release_sha256")
        if not _sha_id(release) or (candidate_id is not None and candidate_id != release[:16]):
            return None
        try:
            request, digest = _payload(self.request_root / f"approval-request-{release}.json")
            deadline = request["review_deadline"]
            starts = request["review_started_at"]
            boundary = request["activation_boundary"]
            ends = request["candidate_effective_end"]
            checks = request["checks"]
            attachments = request["attachments"]
            if (
                request.get("schema") != REQUEST_SCHEMA or request.get("model_type") != MODEL_TYPE
                or request.get("source_pair") != SOURCE_PAIR
                or request.get("release_sha256") != release or state.get("approval_request_sha256") != digest
                or not _sha_id(request.get("baseline_release_sha256"))
                or request["baseline_release_sha256"] == release
                or not all(type(ts) is int for ts in (starts, deadline, boundary, ends))
                or not 0 < starts < deadline <= boundary < ends or ends - boundary != WEEK_SECONDS
                or request.get("default_decision") not in (None, "manual", AUTO_DEFAULT_DECISION)
                or not isinstance(checks, dict) or not checks
                or not all(isinstance(k, str) and type(v) is bool for k, v in checks.items())
                or not _attachment_rows(attachments)
            ):
                return None
            current = int(time.time()) if now is None else now
            phase = state["phase"]
            decision_path = self.decision_root / f"{release}.json"
            if decision_path.exists() or decision_path.is_symlink():
                decision, _ = _payload(decision_path)
                if not self._matches_decision(decision, release, request["baseline_release_sha256"], digest):
                    return None
                if phase == "AWAITING_APPROVAL":
                    phase = "APPROVED_PENDING_PREWARM" if decision["decision"] == "approve" else "REJECTED"
            elif phase == "AWAITING_APPROVAL":
                if current < starts:
                    phase = "WAITING_FOR_RESEARCH"
                elif current >= deadline:
                    phase = (
                        "DEFAULT_APPROVAL_PENDING"
                        if request.get("default_decision") == AUTO_DEFAULT_DECISION and current < boundary else "EXPIRED"
                    )
            return {**request, "candidate_id": release[:16], "request_sha256": digest, "phase": phase,
                    "approval_mode": state.get("approval_mode")}
        except (OSError, ValueError, KeyError):
            return None

    def failed_report(self, candidate_id: str | None = None) -> dict | None:
        state, digest = self._state()
        release = state.get("candidate_release_sha256")
        failed = state.get("failed_checks")
        if (
            state.get("phase") != "VALIDATION_FAILED" or not _sha_id(release)
            or (candidate_id is not None and candidate_id != release[:16])
            or not _attachment_rows(state.get("attachments"))
            or not isinstance(failed, list) or not failed or not all(isinstance(key, str) for key in failed)
        ):
            return None
        return {**state, "release_sha256": release, "candidate_id": release[:16], "request_sha256": digest,
                "checks": dict.fromkeys(failed, False)}

    @staticmethod
    def _matches_decision(decision, release, baseline, digest):
        return (
            decision.get("schema") == DECISION_SCHEMA and decision.get("model_type") == MODEL_TYPE
            and decision.get("release_sha256") == release and decision.get("baseline_release_sha256") == baseline
            and decision.get("approval_request_sha256") == digest and decision.get("decision") in {"approve", "reject"}
        )

    def attachments(self, candidate: dict, *, page: int | None = None) -> list[Path]:
        root = self.evidence_root.resolve()
        rows = candidate["attachments"]
        if page is not None:
            rows = rows[page * FILES_PER_PAGE:(page + 1) * FILES_PER_PAGE]
        valid = []
        for attachment in rows:
            name = Path(attachment["path"])
            try:
                if name.is_absolute() or name.drive or ".." in name.parts:
                    raise ValueError
                path = (root / name).resolve(strict=True)
                path.relative_to(root)
                if path.suffix.lower() not in ATTACHMENT_TYPES or not path.is_file():
                    raise ValueError
                if _sha_file(path) != attachment["sha256"]:
                    raise ValueError
            except (OSError, ValueError, RuntimeError):
                raise ValueError("BTC v23 回测附件缺失或身份校验失败") from None
            valid.append(path)
        return valid

    def delivery_images(self, candidate: dict) -> list[tuple[Path, str]]:
        release = candidate["release_sha256"]
        photo_paths = {f"november/v23/{release}/{name}" for name in FILENAMES}
        expected = {f"{release}/weekly_evidence.json", *photo_paths}
        if {item["path"] for item in candidate["attachments"]} != expected:
            raise ValueError("BTC v23 自动审批回测附件不完整")
        photos = []
        for item, path in zip(candidate["attachments"], self.attachments(candidate), strict=True):
            if item["path"] in photo_paths:
                with path.open("rb") as stream:
                    if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                        raise ValueError("BTC v23 自动审批回测图片格式无效")
                photos.append((path, Path(item["path"]).name))
        return photos

    def record_delivery(self, candidate: dict) -> None:
        latest = self.candidate(candidate["candidate_id"])
        delivered_at = int(time.time())
        if (latest != candidate or candidate["phase"] != "AWAITING_APPROVAL"
                or candidate.get("default_decision") != AUTO_DEFAULT_DECISION
                or not candidate["review_started_at"] <= delivered_at < candidate["review_deadline"]):
            raise ValueError("BTC v23 审批请求已变化或超过送达期限")
        release = candidate["release_sha256"]
        digests = {item["path"]: item["sha256"] for item in candidate["attachments"]}
        payload = {
            "schema": DELIVERY_SCHEMA,
            "release_sha256": release,
            "approval_request_sha256": candidate["request_sha256"],
            "evidence_sha256": digests.pop(f"{release}/weekly_evidence.json"),
            "delivered_at": delivered_at,
            "png_sha256": digests,
        }
        target = self.decision_root / "deliveries" / f"{release}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            raise ValueError("BTC v23 送达回执路径无效")
        if target.exists():
            previous, _ = _payload(target)
            if previous == {**payload, "delivered_at": previous.get("delivered_at")}:
                return
        fd, temporary = tempfile.mkstemp(prefix=".btc-v23-delivery-", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
                os.chmod(temporary, 0o640)
                json.dump(payload, file, sort_keys=True, separators=(",", ":"))
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def decide(self, candidate_id: str, request_sha256: str, decision: str, *,
               operator: str, reason: str, telegram_user_id: int, telegram_chat_id: int,
               telegram_update_id: int, telegram_callback_query_id: str) -> dict:
        if decision not in {"approve", "reject"} or (decision == "reject" and not 3 <= len(reason.strip()) <= 300):
            raise ValueError("BTC v23 审批决定或拒绝原因无效")
        candidate = self.candidate(candidate_id)
        if candidate is None or candidate["request_sha256"] != request_sha256:
            raise ValueError("候选或审批材料已更新，请重新查看")
        release = candidate["release_sha256"]
        baseline = candidate["baseline_release_sha256"]
        target = self.decision_root / f"{release}.json"
        if target.exists() or target.is_symlink():
            existing, _ = _payload(target)
            if (self._matches_decision(existing, release, baseline, request_sha256)
                    and existing["decision"] == decision
                    and existing.get("telegram_user_id") == str(telegram_user_id)
                    and existing.get("telegram_chat_id") == str(telegram_chat_id)):
                return existing
            raise ValueError("这个 BTC v23 候选已有审批决定")
        if candidate["phase"] != "AWAITING_APPROVAL":
            raise ValueError("这个 BTC v23 候选的审批窗口已结束")
        if decision == "approve":
            if not all(candidate["checks"].values()):
                raise ValueError("BTC v23 回测门槛未全部通过")
            self.attachments(candidate)
        # Recheck after hashing evidence, which can take the review beyond its
        # deadline or overlap withdrawal. The manager rechecks on consumption.
        latest = self.candidate(candidate_id)
        if latest != candidate:
            raise ValueError("候选或审批状态已变化，请重新查看")
        decided_at = int(time.time())
        if decided_at >= candidate["review_deadline"]:
            raise ValueError("这个 BTC v23 候选的审批窗口已结束")
        payload = {
            "schema": DECISION_SCHEMA,
            "candidate_id": candidate_id,
            "model_type": MODEL_TYPE,
            "release_sha256": release,
            "baseline_release_sha256": baseline,
            "approval_request_sha256": request_sha256,
            "decision": decision,
            "operator": operator,
            "reason": reason.strip(),
            "decided_at": decided_at,
            "telegram_user_id": str(telegram_user_id),
            "telegram_chat_id": str(telegram_chat_id),
            "telegram_update_id": str(telegram_update_id),
            "telegram_callback_query_id": telegram_callback_query_id,
        }
        self.decision_root.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".btc-v23-", dir=self.decision_root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
                os.chmod(temporary, 0o640)
                json.dump(payload, file, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            # Publish the complete decision without overwriting a winner from a
            # concurrent confirmation or another review surface.
            try:
                os.link(temporary, target)
            except FileExistsError:
                raise ValueError("这个 BTC v23 候选已有审批决定") from None
            if os.name == "posix":
                directory = os.open(self.decision_root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return payload
