"""Read-only metadata snapshot for the DSAC-T / REDQ / original SAC study.

No account, financial summary, model checkpoint, replay or market file opens.
Audit receipts are copied as opaque evidence, not interpreted as performance.
Missing candidates and raw failure markers are explicitly recorded. Files have
individual capture times: this is not a globally atomic running-process view.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import uuid


STUDY_NAME = "eth_dsact_redq_30seeds_20261113"
GROUPS = ("sac", "dsact", "redq")
ROOT_FILES = ("WORK_STATE.json", "protocol.json", "protocol_receipt.json", "probe_plan.json", "baseline_reuse.json",
              "fit_launch.json", "fit_complete.json", "resource_plan.json", "pipeline_launch_receipt.json",
              "independent_probe_audit.json", "independent_training_audit.json", "independent_validation_audit.json",
              "independent_final_audit.json", "EXPERIMENT.md", "launch_pipeline.py", "package_inputs.py",
              "stage_inputs.py", "validate_inputs.py", "scaffold_study.py")
PIPELINE_FILES = ("plan.json", "plan_receipt.json", "state.json", "resource_plan.json", "resource_plan_receipt.json",
                  "resource_preflight.json", "timeout_anomaly.json", "complete.json", "resource_samples.jsonl")
MODEL_FILES = ("manifest.json", "complete.json", "execution.json", "failed.json", "training_record.json", "record.json",
               "original_record.json", "progress.json", "numeric_registration.json", "original_manifest.json",
               "comparison_manifest.json", "inference_registration.json", "economic_inference_registration.json",
               "comparison_target_registration.json")
PHASES = ("probe_prepare", "probe_reuse", "probe_fit", "probe_audit", "formal_prepare", "formal_reuse",
          "formal_fit", "training_audit", "validation", "validation_audit", "evaluation", "final_audit")
PHASE_FILES = ("task.json", "controller_launch.json", "worker_start.json", "worker_active.json", "worker_exit.json",
               "phase_receipt.json", "wrapper.log", "command.log")
SOURCE_TREES = ("upstream", "frozen_source", "implementation", "dsact_adapter_evidence", "redq_adapter_evidence",
                "packaging")
TEXT_SUFFIXES = {".py", ".json", ".jsonl", ".md", ".txt", ".log", ".yml", ".yaml", ".toml", ".css", ".jsx"}
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", ".mypy_cache", ".ruff_cache", "adapter_tests", "report"}
MANIFEST = "progress_export_manifest.json"
SCHEMA = "eth-distributional-rl-progress-capture-v1"
MAX_BYTES = 64 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def safe_name(relative):
    require(isinstance(relative, str) and relative and not any(ord(c) < 32 for c in relative), "Invalid path")
    p = PurePosixPath(relative)
    require(bool(p.parts) and p.as_posix() == relative and not p.is_absolute() and "\\" not in relative
            and ":" not in relative and all(x not in (".", "..") for x in p.parts), "Unsafe relative path: " + relative)
    return relative


def linked(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def root_path(value):
    p = Path(os.path.abspath(value))
    require(all(not linked(x) for x in (p, *p.parents)), "Source/output directory uses a link")
    require(p.is_dir(), "Missing directory: " + str(p))
    return p.resolve(strict=True)


def path_in(root, relative):
    safe_name(relative)
    p = root
    for component in PurePosixPath(relative).parts:
        p = p / component
        require(not linked(p), "Symbolic link/junction rejected: " + relative)
    require(p.resolve(strict=True).is_relative_to(root), "Source escaped study")
    return p


def fingerprint(info):
    changed = getattr(info, "st_birthtime_ns", 0) if os.name == "nt" else info.st_ctime_ns
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, changed


def forbidden_metadata(relative):
    parts = [part.casefold() for part in PurePosixPath(relative).parts]
    return ("accounts" in parts or any(part in SKIP_DIRS for part in parts)
            or parts[-1] == "summary.json" or parts[-1].endswith("_summary.json"))


def read_stable(root, relative):
    path = path_in(root, relative)
    before = path.lstat()
    require(stat.S_ISREG(before.st_mode) and before.st_size <= MAX_BYTES, "Non-regular/oversized metadata: " + relative)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as stream:
        require(fingerprint(os.fstat(stream.fileno())) == fingerprint(before), "Source changed while opening: " + relative)
        raw = stream.read(MAX_BYTES + 1)
        require(len(raw) == before.st_size and fingerprint(os.fstat(stream.fileno())) == fingerprint(before),
                "Metadata changed while reading: " + relative)
    return raw


def source_files(root, relative):
    path = path_in(root, relative)
    info = path.lstat()
    if stat.S_ISDIR(info.st_mode):
        for child in sorted(path.iterdir(), key=lambda p: p.name):
            if child.name.casefold() in SKIP_DIRS or forbidden_metadata(relative + "/" + child.name):
                continue
            yield from source_files(root, relative + "/" + child.name)
    else:
        require(stat.S_ISREG(info.st_mode), "Non-regular source: " + relative)
        if not forbidden_metadata(relative) and (path.suffix in TEXT_SUFFIXES or path.name in ("LICENSE", "COPYING", "NOTICE")):
            yield relative


def candidates(root):
    names = set(ROOT_FILES)
    names.update("pipeline/" + n for n in PIPELINE_FILES)
    names.update(f"pipeline/phases/{phase}/{name}" for phase in PHASES for name in PHASE_FILES)
    for prefix, seeds in (("", range(30)), ("probe/unique1024/", (0,))):
        names.update(prefix + name for name in ROOT_FILES if name.endswith((".json", ".md")))
        names.update(f"{prefix}models/{g}/seed{s}/{name}" for g in GROUPS for s in seeds for name in MODEL_FILES)
    for pattern in ("input_manifest_*.json", "input_capture_*.json", "pipeline_launch_*.json"):
        names.update(p.relative_to(root).as_posix() for p in root.glob(pattern))
    for prefix in ("", "probe/unique1024/"):
        for tree in SOURCE_TREES:
            relative = prefix + tree
            if os.path.lexists(root / relative):
                names.update(source_files(root, relative))
    return sorted(names)


def add_bytes(archive, name, raw):
    info = tarfile.TarInfo(safe_name(name))
    info.size, info.mode = len(raw), 0o600
    archive.addfile(info, io.BytesIO(raw))


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for data in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def export_progress(root, output):
    root = root_path(root)
    require(root.name == STUDY_NAME, "Wrong named research root")
    output = Path(os.path.abspath(output))
    output = root_path(output.parent) / output.name
    require(not output.is_relative_to(root), "Keep captures outside research source evidence")
    require(not os.path.lexists(output) and not os.path.lexists(str(output) + ".receipt.json"), "Existing capture preserved")
    partial = output.with_name(output.name + ".partial." + uuid.uuid4().hex)
    manifest = {"schema": SCHEMA, "source_root": str(root), "started_at_utc": now(), "files": {},
                "financial_summaries_read": False, "financial_statistics_parsed": False,
                "checkpoint_or_replay_read": False, "account_files_read": False, "source_modified": False,
                "private_requests": 0, "real_orders": 0, "missing_paths": [], "copied_failure_markers": [],
                "cross_file_atomic_snapshot": False,
                "failure_marker_scope": "Raw evidence markers, including retained history; not a current-fault diagnosis"}
    marker = re.compile(rb'"(?:status|passed)"\s*:\s*(?:false|"(?:FAILED|ERROR|BLOCKED|ANOMALY)")')
    with partial.open("xb") as target:
        with tarfile.open(fileobj=target, mode="w:gz", compresslevel=1) as archive:
            for relative in candidates(root):
                if not os.path.lexists(root / relative):
                    manifest["missing_paths"].append(relative)
                    continue
                raw = read_stable(root, relative)  # An open/read failure aborts, never becomes a skipped file.
                add_bytes(archive, relative, raw)
                manifest["files"][relative] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "captured_at_utc": now()}
                if Path(relative).name == "failed.json" or marker.search(raw):
                    manifest["copied_failure_markers"].append(relative)
            manifest["completed_at_utc"] = now()
            add_bytes(archive, MANIFEST, (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode())
        target.flush()
        os.fsync(target.fileno())
    os.link(partial, output)
    partial.unlink()
    receipt = {"output": str(output), "archive": str(output), "archive_sha256": sha_file(output), "files": len(manifest["files"]),
               "missing_paths": len(manifest["missing_paths"]), "copied_failure_markers": manifest["copied_failure_markers"],
               "financial_summaries_read": False, "checkpoint_or_replay_read": False, "completed_at_utc": manifest["completed_at_utc"]}
    with Path(str(output) + ".receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_progress(args.root, args.output), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
