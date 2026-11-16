"""Read-only, metadata-only capture of the authorized four-model RL study.

The source tree is never written. Only the explicit metadata whitelist enters a
new tar archive; no checkpoint, market file, account or financial summary opens.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time


GROUPS = ("sac", "simba_sac", "td7", "bro_fast")
ROOT_FILES = ("WORK_STATE.json", "protocol.json", "protocol_receipt.json", "probe_plan.json", "fit_launch.json", "fit_complete.json")
PIPELINE_FILES = ("plan.json", "plan_receipt.json", "state.json", "resource_plan.json", "resource_plan_receipt.json", "resource_preflight.json", "timeout_anomaly.json")
MODEL_FILES = ("manifest.json", "complete.json", "execution.json", "training_record.json", "record.json", "original_record.json", "progress.json", "numeric_registration.json")


def now():
    return datetime.now(timezone.utc).isoformat()


def candidate_paths(root):
    relative = list(ROOT_FILES) + ["pipeline/" + name for name in PIPELINE_FILES]
    relative += [f"models/{group}/seed{seed}/{name}" for group in GROUPS for seed in range(30) for name in MODEL_FILES]
    for name in relative:
        path = root / name
        if path.is_symlink():
            raise ValueError("Metadata capture will not follow symbolic links: " + name)
        if path.is_file():
            if not path.resolve().is_relative_to(root):
                raise ValueError("Metadata source escaped the named study")
            yield name, path


def add_bytes(archive, relative, raw):
    info = tarfile.TarInfo(relative)
    info.size, info.mtime, info.mode = len(raw), int(time.time()), 0o600
    archive.addfile(info, io.BytesIO(raw))


def export_progress(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Preserve the existing progress capture: " + str(output))
    if output.is_relative_to(root):
        raise ValueError("Keep the read-only capture archive outside the study source")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "eth-new-rl-readonly-progress-capture-v1", "source_root": str(root), "started_at_utc": now(),
                "financial_summaries_read": False, "checkpoint_or_replay_read": False, "source_modified": False,
                "private_requests": 0, "real_orders": 0, "files": {}}
    with output.open("xb") as target:
        with tarfile.open(fileobj=target, mode="w:gz") as archive:
            for relative, path in candidate_paths(root):
                # One byte read is both the exported body and its identity. The
                # writer can append after capture without changing this bundle.
                raw = path.read_bytes()
                manifest["files"][relative] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "captured_at_utc": now()}
                add_bytes(archive, relative, raw)
            manifest["completed_at_utc"] = now()
            add_bytes(archive, "progress_export_manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())
    checksum = hashlib.sha256()
    with output.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            checksum.update(block)
    return {"output": str(output), "archive_sha256": checksum.hexdigest(), "files": len(manifest["files"]), "completed_at_utc": manifest["completed_at_utc"],
            "financial_summaries_read": False, "checkpoint_or_replay_read": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_progress(args.root, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
