"""Start an approved BTC v23 publisher and atomically switch both consumers."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from btc_v23_buy_guard import (  # noqa: E402
    DELAY, HOUR, SCHEMA, TARGETS, WEEKLY_ACTIVE_SCHEMA, WEEKLY_READER_SCHEMA, eligible_hour,
    read_v23_decision, read_weekly_activation, read_weekly_signals, valid_release,
)


AUTH_SCHEMA = "btc-v23-weekly-authorization/1"
AUTO_DECISION_SCHEMA = "btc-v23-weekly-auto-decision/1"
AUTO_REVIEW_SECONDS = 12 * HOUR
REVIEW_PREWARM_LEAD = HOUR // 2
EVIDENCE_SCHEMA = "btc-v23-weekly-evidence/1"
REQUIRED_GATES = frozenset({
    "causal_weekly_training", "runtime_release_verified", "execution_safety",
    "historical_grid_noninferior", "historical_dca_noninferior", "october_grid_protection",
    "november_grid_protection", "november_dca_protection",
})
REQUIRED_FILES = frozenset({
    "BTCFDUSD_1h.csv.gz", "weak.ubj", "backstop.ubj", "weak_history.csv.gz",
    "backstop_history.csv.gz", "evidence_flags.csv.gz", "weekly_evidence.json",
})
MAX_PROMOTION_HEARTBEAT_AGE = 30
MAX_READER_AGE = 15
GRID_READER_PATH = "/home/hummingbot/data/btc_v23/weekly/active.json"
DCA_READER_PATH = "/workspace/bots/instances/grid-live-fdusd-400/data/btc_v23/weekly/active.json"
RUNTIME_LABEL = "org.hummingbot.btc-v23.weekly-release"


class CutoverError(RuntimeError):
    """The release is not safe to activate."""


@dataclass(frozen=True)
class ApprovedRelease:
    directory: Path
    release: str
    baseline: str
    authorization_sha: str
    activate_not_before: int
    activate_before: int


def require(condition, message):
    if not condition:
        raise CutoverError(message)


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def load_object(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"{path.name} must contain an object")
    return value


def read_private_receipt(path):
    require(path.resolve(strict=True) == path, "A private approval record cannot be a link")
    record = path.stat()
    require(stat.S_ISREG(record.st_mode), "A private approval record must be a regular file")
    if os.name == "posix":
        directory = path.parent.stat()
        require(record.st_uid == directory.st_uid and record.st_mode & 0o077 == 0
                and directory.st_mode & 0o022 == 0, "Unsafe access permissions on a private approval record")
    return path.read_bytes()


def verify_automatic_decision(authorization_path, auth, evidence):
    release = auth["release_sha256"]
    proof_path = authorization_path.with_name(f"{release}.auto-decision.json")
    proof_bytes = read_private_receipt(proof_path)
    require(sha256(proof_bytes).hexdigest() == auth["decision_sha256"],
            "The automatic decision does not match the authorization receipt")
    proof = json.loads(proof_bytes)
    require(isinstance(proof, dict) and proof.get("schema") == AUTO_DECISION_SCHEMA
            and proof.get("default_decision") == "approve"
            and valid_release(auth.get("evidence_delivery_sha256"))
            and all(proof.get(key) == auth[key] for key in (
                "release_sha256", "baseline_release_sha256", "approval_request_sha256",
                "evidence_sha256", "evidence_delivery_sha256", "approved_at",
            ))
            and type(proof.get("approved_at")) is int and type(proof.get("activation_boundary")) is int
            and proof["activation_boundary"] == auth["activate_not_before"],
            "The automatic decision does not match its release, delivery or approval identity")
    started, deadline = proof.get("review_started_at"), proof.get("review_deadline")
    boundary = auth["activate_not_before"]
    require(type(started) is int and type(deadline) is int and 0 < started
            and deadline == started + AUTO_REVIEW_SECONDS
            and deadline <= boundary - REVIEW_PREWARM_LEAD and deadline <= auth["approved_at"] < boundary,
            "Automatic approval occurred outside its permitted review and activation window")
    training_as_of = evidence.get("training_as_of")
    if training_as_of is not None:
        require(type(training_as_of) is int and 0 < training_as_of <= started,
                "Automatic review began before the candidate evidence could be finalized")


def verify_release(release_dir, authorization_path, active_release, now):
    """Verify the private approval receipt, its exact package and all evidence files."""
    release_dir, authorization_path = Path(release_dir).absolute(), Path(authorization_path).absolute()
    release = release_dir.name
    require(valid_release(release) and valid_release(active_release) and release != active_release,
            "Invalid BTC v23 candidate or baseline identity")
    require(release_dir.resolve(strict=True) == release_dir and release_dir.parent.name == "releases",
            "The candidate must be an immutable release directory")
    expected_auth = release_dir.parents[1] / "authorizations" / f"{release}.json"
    require(authorization_path == expected_auth,
            "The candidate requires its private authorization receipt")
    auth_bytes = read_private_receipt(authorization_path)
    auth = json.loads(auth_bytes)
    require(isinstance(auth, dict) and auth.get("schema") == AUTH_SCHEMA
            and auth.get("release_sha256") == release and auth.get("baseline_release_sha256") == active_release
            and all(valid_release(auth.get(key)) for key in (
                "approval_request_sha256", "decision_sha256", "evidence_sha256",
            )), "The approval receipt identity does not match this candidate and baseline")
    mode = auth.get("approval_mode", "manual")
    require(mode in ("manual", "automatic_default"), "Unknown BTC v23 approval mode")
    times = [auth.get(k) for k in ("approved_at", "activate_not_before", "activate_before")]
    require(all(type(t) is int for t in times) and 0 < times[0] <= now and times[0] <= times[1] < times[2]
            and times[1] % HOUR == 0 and times[2] <= times[1] + HOUR,
            "Approval time or activation window is invalid")

    manifest_path = release_dir / "manifest.json"
    require(not manifest_path.is_symlink(), "The release manifest cannot be a link")
    manifest_bytes = manifest_path.read_bytes()
    require(sha256(manifest_bytes).hexdigest() == release, "Weekly BTC v23 manifest identity differs")
    manifest = json.loads(manifest_bytes)
    require(isinstance(manifest, dict), "The release manifest must contain an object")
    files = manifest.get("files")
    models = manifest.get("models")
    require(manifest.get("schema") == SCHEMA and manifest.get("source_pair") == TARGETS["grid"]
            and manifest.get("action") == "liquidate_owned" and isinstance(files, dict)
            and REQUIRED_FILES <= files.keys() and isinstance(models, dict) and set(models) == {"weak", "backstop"}
            and all(isinstance(spec, dict) and spec.get("sha256") == files[f"{name}.ubj"]
                    for name, spec in models.items())
            and files.get("weekly_evidence.json") == auth["evidence_sha256"],
            "The release does not pin the approved BTC-only protection evidence")
    require({p.name for p in release_dir.iterdir()} == files.keys() | {"manifest.json"},
            "Unlisted or missing release artifacts")
    for filename, expected in files.items():
        file = release_dir / filename
        require(Path(filename).name == filename and filename not in {"", ".", "..", "manifest.json"}
                and valid_release(expected) and file.is_file() and not file.is_symlink()
                and digest(file) == expected, "A frozen BTC v23 release artifact failed integrity checks")
    evidence = load_object(release_dir / "weekly_evidence.json")
    checks = evidence.get("checks")
    require(evidence.get("schema") == EVIDENCE_SCHEMA and evidence.get("passed") is True
            and evidence.get("reference_release_sha256") == active_release
            and evidence.get("source_pair") == TARGETS["grid"]
            and evidence.get("feature_sources") == [TARGETS["grid"]]
            and evidence.get("holdout_mode") == "weekly_asof_walk_forward"
            and evidence.get("effective_week") == times[1]
            and isinstance(checks, dict) and REQUIRED_GATES <= checks.keys()
            and all(value is True for value in checks.values()),
            "The BTC-only training, historical or November replay gates did not pass")
    if mode == "automatic_default":
        verify_automatic_decision(authorization_path, auth, evidence)
    return ApprovedRelease(release_dir, release, active_release, sha256(auth_bytes).hexdigest(), times[1], times[2])


def legacy_pointer(control):
    value = load_object(Path(control) / "activation.json")
    require(value.get("schema") == SCHEMA and value.get("enabled") is True
            and value.get("action") == "liquidate_owned" and valid_release(value.get("release_sha256")),
            "The legacy BTC v23 feature is missing or disabled")
    return value["release_sha256"]


def current_pointer(root, legacy_grid, legacy_dca, now):
    legacy = legacy_pointer(legacy_grid)
    require(legacy == legacy_pointer(legacy_dca), "Grid and DCA have different legacy BTC v23 pins")
    return read_weekly_activation(root, now), legacy


def require_readers(root, legacy_dca, release, now, *, signal_since=None):
    """Require live evidence emitted by both patched consumers, not staged files."""
    grid_state = load_object(root.parents[1] / "live_grid_runtime_state.json")
    dca_state = load_object(Path(legacy_dca).absolute().parents[1] / "dca-live-data/guard_state.json")
    g = grid_state["technical_buy_gate"]["pairs"][TARGETS["grid"]]["signal"]["btc_v23"]
    d = dca_state["gate_aggregate"]["bots"]["dca-live-btcusdt-200"]["btc_v23"]
    for value, expected, label in ((g, GRID_READER_PATH, "Grid"), (d, DCA_READER_PATH, "DCA")):
        observed = value.get("weekly_reader_checked_at")
        require(value.get("weekly_reader_schema") == WEEKLY_READER_SCHEMA
                and value.get("weekly_activation_path") == expected
                and type(observed) is int and 0 <= now - observed <= MAX_READER_AGE
                and (signal_since is None or observed >= signal_since)
                and value.get("release_sha256") == release and value.get("healthy") is True,
                f"{label} has not acknowledged the shared BTC v23 reader and release")


def require_reader_mounts(root):
    """Confirm both path names resolve to the same host directory in the live containers."""
    for name, directory, expected in (
        ("grid-live-fdusd-400", "/home/hummingbot/data", root.parents[1]),
        ("dca-live-guard", "/workspace/bots", root.parents[4]),
    ):
        container = inspect(name)
        require(container["State"]["Running"] is True and any(
            mount["Type"] == "bind" and mount["Destination"] == directory
            and Path(mount["Source"]).resolve(strict=True) == expected for mount in container["Mounts"]
        ), f"{name} is not reading the shared BTC v23 volume")


def check_current_packets(packets, release, now, *, since=0):
    for strategy, packet in packets.items():
        decision = read_v23_decision(packet, release, strategy, now)
        require(decision["signal_ts"] == eligible_hour(now) and decision["generated_at"] >= since
                and now - decision["generated_at"] <= MAX_PROMOTION_HEARTBEAT_AGE,
                "The BTC v23 publisher has not reached the current hour")
        require(decision["buy_enabled"] is True and decision["force_exit"] is False,
                "The current or candidate BTC v23 has an active liquidation episode")


def write_pointer(root, value):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=root, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(value, file, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.chmod(temp, 0o644)
            os.fsync(file.fileno())
            file.close()
            temp.replace(root / "active.json")
            if os.name == "posix":
                fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        finally:
            temp.unlink(missing_ok=True)


def acknowledge_promotion(result, previous, root, legacy_dca, approved):
    """Require both processes to consume the new pointer or restore the exact prior pointer."""
    deadline = time.monotonic() + MAX_READER_AGE
    while time.monotonic() < deadline:
        try:
            require_readers(root, legacy_dca, approved.release, int(time.time()), signal_since=result["activated_at"])
            return result
        except (CutoverError, OSError, ValueError, KeyError, TypeError):
            time.sleep(0.5)
    pointer = read_weekly_activation(root, int(time.time()))
    require(pointer is not None and pointer["release_sha256"] == approved.release
            and pointer["authorization_sha256"] == approved.authorization_sha,
            "The new pointer changed while waiting for live acknowledgments")
    if previous is None:
        (root / "active.json").unlink()
        if os.name == "posix":
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    else:
        write_pointer(root, previous)
    return {"status": "WAITING", "reason": "both_consumers_did_not_acknowledge",
            "release_sha256": approved.baseline}


def promote(approved, root, legacy_grid, legacy_dca, now, *, candidate_started_at=0):
    """Publish one pointer; the two legacy files and every other release stay unchanged."""
    pointer, legacy = current_pointer(root, legacy_grid, legacy_dca, now)
    current = legacy if pointer is None else pointer["release_sha256"]
    if current == approved.release:
        require(pointer is not None and pointer["authorization_sha256"] == approved.authorization_sha,
                "The candidate is active under a different authorization")
        return {"status": "ACTIVE", **pointer}
    require(current == approved.baseline, "The approved baseline is no longer active")
    if not approved.activate_not_before <= now < approved.activate_before:
        return {"status": "WAITING" if now < approved.activate_not_before else "EXPIRED",
                "reason": "outside_activation_window", "release_sha256": current}
    if not DELAY + MAX_PROMOTION_HEARTBEAT_AGE <= now % HOUR < HOUR - MAX_PROMOTION_HEARTBEAT_AGE:
        return {"status": "WAITING", "reason": "near_hour_boundary", "release_sha256": current}
    try:
        if pointer is None:
            active_packets = {
                "grid": load_object(Path(legacy_grid) / "signal.json"),
                "dca": load_object(Path(legacy_dca) / "signal.json"),
            }
        else:
            active_packets = read_weekly_signals(root, current)
        check_current_packets(active_packets, current, now)
        check_current_packets(read_weekly_signals(root, approved.release), approved.release, now,
                              since=candidate_started_at)
    except (CutoverError, OSError, ValueError, KeyError, TypeError) as exc:
        return {"status": "WAITING", "reason": "btc_v23_signal_not_safe_to_switch",
                "detail": str(exc) if isinstance(exc, CutoverError) else type(exc).__name__,
                "release_sha256": current}
    value = {"schema": WEEKLY_ACTIVE_SCHEMA, "source_pair": TARGETS["grid"], "action": "liquidate_owned",
             "release_sha256": approved.release, "baseline_release_sha256": current,
             "authorization_sha256": approved.authorization_sha, "activated_at": now}
    write_pointer(Path(root), value)
    return {"status": "ACTIVE", **value}


def docker(*args, allow_missing=False):
    result = subprocess.run(["docker", *args], text=True, capture_output=True, timeout=25, check=False)
    if result.returncode != 0:
        if allow_missing and ("No such object" in result.stderr or "No such container" in result.stderr):
            return None
        raise CutoverError(f"Docker {args[0]} did not complete")
    return result.stdout.strip()


def inspect(name, *, missing=False):
    output = docker("container", "inspect", name, allow_missing=missing)
    return json.loads(output)[0] if output is not None else None


def publisher_id(release):
    return "btc-v23-weekly-" + release[:24]


def started_epoch(candidate):
    stamp = candidate["State"]["StartedAt"].replace("Z", "+00:00")
    return int(datetime.fromisoformat(stamp).timestamp())


def publisher_limits(legacy):
    host = legacy["HostConfig"]
    user = legacy["Config"].get("User")
    require(legacy["State"]["Running"] is True and isinstance(user, str)
            and re.fullmatch(r"[1-9][0-9]*:[1-9][0-9]*", user) and host.get("ReadonlyRootfs") is True
            and host.get("NetworkMode") == "bridge" and host.get("Privileged") is False
            and set(host.get("CapDrop") or ()) == {"ALL"}
            and "no-new-privileges" in (host.get("SecurityOpt") or ())
            and all(type(host.get(key)) is int and host[key] > 0 for key in (
                "Memory", "MemorySwap", "NanoCpus", "PidsLimit",
            )) and re.fullmatch(r"sha256:[a-f0-9]{64}", legacy["Image"]),
            "The running legacy producer has unexpected Docker isolation")
    return {key: host[key] for key in ("Memory", "MemorySwap", "NanoCpus", "PidsLimit")}, user


def publisher_mounts(approved, root, publisher_script):
    return {
        "/release": (approved.directory, False),
        "/runtime/btc_v23_live.py": (publisher_script, False),
        "/runtime/btc_v23_buy_guard.py": (publisher_script.with_name("btc_v23_buy_guard.py"), False),
        "/shadow": (root / approved.release, True),
    }


def validate_publisher(candidate, approved, legacy, mounts):
    limits, user = publisher_limits(legacy)
    host, config = candidate["HostConfig"], candidate["Config"]
    effective_mounts = {m["Destination"]: (Path(m["Source"]), m["RW"]) for m in candidate["Mounts"]}
    require(candidate["Image"] == legacy["Image"] and config.get("User") == user
            and config.get("Labels", {}).get(RUNTIME_LABEL) == approved.release
            and config.get("Entrypoint") == ["python"]
            and config.get("Cmd") == ["/runtime/btc_v23_live.py", "--release", "/release",
                                      "--release-sha256", approved.release, "--combined-output", "/shadow/signals.json"]
            and effective_mounts == mounts and host.get("ReadonlyRootfs") is True
            and host.get("NetworkMode") == "bridge" and host.get("Privileged") is False
            and set(host.get("CapDrop") or ()) == {"ALL"}
            and "no-new-privileges" in (host.get("SecurityOpt") or ())
            and host.get("Tmpfs") == {"/tmp": "rw,nosuid,size=32m"}
            and not host.get("PortBindings") and not host.get("PublishAllPorts")
            and all(host.get(key) == value for key, value in limits.items()),
            "The candidate publisher does not match the isolated runtime configuration")


def stop_superseded_publishers(root, keep):
    for identifier in docker("ps", "--filter", f"label={RUNTIME_LABEL}", "--format", "{{.ID}}").splitlines():
        instance = inspect(identifier)
        release = instance["Config"].get("Labels", {}).get(RUNTIME_LABEL)
        if release in keep:
            continue
        shadow = [row for row in instance["Mounts"] if row["Destination"] == "/shadow"]
        require(valid_release(release) and instance["Name"] == "/" + publisher_id(release)
                and len(shadow) == 1 and Path(shadow[0]["Source"]) == root / release,
                "Unexpected BTC v23 weekly publisher ownership")
        docker("stop", "--timeout", "5", identifier)


def prepare_publisher(approved, root, publisher_script, legacy_container):
    """A publisher can only write its own release directory, even before promotion."""
    legacy = inspect(legacy_container)
    limits, user = publisher_limits(legacy)
    uid, gid = (int(n) for n in user.split(":"))
    mounts = publisher_mounts(approved, root, publisher_script)
    out = root / approved.release
    out.mkdir(exist_ok=True, mode=0o755)
    require(out.resolve(strict=True) == out, "The candidate signal directory cannot be a link")
    os.chown(out, uid, gid)
    os.chmod(out, 0o755)
    name = publisher_id(approved.release)
    stop_superseded_publishers(root, {approved.baseline, approved.release})
    candidate = inspect(name, missing=True)
    if candidate is None:
        args = ["run", "-d", "--name", name, "--label", f"{RUNTIME_LABEL}={approved.release}",
                "--restart", "unless-stopped", "--user", user, "--network", "bridge", "--read-only",
                "--memory", str(limits["Memory"]), "--memory-swap", str(limits["MemorySwap"]),
                "--cpus", str(limits["NanoCpus"] / 10**9), "--pids-limit", str(limits["PidsLimit"]),
                "--tmpfs", "/tmp:rw,nosuid,size=32m", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--log-driver", "json-file",
                "--log-opt", "max-size=10m", "--log-opt", "max-file=3",
                "-e", "PYTHONPATH=/release:/app", "-e", "PYTHONDONTWRITEBYTECODE=1"]
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            args.extend(("-e", f"{key}=1"))
        for dest, (source, rw) in mounts.items():
            require(source.resolve(strict=True) == source and "," not in str(source), "Invalid Docker bind mount")
            args.extend(("--mount", f"type=bind,source={source},target={dest}" + ("" if rw else ",readonly")))
        docker(*args, "--entrypoint", "python", legacy["Image"], "/runtime/btc_v23_live.py", "--release", "/release",
               "--release-sha256", approved.release, "--combined-output", "/shadow/signals.json")
        candidate = inspect(name)
    validate_publisher(candidate, approved, legacy, mounts)
    if not candidate["State"]["Running"]:
        docker("start", candidate["Id"])
        candidate = inspect(name)
    result = {"status": "WARMING", "release_sha256": approved.release, "container": name}
    try:
        now = time.time()
        started = started_epoch(candidate)
        packets = read_weekly_signals(root, approved.release)
        for strategy, packet in packets.items():
            decision = read_v23_decision(packet, approved.release, strategy, now)
            require(decision["signal_ts"] == eligible_hour(now) and decision["generated_at"] >= started
                    and now - decision["generated_at"] <= MAX_PROMOTION_HEARTBEAT_AGE,
                    "The candidate heartbeat is late")
    except (CutoverError, OSError, ValueError, KeyError, TypeError):
        return result
    return {**result, "status": "READY", "signal_ts": eligible_hour(now)}


@contextmanager
def rollout_lock(root):
    # The operational entry point runs on the Linux OCI host.
    import fcntl

    with (root / ".cutover.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run(args):
    now = int(time.time())
    approved = verify_release(args.release, args.authorization, args.active_release_sha256, now)
    root = args.runtime_root.absolute()
    require(root.name == "weekly" and root.parent.name == "btc_v23" and root.parent.is_dir()
            and root.parent.resolve() == root.parent and not root.is_symlink()
            and root.parent == args.legacy_grid_control.absolute()
            and root.parts[-5:] == ("instances", "grid-live-fdusd-400", "data", "btc_v23", "weekly"),
            "The shared runtime root must be the existing Grid BTC v23 weekly directory")
    root.mkdir(mode=0o755, exist_ok=True)
    with rollout_lock(root):
        pointer, legacy = current_pointer(root, args.legacy_grid_control, args.legacy_dca_control, now)
        active = legacy if pointer is None else pointer["release_sha256"]
        require(active in {approved.baseline, approved.release}, "The approved baseline is no longer active")
        if active == approved.release:
            require(pointer["authorization_sha256"] == approved.authorization_sha,
                    "The active release is bound to a different authorization")
        elif now >= approved.activate_before:
            return {"status": "EXPIRED", "release_sha256": active, "reason": "authorization_window_ended"}
        script = args.publisher_script.absolute()
        if args.command == "verify-release":
            return {"status": "VERIFIED", "release_sha256": approved.release, "baseline_release_sha256": approved.baseline}
        if args.command == "prepare":
            return prepare_publisher(approved, root, script, args.legacy_container)
        require_reader_mounts(root)
        candidate = inspect(publisher_id(approved.release), missing=True)
        if candidate is None or candidate["State"]["Running"] is not True:
            return {"status": "WAITING", "reason": "candidate_publisher_not_running", "release_sha256": active}
        validate_publisher(candidate, approved, inspect(args.legacy_container), publisher_mounts(approved, root, script))
        require(digest(args.authorization) == approved.authorization_sha,
                "The authorization changed while the candidate was warming")
        switch_time = int(time.time())
        require_readers(root, args.legacy_dca_control, active, switch_time)
        result = promote(approved, root, args.legacy_grid_control, args.legacy_dca_control, switch_time,
                         candidate_started_at=started_epoch(candidate))
        if result["status"] == "ACTIVE" and active != approved.release:
            return acknowledge_promotion(result, pointer, root, args.legacy_dca_control, approved)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-release", "prepare", "activate"))
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--active-release-sha256", required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--legacy-grid-control", type=Path, required=True)
    parser.add_argument("--legacy-dca-control", type=Path, required=True)
    parser.add_argument("--publisher-script", type=Path, default=SCRIPTS / "btc_v23_live.py")
    parser.add_argument("--legacy-container", default="btc-v23-runtime")
    args = parser.parse_args()
    try:
        print(json.dumps(run(args), allow_nan=False))
        return 0
    except (CutoverError, OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        print(json.dumps({"status": "ERROR", "reason": str(exc) if isinstance(exc, CutoverError) else type(exc).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
