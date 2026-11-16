"""Continuous, source-bound research queue for DSAC-T / REDQ.

Run on the authorized V100 research machine. This standard-library controller
never trains a policy itself, selects a model by annual return, contacts an
exchange, kills another process, or modifies a frozen source tree. Each phase
has a fresh Python process and independent durable start/exit/receipt files.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


COMMON_MODULE = "sac_runtime.distributional_rl_study"
AUDIT_MODULE = "sac_runtime.distributional_rl_study_audit"
SOURCE_RELATIVE = "scripts/run_eth_distributional_rl_pipeline.py"
GROUPS = ("dsact", "redq")
STAGES = (
    ("probe_prepare", "probe", COMMON_MODULE, "prepare", ("protocol.json", "protocol_receipt.json")),
    ("probe_reuse", "probe", COMMON_MODULE, "reuse", ("baseline_reuse.json",)),
    ("probe_fit", "probe", COMMON_MODULE, "fit", ("fit_launch.json", "fit_complete.json")),
    ("probe_audit", "probe", AUDIT_MODULE, "probe", ("independent_probe_audit.json",)),
    ("formal_prepare", "formal", COMMON_MODULE, "prepare", ("protocol.json", "protocol_receipt.json")),
    ("formal_reuse", "formal", COMMON_MODULE, "reuse", ("baseline_reuse.json",)),
    ("formal_fit", "formal", COMMON_MODULE, "fit", ("fit_launch.json", "fit_complete.json")),
    ("training_audit", "formal", AUDIT_MODULE, "training", ("independent_training_audit.json",)),
    ("validation", "formal", COMMON_MODULE, "validation", ("validation_summary.json", "validation_complete.json")),
    ("validation_audit", "formal", AUDIT_MODULE, "validation", ("independent_validation_audit.json",)),
    ("evaluation", "formal", COMMON_MODULE, "evaluation", ("evaluation_summary.json", "evaluation_complete.json")),
    ("final_audit", "formal", AUDIT_MODULE, "final", ("independent_final_audit.json",)),
)
PASSED_ARTIFACTS = {"baseline_reuse.json", "fit_complete.json", "validation_complete.json", "evaluation_complete.json",
                    "independent_probe_audit.json", "independent_training_audit.json",
                    "independent_validation_audit.json", "independent_final_audit.json"}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + f".{os.getpid()}.{time.time_ns()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    if exclusive:
        try:
            # Atomic commit without an overwrite or a visible partial JSON.
            os.link(temporary, path)
        finally:
            temporary.unlink()
    else:
        temporary.replace(path)


def safe_child(parent, relative):
    parent, rel = Path(parent).resolve(), Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Only declared relative research paths are admitted")
    candidate = (parent / rel).resolve()
    if not candidate.is_relative_to(parent):
        raise ValueError("Research path escapes its declared root")
    return candidate


def verify_protocol(root):
    """No existing protocol is accepted without its receipt and source bytes."""
    root = Path(root).resolve()
    p = read(root / "protocol.json")
    if sha(root / "protocol.json") != read(root / "protocol_receipt.json")["sha256"]:
        raise ValueError("Frozen study protocol differs from its receipt")
    source = Path(p["source_directory"]).resolve()
    if source != (root / "frozen_source").resolve():
        raise ValueError("Execution source is not the declared isolated frozen tree")
    for relative, expected in p["source_sha256"].items():
        if sha(safe_child(source, relative)) != expected:
            raise ValueError("Frozen execution source changed: " + relative)
    for collection in ("vendor_sha256", "upstream_sha256"):
        for relative, expected in p.get(collection, {}).items():
            if sha(safe_child(root, relative)) != expected:
                raise ValueError("Pinned vendor/upstream source changed: " + relative)
    if SOURCE_RELATIVE not in p["source_sha256"]:
        raise ValueError("The actual pipeline controller must be included in the source freeze")
    return p


def copy_probe_inputs(root, probe):
    root, probe = Path(root).resolve(), Path(probe).resolve()
    if probe != (root / "probe/unique1024").resolve():
        raise ValueError("The unique technical probe has one fixed owned directory")
    copied = {}
    for collection in ("upstream",):
        source = root / collection
        if not source.is_dir():
            raise ValueError("Pinned study input directory is missing: " + collection)
        for path in sorted(source.rglob("*")):
            if path.is_symlink():
                raise ValueError("Do not follow vendor symlinks")
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            target = safe_child(probe, relative)
            expected = sha(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if sha(target) != expected:
                    raise ValueError("Existing probe source differs; preserve it rather than overwrite")
            else:
                shutil.copy2(path, target)
            copied[relative.as_posix()] = expected
    receipt = {"passed": True, "at": now(), "source_root": str(root), "probe_root": str(probe),
               "files_sha256": copied, "no_training": True}
    path = probe / "input_copy_receipt.json"
    if path.exists():
        prior = read(path)
        if prior["files_sha256"] != copied:
            raise ValueError("Pinned probe input set changed on resume")
        return prior
    write(path, receipt, exclusive=True)
    return receipt


def model_set_digest(root, p):
    return digest({f"{group}/seed{seed}": sha(Path(root) / "models" / group / f"seed{seed}" / "manifest.json")
                   for group in p["groups"] for seed in p["seeds"]})


def verify_outputs(stage, root):
    name, scope, module, phase, outputs = stage
    root = Path(root).resolve()
    p = verify_protocol(root)
    expected_role = "diagnostic_unique_probe" if scope == "probe" else "formal30seed_fixed_recipe_comparison"
    if p["role"] != expected_role:
        raise ValueError("Wrong study role for phase " + name)
    if p["seeds"] != ([0] if scope == "probe" else list(range(30))):
        raise ValueError("Seed population changed")
    if p["steps"] != (1024 if scope == "probe" else 32768):
        raise ValueError("Environment-step budget changed")
    protocol_hash = sha(root / "protocol.json")
    hashes = {}
    for relative in outputs:
        path = safe_child(root, relative)
        row = read(path)
        if relative in PASSED_ARTIFACTS and row.get("passed") is not True:
            raise ValueError("Phase evidence did not pass: " + relative)
        if isinstance(row, dict) and "protocol_sha256" in row and row["protocol_sha256"] != protocol_hash:
            raise ValueError("Phase evidence belongs to another protocol: " + relative)
        hashes[relative] = sha(path)
    if phase == "reuse":
        receipt = read(root / "baseline_reuse.json")
        if receipt["models"] != len(p["seeds"]) or receipt["accounts"] != (0 if scope == "probe" else 4 * len(p["seeds"])):
            raise ValueError("Probe may reuse models only; formal reuse must retain all baseline accounts")
        if scope == "probe" and (root / "accounts").exists() and any((root / "accounts").iterdir()):
            raise ValueError("A technical probe must not read copied validation or annual accounts")
    if phase == "fit":
        fit = read(root / "fit_complete.json")
        if fit["models"] != len(GROUPS) * len(p["seeds"]) or fit["model_set_sha256"] != model_set_digest(root, p):
            raise ValueError("Training completion is missing the exact frozen model set")
        for group in GROUPS:
            for seed in p["seeds"]:
                folder = root / "models" / group / f"seed{seed}"
                completed = read(folder / "complete.json")
                if not completed["passed"] or completed["manifest_sha256"] != sha(folder / "manifest.json"):
                    raise ValueError("Incomplete or changed model completion")
    if phase in ("validation", "evaluation"):
        rows = read(root / (phase + "_summary.json"))
        completed = read(root / (phase + "_complete.json"))
        expected = (len(GROUPS) + 1) * 2 * len(p["seeds"])
        if (len(rows) != expected or completed["accounts"] != expected
                or completed["summary_sha256"] != sha(root / (phase + "_summary.json"))):
            raise ValueError("Replay phase does not contain all algorithms/seeds/costs")
    if module == AUDIT_MODULE:
        audit = read(root / outputs[0])
        if audit.get("protocol_sha256") != protocol_hash:
            raise ValueError("An independent audit must bind the exact protocol")
        if phase in ("training", "validation"):
            if audit["model_set_sha256"] != model_set_digest(root, p):
                raise ValueError("Independent audit binds another model set")
        if phase == "training" and audit["fit_complete_sha256"] != sha(root / "fit_complete.json"):
            raise ValueError("Training audit is stale")
        if phase == "validation":
            if (audit["validation_summary_sha256"] != sha(root / "validation_summary.json")
                    or audit["training_audit_sha256"] != sha(root / "independent_training_audit.json")):
                raise ValueError("Validation audit is stale")
    return {"protocol_sha256": protocol_hash, "outputs_sha256": hashes,
            "source_tree_sha256": digest(p["source_sha256"]), "source_directory": p["source_directory"]}


def command_for(stage, *, python, root, probe, parent, dataset, probe_plan, gpu_workers, cpu_workers):
    name, scope, module, phase, _ = stage
    folder = Path(probe if scope == "probe" else root).resolve()
    command = [str(python), "-m", module, phase, "--root", str(folder)]
    if module == COMMON_MODULE and phase == "prepare":
        command += ["--parent", str(Path(parent).resolve()), "--dataset", str(Path(dataset).resolve()),
                    "--probe-plan", str(Path(probe_plan).resolve()), "--gpu-workers", str(gpu_workers)]
        command += ["--smoke"] if scope == "probe" else ["--probe-root", str(Path(probe).resolve())]
    elif module == COMMON_MODULE and phase == "fit":
        command += ["--gpu-workers", str(gpu_workers)]
    elif module == COMMON_MODULE and phase in ("validation", "evaluation"):
        command += ["--workers", str(cpu_workers)]
    elif module == AUDIT_MODULE and phase == "probe":
        command += ["--probe-plan", str(Path(probe_plan).resolve())]
    elif module == AUDIT_MODULE and phase in ("training", "validation", "final"):
        command += ["--probe-root", str(Path(probe).resolve())]
    return command


def process_identity(pid):
    """Read only non-secret proc identity, never full process arguments."""
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_text()
        end = raw.rindex(")")
        fields = raw[end + 2:].split()
        return {"pid": int(pid), "start_ticks": int(fields[19]), "state": fields[0]}
    except (OSError, ValueError, IndexError):
        return None


def same_live_process(identity):
    if not identity:
        return False
    current = process_identity(identity["pid"])
    return bool(current and current["start_ticks"] == identity["start_ticks"] and current["state"] != "Z")


def collect_processes(roots):
    entries = {}
    if not Path("/proc").is_dir():
        return []
    ticks = os.sysconf("SC_CLK_TCK")
    page_size = os.sysconf("SC_PAGE_SIZE")
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "stat").read_text()
            end = text.rindex(")")
            fields = text[end + 2:].split()
            status = {}
            for line in (entry / "status").read_text().splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    if key in ("Threads", "Cpus_allowed_list"):
                        status[key] = value.strip()
            pid = int(entry.name)
            entries[pid] = {"pid": pid, "ppid": int(fields[1]), "state": fields[0],
                "cpu_seconds": (int(fields[11]) + int(fields[12])) / ticks,
                "rss_bytes": int(fields[21]) * page_size, "threads": int(status.get("Threads", 0)),
                "cpu_allowed_list": status.get("Cpus_allowed_list"), "start_ticks": int(fields[19])}
        except (OSError, ValueError, IndexError):
            continue
    wanted = set(int(p) for p in roots if p)
    queue = deque(wanted)
    children = {}
    for row in entries.values():
        children.setdefault(row["ppid"], []).append(row["pid"])
    while queue:
        for child in children.get(queue.popleft(), []):
            if child not in wanted:
                wanted.add(child); queue.append(child)
    return [entries[p] for p in sorted(wanted) if p in entries]


def gpu_snapshot(own_pids=()):
    result = {"devices": [], "own_compute_processes": [], "query_error": None}
    try:
        devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.free",
                                           "--format=csv,noheader,nounits"], text=True, timeout=8)
        for row in csv.reader(devices.splitlines()):
            if len(row) == 6:
                result["devices"].append(dict(zip(("index", "uuid", "name", "utilization_pct", "memory_used_mib", "memory_free_mib"),
                    (value.strip() for value in row))))
        processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
                                             "--format=csv,noheader,nounits"], text=True, timeout=8)
        for row in csv.reader(processes.splitlines()):
            if len(row) == 3 and row[0].strip().isdigit() and int(row[0].strip()) in own_pids:
                result["own_compute_processes"].append({"pid": int(row[0]), "gpu_uuid": row[1].strip(),
                                                        "used_memory_mib": row[2].strip()})
    except (OSError, subprocess.SubprocessError) as error:
        result["query_error"] = type(error).__name__ + ": " + str(error)[:180]
    return result


def resource_sample(roots, previous=None):
    processes = collect_processes(roots)
    monotonic = time.monotonic()
    prior = {(r["pid"], r["start_ticks"]): r for r in (previous or {}).get("processes", [])}
    elapsed = monotonic - (previous or {}).get("monotonic", monotonic)
    for row in processes:
        old = prior.get((row["pid"], row["start_ticks"]))
        row["cpu_pct_one_core"] = (100 * max(0, row["cpu_seconds"] - old["cpu_seconds"]) / elapsed
                                    if old and elapsed > 0 else None)
    memory = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                memory[key + "_bytes"] = int(value.strip().split()[0]) * 1024
    except OSError:
        pass
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {"at_utc": now(), "monotonic": monotonic, "controller_pid": os.getpid(),
        "controller_affinity": affinity, "memory": memory, "processes": processes,
        "research_rss_bytes": sum(p["rss_bytes"] for p in processes),
        "research_cpu_pct_one_core": sum(p["cpu_pct_one_core"] or 0 for p in processes),
        "gpus": gpu_snapshot({p["pid"] for p in processes})}


def training_progress(root):
    result = {"completed_models": 0, "failed_models": 0, "model_environment_steps": {}}
    for group in GROUPS:
        directory = Path(root) / "models" / group
        if not directory.is_dir():
            continue
        for folder in directory.iterdir():
            if not folder.is_dir():
                continue
            result["completed_models"] += int((folder / "complete.json").exists())
            result["failed_models"] += int((folder / "failed.json").exists())
            if (folder / "progress.json").exists():
                try:
                    p = read(folder / "progress.json")
                    value = p.get("counters", {}).get("environment_steps", p.get("environment_steps"))
                    result["model_environment_steps"][group + "/" + folder.name] = value
                except (OSError, ValueError):
                    pass
    return result


def plan_formal_resources(memory_records, devices, host_available_bytes, cpu_workers, cap):
    """Conservative scheduling only; never alter model or optimizer budgets."""
    if len(memory_records) != len(GROUPS) or len(devices) != 2:
        raise ValueError("Require both actual probe models and both GPUs")
    gpu_peaks, rss_peaks = [], []
    for row in memory_records:
        reserved = float(row["peak_cuda_reserved_bytes"]) / 1024 ** 2
        process_memory = float(row.get("current_process_gpu_memory_mib") or 0)
        rss = int(row["peak_rss_bytes"])
        if reserved <= 0 or rss <= 0:
            raise ValueError("Actual probe GPU and host-memory peaks are required")
        gpu_peaks.append(max(reserved, process_memory))
        rss_peaks.append(rss)
    estimated_worker_mib = max(gpu_peaks) + 384
    gpu_limit = min(int(max(0, float(row["memory_free_mib"]) - 2048) // estimated_worker_mib) for row in devices)
    host_reserve = max(4 * 1024 ** 3, int(host_available_bytes * .05))
    host_limit = max(0, int((host_available_bytes - host_reserve) // max(rss_peaks))) // 2
    cpu_limit = max(0, (cpu_workers - 3) // 2)
    selected = min(cap, gpu_limit, host_limit, cpu_limit)
    if selected < 1:
        raise RuntimeError("Insufficient free resources for one safe learner per GPU; preserve the probe and wait")
    return {"selected_workers_per_device": selected, "gpu_workers_upper_bound": cap,
        "estimated_worker_gpu_mib": estimated_worker_mib, "context_margin_mib": 384,
        "reserved_free_memory_per_device_mib": 2048, "maximum_probe_rss_bytes": max(rss_peaks),
        "host_available_bytes": host_available_bytes, "host_reserve_bytes": host_reserve,
        "limits_per_device": {"gpu_memory": gpu_limit, "host_memory": host_limit, "cpu_threads": cpu_limit},
        "learning_recipe_changed": False, "environment_steps_changed": False}


def validate_worker_task(task, expected_sha, path):
    if sha(path) != expected_sha:
        raise ValueError("The immutable phase task changed before execution")
    command = task["command"]
    if (len(command) < 6 or command[0] != sys.executable or command[1] != "-m"
            or command[2] not in (COMMON_MODULE, AUDIT_MODULE)
            or command[3] not in ("prepare", "reuse", "fit", "validation", "evaluation", "probe", "training", "final")):
        raise ValueError("Only the two declared research modules and phases are executable")
    source = Path(task["cwd"]).resolve()
    if sha(safe_child(source, SOURCE_RELATIVE)) != task["controller_source_sha256"]:
        raise ValueError("Phase worker is not in the frozen source tree")
    if sha(__file__) != task["controller_source_sha256"]:
        raise ValueError("Loaded phase wrapper source differs")


def phase_worker(task_path, task_sha256):
    """The wrapper survives a controller disconnect and records real CLI exit."""
    task_path = Path(task_path).resolve(); task = read(task_path)
    validate_worker_task(task, task_sha256, task_path)
    output = task_path.parent
    start = {"at_utc": now(), "pid": os.getpid(), "identity": process_identity(os.getpid()),
             "task_sha256": task_sha256, "source_sha256": sha(__file__), "command": task["command"],
             "cwd": task["cwd"], "actual_child": None}
    write(output / "worker_start.json", start, exclusive=True)
    environment = {**os.environ, "PYTHONPATH": task["cwd"], "OMP_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    began = time.monotonic()
    error = None
    code = None
    try:
        with (output / "command.log").open("x", encoding="utf-8") as stream:
            child = subprocess.Popen(task["command"], cwd=task["cwd"], env=environment,
                                     stdout=stream, stderr=subprocess.STDOUT)
            start["actual_child"] = process_identity(child.pid)
            start["actual_child_pid"] = child.pid
            write(output / "worker_active.json", start, exclusive=True)
            code = child.wait()
    except BaseException as exc:
        error = {"type": type(exc).__name__, "detail": str(exc)[:1000]}
    unchanged = sha(__file__) == start["source_sha256"]
    result = {"at_utc": now(), "started_at_utc": start["at_utc"], "pid": os.getpid(),
        "task_sha256": task_sha256, "source_sha256": start["source_sha256"],
        "source_unchanged": unchanged, "return_code": code, "elapsed_seconds": time.monotonic() - began,
        "passed": code == 0 and unchanged and error is None, "error": error,
        "log_sha256": sha(output / "command.log") if (output / "command.log").exists() else None}
    write(output / "worker_exit.json", result, exclusive=True)
    return 0 if result["passed"] else 1


class MonitorLimitReached(RuntimeError):
    pass


class Pipeline:
    def __init__(self, root, parent, dataset, probe_plan, source_directory, *, python=sys.executable,
                 gpu_workers=8, cpu_workers=77, monitor_seconds=30, hard_timeout_hours=72, resume=False):
        self.root, self.parent = Path(root).resolve(), Path(parent).resolve()
        self.dataset, self.probe_plan = Path(dataset).resolve(), Path(probe_plan).resolve()
        self.bootstrap_source = Path(source_directory).resolve()
        self.probe = self.root / "probe/unique1024"
        self.directory = self.root / "pipeline"
        self.python, self.gpu_workers, self.cpu_workers = str(python), gpu_workers, cpu_workers
        self.monitor_seconds, self.hard_timeout_hours = monitor_seconds, hard_timeout_hours
        self.previous_sample = None
        self.original_source_sha256 = sha(__file__)
        if not 1 <= gpu_workers <= 32 or not 1 <= cpu_workers <= 77 or monitor_seconds <= 0 or hard_timeout_hours <= 0:
            raise ValueError("Positive bounded resource and monitoring parameters required")
        if self.root == self.parent or self.root.is_relative_to(self.parent):
            raise ValueError("The parent study is immutable")
        if not self.probe_plan.is_file() or not self.dataset.is_file():
            raise ValueError("Explicit frozen probe plan and original market data are required")
        if sha(safe_child(self.bootstrap_source, SOURCE_RELATIVE)) != self.original_source_sha256:
            raise ValueError("Bootstrap source tree differs from the loaded pipeline")
        identity = {"schema": "eth-new-rl-continuous-pipeline-v1", "root": str(self.root), "parent": str(self.parent),
            "dataset": str(self.dataset), "probe_plan": str(self.probe_plan), "probe_plan_sha256": sha(self.probe_plan),
            "bootstrap_source_directory": str(self.bootstrap_source), "controller_source_sha256": self.original_source_sha256,
            "python": self.python, "gpu_workers_per_device_upper_bound": gpu_workers, "cpu_pool_limit": cpu_workers,
            "formal_worker_rule": "actual two-model probe peaks plus384MiB per worker; leave2GiB/card and host reserve; bound by CLI cap/77CPU",
            "threads_per_worker": 1, "monitor_seconds": monitor_seconds, "hard_timeout_hours": hard_timeout_hours,
            "timeout_policy": "Stop automatic continuation and mark anomaly; leave active learning process and all state intact",
            "phases": [stage[0] for stage in STAGES], "no_automatic_retraining_or_phase_retry": True,
            "private_requests": 0, "real_orders": 0, "production_changes": False}
        self.directory.mkdir(parents=True, exist_ok=True)
        plan_path = self.directory / "plan.json"
        if plan_path.exists():
            if not resume:
                raise FileExistsError("Existing pipeline requires explicit --resume; do not launch a second controller")
            stored = read(plan_path)
            if {k: v for k, v in stored.items() if k != "created_at_utc"} != identity:
                raise ValueError("Pipeline configuration/source changed; preserve the existing run")
            if sha(plan_path) != read(self.directory / "plan_receipt.json")["sha256"]:
                raise ValueError("Frozen pipeline plan differs from its receipt")
            self.plan = stored
        else:
            if resume:
                raise FileNotFoundError("No pipeline plan exists to resume")
            self.plan = {**identity, "created_at_utc": now()}
            write(plan_path, self.plan, exclusive=True)
            write(self.directory / "plan_receipt.json", {"at_utc": now(), "sha256": sha(plan_path)}, exclusive=True)
        self.plan_sha256 = sha(plan_path)
        self.limit_at = datetime.fromisoformat(self.plan["created_at_utc"]).timestamp() + hard_timeout_hours * 3600
        self._lock = None

    def lock(self):
        if os.name != "posix":
            raise RuntimeError("Run the actual pipeline on the authorized Linux V100 host")
        import fcntl
        self._lock = (self.directory / "controller.lock").open("a+")
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._lock.close()
            raise RuntimeError("Another live controller owns this research queue") from exc

    def source_for(self, stage):
        name, scope, _, _, _ = stage
        if stage[3] == "prepare":
            # Both prepares copy the same reviewed implementation. Keep this
            # command identity stable after a protocol appears during resume.
            return self.bootstrap_source
        target = self.probe if scope == "probe" else self.root
        if (target / "protocol.json").exists():
            return Path(verify_protocol(target)["source_directory"])
        return self.bootstrap_source

    def state(self, **values):
        write(self.directory / "state.json", {"at_utc": now(), "controller_pid": os.getpid(),
            "plan_sha256": self.plan_sha256, "source_sha256": self.original_source_sha256,
            "elapsed_seconds_since_first_launch": max(0, time.time() - datetime.fromisoformat(self.plan["created_at_utc"]).timestamp()),
            **values})

    def sample(self, stage, active=None):
        roots = [os.getpid()]
        if active:
            roots += [active.get("pid"), active.get("actual_child_pid")]
        value = resource_sample(roots, self.previous_sample)
        value["phase"] = stage[0]
        target = self.probe if stage[1] == "probe" else self.root
        value["progress"] = training_progress(target)
        with (self.directory / "resource_samples.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")
        self.previous_sample = value
        self.state(status="RUNNING", phase=stage[0], phase_scope=stage[1], active_process=active,
                   progress=value["progress"], latest_resources=value)

    def check_limit(self, stage, active=None):
        if time.time() <= self.limit_at:
            return
        anomaly = {"at_utc": now(), "type": "MONITOR72H_LIMIT_REACHED", "phase": stage[0],
            "hard_timeout_hours": self.hard_timeout_hours, "active_process": active,
            "learning_process_killed": False, "state_discarded": False,
            "automatic_next_phase_started": False, "plan_sha256": self.plan_sha256}
        path = self.directory / "timeout_anomaly.json"
        if not path.exists():
            write(path, anomaly, exclusive=True)
        self.state(status="MONITOR_LIMIT_REACHED_ACTIVE_PHASE_PRESERVED", phase=stage[0], anomaly=anomaly)
        raise MonitorLimitReached("Monitoring wall-time limit reached; active phase and training state preserved")

    def dependencies(self, index):
        if not index:
            return {"pipeline_plan": self.plan_sha256}
        previous = self.directory / "phases" / STAGES[index - 1][0] / "phase_receipt.json"
        receipt = read(previous)
        if receipt.get("passed") is not True:
            raise ValueError("A previous phase has not passed")
        return {"previous_phase": STAGES[index - 1][0], "previous_receipt_sha256": sha(previous),
                "pipeline_plan": self.plan_sha256}

    def workers_for(self, stage):
        if stage[1] == "probe":
            return self.gpu_workers
        path, receipt_path = self.directory / "resource_plan.json", self.directory / "resource_plan_receipt.json"
        probe_audit = self.probe / "independent_probe_audit.json"
        if path.exists():
            plan, receipt = read(path), read(receipt_path)
            if (sha(path) != receipt["sha256"] or plan["pipeline_plan_sha256"] != self.plan_sha256
                    or plan["probe_audit_sha256"] != sha(probe_audit)
                    or plan["probe_protocol_sha256"] != sha(self.probe / "protocol.json")):
                raise ValueError("Formal resource plan changed or its actual probe evidence is stale")
            for group, row in plan["probe_execution"].items():
                if sha(self.probe / "models" / group / "seed0/execution.json") != row["sha256"]:
                    raise ValueError("Actual probe memory evidence changed")
            return plan["selected_workers_per_device"]
        if stage[0] != "formal_prepare":
            raise ValueError("Formal training cannot skip its probe-based resource plan")
        audit = read(probe_audit)
        if audit.get("passed") is not True or audit["protocol_sha256"] != sha(self.probe / "protocol.json"):
            raise ValueError("Resource planning requires the successful independent probe audit")
        records = {}
        for group in GROUPS:
            source = self.probe / "models" / group / "seed0/execution.json"
            record = read(source)
            records[group] = {"sha256": sha(source),
                "peak_cuda_reserved_bytes": record["peak_cuda_reserved_bytes"],
                "current_process_gpu_memory_mib": record.get("current_process_gpu_memory_mib"),
                "peak_rss_bytes": record["peak_rss_bytes"]}
        sample = resource_sample([os.getpid()])
        plan = plan_formal_resources(list(records.values()), sample["gpus"]["devices"],
            sample["memory"]["MemAvailable_bytes"], self.cpu_workers, self.gpu_workers)
        plan.update(at_utc=now(), pipeline_plan_sha256=self.plan_sha256,
                    probe_protocol_sha256=sha(self.probe / "protocol.json"), probe_audit_sha256=sha(probe_audit),
                    probe_execution=records, actual_resource_sample=sample)
        write(path, plan, exclusive=True)
        write(receipt_path, {"at_utc": now(), "sha256": sha(path)}, exclusive=True)
        return plan["selected_workers_per_device"]

    def completed_phase(self, stage, index, folder):
        receipt = read(folder / "phase_receipt.json")
        dependency = self.dependencies(index)
        if (receipt.get("passed") is not True or receipt["plan_sha256"] != self.plan_sha256
                or receipt["dependency"] != dependency or receipt["phase"] != stage[0]
                or receipt["controller_source_sha256"] != self.original_source_sha256):
            raise ValueError("Completed phase receipt/source/dependencies changed")
        if sha(folder / "task.json") != receipt["task_sha256"] or sha(folder / "worker_exit.json") != receipt["worker_exit_sha256"]:
            raise ValueError("Completed phase process evidence changed")
        task = read(folder / "task.json")
        expected = command_for(stage, python=self.python, root=self.root, probe=self.probe, parent=self.parent,
            dataset=self.dataset, probe_plan=self.probe_plan, gpu_workers=self.workers_for(stage), cpu_workers=self.cpu_workers)
        if task["command"] != expected or not read(folder / "worker_exit.json")["passed"]:
            raise ValueError("Completed phase command or real exit evidence changed")
        target = self.probe if stage[1] == "probe" else self.root
        verification = verify_outputs(stage, target)
        if receipt["verification"] != verification:
            raise ValueError("Completed phase artifacts changed after their receipt")
        return receipt

    def run_phase(self, stage, index):
        folder = self.directory / "phases" / stage[0]
        if (folder / "phase_receipt.json").exists():
            return self.completed_phase(stage, index, folder)
        dependency = self.dependencies(index)
        source = self.source_for(stage).resolve()
        if sha(safe_child(source, SOURCE_RELATIVE)) != self.original_source_sha256:
            raise ValueError("Phase source differs from the loaded immutable controller")
        folder.mkdir(parents=True, exist_ok=True)
        command = command_for(stage, python=self.python, root=self.root, probe=self.probe, parent=self.parent,
            dataset=self.dataset, probe_plan=self.probe_plan, gpu_workers=self.workers_for(stage), cpu_workers=self.cpu_workers)
        task = {"phase": stage[0], "command": command, "cwd": str(source), "dependency": dependency,
                "controller_source_sha256": self.original_source_sha256, "plan_sha256": self.plan_sha256}
        task_path = folder / "task.json"
        if task_path.exists():
            if read(task_path) != task:
                raise ValueError("Existing phase task changed; no retry is admitted")
        else:
            # A stray protocol with no process/task evidence is not a completed prepare.
            target = self.probe if stage[1] == "probe" else self.root
            if stage[3] == "prepare" and (target / "protocol.json").exists():
                raise ValueError("Existing prepare output has no matching pipeline task/exit evidence")
            write(task_path, task, exclusive=True)
        task_hash = sha(task_path)
        child = None
        exit_path = folder / "worker_exit.json"
        start_path = folder / "worker_start.json"
        if not exit_path.exists():
            if start_path.exists():
                active = read(folder / "worker_active.json") if (folder / "worker_active.json").exists() else read(start_path)
                if not same_live_process(active.get("identity")):
                    raise RuntimeError("Phase worker disappeared without exit evidence; do not rerun or infer success")
            elif (folder / "controller_launch.json").exists():
                active = read(folder / "controller_launch.json")
                if not same_live_process(active.get("identity")):
                    raise RuntimeError("Launched phase has no live worker or exit evidence; do not relaunch")
            else:
                self.check_limit(stage)
                with (folder / "wrapper.log").open("x", encoding="utf-8") as log:
                    child = subprocess.Popen([self.python, str(source / SOURCE_RELATIVE), "phase-worker",
                        "--task", str(task_path), "--task-sha256", task_hash], cwd=source,
                        env={**os.environ, "PYTHONPATH": str(source)}, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True)
                # Store a durable launched PID before waiting for the independent wrapper start.
                write(folder / "controller_launch.json", {"at_utc": now(), "pid": child.pid,
                    "identity": process_identity(child.pid), "task_sha256": task_hash}, exclusive=True)
            next_sample = 0.0
            while not exit_path.exists():
                active = (read(folder / "worker_active.json") if (folder / "worker_active.json").exists()
                          else read(start_path) if start_path.exists()
                          else read(folder / "controller_launch.json"))
                if time.monotonic() >= next_sample:
                    self.sample(stage, active)
                    next_sample = time.monotonic() + self.monitor_seconds
                self.check_limit(stage, active)
                if child is not None and child.poll() is not None and not exit_path.exists():
                    raise RuntimeError("Phase wrapper exited without its durable result; preserve all state")
                if child is None and start_path.exists() and not same_live_process(active.get("identity")) and not exit_path.exists():
                    raise RuntimeError("Attached phase vanished without durable exit evidence")
                time.sleep(min(1.0, max(0.05, next_sample - time.monotonic())))
            if child is not None:
                child.wait()
        result = read(exit_path)
        if result.get("passed") is not True or result["task_sha256"] != task_hash or result["source_sha256"] != self.original_source_sha256:
            self.state(status="FAILED", phase=stage[0], exit_evidence=result,
                       next_phase_started=False, automatic_retry=False)
            raise RuntimeError("Phase did not pass; preserve source, log and completed training, and stop continuation")
        target = self.probe if stage[1] == "probe" else self.root
        verification = verify_outputs(stage, target)
        receipt = {"passed": True, "at_utc": now(), "phase": stage[0], "scope": stage[1],
            "plan_sha256": self.plan_sha256, "controller_source_sha256": self.original_source_sha256,
            "task_sha256": task_hash, "worker_exit_sha256": sha(exit_path), "dependency": dependency,
            "verification": verification, "automatic_retry": False}
        write(folder / "phase_receipt.json", receipt, exclusive=True)
        self.sample(stage)
        return receipt

    def run(self):
        self.lock()
        receipts = []
        try:
            if hasattr(os, "sched_getaffinity"):
                available = sorted(os.sched_getaffinity(0))
                os.sched_setaffinity(0, set(available[:self.cpu_workers]))
            resources = resource_sample([os.getpid()])
            if len(resources["gpus"]["devices"]) != 2 or any("V100" not in row["name"] for row in resources["gpus"]["devices"]):
                raise RuntimeError("The pipeline requires the two verified V100 GPUs; no unrelated device substitution")
            preflight = self.directory / "resource_preflight.json"
            if not preflight.exists():
                write(preflight, {"at_utc": now(), "resources": resources, "no_unrelated_process_stopped": True}, exclusive=True)
            copy_probe_inputs(self.root, self.probe)
            for index, stage in enumerate(STAGES):
                receipts.append(self.run_phase(stage, index))
        except MonitorLimitReached:
            raise
        except BaseException as error:
            self.state(status="FAILED", phase=STAGES[len(receipts)][0],
                error_type=type(error).__name__, detail=str(error)[:1600],
                automatic_retry=False, next_phase_started=False, learning_process_killed=False)
            raise
        completion = {"passed": True, "at_utc": now(), "phases": len(receipts),
            "plan_sha256": self.plan_sha256, "controller_source_sha256": self.original_source_sha256,
            "phase_receipts_sha256": {stage[0]: sha(self.directory / "phases" / stage[0] / "phase_receipt.json") for stage in STAGES},
            "probe_protocol_sha256": sha(self.probe / "protocol.json"),
            "formal_protocol_sha256": sha(self.root / "protocol.json"),
            "final_audit_sha256": sha(self.root / "independent_final_audit.json"),
            "resource_plan_sha256": sha(self.directory / "resource_plan.json"),
            "formal_workers_per_device": read(self.directory / "resource_plan.json")["selected_workers_per_device"],
            "new_models": 60, "reused_models": 30, "formal_accounts": 360,
            "private_requests": 0, "real_orders": 0, "production_changes": False}
        path = self.directory / "complete.json"
        if path.exists():
            old = read(path)
            if old["phase_receipts_sha256"] != completion["phase_receipts_sha256"]:
                raise ValueError("Prior pipeline completion evidence changed")
            completion = old
        else:
            write(path, completion, exclusive=True)
        self.state(status="COMPLETE", completion=completion, phase=None)
        return completion


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "phase-worker":
        parser = argparse.ArgumentParser(description="Immutable research phase wrapper")
        parser.add_argument("phase-worker")
        parser.add_argument("--task", type=Path, required=True)
        parser.add_argument("--task-sha256", required=True)
        args = parser.parse_args()
        return phase_worker(args.task, args.task_sha256)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--probe-plan", type=Path)
    parser.add_argument("--source-directory", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--gpu-workers", type=int, default=8)
    parser.add_argument("--workers", type=int, default=77)
    parser.add_argument("--monitor-seconds", type=float, default=30)
    parser.add_argument("--hard-timeout-hours", type=float, default=72)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    parent = read(args.parent / "protocol.json")
    dataset = args.dataset or Path(parent["dataset"]["path"])
    try:
        result = Pipeline(args.root, args.parent, dataset, args.probe_plan or args.root / "probe_plan.json",
            args.source_directory, gpu_workers=args.gpu_workers, cpu_workers=args.workers,
            monitor_seconds=args.monitor_seconds, hard_timeout_hours=args.hard_timeout_hours, resume=args.resume).run()
    except MonitorLimitReached as error:
        print(json.dumps({"status": "MONITOR_LIMIT_REACHED", "error": str(error), "active_learning_state_preserved": True}))
        return 2
    except Exception as error:
        print(json.dumps({"status": "FAILED", "error_type": type(error).__name__, "error": str(error)[:1200], "automatic_retry": False}))
        traceback.print_exc()
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
