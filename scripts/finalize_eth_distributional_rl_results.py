"""One-batch, durable delivery queue for the authorized DSAC-T/REDQ study.

This is not a scheduler. It never fits a model, kills a research process,
contacts an exchange or publishes/sends a report. Remote and local mutations
have fixed request identities and durable receipts; uncertain jobs are queried
before any continuation and are never automatically submitted a second time.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid


STUDY = "eth_dsact_redq_30seeds_20261113"
LOCAL_ROOT = Path("H:/PycharmProjects/hummingbot/results/backtests") / STUDY
REMOTE_ROOT = "/home/sunny/research/" + STUDY
REMOTE_DELIVERY = REMOTE_ROOT + "_delivery"
HOST = "v100-192-168-8-120"
REMOTE_PYTHON = "/home/sunny/research-envs/btceth-rl-20261029/bin/python"
LOCAL_PYTHON = "C:/Users/sunny/anaconda3/envs/hummingbot/python.exe"
SELF_NAME = "finalize_eth_distributional_rl_results.py"
REPORT_FILES = ("sac_runtime/distributional_rl_report.py", "sac_runtime/distributional_rl_report.jsx",
                "sac_runtime/distributional_rl_report.css")


class EvidenceError(RuntimeError):
    pass


class UnknownJob(EvidenceError):
    pass


def require(condition, detail):
    if not condition:
        raise EvidenceError(detail)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def value_sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read(path):
    def bad(value):
        raise EvidenceError("Nonfinite JSON evidence: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=bad)


def write(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    else:
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)


def safe(root, relative):
    root = Path(root).resolve()
    relative = Path(relative)
    require(not relative.is_absolute() and ".." not in relative.parts, "Only contained relative evidence paths are allowed")
    result = (root / relative).resolve()
    require(result.is_relative_to(root), "Evidence path left this study")
    return result


def run_id(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{32}", value) is not None, "Invalid fixed run_id")
    return value


def process_identity(pid):
    """PID plus creation identity; never enumerate command lines/environment."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            handle = kernel.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return None
            try:
                start, end, cpu_kernel, cpu_user = (wintypes.FILETIME() for _ in range(4))
                code = wintypes.DWORD()
                kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
                kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
                if not kernel.GetProcessTimes(handle, *map(ctypes.byref, (start, end, cpu_kernel, cpu_user))):
                    return None
                if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:
                    return None
                return {"pid": int(pid), "creation": (start.dwHighDateTime << 32) | start.dwLowDateTime}
            finally:
                kernel.CloseHandle.argtypes = [wintypes.HANDLE]
                kernel.CloseHandle(handle)
        raw = Path(f"/proc/{int(pid)}/stat").read_text()
        fields = raw[raw.rindex(")") + 2:].split()
        if fields[0] == "Z":
            return None
        return {"pid": int(pid), "creation": int(fields[19])}
    except (OSError, ValueError, IndexError):
        return None


def alive(identity):
    return isinstance(identity, dict) and process_identity(identity.get("pid", 0)) == identity


def hidden_process(command, *, cwd, stdout, env=None):
    options = ({"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
               if os.name == "nt" else {"start_new_session": True})
    return subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                            stdout=stdout, stderr=subprocess.STDOUT, **options)


def remote_paths(identifier, output):
    identifier = run_id(identifier)
    root = Path(REMOTE_ROOT).resolve()
    expected = Path(REMOTE_DELIVERY).resolve() / ("final-" + identifier + ".tar.gz")
    require(Path(output).resolve() == expected, "Archive path is outside the one authorized delivery file")
    return root, safe(root, "finalization_export/" + identifier), expected


def remote_gate(root):
    """Only completion/identity fields are returned; no performance aggregation."""
    state_path = root / "pipeline/state.json"
    state = read(state_path) if state_path.exists() else {}
    status = state.get("status", "WAITING_PIPELINE_STATE")
    if status != "COMPLETE":
        return {"ready": False, "status": status, "at_utc": state.get("at_utc")}
    completion, audit = read(root / "pipeline/complete.json"), read(root / "independent_final_audit.json")
    protocol_sha, final_sha = sha(root / "protocol.json"), sha(root / "independent_final_audit.json")
    require(completion.get("passed") is True and audit.get("passed") is True
            and audit.get("phase") == "final" and audit.get("independent_implementation") is True,
            "Pipeline completion does not have an independent final PASS")
    require((completion.get("new_models"), completion.get("reused_models"), completion.get("formal_accounts")) == (60, 30, 360),
            "Completed model/account population differs")
    require(completion["formal_protocol_sha256"] == protocol_sha and audit["protocol_sha256"] == protocol_sha
            and completion["final_audit_sha256"] == final_sha, "Final identity/completion binding changed")
    require(all(completion.get(key) == expected for key, expected in
                {"private_requests": 0, "real_orders": 0, "production_changes": False}.items()), "Research-only boundary changed")
    return {"ready": True, "status": "COMPLETE", "protocol_sha256": protocol_sha,
            "model_set_sha256": audit["model_set_sha256"], "final_audit_sha256": final_sha,
            "pipeline_complete_sha256": sha(root / "pipeline/complete.json")}


def verify_export(receipt, root, output, gate):
    require(isinstance(receipt, dict) and receipt.get("verified") is True, "Export is not verified")
    export_population(receipt)
    require(Path(receipt["archive"]).resolve() == output and output.is_file(), "Export receipt names another archive")
    require(receipt["archive_bytes"] == output.stat().st_size and receipt["archive_sha256"] == sha(output), "Export archive identity changed")
    for key in ("protocol_sha256", "model_set_sha256"):
        require(receipt[key] == gate[key], "Export gate identity differs: " + key)
    require(receipt["final_audit_sha256"] == gate["final_audit_sha256"], "Export final audit differs")
    return receipt


def export_population(receipt):
    require(receipt.get("schema") == "eth-distributional-rl-full-export-receipt-v1", "Wrong export receipt schema")
    for key, expected in {"groups": ["sac", "dsact", "redq"], "seeds_per_group": 30, "models": 90,
            "new_models": 60, "reused_models": 30, "accounts_per_window": 180, "formal_accounts": 360}.items():
        require(receipt.get(key) == expected, "Export population differs: " + key)


def remote_probe(identifier, output):
    root, job, output = remote_paths(identifier, output)
    gate = remote_gate(root)
    result = {"gate": gate, "job": "NOT_DISPATCHED", "run_id": identifier,
              "receipt_path": str(output) + ".receipt.json"}
    receipt_path = Path(result["receipt_path"])
    if receipt_path.exists():
        require(gate["ready"], "A published export has no current final PASS")
        receipt = verify_export(read(receipt_path), root, output, gate)
        if not (job / "request.json").exists():
            result["job"] = "UNKNOWN"
            return result
        request = read(job / "request.json")
        require(request["run_id"] == identifier and request["output"] == str(output)
                and request["gate"] == gate and request["finalizer_sha256"] == sha(__file__),
                "Export receipt has a different durable request")
        require(sha(root / "full_capture_helpers/export_full_results.py") == request["exporter_sha256"]
                and sha(job / "worker_source.py") == request["finalizer_sha256"], "Export source changed after dispatch")
        exit_path = job / "worker_exit.json"
        if exit_path.exists():
            exit_record = read(exit_path)
            if exit_record.get("passed") is not True:
                result.update(job="FAILED", exit=exit_record)
                return result
            require(exit_record["request_sha256"] == sha(job / "request.json")
                    and exit_record["receipt_sha256"] == sha(receipt_path), "Export worker receipt binding changed")
            result.update(job="COMPLETE", receipt=receipt, receipt_sha256=sha(receipt_path))
        else:
            record_path = next((job / name for name in ("worker_start.json", "worker_launch.json") if (job / name).exists()), None)
            result["job"] = "RUNNING" if record_path and alive(read(record_path).get("identity")) else "UNKNOWN"
        return result
    if (job / "worker_exit.json").exists():
        result.update(job="FAILED", exit=read(job / "worker_exit.json"))
    elif (job / "dispatch_intent.json").exists():
        record_path = next((job / name for name in ("worker_start.json", "worker_launch.json") if (job / name).exists()), None)
        record = read(record_path) if record_path else {}
        result["job"] = "RUNNING" if alive(record.get("identity")) else "UNKNOWN"
    elif output.exists() or (job / "request.json").exists():
        result["job"] = "UNKNOWN"
    return result


def remote_dispatch(request):
    root, job, output = remote_paths(request["run_id"], request["output"])
    require(request["schema"] == "eth-distributional-export-request-v1", "Wrong export request")
    require(request["finalizer_sha256"] == sha(__file__), "Remote finalizer source differs")
    require(remote_gate(root) == request["gate"] and request["gate"]["ready"], "Remote final PASS changed before export")
    helper = root / "full_capture_helpers/export_full_results.py"
    require(sha(helper) == request["exporter_sha256"], "Remote exporter differs from the reviewed source")
    observed = remote_probe(request["run_id"], str(output))
    if observed["job"] != "NOT_DISPATCHED":
        return observed
    job.mkdir(parents=True, exist_ok=True)
    # Request and dispatch intent are separate evidence. A crash in either gap
    # is UNKNOWN and never causes a second export submission.
    write(job / "request.json", request, exclusive=True)
    source = job / "worker_source.py"
    with source.open("xb") as stream:
        stream.write(Path(__file__).read_bytes())
    write(job / "dispatch_intent.json", {"at_utc": now(), "request_sha256": sha(job / "request.json")}, exclusive=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (job / "worker.log").open("xb") as log:
        child = hidden_process([sys.executable, str(source), "remote-worker", "--request", str(job / "request.json")], cwd=root, stdout=log)
    write(job / "worker_launch.json", {"at_utc": now(), "identity": process_identity(child.pid)}, exclusive=True)
    return remote_probe(request["run_id"], str(output))


def remote_worker(request_path):
    request = read(request_path)
    root, job, output = remote_paths(request["run_id"], request["output"])
    require(Path(request_path).resolve() == job / "request.json", "Worker request path differs")
    require(sha(__file__) == request["finalizer_sha256"], "Durable export worker source changed")
    write(job / "worker_start.json", {"at_utc": now(), "identity": process_identity(os.getpid()),
          "request_sha256": sha(request_path)}, exclusive=True)
    result = {"passed": False, "at_utc": now(), "request_sha256": sha(request_path)}
    try:
        require(remote_gate(root) == request["gate"], "Final gate changed before export execution")
        helper = root / "full_capture_helpers/export_full_results.py"
        require(sha(helper) == request["exporter_sha256"], "Export source changed")
        with (job / "export.log").open("xb") as log:
            child = subprocess.Popen([sys.executable, str(helper), "export", "--root", str(root), "--output", str(output)],
                                     cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write(job / "export_child.json", {"identity": process_identity(child.pid)}, exclusive=True)
            result["return_code"] = child.wait()
        require(result["return_code"] == 0 and sha(helper) == request["exporter_sha256"], "Exporter failed or changed")
        receipt_path = Path(str(output) + ".receipt.json")
        verify_export(read(receipt_path), root, output, request["gate"])
        result.update(passed=True, receipt_sha256=sha(receipt_path))
    except Exception as error:
        result.update(error_type=type(error).__name__, detail=str(error)[:1000])
    result["completed_at_utc"] = now()
    write(job / "worker_exit.json", result, exclusive=True)
    return 0 if result["passed"] else 1


class SSH:
    def rpc(self, action, identifier, output, request=None):
        helper = REMOTE_ROOT + "/full_capture_helpers/" + SELF_NAME
        command = [REMOTE_PYTHON, helper, action, "--run-id", identifier, "--output", output,
                   "--source-sha256", sha(__file__)]
        if request is not None:
            command += ["--request-base64", base64.b64encode(canonical(request).encode()).decode()]
        result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST, shlex.join(command)],
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        if result.returncode == 255:
            raise ConnectionError("SSH evidence connection unavailable: " + result.stderr[-800:])
        require(result.returncode == 0, "Remote evidence command failed: " + result.stderr[-1000:])
        return json.loads(result.stdout)

    def probe(self, identifier, output):
        return self.rpc("remote-probe", identifier, output)

    def dispatch(self, request):
        return self.rpc("remote-dispatch", request["run_id"], request["output"], request)

    def download(self, remote, local):
        subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST + ":" + remote, str(local)],
                       stdin=subprocess.DEVNULL, check=True, timeout=3600)


class SingleWriter:
    def __init__(self, path):
        self.path, self.stream = Path(path), None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            self.stream.write(b"0"); self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.stream.close()
            raise EvidenceError("Another finalization queue holds this batch lock") from error
        return self

    def __exit__(self, *ignored):
        if os.name == "nt":
            import msvcrt
            self.stream.seek(0); msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()


class Finalizer:
    def __init__(self, root=LOCAL_ROOT, *, python=LOCAL_PYTHON, poll_seconds=30, timeout_hours=72,
                 resume=False, transport=None, epoch=time.time, sleep=time.sleep):
        self.root = Path(root).resolve()
        self.repo = self.root.parents[2]
        self.directory = safe(self.root, "finalization")
        self.transport, self.epoch, self.sleep = transport or SSH(), epoch, sleep
        require(0 < poll_seconds <= 60 and 0 < timeout_hours <= 72, "Bounded polling/deadline required")
        self.directory.mkdir(parents=True, exist_ok=True)
        sources = [Path(__file__).resolve(), self.root / "full_capture_helpers/export_full_results.py",
                   self.root / "full_capture_helpers/import_results.py", *(self.repo / name for name in REPORT_FILES)]
        source_hashes = {str(path): sha(path) for path in sources}
        identity = {"schema": "eth-distributional-one-batch-finalization-v1", "root": str(self.root), "repo": str(self.repo),
                    "python": str(python), "host": HOST, "remote_root": REMOTE_ROOT, "remote_delivery": REMOTE_DELIVERY,
                    "remote_python": REMOTE_PYTHON, "poll_seconds": poll_seconds, "timeout_hours": timeout_hours,
                    "sources_sha256": source_hashes, "finalizer_source_sha256": sha(__file__), "private_requests": 0, "real_orders": 0,
                    "production_changes": False, "training_process_control": False}
        plan_path = self.directory / "plan.json"
        if plan_path.exists():
            require(resume, "Existing finalization requires --resume; do not launch a duplicate queue")
            plan = read(plan_path)
            require({k: v for k, v in plan.items() if k not in ("run_id", "created_at_utc", "created_epoch")} == identity,
                    "Finalization configuration/source changed; preserve the existing batch")
            require(read(self.directory / "plan_receipt.json")["sha256"] == sha(plan_path), "Plan receipt changed")
        else:
            require(not resume, "No previous batch exists to resume")
            plan = {**identity, "run_id": uuid.uuid4().hex, "created_at_utc": now(), "created_epoch": epoch()}
            write(plan_path, plan, exclusive=True)
            write(self.directory / "plan_receipt.json", {"sha256": sha(plan_path)}, exclusive=True)
        run_id(plan["run_id"])
        self.plan, self.plan_sha = plan, sha(plan_path)
        self.output = REMOTE_DELIVERY + "/final-" + plan["run_id"] + ".tar.gz"
        self.deadline = plan["created_epoch"] + timeout_hours * 3600

    def state(self, status, **extra):
        row = {"status": status, "at_utc": now(), "run_id": self.plan["run_id"], "plan_sha256": self.plan_sha,
               "training_process_killed": False, "automatic_retraining": False, "real_orders": 0, **extra}
        previous = read(self.directory / "state.json") if (self.directory / "state.json").exists() else {}
        write(self.directory / "state.json", row)
        if previous.get("status") != status:
            with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(canonical(row) + "\n")
        return row

    def verify_sources(self):
        require(sha(self.directory / "plan.json") == self.plan_sha, "Frozen delivery plan changed")
        for path, expected in self.plan["sources_sha256"].items():
            require(sha(path) == expected, "Delivery/report/helper source changed: " + path)

    def request(self, gate):
        path = self.directory / "remote_request.json"
        result = {"schema": "eth-distributional-export-request-v1", "run_id": self.plan["run_id"], "output": self.output,
                  "gate": gate, "finalizer_sha256": sha(__file__),
                  "exporter_sha256": sha(self.root / "full_capture_helpers/export_full_results.py")}
        if path.exists():
            require(read(path) == result, "Final completion/export request changed")
        else:
            write(path, result, exclusive=True)
        return result

    def accept_remote(self, observed):
        receipt, gate = observed["receipt"], observed["gate"]
        require(gate.get("ready") is True and observed["job"] == "COMPLETE", "No verified remote export")
        export_population(receipt)
        require(receipt.get("verified") is True and receipt["archive"] == self.output,
                "Remote receipt left the authorized delivery file")
        require(observed["receipt_path"] == self.output + ".receipt.json" and observed["run_id"] == self.plan["run_id"],
                "Remote export request/receipt path differs")
        require(re.fullmatch(r"[a-f0-9]{64}", receipt["archive_sha256"]) is not None
                and type(receipt["archive_bytes"]) is int and receipt["archive_bytes"] > 0, "Invalid archive identity")
        for key in ("protocol_sha256", "model_set_sha256", "final_audit_sha256"):
            require(receipt[key] == gate[key], "Remote receipt/gate mismatch: " + key)
        result = {"gate": gate, "receipt": receipt, "receipt_sha256": observed["receipt_sha256"],
                  "receipt_path": self.output + ".receipt.json"}
        path = self.directory / "verified_remote_export.json"
        if path.exists():
            require(read(path) == result, "Previously accepted export changed")
        else:
            write(path, result, exclusive=True)
        receipt_path = self.directory / "verified_remote_export_receipt.json"
        if not receipt_path.exists():
            write(receipt_path, {"sha256": sha(path)}, exclusive=True)
        require(read(receipt_path)["sha256"] == sha(path), "Accepted export receipt changed")
        return result

    def download(self, receipt):
        destination = safe(self.root, "finalization/incoming/final-" + self.plan["run_id"] + ".tar.gz")
        if destination.exists():
            require(sha(destination) == receipt["archive_sha256"] and destination.stat().st_size == receipt["archive_bytes"],
                    "Preserve different existing inbound archive")
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        require(shutil.disk_usage(destination.parent).free >= receipt["archive_bytes"] + 512 * 1024 ** 2,
                "Insufficient local space for verified download; existing files preserved")
        partial = destination.with_name(destination.name + ".part-" + uuid.uuid4().hex)
        self.state("DOWNLOADING", destination=str(destination), partial=str(partial))
        self.transport.download(self.output, partial)
        require(partial.is_file() and partial.stat().st_size == receipt["archive_bytes"]
                and sha(partial) == receipt["archive_sha256"], "Downloaded archive failed SHA/size verification; partial preserved")
        require(not destination.exists(), "Inbound archive appeared concurrently; preserve both files")
        partial.rename(destination)
        write(self.directory / "download_complete.json", {"archive": str(destination), "sha256": sha(destination),
              "bytes": destination.stat().st_size, "remote_receipt_sha256": sha(self.directory / "verified_remote_export.json")}, exclusive=True)
        return destination

    def step_request(self, kind, archive, receipt):
        if kind == "import":
            command = [self.plan["python"], str(self.root / "full_capture_helpers/import_results.py"), "import",
                       "--archive", str(archive), "--archive-sha256", receipt["archive_sha256"], "--capture-id", self.plan["run_id"]]
        else:
            require(kind == "report", "Only import and final-report local steps are authorized")
            command = [self.plan["python"], "-m", "sac_runtime.distributional_rl_report", "--root", str(self.root), "--final"]
        return {"kind": kind, "root": str(self.root), "repo": str(self.repo), "plan_sha256": self.plan_sha,
                "command": command, "sources_sha256": self.plan["sources_sha256"], "archive_sha256": receipt["archive_sha256"]}

    def find_import(self, receipt):
        path = safe(self.root, "capture_imports/" + self.plan["run_id"] + "/complete.json")
        if not path.exists():
            return None
        row = read(path)
        require(row.get("archive_sha256") == receipt["archive_sha256"] and row.get("import_complete") is True,
                "Importer receipt is not complete or names another archive")
        archive = safe(self.root, "finalization/incoming/final-" + self.plan["run_id"] + ".tar.gz")
        require(Path(row["archive"]).resolve() == archive and row["capture"] == self.plan["run_id"]
                and Path(row["receipt_path"]).resolve() == path, "Importer receipt left the fixed capture")
        gate = read(self.directory / "verified_remote_export.json")["gate"]
        for key in ("protocol_sha256", "model_set_sha256", "final_audit_sha256"):
            require(row[key] == gate[key], "Importer/export identity differs: " + key)
        return {"receipt_path": str(path), "receipt_sha256": sha(path), "capture": row["capture"]}

    def find_report(self):
        path = safe(self.root, "report/report_build.json")
        if not path.exists():
            return None
        row = read(path)
        require(row.get("built") is True and row.get("final") is True and row.get("financial_values_audited") is True,
                "Final report build is not financially audited")
        require(row["html_sha256"] == sha(safe(self.root, "report/report.html")), "Final HTML changed after build")
        manifest = read(safe(self.root, "report/report_input_manifest.json"))
        gate = read(self.directory / "verified_remote_export.json")["gate"]
        require(manifest.get("annual_financial_values_read") is True
                and manifest.get("financial_values_require_final_audit") is True,
                "Final report did not require audited financial inputs")
        require(manifest["protocol_sha256"] == gate["protocol_sha256"] and manifest["model_set_sha256"] == gate["model_set_sha256"]
                and manifest["files"].get(str(safe(self.root, "independent_final_audit.json"))) == gate["final_audit_sha256"],
                "Final report belongs to another audited study")
        for name, expected_sha in manifest["files"].items():
            path = Path(name).resolve()
            require(path.is_relative_to(self.root), "Final report evidence left this study")
            require(sha(path) == expected_sha, "Final report evidence changed after build: " + name)
        report_sources = {str(Path(name).resolve()): digest for name, digest in manifest.get("report_sources", {}).items()}
        for relative in REPORT_FILES:
            source = str((self.repo / relative).resolve())
            require(report_sources.get(source) == self.plan["sources_sha256"][source], "Final report authoring source differs")
        return {"receipt_path": str(path), "receipt_sha256": sha(path), "html_sha256": row["html_sha256"]}

    def local_step(self, kind, archive, receipt):
        job = safe(self.root, "finalization/local_steps/" + kind)
        request = self.step_request(kind, archive, receipt)
        request_path = job / "request.json"
        if request_path.exists():
            require(read(request_path) == request, "Durable local step request changed")
            require(sha(job / "worker_source.py") == self.plan["finalizer_source_sha256"], "Durable local worker source changed")
            if (job / "worker_exit.json").exists():
                result = read(job / "worker_exit.json")
                require(result.get("passed") is True, "Local " + kind + " failed; inspect its preserved log")
                require(result["request_sha256"] == sha(request_path), "Local worker request binding changed")
                completed = self.find_import(receipt) if kind == "import" else self.find_report()
                if completed:
                    return completed
                raise EvidenceError("Successful local worker has no complete " + kind + " receipt")
            record_path = next((job / name for name in ("worker_start.json", "worker_launch.json") if (job / name).exists()), None)
            if record_path and alive(read(record_path).get("identity")):
                return None
            raise UnknownJob("Local " + kind + " state unknown; no automatic resubmission")
        completed = self.find_import(receipt) if kind == "import" else self.find_report()
        if completed:
            return completed
        job.mkdir(parents=True, exist_ok=True)
        write(request_path, request, exclusive=True)
        source = job / "worker_source.py"
        with source.open("xb") as stream:
            stream.write(Path(__file__).read_bytes())
        write(job / "dispatch_intent.json", {"request_sha256": sha(request_path), "at_utc": now()}, exclusive=True)
        with (job / "worker.log").open("xb") as log:
            child = hidden_process([self.plan["python"], str(source), "local-worker", "--request", str(request_path)],
                                   cwd=self.repo, stdout=log)
        write(job / "worker_launch.json", {"identity": process_identity(child.pid), "at_utc": now()}, exclusive=True)
        return None

    def advance(self):
        self.verify_sources()
        complete_path = self.directory / "complete.json"
        if complete_path.exists():
            complete = read(complete_path)
            require(complete.get("passed") is True and complete["plan_sha256"] == self.plan_sha
                    and complete["run_id"] == self.plan["run_id"], "Delivery completion identity changed")
            expected_archive = safe(self.root, "finalization/incoming/final-" + self.plan["run_id"] + ".tar.gz")
            require(Path(complete["archive"]).resolve() == expected_archive, "Completed archive left the fixed inbound path")
            require(sha(complete["archive"]) == complete["archive_sha256"], "Completed inbound archive changed")
            require(complete["report"] == self.find_report(), "Completed report evidence changed")
            require(read(self.directory / "verified_remote_export_receipt.json")["sha256"]
                    == sha(self.directory / "verified_remote_export.json"), "Completed export evidence changed")
            verified = read(self.directory / "verified_remote_export.json")
            require(complete["gate"] == verified["gate"] and complete["archive_sha256"] == verified["receipt"]["archive_sha256"],
                    "Completed delivery/export binding changed")
            require(complete["import"] == self.find_import(verified["receipt"]), "Completed import evidence changed")
            self.state("COMPLETE", completion_sha256=sha(complete_path), report=complete["report"])
            return "COMPLETE"
        if self.epoch() >= self.deadline:
            self.state("TIMEOUT_STATE_PRESERVED", timeout_hours=self.plan["timeout_hours"], active_training_untouched=True)
            return "TIMEOUT"
        verified_path = self.directory / "verified_remote_export.json"
        if verified_path.exists():
            receipt_path = self.directory / "verified_remote_export_receipt.json"
            if not receipt_path.exists():
                self.accept_remote(self.transport.probe(self.plan["run_id"], self.output))
            require(read(receipt_path)["sha256"] == sha(verified_path),
                    "Previously accepted export evidence changed")
            verified = read(verified_path)
        else:
            observed = self.transport.probe(self.plan["run_id"], self.output)
            if not observed["gate"].get("ready"):
                status = observed["gate"].get("status", "UNKNOWN")
                require(not status.startswith("FAILED"), "Remote research failed; delivery will not rerun it")
                self.state("WAITING_FINAL_AUDIT", remote_status=status)
                return "WAIT"
            require(observed["job"] not in ("FAILED", "UNKNOWN"), "Remote export " + observed["job"] + "; inspect fixed receipts, do not resubmit")
            if observed["job"] == "NOT_DISPATCHED":
                attempt = self.directory / "export_dispatch_attempt.json"
                if attempt.exists():
                    raise UnknownJob("Export was previously submitted but remote has no complete receipt; no resubmission")
                request = self.request(observed["gate"])
                write(attempt, {"request_sha256": sha(self.directory / "remote_request.json"), "at_utc": now()}, exclusive=True)
                self.state("EXPORT_DISPATCHED", fixed_receipt=self.output + ".receipt.json")
                observed = self.transport.dispatch(request)
            if observed["job"] != "COMPLETE":
                self.state("WAITING_EXPORT_RECEIPT", remote_job=observed["job"])
                return "WAIT"
            verified = self.accept_remote(observed)
        archive = self.download(verified["receipt"])
        self.state("IMPORTING_VERIFIED_ARCHIVE", archive=str(archive))
        imported = self.local_step("import", archive, verified["receipt"])
        if imported is None:
            return "WAIT"
        self.state("BUILDING_FINAL_REPORT", import_receipt=imported)
        report = self.local_step("report", archive, verified["receipt"])
        if report is None:
            return "WAIT"
        completion = {"passed": True, "at_utc": now(), "run_id": self.plan["run_id"], "plan_sha256": self.plan_sha,
                      "gate": verified["gate"], "archive": str(archive), "archive_sha256": verified["receipt"]["archive_sha256"],
                      "import": imported, "report": report, "private_requests": 0, "real_orders": 0, "production_changes": False}
        path = self.directory / "complete.json"
        if not path.exists():
            write(path, completion, exclusive=True)
        self.state("COMPLETE", completion_sha256=sha(path), report=report)
        return "COMPLETE"

    def run(self):
        with SingleWriter(self.directory / "queue.lock"):
            write(self.directory / "active.json", {"identity": process_identity(os.getpid()), "at_utc": now(), "plan_sha256": self.plan_sha})
            while True:
                try:
                    result = self.advance()
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError, ConnectionError) as error:
                    # A mutation may have reached the remote host. The next
                    # iteration only probes its fixed request/receipt first.
                    self.state("CONNECTION_OR_TRANSFER_UNCERTAIN", error_type=type(error).__name__, detail=str(error)[:800])
                    result = "WAIT"
                except Exception as error:
                    self.state("NEEDS_ATTENTION", error_type=type(error).__name__, detail=str(error)[:1000], automatic_retry=False)
                    raise
                if result != "WAIT":
                    return result
                self.sleep(min(self.plan["poll_seconds"], max(.01, self.deadline - self.epoch())))


def local_worker(request_path):
    request = read(request_path)
    root = Path(request["root"]).resolve()
    job = safe(root, "finalization/local_steps/" + request["kind"])
    require(Path(request_path).resolve() == job / "request.json" and request["kind"] in ("import", "report"), "Local worker path/kind differs")
    plan = read(safe(root, "finalization/plan.json"))
    require(sha(root / "finalization/plan.json") == request["plan_sha256"], "Local worker plan differs")
    require(request["sources_sha256"] == plan["sources_sha256"] and sha(__file__) == plan["finalizer_source_sha256"], "Local worker source changed")
    # Compare the immutable request with the queue's exact approved command.
    receipt = read(root / "finalization/verified_remote_export.json")["receipt"]
    archive = safe(root, "finalization/incoming/final-" + plan["run_id"] + ".tar.gz")
    expected = ([plan["python"], str(root / "full_capture_helpers/import_results.py"), "import", "--archive", str(archive),
                 "--archive-sha256", receipt["archive_sha256"], "--capture-id", plan["run_id"]] if request["kind"] == "import" else
                [plan["python"], "-m", "sac_runtime.distributional_rl_report", "--root", str(root), "--final"])
    require(request["command"] == expected and request["repo"] == plan["repo"], "Unapproved local command")
    write(job / "worker_start.json", {"identity": process_identity(os.getpid()), "request_sha256": sha(request_path), "at_utc": now()}, exclusive=True)
    result = {"passed": False, "request_sha256": sha(request_path), "at_utc": now()}
    try:
        for path, expected_sha in plan["sources_sha256"].items():
            require(sha(path) == expected_sha, "Local step source changed: " + path)
        env = {**os.environ, "PYTHONPATH": plan["repo"], "PYTHONDONTWRITEBYTECODE": "1"}
        with (job / "command.log").open("xb") as log:
            child = hidden_process(request["command"], cwd=plan["repo"], stdout=log, env=env)
            write(job / "command_child.json", {"identity": process_identity(child.pid)}, exclusive=True)
            result["return_code"] = child.wait()
        require(result["return_code"] == 0, "Local command failed; preserved log contains the evidence")
        for path, expected_sha in plan["sources_sha256"].items():
            require(sha(path) == expected_sha, "Local step source changed during execution")
        result["passed"] = True
    except Exception as error:
        result.update(error_type=type(error).__name__, detail=str(error)[:1000])
    result["completed_at_utc"] = now()
    write(job / "worker_exit.json", result, exclusive=True)
    return 0 if result["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    local = sub.add_parser("run")
    local.add_argument("--root", type=Path, default=LOCAL_ROOT)
    local.add_argument("--poll-seconds", type=float, default=30)
    local.add_argument("--timeout-hours", type=float, default=72)
    local.add_argument("--resume", action="store_true")
    for name in ("remote-probe", "remote-dispatch"):
        remote = sub.add_parser(name)
        remote.add_argument("--run-id", required=True)
        remote.add_argument("--output", required=True)
        remote.add_argument("--source-sha256", required=True)
        if name == "remote-dispatch":
            remote.add_argument("--request-base64", required=True)
    for name in ("remote-worker", "local-worker"):
        sub.add_parser(name).add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "run":
        require(args.root.resolve() == LOCAL_ROOT.resolve(), "Only the authorized current study can be finalized")
        result = Finalizer(args.root, poll_seconds=args.poll_seconds, timeout_hours=args.timeout_hours, resume=args.resume).run()
        print(canonical({"status": result}))
        return 0 if result == "COMPLETE" else 2
    if args.action in ("remote-probe", "remote-dispatch"):
        require(sha(__file__) == args.source_sha256, "Loaded remote delivery source differs")
        if args.action == "remote-dispatch":
            request = json.loads(base64.b64decode(args.request_base64, validate=True))
            require(request["run_id"] == args.run_id and request["output"] == args.output, "RPC/request identity differs")
            result = remote_dispatch(request)
        else:
            result = remote_probe(args.run_id, args.output)
        print(canonical(result))
        return 0
    if args.action == "remote-worker":
        return remote_worker(args.request)
    require(args.request.resolve().is_relative_to((LOCAL_ROOT / "finalization/local_steps").resolve()),
            "Local worker request left the authorized study")
    return local_worker(args.request)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(canonical({"status": "FAILED", "error_type": type(error).__name__, "detail": str(error)[:1200]}), file=sys.stderr)
        raise SystemExit(1)
