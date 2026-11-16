"""Synthetic-only one-batch delivery tests: no SSH, model, order or server."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import finalize_eth_distributional_rl_results as queue


BODY = b"synthetic capture, never a real model or financial result"
AUDIT_BODY = b'{"synthetic audit": true}\n'


def put(path, value):
    queue.write(path, value)


@pytest.fixture
def root(tmp_path):
    path = tmp_path / "repo/results/backtests" / queue.STUDY
    for name in ("full_capture_helpers/export_full_results.py", "full_capture_helpers/import_results.py"):
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# synthetic helper only\n")
    for name in queue.REPORT_FILES:
        target = path.parents[2] / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("synthetic report source\n")
    return path


def gate():
    return {"ready": True, "status": "COMPLETE", "protocol_sha256": "1" * 64,
            "model_set_sha256": "2" * 64, "final_audit_sha256": hashlib.sha256(AUDIT_BODY).hexdigest(),
            "pipeline_complete_sha256": "4" * 64}


def observed(instance):
    receipt = {"schema": "eth-distributional-rl-full-export-receipt-v1", "verified": True,
        "archive": instance.output, "archive_sha256": hashlib.sha256(BODY).hexdigest(), "archive_bytes": len(BODY),
        "groups": ["sac", "dsact", "redq"], "seeds_per_group": 30, "models": 90, "new_models": 60,
        "reused_models": 30, "accounts_per_window": 180, "formal_accounts": 360,
        **{k: v for k, v in gate().items() if k in ("protocol_sha256", "model_set_sha256", "final_audit_sha256")}}
    return {"job": "COMPLETE", "gate": gate(), "run_id": instance.plan["run_id"], "receipt": receipt,
            "receipt_path": instance.output + ".receipt.json", "receipt_sha256": "5" * 64}


class Transport:
    def __init__(self):
        self.calls = []
        self.observation = None
        self.dispatch_error = None

    def probe(self, identifier, output):
        self.calls.append("probe")
        return self.observation

    def dispatch(self, request):
        self.calls.append("dispatch")
        if self.dispatch_error:
            raise self.dispatch_error
        return {"job": "RUNNING", "gate": gate()}

    def download(self, remote, path):
        self.calls.append("download")
        path.write_bytes(BODY)


def instance(root, **kwargs):
    return queue.Finalizer(root, python=sys.executable, transport=kwargs.pop("transport", Transport()), **kwargs)


def fake_import(q, receipt):
    archive = queue.safe(q.root, "finalization/incoming/final-" + q.plan["run_id"] + ".tar.gz")
    path = queue.safe(q.root, "capture_imports/" + q.plan["run_id"] + "/complete.json")
    put(path, {"import_complete": True, "archive_sha256": receipt["archive_sha256"], "archive": str(archive),
               "capture": q.plan["run_id"], "receipt_path": str(path), **{k: gate()[k] for k in
                   ("protocol_sha256", "model_set_sha256", "final_audit_sha256")}})
    return q.find_import(receipt)


def fake_report(q):
    html = queue.safe(q.root, "report/report.html")
    html.parent.mkdir(parents=True, exist_ok=True)
    html.write_text("<html>Synthetic final only</html>")
    queue.safe(q.root, "independent_final_audit.json").write_bytes(AUDIT_BODY)
    put(queue.safe(q.root, "report/report_build.json"), {"built": True, "final": True, "published": False,
                "financial_values_audited": True, "html_sha256": queue.sha(html)})
    put(queue.safe(q.root, "report/report_input_manifest.json"), {"annual_financial_values_read": True,
        "financial_values_require_final_audit": True, "protocol_sha256": gate()["protocol_sha256"],
        "model_set_sha256": gate()["model_set_sha256"],
        "files": {str(queue.safe(q.root, "independent_final_audit.json")): gate()["final_audit_sha256"]},
        "report_sources": {str((q.repo / name).resolve()): queue.sha(q.repo / name) for name in queue.REPORT_FILES}})
    return q.find_report()


def synthetic_local_steps(q, monkeypatch):
    calls = []
    def step(kind, archive, receipt):
        calls.append(kind)
        return fake_import(q, receipt) if kind == "import" else fake_report(q)
    monkeypatch.setattr(q, "local_step", step)
    return calls


def test_pending_remote_never_exports_downloads_imports_or_builds(root):
    q = instance(root)
    q.transport.observation = {"gate": {"ready": False, "status": "RUNNING"}, "job": "NOT_DISPATCHED"}
    assert q.advance() == "WAIT"
    assert q.transport.calls == ["probe"]
    assert queue.read(q.directory / "state.json")["status"] == "WAITING_FINAL_AUDIT"
    assert not (q.directory / "remote_request.json").exists()


def test_normal_batch_exports_once_then_imports_and_builds_final(root, monkeypatch):
    q = instance(root)
    q.transport.observation = {"gate": gate(), "job": "NOT_DISPATCHED"}
    assert q.advance() == "WAIT"
    q.transport.observation = observed(q)
    steps = synthetic_local_steps(q, monkeypatch)
    assert q.advance() == "COMPLETE"
    assert q.transport.calls == ["probe", "dispatch", "probe", "download"]
    assert steps == ["import", "report"]
    complete = queue.read(q.directory / "complete.json")
    assert complete["passed"] and complete["gate"] == gate() and complete["real_orders"] == 0
    assert q.advance() == "COMPLETE"
    assert steps == ["import", "report"] and q.transport.calls.count("dispatch") == 1


def test_unknown_dispatch_checks_fixed_receipt_without_resubmission(root):
    q = instance(root)
    q.transport.observation = {"gate": gate(), "job": "NOT_DISPATCHED"}
    q.transport.dispatch_error = subprocess.TimeoutExpired("synthetic SSH", 60)
    with pytest.raises(subprocess.TimeoutExpired):
        q.advance()
    assert (q.directory / "export_dispatch_attempt.json").exists()
    with pytest.raises(queue.UnknownJob, match="no resubmission"):
        q.advance()
    assert q.transport.calls.count("dispatch") == 1 and q.transport.calls.count("probe") == 2


@pytest.mark.parametrize("job", ["FAILED", "UNKNOWN"])
def test_remote_failed_or_unknown_export_is_never_reissued(root, job):
    q = instance(root)
    q.transport.observation = {"gate": gate(), "job": job}
    with pytest.raises(queue.EvidenceError, match=job):
        q.advance()
    assert q.transport.calls == ["probe"]


def test_resume_binds_same_source_plan_and_run_id(root):
    q = instance(root)
    with pytest.raises(queue.EvidenceError, match="--resume"):
        instance(root)
    resumed = instance(root, resume=True)
    assert resumed.plan == q.plan and resumed.output == q.output
    (root / "full_capture_helpers/import_results.py").write_text("changed")
    with pytest.raises(queue.EvidenceError, match="source changed"):
        instance(root, resume=True)


@pytest.mark.parametrize("field,value", [("archive", "/tmp/unrelated.tar.gz"), ("models", 89), ("formal_accounts", 359),
                                      ("verified", False), ("final_audit_sha256", "bad")])
def test_wrong_export_identity_or_population_is_rejected(root, field, value):
    q = instance(root)
    value_observed = observed(q)
    value_observed["receipt"][field] = value
    with pytest.raises(queue.EvidenceError):
        q.accept_remote(value_observed)
    assert not (q.directory / "verified_remote_export.json").exists()


def test_changed_accepted_receipt_is_not_trusted(root):
    q = instance(root)
    q.accept_remote(observed(q))
    changed = queue.read(q.directory / "verified_remote_export.json")
    changed["gate"]["model_set_sha256"] = "tampered"
    put(q.directory / "verified_remote_export.json", changed)
    with pytest.raises(queue.EvidenceError, match="accepted export evidence changed"):
        q.advance()
    assert q.transport.calls == []


def test_crash_between_accepted_record_and_receipt_requeries_same_export(root):
    q = instance(root)
    o = observed(q)
    put(q.directory / "verified_remote_export.json", {"gate": o["gate"], "receipt": o["receipt"],
        "receipt_sha256": o["receipt_sha256"], "receipt_path": o["receipt_path"]})
    q.transport.observation = o
    monkey_result = []
    q.local_step = lambda *args: monkey_result.append(args[0])  # stop at synthetic pending import
    assert q.advance() == "WAIT"
    assert q.transport.calls == ["probe", "download"]
    assert (q.directory / "verified_remote_export_receipt.json").exists()


def test_inbound_hash_failure_preserves_partial_and_does_not_import(root):
    q = instance(root)
    receipt = observed(q)["receipt"]
    q.transport.download = lambda remote, path: path.write_bytes(b"incomplete")
    with pytest.raises(queue.EvidenceError, match="SHA/size"):
        q.download(receipt)
    assert len(list((q.directory / "incoming").glob("*.part-*"))) == 1
    assert not list((q.directory / "incoming").glob("*.tar.gz"))


def test_existing_different_inbound_is_not_overwritten(root):
    q = instance(root)
    target = queue.safe(root, "finalization/incoming/final-" + q.plan["run_id"] + ".tar.gz")
    target.parent.mkdir(parents=True)
    target.write_bytes(b"prior private bytes")
    with pytest.raises(queue.EvidenceError, match="Preserve different"):
        q.download(observed(q)["receipt"])
    assert target.read_bytes() == b"prior private bytes" and q.transport.calls == []


def test_timeout_preserves_training_and_starts_no_export(root):
    q = instance(root, epoch=lambda: 100, timeout_hours=.001)
    q.epoch = lambda: q.deadline + 1
    assert q.advance() == "TIMEOUT"
    state = queue.read(q.directory / "state.json")
    assert not state["training_process_killed"] and not state["automatic_retraining"] and q.transport.calls == []


def test_single_writer_prevents_concurrent_queues(root):
    path = root / "lock"
    with queue.SingleWriter(path):
        with pytest.raises(queue.EvidenceError, match="batch lock"):
            with queue.SingleWriter(path):
                pass
    with queue.SingleWriter(path):
        pass


def test_pid_identity_includes_actual_creation_time():
    import os
    identity = queue.process_identity(os.getpid())
    assert identity["pid"] == os.getpid() and identity["creation"] > 0 and queue.alive(identity)
    assert not queue.alive({**identity, "creation": identity["creation"] + 1})


def test_low_local_space_stops_before_transfer(root, monkeypatch):
    q = instance(root)
    monkeypatch.setattr(queue.shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
    with pytest.raises(queue.EvidenceError, match="Insufficient local space"):
        q.download(observed(q)["receipt"])
    assert q.transport.calls == []


def test_import_complete_outside_fixed_capture_is_not_used(root):
    q = instance(root)
    receipt = observed(q)["receipt"]
    q.accept_remote(observed(q))
    assert q.find_import(receipt) is None
    fake_import(q, receipt)
    path = root / "capture_imports" / q.plan["run_id"] / "complete.json"
    row = queue.read(path)
    row["receipt_path"] = str(root.parent / "another-capture/complete.json")
    put(path, row)
    with pytest.raises(queue.EvidenceError, match="fixed capture"):
        q.find_import(receipt)


def test_report_must_bind_current_authoring_sources(root):
    q = instance(root)
    q.accept_remote(observed(q))
    fake_report(q)
    manifest = root / "report/report_input_manifest.json"
    row = queue.read(manifest)
    row["report_sources"][str((q.repo / queue.REPORT_FILES[0]).resolve())] = "wrong-source"
    put(manifest, row)
    with pytest.raises(queue.EvidenceError, match="authoring source"):
        q.find_report()


def test_report_evidence_changed_after_build_is_not_delivered(root):
    q = instance(root)
    q.accept_remote(observed(q))
    fake_report(q)
    (root / "independent_final_audit.json").write_bytes(b"changed audit")
    with pytest.raises(queue.EvidenceError, match="evidence changed after build"):
        q.find_report()


def test_report_cannot_hash_evidence_outside_this_study(root):
    q = instance(root)
    q.accept_remote(observed(q))
    fake_report(q)
    manifest = root / "report/report_input_manifest.json"
    row = queue.read(manifest)
    row["files"][str(root.parent / "private-other-study")] = "bad"
    put(manifest, row)
    with pytest.raises(queue.EvidenceError, match="left this study"):
        q.find_report()


def test_local_import_command_has_fixed_capture_and_no_training(root):
    q = instance(root)
    receipt = observed(q)["receipt"]
    archive = root / "finalization/incoming/test.tar.gz"
    command = q.step_request("import", archive, receipt)["command"]
    assert command[-2:] == ["--capture-id", q.plan["run_id"]]
    assert q.step_request("report", archive, receipt)["command"][-1] == "--final"
    assert not any("train" in token or "live" in token for token in command)


def test_unknown_local_job_is_not_resubmitted(root, monkeypatch):
    q = instance(root)
    receipt = observed(q)["receipt"]
    archive = root / "finalization/incoming/final.tar.gz"
    job = root / "finalization/local_steps/import"
    put(job / "request.json", q.step_request("import", archive, receipt))
    (job / "worker_source.py").write_bytes(Path(queue.__file__).read_bytes())
    monkeypatch.setattr(queue, "hidden_process", lambda *a, **k: pytest.fail("Must not relaunch unknown local import"))
    with pytest.raises(queue.UnknownJob, match="no automatic resubmission"):
        q.local_step("import", archive, receipt)


def test_local_success_receipt_cannot_hide_explicit_worker_failure(root):
    q = instance(root)
    receipt = observed(q)["receipt"]
    q.accept_remote(observed(q))
    archive = q.download(receipt)
    fake_import(q, receipt)
    job = root / "finalization/local_steps/import"
    put(job / "request.json", q.step_request("import", archive, receipt))
    (job / "worker_source.py").write_bytes(Path(queue.__file__).read_bytes())
    put(job / "worker_exit.json", {"passed": False, "detail": "source changed after execution"})
    with pytest.raises(queue.EvidenceError, match="Local import failed"):
        q.local_step("import", archive, receipt)


def test_sources_changed_after_launch_block_continuation(root):
    q = instance(root)
    (root.parents[2] / queue.REPORT_FILES[0]).write_text("unauthorized later report rewrite")
    with pytest.raises(queue.EvidenceError, match="source changed"):
        q.advance()
    assert q.transport.calls == []


@pytest.fixture
def remote(tmp_path, monkeypatch):
    root = tmp_path / "remote" / queue.STUDY
    delivery = tmp_path / "remote" / (queue.STUDY + "_delivery")
    monkeypatch.setattr(queue, "REMOTE_ROOT", str(root))
    monkeypatch.setattr(queue, "REMOTE_DELIVERY", str(delivery))
    put(root / "protocol.json", {"synthetic": True})
    put(root / "independent_final_audit.json", {"passed": True, "phase": "final", "independent_implementation": True,
        "protocol_sha256": queue.sha(root / "protocol.json"), "model_set_sha256": "2" * 64})
    put(root / "pipeline/complete.json", {"passed": True, "new_models": 60, "reused_models": 30, "formal_accounts": 360,
        "formal_protocol_sha256": queue.sha(root / "protocol.json"), "final_audit_sha256": queue.sha(root / "independent_final_audit.json"),
        "private_requests": 0, "real_orders": 0, "production_changes": False})
    put(root / "pipeline/state.json", {"status": "COMPLETE"})
    return root, delivery


def test_remote_gate_requires_final_binding_and_population(remote):
    root, _ = remote
    assert queue.remote_gate(root)["ready"]
    complete = queue.read(root / "pipeline/complete.json")
    complete["new_models"] = 59
    put(root / "pipeline/complete.json", complete)
    with pytest.raises(queue.EvidenceError, match="population"):
        queue.remote_gate(root)


def test_remote_paths_allow_only_fixed_run_id_in_declared_sibling(remote):
    root, delivery = remote
    identifier = "a" * 32
    assert queue.remote_paths(identifier, str(delivery / ("final-" + identifier + ".tar.gz")))[0] == root
    for bad in (root / "final.tar.gz", delivery / "other.tar.gz", delivery.parent / "unrelated.tar.gz"):
        with pytest.raises(queue.EvidenceError, match="authorized delivery file"):
            queue.remote_paths(identifier, str(bad))
    with pytest.raises(queue.EvidenceError, match="run_id"):
        queue.remote_paths("../escape", str(delivery / "file.tar.gz"))


def test_remote_dispatch_is_durable_and_never_relaunches_unknown(remote, monkeypatch):
    root, delivery = remote
    helper = root / "full_capture_helpers/export_full_results.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("# synthetic exporter only")
    identifier = "b" * 32
    request = {"schema": "eth-distributional-export-request-v1", "run_id": identifier,
        "output": str(delivery / ("final-" + identifier + ".tar.gz")), "gate": queue.remote_gate(root),
        "finalizer_sha256": queue.sha(queue.__file__), "exporter_sha256": queue.sha(helper)}
    calls = []
    monkeypatch.setattr(queue, "hidden_process", lambda *a, **k: calls.append(a[0]) or SimpleNamespace(pid=999999))
    first = queue.remote_dispatch(request)
    assert first["job"] == "UNKNOWN" and len(calls) == 1
    second = queue.remote_dispatch(request)
    assert second["job"] == "UNKNOWN" and len(calls) == 1
    job = root / "finalization_export" / identifier
    assert queue.read(job / "request.json") == request
    assert (job / "dispatch_intent.json").exists() and (job / "worker_source.py").read_bytes() == Path(queue.__file__).read_bytes()


def published_remote(remote):
    root, delivery = remote
    identifier = "c" * 32
    output = delivery / ("final-" + identifier + ".tar.gz")
    output.parent.mkdir(parents=True)
    output.write_bytes(BODY)
    helper = root / "full_capture_helpers/export_full_results.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("# synthetic exporter only")
    g = queue.remote_gate(root)
    request = {"schema": "eth-distributional-export-request-v1", "run_id": identifier, "output": str(output),
               "gate": g, "finalizer_sha256": queue.sha(queue.__file__), "exporter_sha256": queue.sha(helper)}
    job = root / "finalization_export" / identifier
    put(job / "request.json", request)
    (job / "worker_source.py").write_bytes(Path(queue.__file__).read_bytes())
    fake = SimpleNamespace(output=str(output), plan={"run_id": identifier})
    receipt = observed(fake)["receipt"]
    receipt.update(**{k: g[k] for k in ("protocol_sha256", "model_set_sha256", "final_audit_sha256")})
    receipt_path = Path(str(output) + ".receipt.json")
    put(receipt_path, receipt)
    return root, identifier, output, job, receipt_path


@pytest.mark.parametrize("passed", [True, False])
def test_remote_receipt_requires_actual_worker_pass(remote, passed):
    _, identifier, output, job, receipt_path = published_remote(remote)
    put(job / "worker_exit.json", {"passed": passed, "request_sha256": queue.sha(job / "request.json"),
                                   "receipt_sha256": queue.sha(receipt_path)})
    result = queue.remote_probe(identifier, str(output))
    assert result["job"] == ("COMPLETE" if passed else "FAILED")
    assert ("receipt" in result) is passed


def test_early_remote_receipt_waits_for_live_worker_and_unknown_dead_worker(remote):
    import os
    _, identifier, output, job, _ = published_remote(remote)
    put(job / "worker_start.json", {"identity": queue.process_identity(os.getpid())})
    assert queue.remote_probe(identifier, str(output))["job"] == "RUNNING"
    put(job / "worker_start.json", {"identity": {"pid": 999999999, "creation": 1}})
    assert queue.remote_probe(identifier, str(output))["job"] == "UNKNOWN"


@pytest.mark.parametrize("changed", ["request", "exporter", "worker", "receipt_sha"])
def test_remote_completed_receipt_cannot_bypass_source_or_request_binding(remote, changed):
    root, identifier, output, job, receipt_path = published_remote(remote)
    put(job / "worker_exit.json", {"passed": True, "request_sha256": queue.sha(job / "request.json"),
                                   "receipt_sha256": queue.sha(receipt_path)})
    if changed == "request":
        request = queue.read(job / "request.json")
        request["output"] = str(root / "wrong.tar.gz")
        put(job / "request.json", request)
    elif changed == "receipt_sha":
        record = queue.read(job / "worker_exit.json")
        record["receipt_sha256"] = "bad"
        put(job / "worker_exit.json", record)
    else:
        path = root / "full_capture_helpers/export_full_results.py" if changed == "exporter" else job / "worker_source.py"
        path.write_text("changed source")
    with pytest.raises(queue.EvidenceError):
        queue.remote_probe(identifier, str(output))


def test_local_durable_worker_executes_only_synthetic_import_and_records_real_exit(root):
    # The production CLI is scoped to LOCAL_ROOT; this direct library test uses
    # a temporary synthetic importer and never starts a real delivery queue.
    helper = root / "full_capture_helpers/import_results.py"
    helper.write_text('''import argparse,json\nfrom pathlib import Path\np=argparse.ArgumentParser();p.add_argument('action');p.add_argument('--archive');p.add_argument('--archive-sha256');p.add_argument('--capture-id');a=p.parse_args()\nassert a.action=='import'\nr=Path(__file__).resolve().parents[1];v=json.loads((r/'finalization/verified_remote_export.json').read_text());c=r/'capture_imports'/a.capture_id/'complete.json';c.parent.mkdir(parents=True)\nrow={'import_complete':True,'archive':str(Path(a.archive).resolve()),'archive_sha256':a.archive_sha256,'capture':a.capture_id,'receipt_path':str(c),**{k:v['gate'][k] for k in ('protocol_sha256','model_set_sha256','final_audit_sha256')}}\nc.write_text(json.dumps(row));print(json.dumps(row))\n''')
    q = instance(root)
    receipt = observed(q)["receipt"]
    q.accept_remote(observed(q))
    archive = q.download(receipt)
    job = root / "finalization/local_steps/import"
    request_path = job / "request.json"
    put(request_path, q.step_request("import", archive, receipt))
    (job / "worker_source.py").write_bytes(Path(queue.__file__).read_bytes())
    assert queue.local_worker(request_path) == 0
    exit_record = queue.read(job / "worker_exit.json")
    assert exit_record["passed"] is True and exit_record["return_code"] == 0
    assert queue.read(job / "worker_start.json")["identity"]["creation"] > 0
    assert q.local_step("import", archive, receipt)["capture"] == q.plan["run_id"]


def test_ssh_transport_uses_noninteractive_fixed_source_and_no_shell_local(monkeypatch):
    calls = []
    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout='{"gate":{"ready":false},"job":"NOT_DISPATCHED"}', stderr="")
    monkeypatch.setattr(queue.subprocess, "run", run)
    queue.SSH().probe("a" * 32, queue.REMOTE_DELIVERY + "/final-" + "a" * 32 + ".tar.gz")
    command, options = calls[0]
    assert command[:5] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    assert command[5] == queue.HOST and "--source-sha256" in command[6] and not options.get("shell")
    assert options["timeout"] == 60
