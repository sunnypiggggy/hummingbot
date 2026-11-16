"""Fail-closed ordering/resume/resource contracts, without any policy training."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

import pytest

from scripts import run_eth_distributional_rl_pipeline as pipeline


def make_protocol(root, scope="probe"):
    source = root / "frozen_source"
    target = source / pipeline.SOURCE_RELATIVE
    target.parent.mkdir(parents=True)
    shutil.copyfile(pipeline.__file__, target)
    p = {"role": "diagnostic_unique_probe" if scope == "probe" else "formal30seed_fixed_recipe_comparison",
         "source_directory": str(source.resolve()), "source_sha256": {pipeline.SOURCE_RELATIVE: pipeline.sha(target)},
         "vendor_sha256": {}, "upstream_sha256": {}, "groups": ["sac", *pipeline.GROUPS],
         "seeds": [0] if scope == "probe" else list(range(30)), "steps": 1024 if scope == "probe" else 32768}
    pipeline.write(root / "protocol.json", p)
    pipeline.write(root / "protocol_receipt.json", {"sha256": pipeline.sha(root / "protocol.json")})
    return p


def fake_controller(tmp_path):
    item = pipeline.Pipeline.__new__(pipeline.Pipeline)
    item.root, item.parent = tmp_path / "study", tmp_path / "prior"
    item.probe = item.root / "probe/unique1024"
    item.directory = item.root / "pipeline"
    item.directory.mkdir(parents=True)
    item.bootstrap_source = tmp_path / "implementation"
    file = item.bootstrap_source / pipeline.SOURCE_RELATIVE
    file.parent.mkdir(parents=True)
    shutil.copyfile(pipeline.__file__, file)
    item.python, item.gpu_workers, item.cpu_workers = sys.executable, 8, 77
    item.dataset, item.probe_plan = tmp_path / "data.gz", item.root / "probe_plan.json"
    item.original_source_sha256 = pipeline.sha(pipeline.__file__)
    item.plan = {"created_at_utc": datetime.now(timezone.utc).isoformat()}
    item.plan_sha256 = "fixture-plan"
    item.monitor_seconds, item.hard_timeout_hours = 30, 72
    item.limit_at = float("inf")
    item.previous_sample = None
    return item


def phase_task(controller, stage):
    command = pipeline.command_for(stage, python=controller.python, root=controller.root,
        probe=controller.probe, parent=controller.parent, dataset=controller.dataset,
        probe_plan=controller.probe_plan, gpu_workers=8, cpu_workers=77)
    return {"phase": stage[0], "command": command, "cwd": str(controller.bootstrap_source.resolve()),
            "dependency": controller.dependencies(0), "controller_source_sha256": controller.original_source_sha256,
            "plan_sha256": controller.plan_sha256}


def test_stage_order_has_independent_gates_before_formal_and_annual():
    names = [s[0] for s in pipeline.STAGES]
    assert names.index("probe_audit") < names.index("formal_prepare") < names.index("formal_fit")
    assert names.index("training_audit") < names.index("validation")
    assert names.index("validation_audit") < names.index("evaluation") < names.index("final_audit")
    assert not any(s[3] in ("validation", "evaluation") for s in pipeline.STAGES if s[1] == "probe")


def test_protocol_requires_receipt_and_unchanged_frozen_source(tmp_path):
    root = tmp_path / "probe"
    p = make_protocol(root)
    assert pipeline.verify_protocol(root) == p
    (root / "frozen_source" / pipeline.SOURCE_RELATIVE).write_text("changed")
    with pytest.raises(ValueError, match="execution source changed"):
        pipeline.verify_protocol(root)


def test_existing_protocol_does_not_imply_completed_prepare(tmp_path):
    controller = fake_controller(tmp_path)
    make_protocol(controller.probe)
    with pytest.raises(ValueError, match="no matching pipeline task/exit"):
        controller.run_phase(pipeline.STAGES[0], 0)
    assert not (controller.directory / "phases/probe_prepare/phase_receipt.json").exists()


def test_prepare_source_stays_bootstrap_after_protocol_appears(tmp_path):
    controller = fake_controller(tmp_path)
    assert controller.source_for(pipeline.STAGES[0]) == controller.bootstrap_source
    make_protocol(controller.probe)
    assert controller.source_for(pipeline.STAGES[0]) == controller.bootstrap_source
    assert controller.source_for(pipeline.STAGES[1]) == controller.probe / "frozen_source"


def test_probe_reuse_cannot_smuggle_annual_accounts(tmp_path):
    root = tmp_path / "probe"
    make_protocol(root)
    pipeline.write(root / "baseline_reuse.json", {"passed": True, "models": 1, "accounts": 0,
        "protocol_sha256": pipeline.sha(root / "protocol.json")})
    assert pipeline.verify_outputs(pipeline.STAGES[1], root)
    (root / "accounts").mkdir()
    (root / "accounts/annual-case.json").write_text("{}")
    with pytest.raises(ValueError, match="validation or annual"):
        pipeline.verify_outputs(pipeline.STAGES[1], root)


def test_failed_audit_cannot_be_a_passed_gate(tmp_path):
    root = tmp_path / "formal"
    make_protocol(root, "formal")
    pipeline.write(root / "independent_validation_audit.json", {"passed": False,
        "protocol_sha256": pipeline.sha(root / "protocol.json")})
    stage = next(s for s in pipeline.STAGES if s[0] == "validation_audit")
    with pytest.raises(ValueError, match="did not pass"):
        pipeline.verify_outputs(stage, root)


def test_completed_phase_resume_validates_hashes_without_reexecution(tmp_path, monkeypatch):
    controller = fake_controller(tmp_path)
    make_protocol(controller.probe)
    stage = pipeline.STAGES[0]
    folder = controller.directory / "phases" / stage[0]
    task = phase_task(controller, stage)
    pipeline.write(folder / "task.json", task)
    pipeline.write(folder / "worker_exit.json", {"passed": True})
    receipt = {"passed": True, "phase": stage[0], "plan_sha256": controller.plan_sha256,
        "controller_source_sha256": controller.original_source_sha256,
        "dependency": controller.dependencies(0), "task_sha256": pipeline.sha(folder / "task.json"),
        "worker_exit_sha256": pipeline.sha(folder / "worker_exit.json"),
        "verification": pipeline.verify_outputs(stage, controller.probe)}
    pipeline.write(folder / "phase_receipt.json", receipt)
    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("reexecution")))
    assert controller.run_phase(stage, 0) == receipt
    pipeline.write(folder / "worker_exit.json", {"passed": False})
    with pytest.raises(ValueError, match="process evidence changed"):
        controller.run_phase(stage, 0)


def test_failed_phase_is_preserved_and_never_retried(tmp_path, monkeypatch):
    controller = fake_controller(tmp_path)
    stage = pipeline.STAGES[0]
    folder = controller.directory / "phases" / stage[0]
    task = phase_task(controller, stage)
    pipeline.write(folder / "task.json", task)
    pipeline.write(folder / "worker_exit.json", {"passed": False, "task_sha256": pipeline.sha(folder / "task.json"),
        "source_sha256": controller.original_source_sha256, "return_code": 7})
    sentinel = controller.root / "already_completed_model.pt"
    sentinel.write_bytes(b"valuable-learning-state")
    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("retry")))
    with pytest.raises(RuntimeError, match="did not pass"):
        controller.run_phase(stage, 0)
    assert sentinel.read_bytes() == b"valuable-learning-state"
    state = pipeline.read(controller.directory / "state.json")
    assert not state["automatic_retry"] and not state["next_phase_started"]


def test_timeout_marks_anomaly_without_killing_active_learning(tmp_path, monkeypatch):
    controller = fake_controller(tmp_path)
    controller.limit_at = 0
    monkeypatch.setattr(pipeline.os, "kill", lambda *a, **k: (_ for _ in ()).throw(AssertionError("kill forbidden")))
    active = {"pid": 123, "identity": {"pid": 123, "start_ticks": 10}}
    with pytest.raises(pipeline.MonitorLimitReached):
        controller.check_limit(pipeline.STAGES[2], active)
    anomaly = pipeline.read(controller.directory / "timeout_anomaly.json")
    assert not anomaly["learning_process_killed"] and not anomaly["state_discarded"]
    assert not anomaly["automatic_next_phase_started"] and anomaly["active_process"] == active


def test_probe_source_copy_is_idempotent_and_never_overwrites(tmp_path):
    root = tmp_path / "new"
    (root / "upstream").mkdir(parents=True)
    (root / "upstream/reference.py").write_text("pinned")
    (root / "upstream/README").write_text("author")
    probe = root / "probe/unique1024"
    one = pipeline.copy_probe_inputs(root, probe)
    assert pipeline.copy_probe_inputs(root, probe) == one
    (root / "upstream/reference.py").write_text("changed")
    with pytest.raises(ValueError, match="rather than overwrite"):
        pipeline.copy_probe_inputs(root, probe)
    assert (probe / "upstream/reference.py").read_text() == "pinned"


def test_path_escape_and_private_module_execution_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="relative research"):
        pipeline.safe_child(tmp_path, "../outside")
    source = tmp_path / "source"
    p = source / pipeline.SOURCE_RELATIVE
    p.parent.mkdir(parents=True)
    shutil.copyfile(pipeline.__file__, p)
    task = {"command": [sys.executable, "-m", "production.orders", "fit", "--root", "anything"],
        "cwd": str(source), "controller_source_sha256": pipeline.sha(p)}
    path = tmp_path / "task.json"
    pipeline.write(path, task)
    with pytest.raises(ValueError, match="two declared research modules"):
        pipeline.validate_worker_task(task, pipeline.sha(path), path)


def test_gpu_monitor_records_only_own_processes_and_no_arguments(monkeypatch):
    def output(command, **kwargs):
        if "--query-compute-apps=pid,gpu_uuid,used_memory" in command:
            return "10, GPU-A, 512\n20, GPU-B, 999\n"
        return "0, GPU-A, Tesla V100, 97, 14000, 2000\n1, GPU-B, Tesla V100, 96, 13000, 3000\n"
    monkeypatch.setattr(pipeline.subprocess, "check_output", output)
    result = pipeline.gpu_snapshot({10})
    assert len(result["devices"]) == 2
    assert result["own_compute_processes"] == [{"pid": 10, "gpu_uuid": "GPU-A", "used_memory_mib": "512"}]
    assert "args" not in json.dumps(result) and "command" not in json.dumps(result)


def test_atomic_exclusive_receipt_cannot_replace_existing_evidence(tmp_path):
    path = tmp_path / "receipt.json"
    pipeline.write(path, {"first": True}, exclusive=True)
    with pytest.raises(FileExistsError):
        pipeline.write(path, {"overwritten": True}, exclusive=True)
    assert pipeline.read(path) == {"first": True}
    assert not list(tmp_path.glob("*.tmp"))


def test_resource_planning_is_bounded_and_leaves_real_memory_margin():
    records = [{"peak_cuda_reserved_bytes": 1024 ** 3, "current_process_gpu_memory_mib": 1500,
                "peak_rss_bytes": 2 * 1024 ** 3} for _ in range(2)]
    devices = [{"memory_free_mib": "16000"}, {"memory_free_mib": "15000"}]
    result = pipeline.plan_formal_resources(records, devices, 80 * 1024 ** 3, 77, 16)
    assert result["estimated_worker_gpu_mib"] == 1884
    assert result["selected_workers_per_device"] == 6
    assert result["selected_workers_per_device"] * 1884 + 2048 <= 15000
    assert not result["learning_recipe_changed"] and not result["environment_steps_changed"]


def test_resource_planning_respects_host_ram_and_cli_cap():
    records = [{"peak_cuda_reserved_bytes": 256 * 1024 ** 2, "current_process_gpu_memory_mib": 512,
                "peak_rss_bytes": 4 * 1024 ** 3} for _ in range(2)]
    devices = [{"memory_free_mib": "16000"}, {"memory_free_mib": "16000"}]
    host = pipeline.plan_formal_resources(records, devices, 20 * 1024 ** 3, 77, 16)
    assert host["selected_workers_per_device"] == 2
    cap = pipeline.plan_formal_resources(records, devices, 80 * 1024 ** 3, 77, 1)
    assert cap["selected_workers_per_device"] == 1
    with pytest.raises(RuntimeError, match="Insufficient free resources"):
        pipeline.plan_formal_resources(records, [{"memory_free_mib": "2200"}] * 2,
                                       80 * 1024 ** 3, 77, 16)


def test_worker_records_real_failure_and_uses_frozen_cwd(tmp_path, monkeypatch):
    controller = fake_controller(tmp_path)
    task = phase_task(controller, pipeline.STAGES[0])
    folder = controller.directory / "phases/probe_prepare"
    path = folder / "task.json"
    pipeline.write(path, task)
    observed = {}

    class Child:
        pid = os.getpid()
        def wait(self):
            return 19

    def spawn(command, **kwargs):
        observed.update(command=command, **kwargs)
        return Child()

    monkeypatch.setattr(pipeline.subprocess, "Popen", spawn)
    assert pipeline.phase_worker(path, pipeline.sha(path)) == 1
    result = pipeline.read(folder / "worker_exit.json")
    assert result["return_code"] == 19 and not result["passed"]
    assert str(observed["cwd"]) == task["cwd"]
    assert observed["env"]["PYTHONPATH"] == task["cwd"]
    assert "shell" not in observed
