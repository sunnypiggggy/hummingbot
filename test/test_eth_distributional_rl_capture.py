"""Synthetic-only, stdlib delivery checks; no market or learner opens."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import types

import pytest


ROOT = Path(__file__).resolve().parents[1]
STUDY = "eth_dsact_redq_30seeds_20261113"
HELPERS = ROOT / "results/backtests" / STUDY / "full_capture_helpers"


def module(path):
    result = types.ModuleType("_capture_test_" + path.stem)
    result.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), "exec"), result.__dict__)
    return result


@pytest.fixture
def api():
    return (module(ROOT / "scripts/export_eth_distributional_rl_progress.py"),
            module(HELPERS / "export_full_results.py"), module(HELPERS / "import_results.py"))


def put(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = value if isinstance(value, bytes) else (json.dumps(value, sort_keys=True) + "\n").encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def progress_root(tmp_path):
    root = tmp_path / STUDY
    root.mkdir()
    put(root, "protocol.json", {"groups": ["sac", "dsact", "redq"], "frozen": True})
    put(root, "pipeline/state.json", {"status": "FAILED", "phase": "formal_fit", "detail": "synthetic failure"})
    put(root, "models/redq/seed0/progress.json", {"environment_steps": 1024})
    put(root, "models/redq/seed0/manifest.json", {"frozen": "model"})
    put(root, "models/dsact/seed0/failed.json", {"error_type": "SyntheticError", "error": "not hidden"})
    put(root, "pipeline/phases/formal_fit/worker_active.json", {"pid": 123})
    put(root, "independent_training_audit.json", {"passed": False, "uninterpreted_statistics": {"hidden": 42}})
    put(root, "upstream/redq/LICENSE", b"synthetic license evidence\n")
    put(root, "frozen_source/source.py", b"# synthetic source\n")
    put(root, "accounts/hidden/summary.json", b"FORBIDDEN FINANCIAL SUMMARY")
    put(root, "evaluation_summary.json", b"FORBIDDEN FINANCIAL SUMMARY")
    put(root, "models/redq/seed0/checkpoint.pt", b"FORBIDDEN CHECKPOINT")
    put(root, "report/owner.json", b"PRIVATE LOCAL REPORT")
    put(root, "adapter_tests/secret.json", b"EXCLUDED TEST DATA")
    put(root, "packaging/validation_summary.json", b"FORBIDDEN NESTED FINANCIAL")
    put(root, "frozen_source/accounts/hidden/summary.json", b"FORBIDDEN NESTED ACCOUNT")
    return root


def make_progress(api, root, output):
    receipt = api[0].export_progress(root, output)
    return receipt, api[1].verify_archive(output, include_manifest=True)["manifest"]


def forged_progress(api, root, output, bodies):
    p, e, _ = api
    manifest = {"schema": p.SCHEMA, "source_root": str(root), "financial_summaries_read": False,
                "financial_statistics_parsed": False, "checkpoint_or_replay_read": False,
                "account_files_read": False, "files": {n: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)} for n, b in bodies.items()}}
    with tarfile.open(output, "w:gz") as archive:
        for name, body in [*bodies.items(), (p.MANIFEST, json.dumps(manifest).encode())]:
            info = tarfile.TarInfo(name)
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    return e.sha_file(output)


def test_progress_never_opens_financial_or_checkpoint_and_preserves_failures(api, tmp_path, monkeypatch):
    p, e, _ = api
    root = progress_root(tmp_path)
    before = files(root)
    original = p.read_stable
    opened = []

    def guarded(root, relative):
        assert not relative.startswith("accounts/") and not relative.endswith("_summary.json")
        assert not relative.endswith((".pt", ".zip", ".npz"))
        opened.append(relative)
        return original(root, relative)

    monkeypatch.setattr(p, "read_stable", guarded)
    # Raw audit bytes must not be JSON-decoded into financial/statistical values.
    with monkeypatch.context() as patch:
        patch.setattr(p.json, "loads", lambda *a, **k: (_ for _ in ()).throw(AssertionError("Unexpected JSON parsing")))
        receipt = p.export_progress(root, tmp_path / "progress.tar.gz")
    manifest = e.verify_archive(tmp_path / "progress.tar.gz", include_manifest=True)["manifest"]
    assert files(root) == before
    assert manifest["financial_summaries_read"] is manifest["financial_statistics_parsed"] is False
    assert manifest["checkpoint_or_replay_read"] is manifest["account_files_read"] is False
    assert manifest["cross_file_atomic_snapshot"] is False
    assert "pipeline/state.json" in manifest["copied_failure_markers"]
    assert "independent_training_audit.json" in manifest["copied_failure_markers"]
    assert "models/dsact/seed0/failed.json" in manifest["copied_failure_markers"]
    assert "models/redq/seed0/complete.json" in manifest["missing_paths"]
    assert receipt["files"] == len(opened) == len(manifest["files"])


def test_progress_existing_capture_and_source_read_errors_fail_explicitly(api, tmp_path, monkeypatch):
    p, _, _ = api
    root = progress_root(tmp_path)
    output = tmp_path / "capture.tar.gz"
    p.export_progress(root, output)
    with pytest.raises(ValueError, match="Existing"):
        p.export_progress(root, output)
    original = p.read_stable

    def fails(root, name):
        if name == "pipeline/state.json":
            raise PermissionError("synthetic inaccessible evidence")
        return original(root, name)

    monkeypatch.setattr(p, "read_stable", fails)
    with pytest.raises(PermissionError):
        p.export_progress(root, tmp_path / "failed.tar.gz")
    assert not (tmp_path / "failed.tar.gz").exists()


def test_progress_safe_import_backups_original_bytes_and_keeps_report(api, tmp_path):
    _, _, importer = api
    root = progress_root(tmp_path)
    archive = tmp_path / "progress.tar.gz"
    receipt, _ = make_progress(api, root, archive)
    destination = tmp_path / "mirror"
    destination.mkdir()
    put(destination, "protocol.json", (root / "protocol.json").read_bytes())
    put(destination, "pipeline/state.json", b"old state")
    put(destination, "models/redq/seed0/progress.json", b"old progress")
    put(destination, "report/owner.json", b"USER REPORT OWNER")
    before = files(destination)
    plan = importer.import_results(archive, destination, receipt["archive_sha256"], plan_only=True)
    assert plan["mutable_replacements"] == 2 and files(destination) == before
    result = importer.import_results(archive, destination, receipt["archive_sha256"])
    assert result["import_complete"] and (destination / "report/owner.json").read_bytes() == before["report/owner.json"]
    backup = Path(result["backup_directory"])
    backups = json.loads((backup / "backup_manifest.json").read_text())["files"]
    for name in ("pipeline/state.json", "models/redq/seed0/progress.json"):
        assert (backup / "original" / name).read_bytes() == before[name]
        assert backups[name]["sha256"] == hashlib.sha256(before[name]).hexdigest()
    again = importer.import_results(archive, destination, receipt["archive_sha256"], plan_only=True)
    assert again["new_files"] == again["mutable_replacements"] == 0


@pytest.mark.parametrize("name", ["protocol.json", "models/redq/seed0/manifest.json", "pipeline/phases/formal_fit/worker_active.json"])
def test_immutable_conflicts_are_rejected_before_any_local_write(api, tmp_path, name):
    root = progress_root(tmp_path)
    archive = tmp_path / "progress.tar.gz"
    receipt, _ = make_progress(api, root, archive)
    destination = tmp_path / "mirror"
    destination.mkdir()
    put(destination, name, b"different owner evidence")
    before = files(destination)
    with pytest.raises(ValueError, match="frozen"):
        api[2].import_results(archive, destination, receipt["archive_sha256"])
    assert files(destination) == before
    assert not (destination / "capture_imports").exists()


@pytest.mark.parametrize("name", ["../escape", "/escape", "accounts/any/summary.json", "report/owner.json", "models/bro_fast/seed0/progress.json",
                                 "packaging/validation_summary.json", "frozen_source/accounts/a/summary.json"])
def test_progress_import_rejects_escape_and_nonmetadata_members(api, tmp_path, name):
    root = tmp_path / STUDY
    root.mkdir()
    archive = tmp_path / "forged.tar.gz"
    expected = forged_progress(api, root, archive, {name: b"payload"})
    destination = tmp_path / "mirror"
    destination.mkdir()
    with pytest.raises(ValueError):
        api[2].import_results(archive, destination, expected)
    assert not list(destination.iterdir())


def test_wrong_archive_sha_and_windows_aliases_fail_before_write(api, tmp_path):
    root = progress_root(tmp_path)
    archive = tmp_path / "progress.tar.gz"
    make_progress(api, root, archive)
    destination = tmp_path / "mirror"
    destination.mkdir()
    with pytest.raises(ValueError, match="receipt SHA256"):
        api[2].import_results(archive, destination, "0" * 64)
    alias = tmp_path / "case.tar.gz"
    expected = forged_progress(api, root, alias, {"upstream/redq/A.json": b"a", "upstream/redq/a.json": b"b"})
    with pytest.raises(ValueError, match="collision"):
        api[2].import_results(alias, destination, expected)
    assert not list(destination.iterdir())


@pytest.mark.parametrize("name", ["REPORT/owner.json", "CAPTURE_BACKUP/private.json", "INCOMING_old/archive.tar.gz", "adapter_TESTS/test.json"])
def test_full_inclusion_exclusions_are_case_insensitive_on_windows(api, name):
    assert not api[1].included(name, "eth-distributional-rl-full-export-v1")


def test_progress_source_and_destination_links_are_never_followed(api, tmp_path):
    root = progress_root(tmp_path)
    link = root / "models/redq/seed0/progress.json"
    link.unlink()
    try:
        link.symlink_to(root / "accounts/hidden/summary.json")
    except OSError:
        pytest.skip("Symlink privilege is unavailable on this Windows host")
    with pytest.raises(ValueError, match="link"):
        api[0].export_progress(root, tmp_path / "link.tar.gz")
    link.unlink()
    put(root, "models/redq/seed0/progress.json", {"environment_steps": 1})
    archive = tmp_path / "progress.tar.gz"
    receipt, _ = make_progress(api, root, archive)
    destination = tmp_path / "mirror"
    destination.mkdir()
    (destination / "models").symlink_to(root / "models", target_is_directory=True)
    with pytest.raises(ValueError, match="link"):
        api[2].import_results(archive, destination, receipt["archive_sha256"])


def complete_root(api, tmp_path):
    """Synthetic90-model/360-account hash chain; no financial or tensor data."""
    e = api[1]
    root = tmp_path / STUDY
    root.mkdir()
    groups, seeds, probe_prefix = e.GROUPS, list(range(30)), "probe/unique1024/"
    source_sha = hashlib.sha256(b"# fixed synthetic source\n").hexdigest()
    upstream_sha = hashlib.sha256(b"# fixed synthetic upstream\n").hexdigest()
    for prefix in ("", probe_prefix):
        put(root, prefix + "frozen_source/source.py", b"# fixed synthetic source\n")
        put(root, prefix + "upstream/reference.py", b"# fixed synthetic upstream\n")
    common = {"schema": "ethusdt-dsact-redq-fixed-recipes-v1", "groups": list(groups),
              "source_sha256": {"source.py": source_sha}, "vendor_sha256": {},
              "upstream_sha256": {"upstream/reference.py": upstream_sha},
              "dataset": {"path": "/external/dataset"}, "parent": {"directory": "/historical"}}
    original = {str(seed): {"directory": f"/historical/models/sac/seed{seed}"} for seed in seeds}

    def models(prefix, protocol_sha, population):
        result, source_files, new_bindings = {}, {}, {}
        for group in groups:
            for seed in population:
                folder = f"{prefix}models/{group}/seed{seed}/"
                body = (group + str(seed)).encode()
                checkpoint = "model.zip" if group == "sac" else "checkpoint.pt"
                cp = put(root, folder + checkpoint, body)
                if group == "sac":
                    model = {"original_checkpoint_reused": True, "new_training": False,
                             "model_file": checkpoint, "model_sha256": cp}
                else:
                    model = {"full_training_state_saved": True, "new_training": True,
                             "protocol_sha256": protocol_sha, "checkpoint_files_sha256": {checkpoint: cp}}
                mh = put(root, folder + "manifest.json", model)
                done = put(root, folder + "complete.json", {"passed": True, "manifest_sha256": mh})
                record = put(root, folder + "record.json", {"origin": group, "seed": seed})
                result[f"{group}/seed{seed}"] = mh
                for name, sha in ((checkpoint, cp), ("manifest.json", mh), ("complete.json", done), ("record.json", record)):
                    if group == "sac":
                        source_files[f"/historical/models/sac/seed{seed}/" + name] = sha
                    else:
                        new_bindings[folder + name] = sha
        return e.digest(result), source_files, new_bindings

    pp = {**common, "seeds": [0], "steps": 1024, "original_sac_models": {"0": original["0"]}}
    pps = put(root, probe_prefix + "protocol.json", pp)
    put(root, probe_prefix + "protocol_receipt.json", {"sha256": pps})
    pms, sac_source, bindings = models(probe_prefix, pps, [0])
    pfit = put(root, probe_prefix + "fit_complete.json", {"passed": True, "protocol_sha256": pps, "models": 2, "model_set_sha256": pms})
    put(root, probe_prefix + "fit_launch.json", {"protocol_sha256": pps})
    put(root, probe_prefix + "baseline_reuse.json", {"passed": True, "protocol_sha256": pps, "models": 1,
                                                  "accounts": 0, "source_files_sha256": sac_source})
    pbounds = {name[len(probe_prefix):]: sha for name, sha in bindings.items()}
    pbounds.update({"protocol.json": pps, "fit_complete.json": pfit})
    pas = put(root, probe_prefix + "independent_probe_audit.json", {"passed": True, "protocol_sha256": pps,
                     "model_set_sha256": pms, "bound_files_sha256": pbounds})
    cases = [{"run_id": f"sac__seed{s}__{w}__{c}", "directory": f"/historical/accounts/sac__seed{s}__{w}__{c}"}
             for s in seeds for w in ("validation", "evaluation") for c in ("base", "stress")]
    p = {**common, "seeds": seeds, "steps": 32768, "original_sac_models": original, "baseline_cases": cases,
         "technical_probe": {"protocol_sha256": pps, "audit_sha256": pas}}
    ps = put(root, "protocol.json", p)
    put(root, "protocol_receipt.json", {"sha256": ps})
    ms, baseline_source, train_bindings = models("", ps, seeds)
    fit_sha = put(root, "fit_complete.json", {"passed": True, "protocol_sha256": ps, "models": 60, "model_set_sha256": ms})
    put(root, "fit_launch.json", {"protocol_sha256": ps})
    train_bindings.update({"fit_complete.json": fit_sha, "protocol.json": ps})
    ts = put(root, "independent_training_audit.json", {"passed": True, "protocol_sha256": ps, "model_set_sha256": ms,
        "private_requests": 0, "real_orders": 0, "fit_complete_sha256": fit_sha, "probe_audit_sha256": pas,
        "bound_files_sha256": train_bindings})
    audits = {}
    for window in ("validation", "evaluation"):
        rows, bounds = [], {}
        for group in groups:
            for seed in seeds:
                for scenario in ("base", "stress"):
                    run = f"{group}__seed{seed}__{window}__{scenario}"
                    name = "accounts/" + run + "/evidence.json"
                    sha = put(root, name, {"synthetic": True, "run": run})
                    bounds[name] = sha
                    rows.append({"group": group, "seed": seed, "scenario": scenario})
                    if group == "sac":
                        baseline_source["/historical/accounts/" + run + "/evidence.json"] = sha
        ss = put(root, window + "_summary.json", rows)
        bounds[window + "_summary.json"] = ss
        put(root, window + "_complete.json", {"passed": True, "protocol_sha256": ps, "accounts": 180, "summary_sha256": ss})
        put(root, window + "_resource_plan.json", {"synthetic": True})
        audit = {"passed": True, "protocol_sha256": ps, "model_set_sha256": ms, "private_requests": 0, "real_orders": 0,
                 "training_audit_sha256": ts, window + "_summary_sha256": ss, "bound_files_sha256": bounds}
        if window == "evaluation":
            audit["validation_audit_sha256"] = audits["validation"]
        audits[window] = put(root, "independent_" + ("validation" if window == "validation" else "final") + "_audit.json", audit)
    put(root, "baseline_reuse.json", {"passed": True, "protocol_sha256": ps, "models": 30, "accounts": 120,
                                     "source_files_sha256": baseline_source})
    zero = "0" * 64
    plan_sha = put(root, "pipeline/plan.json", {"phases": list(e.PHASES), "controller_source_sha256": zero})
    put(root, "pipeline/plan_receipt.json", {"sha256": plan_sha})
    resource_sha = put(root, "pipeline/resource_plan.json", {"synthetic": True})
    put(root, "pipeline/resource_plan_receipt.json", {"sha256": resource_sha})
    previous, receipts = None, {}
    for phase in e.PHASES:
        prefix = "pipeline/phases/" + phase + "/"
        task_sha = put(root, prefix + "task.json", {"phase": phase})
        log_sha = put(root, prefix + "command.log", b"synthetic process log\n")
        exit_sha = put(root, prefix + "worker_exit.json", {"passed": True, "return_code": 0, "source_unchanged": True,
                            "task_sha256": task_sha, "source_sha256": zero, "log_sha256": log_sha})
        dependency = {"pipeline_plan": plan_sha}
        if previous:
            dependency.update(previous_phase=previous, previous_receipt_sha256=receipts[previous])
        receipts[phase] = put(root, prefix + "phase_receipt.json", {"passed": True, "phase": phase, "plan_sha256": plan_sha,
            "scope": "probe" if phase.startswith("probe_") else "formal", "dependency": dependency,
            "task_sha256": task_sha, "worker_exit_sha256": exit_sha,
            "verification": {"protocol_sha256": pps if phase.startswith("probe_") else ps, "outputs_sha256": {}}})
        previous = phase
    put(root, "pipeline/complete.json", {"passed": True, "formal_protocol_sha256": ps, "probe_protocol_sha256": pps,
        "new_models": 60, "reused_models": 30, "formal_accounts": 360, "private_requests": 0, "real_orders": 0,
        "production_changes": False, "final_audit_sha256": audits["evaluation"], "plan_sha256": plan_sha,
        "phases": 12, "phase_receipts_sha256": receipts, "resource_plan_sha256": resource_sha, "controller_source_sha256": zero})
    put(root, "pipeline/state.json", {"status": "COMPLETE"})
    return root


def test_full_gate_export_and_safe_import_of_complete90_models360_accounts(api, tmp_path, monkeypatch):
    _, e, importer = api
    root = complete_root(api, tmp_path)
    put(root, "report/owner.json", b"EXCLUDED REPORT")
    put(root, "adapter_tests/large.bin", b"EXCLUDED TEST")
    put(root, "finalization_export/active.log", b"EXCLUDED DELIVERY WORKFLOW")
    put(root, "capture_backup/private.json", b"EXCLUDED PRIVATE BACKUP")
    archive = tmp_path / "full.tar.gz"
    receipt = e.export(root, archive)
    assert receipt["verified"] and receipt["models"] == 90 and receipt["formal_accounts"] == 360
    manifest = e.verify_archive(archive, include_manifest=True)["manifest"]
    assert all(not e.excluded(name) for name in manifest["files"])
    assert "models/redq/seed29/checkpoint.pt" in manifest["files"]
    assert "validation_resource_plan.json" in manifest["files"]
    destination = tmp_path / "mirror"
    destination.mkdir()
    put(destination, "report/owner.json", b"USER REPORT")
    put(destination, "pipeline/state.json", b"old state")
    result = importer.import_results(archive, destination, receipt["archive_sha256"], capture_id="fixed-final-run")
    assert result["import_complete"] and Path(result["receipt_path"]).is_file()
    assert result["final_audit_sha256"] == receipt["final_audit_sha256"]
    assert (destination / "report/owner.json").read_bytes() == b"USER REPORT"
    with monkeypatch.context() as patch:
        patch.setattr(importer.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=0))
        assert importer.import_results(archive, destination, receipt["archive_sha256"], capture_id="fixed-final-run") == result


@pytest.mark.parametrize("mutation", ["missing_final", "failed_model", "failed_probe", "probe_sac_record", "checkpoint", "frozen_source"])
def test_full_export_refuses_missing_failure_and_audit_bound_byte_changes(api, tmp_path, mutation):
    e = api[1]
    root = complete_root(api, tmp_path)
    if mutation == "missing_final":
        (root / "independent_final_audit.json").unlink()
    elif mutation == "failed_model":
        put(root, "models/dsact/seed0/failed.json", {"error": "synthetic"})
    elif mutation == "failed_probe":
        put(root, "probe/unique1024/models/redq/seed0/failed.json", {"error": "synthetic"})
    elif mutation == "probe_sac_record":
        put(root, "probe/unique1024/models/sac/seed0/record.json", b"changed after audit")
    elif mutation == "checkpoint":
        put(root, "models/redq/seed1/checkpoint.pt", b"changed after audit")
    elif mutation == "frozen_source":
        put(root, "frozen_source/source.py", b"changed after audit")
    archive = tmp_path / "refused.tar.gz"
    with pytest.raises((ValueError, OSError)):
        e.export(root, archive)
    assert not archive.exists() and not Path(str(archive) + ".receipt.json").exists()
