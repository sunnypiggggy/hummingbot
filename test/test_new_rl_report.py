"""Report safety/aggregation tests; fabricated fixtures never become report inputs."""
from copy import deepcopy
import json
from pathlib import Path
import hashlib
import tarfile

import pytest

from sac_runtime import new_rl_report as report
from scripts.export_eth_new_rl_progress import export_progress


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def protocol():
    return {"role": "formal30seed_fixed_recipe_comparison", "groups": list(report.GROUPS), "seeds": list(range(30)),
            "steps": 32768, "symbol": "ETHUSDT", "capital": 10000, "costs": report.COSTS,
            "protective_stop": False, "filters_enabled": False, "seed_selection": False, "parameter_search": False,
            "test_year_already_observed": True, "fresh_holdout": False, "recipes": {}, **report.SPLITS}


def install_protocol(root):
    dump(root / "protocol.json", protocol())
    dump(root / "protocol_receipt.json", {"sha256": report.sha(root / "protocol.json")})


def test_pending_preview_does_not_parse_annual_values_or_zero_fill(tmp_path, monkeypatch):
    dump(tmp_path / "WORK_STATE.json", {"status": "TRAINING", "training_started": True})
    (tmp_path / "evaluation_summary.json").write_text("this must never be parsed", encoding="utf-8")
    original = report.Inputs.load

    def guarded(self, relative, expected=None):
        assert str(relative) != "evaluation_summary.json"
        return original(self, relative, expected)

    monkeypatch.setattr(report.Inputs, "load", guarded)
    snapshot, manifest = report.reviewed_snapshot(tmp_path)
    assert manifest["annual_financial_values_read"] is False
    assert snapshot["queries"]["evaluation_accounts"]["rows"] == []
    assert snapshot["queries"]["evaluation_groups"]["rows"] == []
    assert all(row["net_return"] is None and row["max_drawdown"] is None for row in snapshot["queries"]["progress"]["rows"])


def test_final_cannot_export_pending_results(tmp_path):
    dump(tmp_path / "WORK_STATE.json", {"status": "WAITING"})
    with pytest.raises(ValueError, match="Final export"):
        report.reviewed_snapshot(tmp_path, final=True)


def test_observed_year_cannot_be_relabeled_holdout(tmp_path):
    install_protocol(tmp_path)
    p = protocol()
    p["fresh_holdout"] = True
    dump(tmp_path / "protocol.json", p)
    dump(tmp_path / "protocol_receipt.json", {"sha256": report.sha(tmp_path / "protocol.json")})
    with pytest.raises(ValueError, match="observed year"):
        report.fixed_protocol(report.Inputs(tmp_path))


def test_path_escape_rejected(tmp_path):
    with pytest.raises(ValueError, match="task's copied evidence"):
        report.Inputs(tmp_path).path("../another-study/summary.json")


def install_gate_chain(root):
    install_protocol(root)
    inputs = report.Inputs(root)
    p = report.fixed_protocol(inputs)
    for group in p["groups"]:
        for seed in p["seeds"]:
            dump(root / f"models/{group}/seed{seed}/manifest.json", {"group": group, "seed": seed})
    dump(root / "fit_complete.json", {"passed": True})
    common = {"passed": True, "protocol_sha256": report.sha(root / "protocol.json"),
              "model_set_sha256": report.model_set_hash(inputs, p), "bound_files_sha256": {}}
    dump(root / "independent_training_audit.json", {**common, "fit_complete_sha256": report.sha(root / "fit_complete.json")})
    dump(root / "validation_summary.json", [])
    dump(root / "independent_validation_audit.json", {**common, "validation_summary_sha256": report.sha(root / "validation_summary.json"),
         "training_audit_sha256": report.sha(root / "independent_training_audit.json")})
    dump(root / "evaluation_summary.json", [])
    dump(root / "independent_final_audit.json", {**common, "evaluation_summary_sha256": report.sha(root / "evaluation_summary.json"),
         "training_audit_sha256": report.sha(root / "independent_training_audit.json"),
         "validation_audit_sha256": report.sha(root / "independent_validation_audit.json")})
    return p


@pytest.mark.parametrize("changed", ["models/td7/seed17/manifest.json", "validation_summary.json", "evaluation_summary.json", "fit_complete.json"])
def test_final_gate_rejects_any_changed_dependency(tmp_path, changed):
    p = install_gate_chain(tmp_path)
    assert report.audit_gate(report.Inputs(tmp_path), p, "final")["passed"] is True
    dump(tmp_path / changed, {"tampered": True})
    with pytest.raises(ValueError):
        report.audit_gate(report.Inputs(tmp_path), p, "final")


def financial_fixture(root):
    raw, audited = [], []
    for group in report.GROUPS:
        for seed in range(30):
            for cost in report.COSTS:
                ret = (seed - 15) / 100
                run_id = f"{group}__seed{seed}__evaluation__{cost}"
                summary = {"group": group, "seed": seed, "scenario": cost, "run_id": run_id, "net_return": ret,
                           "max_drawdown": -.2, "final_equity": 10000 * (1 + ret), "fees": 1, "fills": 2, "turnover": 1}
                slice_row = {"period": "2025-10", "start": report.SPLITS["evaluation"][0], "end_exclusive": report.SPLITS["evaluation"][1],
                             "complete_days": 365, "partial_calendar_period": True, "net_return": ret}
                stability = {"longest_underwater_hours": 48, "average_exposure": .5, "active_days": 2,
                             "idle_days": 363, "all_cash_hours": 1, "worst_rolling30d_return": -.1,
                             "monthly_slices": [slice_row], "quarterly_slices": [{**slice_row, "period": "2025-Q4"}]}
                raw.append(summary)
                audited.append({"run_id": run_id, "summary": summary, "stability": stability})
    dump(root / "evaluation_summary.json", raw)
    return raw, {"accounts": audited}


def test_all_seed_population_and_continuous_slices(tmp_path):
    raw, audit = financial_fixture(tmp_path)
    accounts, slices = report.financial_rows(report.Inputs(tmp_path), "evaluation", audit)
    assert len(accounts) == 240 and len(slices) == 480
    assert accounts[0]["underwater_days"] == 2
    assert len(report.period_groups(slices)) == 16
    raw[0] = deepcopy(raw[1])  # Repeat a record while preserving total row count.
    dump(tmp_path / "evaluation_summary.json", raw)
    with pytest.raises(ValueError, match="Missing, duplicate"):
        report.financial_rows(report.Inputs(tmp_path), "evaluation", audit)


def test_calendar_compounding_or_null_value_cannot_be_hidden(tmp_path):
    raw, audit = financial_fixture(tmp_path)
    audit["accounts"][0]["stability"]["monthly_slices"][0]["net_return"] += .01
    with pytest.raises(ValueError, match="calendar product"):
        report.financial_rows(report.Inputs(tmp_path), "evaluation", audit)
    raw, audit = financial_fixture(tmp_path)
    raw[0]["net_return"] = None
    dump(tmp_path / "evaluation_summary.json", raw)
    with pytest.raises(ValueError, match="Missing/nonfinite"):
        report.financial_rows(report.Inputs(tmp_path), "evaluation", audit)


def test_quantile_and_lower_tail_are_fixed_full30_distribution():
    values = list(range(30))
    got = report.distribution(values)
    assert got["median"] == 14.5
    assert got["p10"] == pytest.approx(2.9)
    assert got["p05"] == pytest.approx(1.45)
    assert got["bottom3_mean"] == 1
    with pytest.raises(ValueError, match="All30"):
        report.distribution(values[:29])


def test_original_sac_import_duration_is_not_reported_as_training_time(tmp_path):
    prefix = tmp_path / "models/sac/seed0"
    dump(prefix / "manifest.json", {"steps": 32768, "parameters": {"gamma": .995}})
    dump(prefix / "record.json", {"elapsed_seconds": 999, "scope": "import/certification only",
         "counters": {"environment_steps": 32768, "gradient_update_rounds": 32256,
                      "optimizer_steps": {"actor": 32256, "critic": 32256}}})
    rows, _ = report.actual_models(report.Inputs(tmp_path), None)
    assert rows[0]["elapsed_seconds"] is None
    assert rows[0]["critic_optimizer_steps"] == 32256
    dump(prefix / "original_record.json", {"training": {"elapsed_seconds": 123}})
    rows, _ = report.actual_models(report.Inputs(tmp_path), None)
    assert rows[0]["elapsed_seconds"] == 123


@pytest.mark.parametrize("raw,steps,kind,records,partial", [
    (b'{\n  "environment_steps": 1024,\n  "counters": {"environment_steps": 1024}\n}\n', 1024, "json", 1, False),
    (b'{"actual_steps":512}\n{"actual_steps":1024}\n', 1024, "jsonl", 2, False),
    (b'{"actual_steps":512}\n{"actual_steps":1024}\n{"actual_steps":', 1024, "jsonl", 2, True),
    (b'{"counters":{"environment_steps":2048},"at_utc":"2026-11-12T12:00:00Z"}', 2048, "json", 1, False),
    (b'{"actual_steps":', None, "jsonl", 0, True),
    (b'', None, "empty", 0, False),
])
def test_progress_latest_complete_record(raw, steps, kind, records, partial):
    record, metadata = report.parse_progress(raw)
    assert report.progress_steps(record) == steps
    assert metadata == {"format": kind, "complete_records": records, "trailing_partial_line": partial}


@pytest.mark.parametrize("raw", [b'{"actual_steps":512}\nbroken\n{"actual_steps":1024}\n',
    b'{"actual_steps":1024}\n{"actual_steps":512}\n', b'{"actual_steps":512,"counters":{"environment_steps":1024}}'])
def test_corrupt_or_inconsistent_progress_is_not_silently_skipped(raw):
    with pytest.raises(ValueError):
        report.parse_progress(raw)


def test_progress_raw_sha_and_actual_step_count(tmp_path):
    path = tmp_path / "models/simba_sac/seed4/progress.json"
    path.parent.mkdir(parents=True)
    raw = b'{"at":"2026-11-12T12:00:00Z","actual_steps":512}\n{"at":"2026-11-12T12:01:00Z","actual_steps":1024}\n{"act'
    path.write_bytes(raw)
    inputs = report.Inputs(tmp_path)
    _, progress = report.actual_models(inputs, None)
    simba = next(row for row in progress if row["group"] == "simba_sac")
    assert simba["recorded_environment_steps"] == 1024
    assert simba["models_with_progress"] == 1 and simba["completed_models"] == 0
    assert simba["net_return"] is None and simba["max_drawdown"] is None
    capture = simba["progress_captures"][0]
    assert capture["source_sha256"] == hashlib.sha256(raw).hexdigest() == inputs.files[str(path)]
    assert capture["latest_record_at_utc"] == "2026-11-12T12:01:00Z"
    assert capture["collected_at_utc"] is not None
    assert capture["trailing_partial_line"] is True


def test_read_only_export_never_opens_financial_or_checkpoint_files(tmp_path, monkeypatch):
    root = tmp_path / "study"
    root.mkdir()
    dump(root / "WORK_STATE.json", {"status": "RUNNING"})
    progress_path = root / "models/simba_sac/seed0/progress.json"
    progress_path.parent.mkdir(parents=True)
    progress_path.write_bytes(b'{"actual_steps":512}\n{"actual_steps":1024}\n')
    forbidden = [root / "validation_summary.json", root / "evaluation_summary.json", root / "models/simba_sac/seed0/checkpoint.pt"]
    for path in forbidden:
        path.write_text("must not open", encoding="utf-8")
    original = Path.read_bytes

    def guarded(path):
        assert path not in forbidden
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    output = tmp_path / "progress.tar.gz"
    result = export_progress(root, output)
    assert result["financial_summaries_read"] is result["checkpoint_or_replay_read"] is False
    with tarfile.open(output) as archive:
        names = archive.getnames()
        assert set(names) == {"WORK_STATE.json", "models/simba_sac/seed0/progress.json", "progress_export_manifest.json"}
        manifest = json.load(archive.extractfile("progress_export_manifest.json"))
        assert manifest["files"]["models/simba_sac/seed0/progress.json"]["sha256"] == hashlib.sha256(original(progress_path)).hexdigest()
    inputs = report.Inputs(root)
    inputs.export_manifest = manifest
    state, capture = inputs.load_progress("models/simba_sac/seed0/progress.json")
    assert state["actual_steps"] == 1024
    assert capture["exported_capture"] is True
    assert capture["collected_at_utc"] == manifest["files"]["models/simba_sac/seed0/progress.json"]["captured_at_utc"]
    with pytest.raises(FileExistsError):
        export_progress(root, output)
    progress_path.write_bytes(b'{"actual_steps":2048}\n')
    with pytest.raises(ValueError, match="exported capture"):
        inputs.load_progress("models/simba_sac/seed0/progress.json")
