"""Report safety/aggregation tests; fabricated fixtures never become report inputs."""
from copy import deepcopy
import json
from pathlib import Path
import hashlib
import statistics
import sys
from types import ModuleType

import pytest

from sac_runtime import distributional_rl_report as report


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def protocol():
    return {"schema": "ethusdt-dsact-redq-fixed-recipes-v1", "new_groups": ["dsact", "redq"], "role": "formal30seed_fixed_recipe_comparison", "groups": list(report.GROUPS), "seeds": list(range(30)),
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


def test_import_directory_manifest_binds_real_remote_progress_capture_time(tmp_path):
    progress = tmp_path / "models/dsact/seed4/progress.json"
    dump(progress, {"environment_steps": 1024})
    captured = "2026-11-12T17:27:15+00:00"
    folder = tmp_path / "capture_imports/progress-capture"
    dump(folder / "complete.json", {"import_complete": True, "verified": True,
        "destination": str(tmp_path.resolve()), "completed_at_utc": "2026-11-12T17:28:05+00:00",
        "capture_schema": "eth-distributional-rl-progress-capture-v1"})
    dump(folder / "progress_export_manifest.json", {"schema": "eth-distributional-rl-progress-capture-v1",
        "completed_at_utc": "2026-11-12T17:27:16+00:00", "financial_summaries_read": False,
        "files": {"models/dsact/seed4/progress.json": {"sha256": report.sha(progress), "captured_at_utc": captured}}})
    assert not (tmp_path / "progress_export_manifest.json").exists()
    snapshot, evidence = report.reviewed_snapshot(tmp_path)
    assert snapshot["queries"]["research_status"]["rows"][0]["progress_collected_at_utc"] == "2026-11-12T17:27:16+00:00"
    record = evidence["progress_captures"]["models/dsact/seed4/progress.json"]
    assert record["exported_capture"] is True and record["collected_at_utc"] == captured


def test_latest_completed_full_import_does_not_reuse_old_progress_manifest(tmp_path):
    (tmp_path / "progress_export_manifest.json").write_text("stale manifest must not be parsed", encoding="utf-8")
    folder = tmp_path / "capture_imports/full-capture"
    dump(folder / "complete.json", {"import_complete": True, "verified": True,
        "destination": str(tmp_path.resolve()), "completed_at_utc": "2026-11-13T06:01:00+00:00",
        "capture_schema": "eth-distributional-rl-full-export-v1"})
    dump(folder / "full_export_manifest.json", {"schema": "eth-distributional-rl-full-export-v1",
        "completed_at_utc": "2026-11-13T06:00:00+00:00"})
    inputs = report.Inputs(tmp_path)
    report.capture_context(inputs)
    assert inputs.export_manifest is None
    assert inputs.source_capture_at_utc == "2026-11-13T06:00:00+00:00"
    assert str(tmp_path / "progress_export_manifest.json") not in inputs.files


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
    common = {"passed": True, "independent_implementation": True, "protocol_sha256": report.sha(root / "protocol.json"),
              "model_set_sha256": report.model_set_hash(inputs, p), "bound_files_sha256": {"protocol.json": report.sha(root / "protocol.json")}}
    dump(root / "independent_training_audit.json", {**common, "phase": "training", "fit_complete_sha256": report.sha(root / "fit_complete.json")})
    dump(root / "validation_summary.json", [])
    dump(root / "independent_validation_audit.json", {**common, "phase": "validation", "validation_summary_sha256": report.sha(root / "validation_summary.json"),
         "training_audit_sha256": report.sha(root / "independent_training_audit.json")})
    dump(root / "evaluation_summary.json", [])
    dump(root / "independent_final_audit.json", {**common, "phase": "final", "evaluation_summary_sha256": report.sha(root / "evaluation_summary.json"),
         "training_audit_sha256": report.sha(root / "independent_training_audit.json"),
         "validation_audit_sha256": report.sha(root / "independent_validation_audit.json")})
    return p


@pytest.mark.parametrize("changed", ["models/redq/seed17/manifest.json", "validation_summary.json", "evaluation_summary.json", "fit_complete.json"])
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
                stability = {"longest_underwater_hours": 48, "underwater_fraction": .5, "average_exposure": .5, "active_days": 2,
                             "idle_days": 363, "all_cash_hours": 1, "worst_rolling30d_return": -.1,
                             "monthly_slices": [slice_row], "quarterly_slices": [{**slice_row, "period": "2025-Q4"}]}
                raw.append(summary)
                audited.append({"run_id": run_id, "summary": summary, "stability": stability})
    dump(root / "evaluation_summary.json", raw)
    return raw, {"accounts": audited}


def test_all_seed_population_and_continuous_slices(tmp_path):
    raw, audit = financial_fixture(tmp_path)
    accounts, slices = report.financial_rows(report.Inputs(tmp_path), "evaluation", audit)
    assert len(accounts) == 180 and len(slices) == 360
    assert accounts[0]["underwater_days"] == 2
    assert len(report.period_groups(slices)) == 12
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
    path = tmp_path / "models/dsact/seed4/progress.json"
    path.parent.mkdir(parents=True)
    raw = b'{"at":"2026-11-12T12:00:00Z","actual_steps":512}\n{"at":"2026-11-12T12:01:00Z","actual_steps":1024}\n{"act'
    path.write_bytes(raw)
    inputs = report.Inputs(tmp_path)
    _, progress = report.actual_models(inputs, None)
    simba = next(row for row in progress if row["group"] == "dsact")
    assert simba["recorded_environment_steps"] == 1024
    assert simba["models_with_progress"] == 1 and simba["completed_models"] == 0
    assert simba["net_return"] is None and simba["max_drawdown"] is None
    capture = simba["progress_captures"][0]
    assert capture["source_sha256"] == hashlib.sha256(raw).hexdigest() == inputs.files[str(path)]
    assert capture["latest_record_at_utc"] == "2026-11-12T12:01:00Z"
    assert capture["collected_at_utc"] is not None
    assert capture["trailing_partial_line"] is True


def test_validation_pass_alone_never_parses_or_publishes_financial_summaries(tmp_path, monkeypatch):
    install_gate_chain(tmp_path)
    (tmp_path / "independent_final_audit.json").unlink()
    (tmp_path / "evaluation_summary.json").write_text("must not parse before final gate")
    original = report.Inputs.load
    def guarded(self, relative, expected=None):
        assert str(relative) not in ("validation_summary.json", "evaluation_summary.json")
        return original(self, relative, expected)
    monkeypatch.setattr(report.Inputs, "load", guarded)
    snapshot, evidence = report.reviewed_snapshot(tmp_path)
    assert evidence["annual_financial_values_read"] is False
    for window in ("validation", "evaluation"):
        assert snapshot["queries"][window + "_accounts"]["rows"] == []
        assert snapshot["queries"][window + "_groups"]["rows"] == []
    phases = {x["phase"]: x for x in snapshot["queries"]["audit_status"]["rows"]}
    assert phases["validation"]["passed"] is True and phases["final"]["passed"] is None


def test_failed_final_gate_remains_visible_without_financial_values(tmp_path):
    install_gate_chain(tmp_path)
    dump(tmp_path / "independent_final_audit.json", {"passed": False, "error": "synthetic audit failure"})
    snapshot, evidence = report.reviewed_snapshot(tmp_path)
    final = next(x for x in snapshot["queries"]["audit_status"]["rows"] if x["phase"] == "final")
    assert final["passed"] is False and "未通过" in final["detail"]
    assert evidence["annual_financial_values_read"] is False
    with pytest.raises(ValueError, match="has not passed"):
        report.reviewed_snapshot(tmp_path, final=True)


@pytest.mark.parametrize("field,value", [("phase", "validation"), ("independent_implementation", False), ("bound_files_sha256", {})])
def test_final_gate_rejects_wrong_identity_or_missing_binding(tmp_path, field, value):
    p = install_gate_chain(tmp_path)
    path = tmp_path / "independent_final_audit.json"
    audit = report.read(path); audit[field] = value; dump(path, audit)
    with pytest.raises(ValueError):
        report.audit_gate(report.Inputs(tmp_path), p, "final")


def complete_financial_chain(root):
    p = install_gate_chain(root)
    annual, audited = financial_fixture(root)
    # This fixture is a known synthetic arithmetic sequence, not a market return.
    known = {"median": -.005, "p10": -.121, "p05": -.1355, "min": -.15, "max": .14,
             "sample_std": statistics.stdev((seed - 15) / 100 for seed in range(30)), "bottom_3_mean": -.14}
    stats = {"groups": {group + "__" + cost: {"net_return": known} for group in report.GROUPS for cost in report.COSTS}}
    validation = deepcopy(annual)
    va = deepcopy(audited)
    for row in validation:
        row["run_id"] = row["run_id"].replace("__evaluation__", "__validation__")
    for case in va["accounts"]:
        case["run_id"] = case["run_id"].replace("__evaluation__", "__validation__")
        case["summary"]["run_id"] = case["run_id"]
    dump(root / "validation_summary.json", validation)
    base = {"passed": True, "independent_implementation": True, "protocol_sha256": report.sha(root / "protocol.json"),
            "model_set_sha256": report.model_set_hash(report.Inputs(root), p), "statistics": stats,
            "bound_files_sha256": {"protocol.json": report.sha(root / "protocol.json")},
            "training_audit_sha256": report.sha(root / "independent_training_audit.json")}
    dump(root / "independent_validation_audit.json", {**base, **va, "phase": "validation",
         "validation_summary_sha256": report.sha(root / "validation_summary.json")})
    dump(root / "independent_final_audit.json", {**base, **audited, "phase": "final",
         "evaluation_summary_sha256": report.sha(root / "evaluation_summary.json"),
         "validation_audit_sha256": report.sha(root / "independent_validation_audit.json")})


def test_complete_final_snapshot_keeps_three_groups_360_accounts_and_all_seeds(tmp_path):
    complete_financial_chain(tmp_path)
    snapshot, evidence = report.reviewed_snapshot(tmp_path, final=True)
    assert evidence["annual_financial_values_read"] is True
    assert evidence["annual_accounts"] == evidence["validation_accounts"] == 180
    assert evidence["evaluation_summary_sha256"] == report.sha(tmp_path / "evaluation_summary.json")
    assert evidence["model_set_sha256"] == report.read(tmp_path / "independent_final_audit.json")["model_set_sha256"]
    scope = snapshot["queries"]["research_status"]["rows"][0]
    assert (scope["groups"], scope["target_models"], scope["new_models"], scope["reused_models"], scope["total_window_accounts"]) == (3, 90, 60, 30, 360)
    assert scope["equal_compute_budget"] is False
    for window in ("validation", "evaluation"):
        q = snapshot["queries"][window + "_groups"]
        assert len(q["rows"]) == 6
        assert all(x["seeds"] == 30 and x["positive_seeds"] == 14 and x["zero_fill_seeds"] == 0 for x in q["rows"])
        assert all(x["return_p10"] == pytest.approx(-.121) for x in q["rows"])
        assert all(x["underwater_fraction_median"] == .5 for x in q["rows"])
        assert str(tmp_path / "independent_final_audit.json") in q["source"]["fileHashes"]


def test_planned_compute_and_actual_missing_compute_are_kept_separate(tmp_path):
    rows = {r["group"]: r for r in report.profiles(None)}
    assert rows["dsact"]["planned_joint_critic_steps"] == 32256
    assert rows["dsact"]["planned_actor_steps"] == 16128
    assert rows["redq"]["planned_joint_critic_steps"] == 645120
    assert rows["redq"]["planned_individual_critic_steps"] == 6451200
    assert rows["redq"]["planned_actor_steps"] == 32256
    assert report.actual_models(report.Inputs(tmp_path), None)[0] == []


def test_data_sdk_builder_checks_and_exports_without_starting_server(tmp_path, monkeypatch):
    calls = []
    fake = ModuleType("scripts.btceth_rl_report_app")
    class Runtime:
        def __init__(self, **kwargs):
            pass
        def run(self, script, *args, **kwargs):
            calls.append((script, *map(str, args)))
            if script == "prepare-data-app.mjs":
                project = Path(args[args.index("--output") + 1])
                (project / "src/content/report").mkdir(parents=True)
                (project / "AGENTS.md").write_text("author only src/content/")
                dump(project / "src/data.json", {"id": "synthetic-sdk-test"})
                docs = project / "docs"
                for name in ("index.md", "narrative/reports.md", "charts/charts.md", "tables/tables.md", "controls/controls.md", "sources/sources.md"):
                    file = docs / name; file.parent.mkdir(parents=True, exist_ok=True); file.write_text("synthetic SDK contract")
                return {"documentation": {"entryPoint": docs / "index.md", "referenceRoot": docs}}
            if "export-html" in args:
                output = Path(args[args.index("--output") + 1]); output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text("<html>Synthetic builder test only</html>")
            return {"passed": True}
    fake.DataRuntime, fake.host_path = Runtime, Path
    monkeypatch.setitem(sys.modules, "scripts.btceth_rl_report_app", fake)
    result = report.build_report(tmp_path)
    assert result["built"] and not result["published"] and not result["financial_values_audited"]
    assert any("check" in call for call in calls) and any("build" in call for call in calls) and any("export-html" in call for call in calls)
    assert not any("serve" in call or "publish" in call for call in calls)
    project = tmp_path / "report/report_app"
    assert (project / ".distributional-rl-report-authoring.json").exists()
    jsx = (project / "src/content/report/ReportContent.jsx").read_text(encoding="utf-8")
    assert '"../../data-app-public.jsx"' in jsx and '"./distributional-rl-report.css"' in jsx
    assert "DataComponent" in jsx and "EvidenceChart" in jsx and "queryId=" in jsx
    assert not any(old in jsx for old in ("SimBa", "BRO-Fast", "TD7"))
    snapshot = report.read(project / "src/data.json")
    assert snapshot["id"] == "synthetic-sdk-test"
    assert all(str(tmp_path / "report/report_input_manifest.json") in q["source"]["fileHashes"] for q in snapshot["queries"].values())


