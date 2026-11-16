"""Group aliases preserve old economic evidence and enforce the77CPU contract."""
from copy import deepcopy

import pandas as pd
import pytest

from sac_runtime import modsac_entropy_experiment as suite


def test_plan_changes_one_mod_scalar_and_never_imports_fdusd_accounts():
    p = suite.plan()
    assert p["new_models"] == 30 and p["reused_models"] == 60
    assert p["expected_accounts"] == 360 and p["reused_accounts"] == 240 and p["new_accounts"] == 120
    assert p["only_changed_learning_parameter"] == {"target_entropy": {"from": 0., "to": -1.}}
    assert p["symbol"] == "ETHUSDT" and p["capital"] == 10000 and not p["filters_enabled"]
    assert p["cpu_pool_limit"] == p["cpu_affinity_count"] == 77 and p["threads_per_worker"] == 1
    assert not p["parameter_search"] and not p["seed_selection"]


def test_group_names_and_native_backends_are_distinct():
    assert list(suite.GROUPS) == ["sac", "modsac0", "modsac_m1"]
    assert [v["native_algorithm"] for v in suite.GROUPS.values()] == ["sac", "modsac", "modsac"]
    assert [v["target_entropy"] for v in suite.GROUPS.values()] == [-1., 0., -1.]


def test_only120_accounts_are_new_in_the_formal_matrix(tmp_path):
    suite.write(tmp_path / "protocol.json", {"plan": suite.plan()}, exclusive=True)
    tasks = suite.new_tasks(tmp_path)
    assert len(tasks) == 120 and len({t["run_id"] for t in tasks}) == 120
    assert {t["group"] for t in tasks} == {"modsac_m1"}
    assert {t["window_id"] for t in tasks} == {"validation", "evaluation"}


def test_smoke_has_three_models_and_six_short_validation_accounts(tmp_path):
    suite.write(tmp_path / "protocol.json", {"plan": suite.plan(True)}, exclusive=True)
    tasks = suite.new_tasks(tmp_path)
    assert len(tasks) == 6 and {t["seed"] for t in tasks} == {3}
    assert all(t["window_id"] == "smoke_validation" and t["bounds"][1] == "2025-01-04T00:00:00Z" for t in tasks)


def test_aliasing_copies_only_metadata_and_never_mutates_original_summary():
    row = {"run_id": "old_source_case", "seed": 3, "window_id": "evaluation", "scenario": "base",
        "algorithm": "modsac", "net_return": .12345, "max_drawdown": -.2, "fees": 12.4}
    before = deepcopy(row); mapped = suite.canonical_summary(row, "modsac0", True)
    assert row == before and mapped["source_run_id"] == row["run_id"]
    assert mapped["run_id"] == "modsac0__seed3__evaluation__base" and mapped["native_algorithm"] == "modsac"
    assert mapped["target_entropy"] == 0 and mapped["source_reused"]
    assert all(mapped[k] == row[k] for k in ("net_return", "max_drawdown", "fees"))
    assert not mapped["filters_enabled"] and not mapped["protective_stop"] and not mapped["training_performed"]


def test_affinity_requires77_actual_allowed_cpus(monkeypatch):
    current = set(range(78))
    monkeypatch.setattr(suite.os, "sched_getaffinity", lambda _: current.copy(), raising=False)
    def apply(_, cpus):
        current.clear(); current.update(cpus)
    monkeypatch.setattr(suite.os, "sched_setaffinity", apply, raising=False)
    result = suite.affinity77()
    assert result["available_before_count"] == 78 and result["affinity"] == list(range(77))
    current.clear(); current.update(range(76))
    with pytest.raises(RuntimeError): suite.affinity77()


def test_worker_activity_reports_observed_concurrency_without_inventing77():
    rows = [dict(pid=i, affinity=list(range(77)), started_at=start, completed_at=end) for i, start, end in [
        (1, "2026-11-01T00:00:00Z", "2026-11-01T00:00:03Z"),
        (2, "2026-11-01T00:00:01Z", "2026-11-01T00:00:02Z"),
        (3, "2026-11-01T00:00:03Z", "2026-11-01T00:00:04Z")]]
    actual = suite.activity_stats(rows, 77)
    assert actual["configured_pool_limit"] == 77 and actual["actual_max_active_tasks"] == 2
    assert actual["actual_worker_processes"] == 3 and actual["all_observed_affinity_counts"] == [77]
