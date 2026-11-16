"""Financial scope and validation-only selection gates for positive targets."""
from copy import deepcopy

import pytest

from sac_runtime import modsac_entropy_positive_experiment as suite


def test_fixed_scope_and_all_seeds():
    plan = suite.plan()
    assert plan["new_models"] == 90 and plan["reused_models"] == 60
    assert plan["expected_accounts"] == 600 and plan["new_accounts"] == 360
    assert plan["seeds"] == list(range(30)) and plan["steps"] == 32768
    assert plan["only_changed_learning_parameter"] == {"target_entropy": {"from": 0., "to": [.25, .5, 1.]}}
    assert plan["capital"] == 10000 and plan["symbol"] == "ETHUSDT"
    assert plan["cpu_affinity_count"] == plan["cpu_pool_limit"] == 77 and plan["threads_per_worker"] == 1
    assert not plan["protective_stop"] and not plan["seed_selection"] and not plan["no_train_validation_merge"] is False
    assert plan["costs"] == {"base": {"fee": .001, "slippage": .0002}, "stress": {"fee": .002, "slippage": .0005}}


def test_stage_task_separation_and_smoke_scope(tmp_path):
    suite.write(tmp_path / "protocol.json", {"plan": suite.plan()}, exclusive=True)
    val = suite.new_tasks(tmp_path, "validation"); year = suite.new_tasks(tmp_path, "evaluation")
    assert len(val) == len(year) == 180
    assert not {r["run_id"] for r in val} & {r["run_id"] for r in year}
    assert {r["group"] for r in val} == set(suite.NEW_GROUPS)
    assert all(r["window_id"] == "validation" for r in val)
    assert len(suite.new_tasks(tmp_path)) == 360
    suite.write(tmp_path / "protocol.json", {"plan": suite.plan(True)})
    smoke = suite.new_tasks(tmp_path)
    assert len(smoke) == 10 and {r["seed"] for r in smoke} == {3}
    assert all(r["bounds"] == ["2025-01-01T00:00:00Z", "2025-01-04T00:00:00Z"] for r in smoke)


def selection_fixture(tmp_path, monkeypatch):
    suite.write(tmp_path / "protocol.json", {"plan": suite.plan()}, exclusive=True)
    suite.write(tmp_path / "study_plan.json", suite.plan(), exclusive=True)
    suite.write(tmp_path / "independent_validation_audit.json", {"passed": True}, exclusive=True)
    monkeypatch.setattr(suite, "verify", lambda root: suite.read(root / "protocol.json"))
    rows = []
    # Equal median ROI for0 and+.25: lower drawdown breaks tie. +.5 is
    # dominated; +1 offers lower drawdown at lower return and is Pareto.
    values = {"sac": (.99, .9), "modsac0": (.10, .2), "modsac_p025": (.10, .1),
              "modsac_p05": (.05, .2), "modsac_p1": (.08, .05)}
    for group, (roi, dd) in values.items():
        for seed in range(30):
            for cost in ("base", "stress"):
                rows.append({"group": group, "algorithm": group, "seed": seed, "scenario": cost,
                    "run_id": suite.case_id(group, seed, "validation", cost), "window_id": "validation",
                    "net_return": roi, "max_drawdown": -dd})
    suite.write(tmp_path / "validation_summary.json", rows, exclusive=True)
    return rows


def test_selection_uses_only_validation_and_preserves_all30_seeds(tmp_path, monkeypatch):
    selection_fixture(tmp_path, monkeypatch)
    original_read = suite.read; reads = []
    def observed(path):
        reads.append(path.name)
        assert path.name not in ("summary.json", "reused_summary.json")
        return original_read(path)
    monkeypatch.setattr(suite, "read", observed)
    suite.select_parameters(tmp_path)
    selection = original_read(tmp_path / "validation_selection.json")
    assert selection["selected_group"] == "modsac_p025" and selection["selected_target_entropy"] == .25
    assert [r["group"] for r in selection["ranked_candidates"]] == ["modsac_p025", "modsac0", "modsac_p1", "modsac_p05"]
    assert {r["group"] for r in selection["ranked_candidates"] if r["pareto"]} == {"modsac_p025", "modsac_p1"}
    assert all(r["seeds"] == 30 and len(r["source_case_ids"]) == 30 for r in selection["ranked_candidates"])
    assert not selection["annual_values_read"] and not selection["seed_selection"]
    assert set(selection["allowed_input_hashes"]) == {"protocol.json", "study_plan.json", "validation_summary.json", "independent_validation_audit.json"}
    assert original_read(tmp_path / "validation_selection_receipt.json")["sha256"] == suite.sha(tmp_path / "validation_selection.json")


@pytest.mark.parametrize("failure", ["annual_present", "missing_seed", "mixed_window", "audit_failed"])
def test_selection_fails_closed(tmp_path, monkeypatch, failure):
    rows = selection_fixture(tmp_path, monkeypatch)
    if failure == "annual_present":
        (tmp_path / "accounts" / suite.case_id("modsac_p025", 0, "evaluation", "base")).mkdir(parents=True)
    elif failure == "missing_seed":
        suite.write(tmp_path / "validation_summary.json", rows[:-1])
    elif failure == "mixed_window":
        rows[0]["window_id"] = "evaluation"; suite.write(tmp_path / "validation_summary.json", rows)
    else:
        suite.write(tmp_path / "independent_validation_audit.json", {"passed": False})
    with pytest.raises(ValueError): suite.select_parameters(tmp_path)


def test_old_alias_economic_values_never_change():
    source = {"run_id": "original", "seed": 3, "window_id": "evaluation", "scenario": "base",
        "algorithm": "modsac", "net_return": .2, "max_drawdown": -.1, "fees": 123.4}
    before = deepcopy(source)
    mapped = suite.canonical_summary(source, "modsac0", True)
    assert source == before and mapped["source_run_id"] == "original"
    assert all(mapped[k] == source[k] for k in ("net_return", "max_drawdown", "fees"))
    assert mapped["target_entropy"] == 0 and not mapped["protective_stop"]


@pytest.mark.parametrize("bad_audit", [
    {"passed": False},
    {"passed": True, "selection_sha256": "wrong", "protocol_sha256": "wrong"},
])
def test_direct_annual_entry_cannot_bypass_independent_selection_audit(tmp_path, monkeypatch, bad_audit):
    selection_fixture(tmp_path, monkeypatch)
    suite.select_parameters(tmp_path)
    suite.write(tmp_path / "registration_complete.json", {"passed": True}, exclusive=True)
    suite.write(tmp_path / "independent_training_audit.json", {"passed": True}, exclusive=True)
    suite.write(tmp_path / "independent_selection_audit.json", bad_audit, exclusive=True)
    with pytest.raises(ValueError): suite.evaluate(tmp_path, window_filter="evaluation")
