"""Failure-path checks for the independent new-RL evidence gates."""
import ast
import copy
import csv
import gzip
import json
import math
from pathlib import Path
import struct
import sys
import zipfile

import pytest

from sac_runtime import distributional_rl_study_audit as audit


def recipe_fixture():
    from sac_runtime.distributional_rl_study import PINNED_UPSTREAM
    values = {}
    for group in audit.NEW:
        tree = ast.parse((Path(__file__).resolve().parents[1] / "sac_runtime" / (group + "_study_model.py")).read_text())
        values[group] = {target.id: ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign) for target in node.targets
            if isinstance(target, ast.Name) and target.id in ("PARAMETERS", "UPSTREAM_COMMIT", "PINNED_FILES")}
    recipes = {g: {"parameters": values[g]["PARAMETERS"]} for g in audit.NEW}
    recipes["dsact"].update(upstream_commit=values["dsact"]["UPSTREAM_COMMIT"], source_files_sha256=values["dsact"]["PINNED_FILES"])
    recipes["redq"]["source_commit"] = values["redq"]["UPSTREAM_COMMIT"]
    return recipes, dict(PINNED_UPSTREAM)


def test_native_recipe_and_reference_identity_are_independently_checked():
    recipes, upstream = recipe_fixture()
    audit.audit_recipes(recipes, upstream)
    for group, key in [("redq", "replay_ratio"), ("redq", "num_critics"), ("redq", "target_subset_size"),
                       ("redq", "policy_delay"), ("dsact", "policy_delay"), ("dsact", "initial_log_alpha"),
                       ("dsact", "target_entropy"), ("redq", "hidden_sizes")]:
        changed = copy.deepcopy(recipes)
        changed[group]["parameters"][key] = 999
        with pytest.raises(audit.AuditError):
            audit.audit_recipes(changed, upstream)
    upstream.pop("upstream/redq/LICENSE")
    with pytest.raises(audit.AuditError, match="identity"):
        audit.audit_recipes(recipes, upstream)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def market_file(path, periods=225 * 24):
    start = audit.stamp("2019-06-01T00:00:00Z")
    rows = []
    with gzip.open(path, "wt", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for i in range(periods):
            price = 100 + i * .006 + math.sin(i / 50) * 3
            values = (price, price * 1.012, price * .987, price * (1 + .002 * math.sin(i / 7)), 60 + i % 31)
            at = start + i * audit.HOUR
            out.writerow([at.isoformat(), *values])
            rows.append((at, values))
    return rows


@pytest.fixture
def replay_case(tmp_path):
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    from scripts.single_pair_rl_env import SinglePairEnv
    from scripts.crypto_rl_reporting import save_result, summarize
    path = tmp_path / "market.csv.gz"
    rows = market_file(path)
    data = {"assets": {"ETHUSDT": {"symbol": "ETH"}}}
    for j, field in enumerate(("open", "high", "low", "close", "volume")):
        data["hourly_" + field] = pd.DataFrame({"ETHUSDT": [values[j] for _, values in rows]},
                                             index=pd.DatetimeIndex([t for t, _ in rows]))
    bounds = ["2020-01-01T00:00:00Z", "2020-01-05T00:00:00Z"]
    env = SinglePairEnv(data, "ETHUSDT", *bounds, costs=audit.COSTS["base"], capital=10000., training=False)
    obs, _ = env.reset(seed=0)
    actions = []
    for value in (.7, .71, -.5, .95):
        act = np.asarray([value], dtype=np.float32)
        actions.append({"date": env.current_date.isoformat(), "observation": obs.tolist(), "action": act.tolist(),
                        "target_weights": env.action_to_weights(act).tolist()})
        obs, *_ = env.step(act)
    result = env.get_result()
    result["metadata"]["protective_stop"] = False
    case = tmp_path / "case"
    save_result(case, result)
    row, _, _ = summarize(result, run_id="fixture", strategy="sac", seed=0, scenario="base", split="evaluation",
                           start=pd.Timestamp(bounds[0]), end=pd.Timestamp(bounds[1]), capital=10000., **audit.COSTS["base"])
    row["model_manifest_sha256"] = "fixture"
    write_json(case / "summary.json", row)
    write_json(case / "actions.json", actions)
    write_json(case / "execution.json", {"passed": True, "repeated_equal": True, "private_requests": 0,
                                         "real_orders": 0, "counters_before": [32768, 32256], "counters_after": [32768, 32256]})
    return case, path, bounds


def test_module_has_no_implementation_stack_dependency():
    # A fresh isolated import must work even if all learning/environment stacks
    # are forbidden, rather than merely being cached in this pytest process.
    import subprocess
    code = """
import builtins, importlib.util, sys
original = builtins.__import__
def guard(name, *args, **kwargs):
    if name.split('.')[0] in {'numpy','pandas','torch','gymnasium','stable_baselines3','scripts'}:
        raise AssertionError('implementation dependency: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guard
spec=importlib.util.spec_from_file_location('independent_audit', sys.argv[1])
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.CashLedger(10000,.001,.0002).cash == 10000
"""
    completed = subprocess.run([sys.executable, "-I", "-c", code, str(Path(audit.__file__).resolve())], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_independent_full_reconstruction(replay_case):
    case, path, bounds = replay_case
    receipt = audit.audit_account(case, audit.Market(path), bounds, "base", model_manifest_sha256="fixture")
    assert receipt["passed"] and receipt["hours"] == 96
    assert receipt["fills"] == 3  # buy, force-to-cash sell, buy; day2 stays within2.5pp.
    assert receipt["max_cash_equity_or_fill_abs_error"] < 1e-8
    stability = receipt["stability"]
    assert stability["active_days"] == 3 and stability["idle_days"] == 1
    assert stability["rebalanced_days"] == 3
    assert stability["worst_rolling30d_return"] is None
    for key in ("monthly_slices", "quarterly_slices"):
        assert stability[key][0]["complete_days"] == 4
        assert stability[key][0]["partial_calendar_period"]
        assert stability[key][0]["net_return"] == pytest.approx(receipt["summary"]["net_return"])


@pytest.mark.parametrize("change", ["future_observation", "wrong_action", "shared_capital", "foreign_inventory", "changed_fee", "learner_update", "wrong_model"])
def test_reconstruction_rejects_material_failures(replay_case, change):
    case, path, bounds = replay_case
    if change in ("future_observation", "wrong_action"):
        rows = audit.read(case / "actions.json")
        if change == "future_observation":
            rows[0]["observation"][0] += .01
        else:
            rows[0]["action"][0] = 0.
        write_json(case / "actions.json", rows)
    elif change in ("shared_capital", "foreign_inventory", "changed_fee"):
        row = audit.read(case / "metadata.json")
        if change == "shared_capital":
            row["initial_capital"] += 1
        elif change == "foreign_inventory":
            row["final_positions"]["BTCUSDT"] = 1
        else:
            row["fee_rate"] = .002
        write_json(case / "metadata.json", row)
    elif change == "learner_update":
        row = audit.read(case / "execution.json")
        row["counters_after"][1] += 1
        write_json(case / "execution.json", row)
    else:
        row = audit.read(case / "summary.json")
        row["model_manifest_sha256"] = "other-model"
        write_json(case / "summary.json", row)
    with pytest.raises(audit.AuditError):
        audit.audit_account(case, audit.Market(path), bounds, "base", model_manifest_sha256="fixture")


def test_fill_tamper_cannot_be_hidden_by_unchanged_summary(replay_case):
    case, path, bounds = replay_case
    fills = audit.csv_rows(case / "fills.csv")
    fills[0]["qty"] = str(float(fills[0]["qty"]) + 1)
    with (case / "fills.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fills[0]))
        writer.writeheader(); writer.writerows(fills)
    with pytest.raises(audit.AuditError, match="Independent fill"):
        audit.audit_account(case, audit.Market(path), bounds, "base")


def test_features_are_causal_and_missing_data_is_not_filled(tmp_path):
    path = tmp_path / "market.csv.gz"
    rows = market_file(path)
    first = audit.Market(path)
    date = audit.stamp("2020-01-01T00:00:00Z")
    with gzip.open(path, "rt") as stream:
        table = list(csv.reader(stream))
    for row in table[1:]:
        if audit.stamp(row[0]) >= date:
            row[1:5] = [str(float(x) * 9) for x in row[1:5]]
    with gzip.open(path, "wt", newline="") as stream:
        csv.writer(stream).writerows(table)
    second = audit.Market(path)
    assert first.features[date] == second.features[date]
    assert first.features[date + audit.DAY] != second.features[date + audit.DAY]
    for row in table[1:]:
        if audit.stamp(row[0]) == date - audit.HOUR:
            row[4] = ""
    with gzip.open(path, "wt", newline="") as stream:
        csv.writer(stream).writerows(table)
    third = audit.Market(path)
    assert date not in third.features
    assert not third.complete[date - audit.DAY]


def test_zero_volume_excludes_invalid_ratio_without_inventing_features(tmp_path):
    path = tmp_path / "market.csv.gz"
    market_file(path)
    with gzip.open(path, "rt") as stream:
        table = list(csv.reader(stream))
    for row in table[1:]:
        row[-1] = "0"
    with gzip.open(path, "wt", newline="") as stream:
        csv.writer(stream).writerows(table)
    assert not audit.Market(path).features


def test_market_parser_does_not_parse_values_at_or_after_phase_cutoff(tmp_path):
    path = tmp_path / "market.csv.gz"
    market_file(path)
    cutoff = audit.stamp("2020-01-01T00:00:00Z")
    with gzip.open(path, "rt") as stream:
        table = list(csv.reader(stream))
    for row in table[1:]:
        if audit.stamp(row[0]) >= cutoff:
            row[1:] = ["must-not-be-parsed"] * 5
    with gzip.open(path, "wt", newline="") as stream:
        csv.writer(stream).writerows(table)
    market = audit.Market(path, end=cutoff)
    assert max(market.hours) == cutoff - audit.HOUR
    assert not any(day >= cutoff for day in market.features)
    with pytest.raises(ValueError):
        audit.Market(path)


def counters(group, steps=32768):
    n = steps - 512
    updates = n * (20 if group == "redq" else 1)
    actor = n if group == "redq" else n // 2
    result = {"environment_steps": steps, "replay_add_calls": steps, "replay_transitions": steps,
              "replay_size": steps, "replay_position": steps, "gradient_update_rounds": updates,
              "critic_optimizer_steps": updates, "actor_optimizer_steps": actor,
              "entropy_optimizer_steps": actor,
              "target_update_rounds": updates if group == "redq" else actor,
              "optimizer_steps": {"critic": updates, "actor": actor, "entropy": actor}}
    record = {"counters": result}
    if group == "redq":
        result["individual_critic_optimizer_steps"] = updates * 10
        result["critic_optimizer_steps_per_network"] = [updates] * 10
        result["replay_sample_calls"] = result["target_subset_draws"] = updates
    else:
        result["optimizer_steps"] = {"q1": updates, "q2": updates, "actor": actor, "temperature": actor}
    result["optimizer_current_stage_steps"] = dict(result["optimizer_steps"])
    return result, record


@pytest.mark.parametrize("steps", [1024, 32768])
@pytest.mark.parametrize("group", audit.NEW)
@pytest.mark.parametrize("corrupt", ["replay_size", "replay_position", "optimizer_steps", "optimizer_current_stage_steps"])
def test_native_budget_rejects_missing_replay_or_optimizer_steps(group, steps, corrupt):
    actual, record = counters(group, steps)
    if isinstance(actual[corrupt], dict):
        actual[corrupt]["q2" if group == "dsact" else "critic"] = 0
    else:
        actual[corrupt] = 0
    with pytest.raises(audit.AuditError):
        audit.audit_counters(group, steps, actual, record)


@pytest.mark.parametrize("count", [1, 30])
def test_probe_and_formal_fit_complete_count_only_the_two_new_groups(count):
    protocol = {"seeds": list(range(count))}
    receipt = {"passed": True, "protocol_sha256": "protocol", "model_set_sha256": "models", "models": count * 2}
    audit.audit_fit_complete(receipt, protocol, "protocol", "models")
    receipt["models"] = count * 3
    with pytest.raises(audit.AuditError, match="Fit-complete"):
        audit.audit_fit_complete(receipt, protocol, "protocol", "models")


@pytest.mark.parametrize("field", ["critic_optimizer_steps_per_network", "replay_sample_calls", "target_subset_draws"])
def test_redq_rejects_missing_individual_updates_or_fresh_sampling(field):
    actual, record = counters("redq")
    actual[field] = [0] * 10 if isinstance(actual[field], list) else 0
    with pytest.raises(audit.AuditError):
        audit.audit_counters("redq", 32768, actual, record)


@pytest.mark.parametrize("group", audit.NEW)
@pytest.mark.parametrize("steps", [1024, 32768])
def test_actual_budgets_respect_different_learning_mechanisms(group, steps):
    actual, record = counters(group, steps)
    audit.audit_counters(group, steps, actual, record)
    actual["gradient_update_rounds"] += 1
    with pytest.raises(audit.AuditError, match="Gradient-update"):
        audit.audit_counters(group, steps, actual, record)


def test_redq_counts_all_ten_independent_critics():
    actual, record = counters("redq")
    actual["individual_critic_optimizer_steps"] //= 10
    with pytest.raises(audit.AuditError, match="Ten independent REDQ"):
        audit.audit_counters("redq", 32768, actual, record)


def test_dsact_retains_delayed_policy_and_target_updates():
    actual, record = counters("dsact")
    actual["actor_optimizer_steps"] += 1
    with pytest.raises(audit.AuditError, match="Delayed actor"):
        audit.audit_counters("dsact", 32768, actual, record)


def parity_archive(path, *, drift=0., native=.25):
    def npy(values, shape, dtype="<f8"):
        header = repr({"descr": dtype, "fortran_order": False, "shape": shape}).encode("latin1")
        header += b" " * ((64 - ((10 + len(header) + 1) % 64)) % 64) + b"\n"
        code = ("f" if dtype.endswith("4") else "d") if dtype[1] == "f" else ("i" if dtype.endswith("4") else "q")
        return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + struct.pack("<" + str(len(values)) + code, *values)
    with zipfile.ZipFile(path, "w") as archive:
        for name, vals, shape, dtype in [("observations", [0.] * 13 + [0.] * 10 + [.4, .6, .1], (2, 13), "<f4"),
                                       ("native_gpu32", [native] * 2, (2, 1), "<f4"),
                                       ("canonical_cpu64", [.25] * 2, (2, 1), "<f8"),
                                       ("canonical_gpu64", [.25 + drift] * 2, (2, 1), "<f8"),
                                       ("canonical_cpu_api32", [.25] * 2, (2, 1), "<f4"),
                                       ("initial_completed_episode_indices", [0], (1,), "<i8"),
                                       ("actual_training_probe_indices", [0], (1,), "<i8")]:
            archive.writestr(name + ".npy", npy(vals, shape, dtype))


def parity_receipt(folder, gates):
    write_json(folder / "numeric_registration.json", {"passed": True, "source_unchanged": True, "observations": 2,
        "initial_account_observations": 1, "actual_training_observations": 1,
        "initial_completed_episode_indices": [0], "actual_training_probe_indices": [0],
        "cpu64_gpu64_max_abs": 0., "native32_vs_cpu64_target_max_abs": 0., "gates": gates})
    write_json(folder / "training_record.json", {"training_episodes": [{"completed_steps": 32}],
                                               "parity_observations": [[0.] * 10 + [.4, .6, .1]]})


def test_numeric_gates_use_raw_arrays_not_claimed_pass(tmp_path):
    gates = {"native32_target_abs": 2e-5, "math64_abs": 2e-12}
    parity_archive(tmp_path / "action_parity.npz")
    parity_receipt(tmp_path, gates)
    assert audit.numeric_audit(tmp_path, gates)["observations"] == 2
    parity_archive(tmp_path / "action_parity.npz", drift=3e-12)
    with pytest.raises(audit.AuditError, match="numerical policy gate"):
        audit.numeric_audit(tmp_path, gates)
    parity_archive(tmp_path / "action_parity.npz", native=.251)
    with pytest.raises(audit.AuditError, match="numerical policy gate"):
        audit.numeric_audit(tmp_path, gates)


@pytest.mark.parametrize("mutation", ["actual_source", "provenance_index", "provenance_count"])
def test_parity_provenance_binds_actual_nonzero_account_observations(tmp_path, mutation):
    gates = {"native32_target_abs": 2e-5, "math64_abs": 2e-12}
    parity_archive(tmp_path / "action_parity.npz")
    parity_receipt(tmp_path, gates)
    if mutation == "actual_source":
        record = audit.read(tmp_path / "training_record.json")
        record["parity_observations"][0][-3] = 0.
        write_json(tmp_path / "training_record.json", record)
    else:
        receipt = audit.read(tmp_path / "numeric_registration.json")
        if mutation == "provenance_index":
            receipt["actual_training_probe_indices"] = [1]
        else:
            receipt["initial_account_observations"] = 2
        write_json(tmp_path / "numeric_registration.json", receipt)
    with pytest.raises(audit.AuditError, match="provenance|recorded training observation"):
        audit.numeric_audit(tmp_path, gates)


def test_lower_tail_and_pairing_keep_all_seeds():
    rows = [{"group": g, "scenario": c, "seed": s, "net_return": s / 100 - .1 + audit.GROUPS.index(g) / 100,
             "max_drawdown": -.2, "fees": 10., "turnover": 2.}
            for g in audit.GROUPS for c in audit.COSTS for s in range(30)]
    receipt = audit.statistics_audit(rows)
    sac = receipt["groups"]["sac__base"]["net_return"]
    assert sac["n"] == 30 and sac["bottom_3_mean"] == pytest.approx(-.09)
    assert sac["negative_count"] == 10
    paired = receipt["groups"]["dsact__base"]["paired_return_minus_original_sac"]
    assert paired["mean"] == pytest.approx(.01)
    with pytest.raises(audit.AuditError, match="Seed exclusion"):
        audit.statistics_audit(rows[:-1])
    with pytest.raises(audit.AuditError, match="Duplicate seed"):
        audit.statistics_audit(rows + [rows[0]])


def test_bound_gate_fails_on_replaced_checkpoint(tmp_path):
    write_json(tmp_path / "protocol.json", {"schema": "fixture"})
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"original")
    write_json(tmp_path / "independent_training_audit.json", {"passed": True, "protocol_sha256": audit.sha(tmp_path / "protocol.json"),
               "completed_at_utc": "2026-11-12T00:00:00Z", "bound_files_sha256": {"checkpoint.pt": audit.sha(checkpoint)}})
    audit.bound_audit(tmp_path, "independent_training_audit.json", {})
    checkpoint.write_bytes(b"changed")
    with pytest.raises(audit.AuditError, match="Gate-bound input changed"):
        audit.bound_audit(tmp_path, "independent_training_audit.json", {})


def test_gate_cannot_be_backfilled_after_execution(tmp_path):
    write_json(tmp_path / "protocol.json", {"schema": "fixture"})
    write_json(tmp_path / "independent_training_audit.json", {"passed": True, "protocol_sha256": audit.sha(tmp_path / "protocol.json"),
               "completed_at_utc": "2026-11-12T02:00:00Z"})
    with pytest.raises(audit.AuditError, match="written after dependent"):
        audit.bound_audit(tmp_path, "independent_training_audit.json", {}, before=audit.stamp("2026-11-12T01:00:00Z"))


def test_stability_includes_opening_capital_and_calendar_partial_periods():
    start = audit.stamp("2025-12-17T00:00:00Z")
    end = start + 40 * audit.DAY
    hourly = [9000.] * 30 * 24 + [9500.] * 10 * 24
    result = audit.stability_metrics(start, end, hourly, [.5] * len(hourly), [], 0)
    assert result["longest_underwater_hours"] == len(hourly)
    assert result["worst_rolling30d_return"] == pytest.approx(-.1)
    assert result["active_days"] == 0 and result["idle_days"] == 40
    assert [row["period"] for row in result["monthly_slices"]] == ["2025-12", "2026-01"]
    assert [row["period"] for row in result["quarterly_slices"]] == ["2025-Q4", "2026-Q1"]
    assert math.prod(1 + row["net_return"] for row in result["quarterly_slices"]) == pytest.approx(.95)


def test_nonfinite_json_cannot_be_sanitized_to_valid_evidence(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"action": NaN}', encoding="utf-8")
    with pytest.raises(audit.AuditError, match="Nonfinite JSON"):
        audit.read(path)
