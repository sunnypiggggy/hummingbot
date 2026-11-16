"""Original-USDT boundary and fresh-worker attribution regressions."""
from copy import deepcopy
import json
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

from sac_runtime import modsac_usdt_experiment as study
from scripts.single_pair_rl_env import SinglePairEnv


def exact_env():
    env = object.__new__(SinglePairEnv)
    for name, value in dict(symbol="ETHUSDT", SYMBOLS=("ETHUSDT",), capital=10000., episode_days=32,
        training=True, cash_floor=.05, max_asset_weight=.95, rebalance_band=.025, drawdown_penalty=.25,
        costs=deepcopy(study.COSTS["base"]), start=pd.Timestamp(study.TRAIN[0]), end=pd.Timestamp(study.TRAIN[1]),
        observation_space=SimpleNamespace(shape=(13,)), action_space=SimpleNamespace(shape=(1,))).items():
        setattr(env, name, value)
    return env


def test_private_guard_preserves_truthful_usdt_identity_and_shared_settings():
    identity = study._usdt_identity(exact_env())
    assert identity["symbol"] == "ETHUSDT" and identity["capital_quote"] == 10000
    assert not identity["filters_enabled"] and not identity["protective_stop"]


@pytest.mark.parametrize("name,value", [("capital", 200), ("symbol", "ETHFDUSD"), ("episode_days", 128),
    ("drawdown_penalty", 0), ("rebalance_band", .05), ("costs", {"fee": 0, "slippage": .0002}),
    ("protective_stop", True), ("filters_enabled", False), ("end", pd.Timestamp("2025-04-23", tz="UTC"))])
def test_identity_refuses_nearby_but_incompatible_training_contract(name, value):
    env = exact_env(); setattr(env, name, value)
    with pytest.raises(ValueError): study._usdt_identity(env)


def test_original_modsac_module_and_learning_source_are_untouched():
    from sac_runtime import modsac_model as original
    guard = original._identity
    private = study.native_module()
    assert private is not original and original._identity is guard
    assert private._identity is study._usdt_identity
    assert private.ALGORITHM_CONTRACT == original.ALGORITHM_CONTRACT
    assert private.ALGORITHM_CONTRACT["target_entropy"] == 0
    assert study.sha(study.ROOT / "sac_runtime/modsac_model.py") == study.FROZEN_MODEL_SHA


def test_formal_case_matrix_has_30_new_and_30_original_models_without_search(tmp_path):
    spec = study.plan(); study.write(tmp_path / "protocol.json", {"plan": spec}, exclusive=True)
    tasks = study.evaluation_tasks(tmp_path)
    assert len(tasks) == 360 and len({t["run_id"] for t in tasks}) == 360
    assert sum(t["market"] == "ethusdt10000" for t in tasks) == 240
    assert sum(t["market"] == "ethfdusd200_transfer" for t in tasks) == 120
    assert not spec["parameter_search"] and not spec["seed_selection"]
    assert spec["new_training_models"] == spec["reused_original_sac_models"] == 30
    assert spec["parameters"]["critic_tau"] == .995 and spec["steps"] == 32768


def test_smoke_is_separate_three_validation_days_and_not_annual_replay(tmp_path):
    study.write(tmp_path / "protocol.json", {"plan": study.plan(True)}, exclusive=True)
    tasks = study.evaluation_tasks(tmp_path)
    assert len(tasks) == 8 and {t["seed"] for t in tasks} == {3}
    assert all(t["window_id"] == "smoke_validation" and t["window"][1] == "2025-01-04T00:00:00Z" for t in tasks)


def test_crop_excludes_future_and_derived_cached_tables():
    index = pd.date_range("2024-12-31", periods=48, freq="h", tz="UTC")
    data = {"assets": {"ETHUSDT": {}}, "hourly_close": pd.DataFrame({"ETHUSDT": np.arange(48)}, index=index),
        "test_labels": np.ones(48)}
    clipped = study.crop(data, study.TRAIN[1])
    assert len(clipped["hourly_close"]) == 24 and "test_labels" not in clipped
    assert clipped["hourly_close"].index.max() < pd.Timestamp(study.TRAIN[1])


def test_portable_market_preserves_nan_and_original_index(tmp_path):
    index = pd.date_range("2020-01-01", periods=4, freq="h", tz="UTC")
    frame = pd.DataFrame({"ETHUSDT": [1., np.nan, 2., 3.]}, index=index)
    data = {"hourly_" + k: frame.copy() for k in ("open", "high", "low", "close", "volume")}
    receipt = study.export_hourly(data, "ETHUSDT", tmp_path / "market.csv.gz", "source")
    restored = pd.read_csv(receipt["path"], index_col=0)
    assert len(restored) == 4 and restored.iloc[1].isna().all()
    assert pd.to_datetime(restored.index, utc=True).equals(index)
    assert receipt["missing_values_preserved"] and not receipt["interpolation"]


@pytest.mark.parametrize("smi_pid,torch_uuid,passes", [(None, "GPU-actual", True),
    (9999999, "GPU-actual", False), (None, "GPU-different", False)])
def test_actual_device_requires_process_pid_and_torch_uuid_agreement(monkeypatch, smi_pid, torch_uuid, passes):
    pid = study.os.getpid() if smi_pid is None else smi_pid
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1,
        get_device_properties=lambda _: SimpleNamespace(uuid=torch_uuid))))
    monkeypatch.setattr(study.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=f"{pid}, GPU-actual\n"))
    if passes: assert study.device_evidence("GPU-actual")["actual_gpu_uuid"] == "GPU-actual"
    else:
        with pytest.raises(ValueError): study.device_evidence("GPU-actual")
