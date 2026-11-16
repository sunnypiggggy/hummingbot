"""Cross-pair research must retain original identities and frozen inputs."""
from copy import deepcopy
from pathlib import Path

import pytest

from sac_runtime import cross_pair_evaluation as runner

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results/backtests/eth_rl_seed_stability_20261031"
CURRENT = ROOT / "results/backtests/eth_fdusd_sac_200_20261031"
DATA = ROOT / "data/eth_fdusd_sac_20261031"
BASELINE = ROOT / "results/backtests/eth_fdusd_sac_no_protection_365d_20261101"


def original():
    folder = OLD / "training/ETHUSDT/sac/seed0"
    return runner.read(folder / "checkpoint/single_pair_model.json"), runner.read(folder / "record.json")


def test_original_eth_usdt_checkpoint_is_pinned_without_relabeling():
    pinned = runner.usdt_identity(OLD)
    assert set(pinned["models"]) == {str(seed) for seed in range(5)}
    assert pinned["models"]["0"]["trained_symbol"] == "ETHUSDT"
    assert pinned["models"]["0"]["model_sha256"] == "99f9aa5ff11d1417a5dfde76fcd84fcb7d2d5ba47e93cbd7c509b5a634b90e66"


@pytest.mark.parametrize("key,value", [("symbol", "ETHFDUSD"), ("algorithm", "td3"),
    ("seed", 3), ("observation_shape", [25]), ("action_shape", [2]),
    ("independent_account", False), ("multi_model_target_average", True)])
def test_rejects_renamed_foreign_or_portfolio_checkpoint(key, value):
    manifest, record = original()
    manifest[key] = value
    with pytest.raises(ValueError, match="identity"):
        runner.check_usdt_manifest(manifest, record, 0)


def test_future_training_cutoff_cannot_be_misrepresented():
    manifest, record = original()
    record["maximum_input_hour"] = "2025-10-24T00:00:00Z"
    with pytest.raises(ValueError, match="past-trained"):
        runner.check_usdt_manifest(manifest, record, 0)


def test_current_models_same_frozen_dataset_and_previous_unprotected_accounts():
    pinned = runner.inputs(OLD, CURRENT, DATA, BASELINE)
    assert len(pinned["baseline"]["cases"]) == 10
    assert pinned["native_fdusd"]["dataset_sha256"] == "5feafc90ad3bbc0f007018a7854b32b31383104f7a65a5399b8a643a3cb5619f"
    assert pinned["source_usdt"]["models"]["0"]["model_sha256"] != pinned["native_fdusd"]["models"]["0"]["model_sha256"]


def test_result_cannot_overwrite_original_study(tmp_path):
    with pytest.raises(ValueError, match="original"):
        runner.prepare(OLD, CURRENT, DATA, BASELINE, CURRENT / "should_not_be_created")


def test_exactly_twenty_paired_cases_and_no_new_seed_selection():
    names = {runner.run_id(g, s, c) for g in runner.GROUPS for s in runner.SEEDS for c in runner.COSTS}
    assert len(names) == 20
    for values in [("best_seed", 0, "base"), ("source_usdt", 29, "base"), ("source_usdt", 0, "maker")]:
        with pytest.raises(ValueError):
            runner.run_id(*values)
