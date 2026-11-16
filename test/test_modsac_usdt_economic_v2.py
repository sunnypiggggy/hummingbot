"""Actual environment target mapping, not a relaxed raw-action threshold."""
import numpy as np
import pytest

from sac_runtime.modsac_usdt_economic_v2 import TARGET_TOLERANCE, target_weights
from scripts.single_pair_rl_env import SinglePairEnv


def test_mapping_matches_original_environment_for_all_action_regions():
    env = object.__new__(SinglePairEnv); env.cash_floor = .05; env.max_asset_weight = .95
    raw = np.array([-2., -1., -.09968358, -1e-8, 0., 1e-8, .2, .9, 1., 2.], dtype=np.float32)[:, None]
    expected = np.stack([env.action_to_weights(row) for row in raw])
    np.testing.assert_array_equal(target_weights(raw), expected)


def test_the_actual_seed29_failure_stays_a_raw_failure_but_has_identical_target():
    gpu = np.array([[-.09968148916959763]], dtype=np.float32)
    cpu = np.array([[-.099683584943899]], dtype=np.float32)
    assert abs(float(gpu[0, 0]) - float(cpu[0, 0])) > 2e-6
    np.testing.assert_array_equal(target_weights(gpu), [[0., 1.]])
    np.testing.assert_array_equal(target_weights(cpu), [[0., 1.]])


def test_positive_region_preserves_original_raw_gate_strength():
    a = np.array([[.1]], dtype=np.float32); b = np.array([[.100003]], dtype=np.float32)
    raw_gap = abs(float(a[0, 0]) - float(b[0, 0]))
    gap = np.max(np.abs(target_weights(a) - target_weights(b)))
    assert abs(gap - .95 * raw_gap) < 1e-15 and gap > TARGET_TOLERANCE
    assert TARGET_TOLERANCE == pytest.approx(.95 * 2e-6, abs=1e-20)


@pytest.mark.parametrize("value", [[], [1.], [[np.nan]], [[np.inf]], [[.1, .2]]])
def test_invalid_probe_actions_are_rejected(value):
    with pytest.raises(ValueError): target_weights(value)
