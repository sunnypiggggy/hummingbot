import numpy as np
import pytest

from sac_runtime import modsac_usdt_economic_audit as audit


def data(left, right):
    return {'original_gpu32_daily_actions': np.full((65, 1), left, dtype=np.float32),
            'cpu64_daily_api_actions_float32': np.full((65, 1), right, dtype=np.float32)}


def test_negative_raw_failure_is_not_relabelled_but_same_execution_target():
    result, left, right = audit.check_probe_arrays(data(-.10, -.1000021))
    assert not result['original_raw_passed'] and result['economic_target_passed']
    assert result['target_max_error'] == 0 and len(result['raw_violations']) == 65
    np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(left, np.tile([0., 1.], (65, 1)))


def test_positive_region_keeps_original_linear_tolerance_strength():
    result, _, _ = audit.check_probe_arrays(data(.10, .1000021))
    assert not result['original_raw_passed'] and not result['economic_target_passed']
    assert result['target_max_error'] > audit.TARGET_TOLERANCE


def test_mapping_matches_real_float64_env_api_not_float32_multiply():
    raw = np.array([[.12345679], [-1.], [1.]], dtype=np.float32)
    actual = audit.executable_targets(raw)
    expected = .95 * max(float(raw[0, 0]), 0.)
    assert actual.dtype == np.float64 and actual[0, 0] == expected
    assert actual[0, 0] != float((raw * np.float32(.95))[0, 0])
    assert actual[1].tolist() == [0., 1.] and actual[2].tolist() == [.95, 1 - .95]
    with pytest.raises(AssertionError):
        audit.executable_targets(raw.astype(np.float64))


def test_near_zero_crossing_measures_resulting_position_not_raw_label():
    result, _, right = audit.check_probe_arrays(data(-.0000015, .0000015))
    assert not result['original_raw_passed'] and result['economic_target_passed']
    assert right[0, 0] > 0
    assert not result['raw_violations'][0]['executable_targets_exactly_equal']
