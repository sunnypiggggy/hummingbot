from copy import deepcopy

import numpy as np
import pytest

from sac_runtime import modsac_entropy_audit as audit


def alpha_row(target=-1., mean=-.25, step=1, before=-1.):
    gradient = target - mean
    norm = np.float32(abs(gradient))
    coefficient = min(np.float32(1), np.float32(3) / np.float32(norm + np.float32(1e-6)))
    clipped = float(np.float32(gradient) * coefficient)
    after = float(np.float32(before - .0003 * clipped / (abs(clipped) + 1e-8)))
    return {'target_entropy_actual': target, 'alpha_log_before': before,
            'alpha_logprob_mean': mean, 'alpha_logprob_abs_mean': abs(mean),
            'alpha_objective': before * gradient, 'alpha_gradient_raw': gradient,
            'alpha_gradient_after_clip': clipped, 'alpha_log_after_optimizer': after,
            'alpha_log_after_clamp': float(np.clip(after, -16, 2)),
            'alpha_adam_step': step, 'entropy_grad_norm': abs(gradient)}


def test_true_native_minus_one_gradient_and_first_adam_hand_calculation():
    result = audit.alpha_trace_audit([alpha_row()], expected_updates=1)
    assert result['passed'] and result['target_entropy_actual'] == -1
    assert result['maximum_alpha_gradient_error'] == result['maximum_alpha_objective_error'] == 0


def test_metadata_minus_one_does_not_hide_zero_target_backward():
    changed = alpha_row(target=0.)
    changed['target_entropy_actual'] = -1.
    with pytest.raises(AssertionError, match='gradient'):
        audit.alpha_trace_audit([changed])


def test_same_batch_target_change_shifts_native_gradient_by_minus_one():
    zero, minus_one = alpha_row(target=0), alpha_row(target=-1)
    assert minus_one['alpha_gradient_raw'] - zero['alpha_gradient_raw'] == -1
    assert audit.alpha_trace_audit([zero], target_entropy=0)['passed']
    assert audit.alpha_trace_audit([minus_one], target_entropy=-1)['passed']


def test_clipping_and_alpha_chain_are_observed_not_invented():
    row = alpha_row(mean=10.)
    assert audit.alpha_trace_audit([row])['passed']
    changed = deepcopy(row); changed['alpha_gradient_after_clip'] = changed['alpha_gradient_raw']
    with pytest.raises(AssertionError):
        audit.alpha_trace_audit([changed])
    second = alpha_row(step=2, before=row['alpha_log_after_clamp'])
    assert audit.alpha_trace_audit([row, second])['actual_alpha_updates'] == 2
    second['alpha_log_before'] = -1.
    with pytest.raises(AssertionError):
        audit.alpha_trace_audit([row, second])


def test_only_declared_main_usdt_groups_windows_costs_and_thirty_seeds():
    matrix = audit.expected_matrix()
    assert len(matrix) == 360 and {row['group'] for row in matrix.values()} == {'sac', 'modsac0', 'modsac_m1'}
    assert {row['window_id'] for row in matrix.values()} == {'validation', 'evaluation'}
    assert audit.MAX_WORKERS == 77
    with pytest.raises(AssertionError):
        audit.expected_matrix((0, 1, 2))


def test_canonical_alias_keeps_original_money_and_does_not_mutate_old_case():
    old = {'run_id': 'old__modsac__3', 'seed': 3, 'window_id': 'evaluation', 'scenario': 'base',
           'net_return': .123, 'max_drawdown': -.456}
    expected = audit.canonical_expected(old, 'modsac0', True, 'independently-calculated-manifest-sha')
    assert expected['risk_locked'] is False
    assert expected['comparison_model_manifest_sha256'] == 'independently-calculated-manifest-sha'
    assert expected['net_return'] == old['net_return'] and expected['max_drawdown'] == old['max_drawdown']
    assert expected['source_run_id'] == old['run_id']
    assert 'risk_locked' not in old and 'comparison_model_manifest_sha256' not in old
