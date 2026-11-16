from copy import deepcopy

import numpy as np
import pytest

from sac_runtime import modsac_entropy_positive_audit as audit


def alpha_row(target, mean=-.25):
    gradient = target - mean
    norm = np.float32(abs(gradient))
    coefficient = min(np.float32(1), np.float32(3) / np.float32(norm + np.float32(1e-6)))
    clipped = float(np.float32(gradient) * coefficient)
    after = float(np.float32(-1. - .0003 * clipped / (abs(clipped) + 1e-8)))
    return {'target_entropy_actual': target, 'alpha_log_before': -1.,
        'alpha_logprob_mean': mean, 'alpha_logprob_abs_mean': abs(mean),
        'alpha_objective': -gradient, 'alpha_gradient_raw': gradient,
        'alpha_gradient_after_clip': clipped, 'alpha_log_after_optimizer': after,
        'alpha_log_after_clamp': float(np.clip(after, -16, 2)),
        'alpha_adam_step': 1, 'entropy_grad_norm': abs(gradient)}


@pytest.mark.parametrize('target', audit.TARGETS)
def test_actual_positive_loss_backward_and_first_adam(target):
    result = audit.alpha_trace_audit([alpha_row(target)], target, 1)
    assert result['target_entropy_actual'] == target
    assert result['maximum_alpha_gradient_error'] == result['maximum_alpha_objective_error'] == 0
    assert result['final_alpha_log'] < -1
    forged = alpha_row(0); forged['target_entropy_actual'] = target
    with pytest.raises(AssertionError, match='gradient'):
        audit.alpha_trace_audit([forged], target, 1)


def test_target_gradients_follow_numeric_native_sign_not_sb3_sign():
    zero = alpha_row(0)
    for target in audit.TARGETS:
        assert alpha_row(target)['alpha_gradient_raw'] - zero['alpha_gradient_raw'] == target
    clipped = alpha_row(1, 10)
    assert audit.alpha_trace_audit([clipped], 1)['passed']
    clipped['alpha_gradient_after_clip'] = clipped['alpha_gradient_raw']
    with pytest.raises(AssertionError):
        audit.alpha_trace_audit([clipped], 1)


def validation_rows():
    return [dict(run_id=key, **value, net_return=.1 + value['seed'] / 1000, max_drawdown=-.08)
        for key, value in audit.expected_matrix().items() if value['window_id'] == 'validation']


def test_selection_sac_baseline_excluded_all_seeds_and_stress_not_ranked():
    rows = validation_rows()
    for row in rows:
        if row['group'] == 'sac' or row['scenario'] == 'stress':
            row['net_return'] = 100.
    selected = audit.recompute_selection(rows)
    assert [r['group'] for r in selected] == ['modsac0', 'modsac_p025', 'modsac_p05', 'modsac_p1']
    assert selected[0]['net_return_median'] == pytest.approx(.1145)
    assert selected[0]['net_return_p10'] == pytest.approx(.1029)
    assert all(r['pareto'] and r['seeds'] == 30 for r in selected)


def test_selection_rejects_missing_duplicate_seed_annual_and_foreign_target():
    rows = validation_rows()
    with pytest.raises(AssertionError):
        audit.recompute_selection(rows[:-1])
    for change in ({'seed': 0}, {'window_id': 'evaluation'}, {'target_entropy': 99}, {'net_return': float('nan')}):
        changed = deepcopy(rows); changed[-1].update(change)
        with pytest.raises(AssertionError):
            audit.recompute_selection(changed)


def test_pareto_is_two_dimensional_and_p10_only_breaks_rank_tie():
    rows = validation_rows()
    for row in rows:
        if row['group'] == 'modsac_p025': row['net_return'] += .1
        if row['group'] == 'modsac_p05': row['max_drawdown'] = -.02
        if row['group'] == 'modsac_p1':
            row['net_return'] -= .1; row['max_drawdown'] = -.1
    ranked = audit.recompute_selection(rows)
    by_group = {row['group']: row for row in ranked}
    assert ranked[0]['group'] == 'modsac_p025'
    assert by_group['modsac_p025']['pareto'] and by_group['modsac_p05']['pareto']
    assert not by_group['modsac0']['pareto'] and not by_group['modsac_p1']['pareto']


def test_600_declared_accounts_and_target_specific_recipe_hashes():
    assert len(audit.expected_matrix()) == 600 and audit.MAX_WORKERS == 77
    assert len({audit.recipe_sha(audit.COMMON | {'target_entropy': target}) for target in audit.TARGETS}) == 3
    with pytest.raises(AssertionError): audit.recipe_sha(audit.COMMON | {'target_entropy': -1.})
    with pytest.raises(AssertionError): audit.recipe_sha(audit.COMMON | {'target_entropy': .25, 'gamma': .9})


def test_canonical_alias_preserves_old_economics_and_independent_manifest_hash():
    old = {'run_id': 'original', 'seed': 3, 'window_id': 'evaluation', 'scenario': 'base',
           'net_return': .3, 'max_drawdown': -.2}
    mapped = audit.canonical_expected(old, 'modsac0', True, 'actual-model-manifest-sha')
    assert mapped['comparison_model_manifest_sha256'] == 'actual-model-manifest-sha'
    assert mapped['source_run_id'] == 'original' and not mapped['risk_locked']
    assert mapped['net_return'] == old['net_return'] and mapped['max_drawdown'] == old['max_drawdown']
    assert set(old) == {'run_id', 'seed', 'window_id', 'scenario', 'net_return', 'max_drawdown'}
