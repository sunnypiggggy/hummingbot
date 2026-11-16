"""Independent numeric target-entropy ablation audit; no learner imports.

The pinned ElegantRL alpha loss is log_alpha*(T-log_probability), so changing
T to-1 is a numeric ablation, not semantic equivalence to SB3's entropy target.
Old models and accounts retain their original files and original audit scope.
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import pandas as pd

from sac_runtime import modsac_usdt_audit as account
from sac_runtime import modsac_usdt_economic_audit as economic
from sac_runtime import modsac_revision_audit as mathematics

read, sha, write_new = account.read, account.sha, account.write_new
GROUPS = {'sac': ('sac', -1.), 'modsac0': ('modsac', 0.), 'modsac_m1': ('modsac', -1.)}
MAX_WORKERS = 77
COMMON = {'learning_rate': .0003, 'gamma': .995, 'net_dims': [128, 128], 'batch_size': 128,
          'buffer_size': 100000, 'learning_starts': 512, 'tau': .005, 'critic_tau': .995}
OLD_AUDIT_SHA = 'ce464a5f567f0f91023a2e658de685602079844d5596e67295ea96a31594635c'
_WORKER_RESOURCES = None


def bind_resources():
    """Use77 available research CPUs, one numeric-library thread per process."""
    available = sorted(os.sched_getaffinity(0))
    assert len(available) >= MAX_WORKERS, 'The requested77-CPU affinity is unavailable'
    chosen = available[:MAX_WORKERS]
    os.sched_setaffinity(0, chosen)
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        assert torch.get_num_interop_threads() == 1
    return {'pid': os.getpid(), 'available_before': len(available), 'affinity': chosen,
            'affinity_count': len(os.sched_getaffinity(0)), 'torch_threads': torch.get_num_threads(),
            'worker_limit': MAX_WORKERS}


def file_hashes(directory):
    return {path.name: sha(path) for path in sorted(Path(directory).iterdir()) if path.is_file()}


def _initialize_worker():
    global _WORKER_RESOURCES
    _WORKER_RESOURCES = bind_resources()


def _invoke(task):
    function, args = task; started = time.monotonic()
    result = globals()[function](*args)
    result['audit_resource'] = dict(_WORKER_RESOURCES, started_monotonic=started, completed_monotonic=time.monotonic())
    return result


def parallel(function, tasks, workers=MAX_WORKERS):
    assert 1 <= workers <= MAX_WORKERS and tasks
    configured = min(workers, len(tasks))
    with ProcessPoolExecutor(max_workers=configured, initializer=_initialize_worker, mp_context=mp.get_context('spawn')) as pool:
        rows = list(pool.map(_invoke, [(function, task) for task in tasks]))
    events = [(row['audit_resource']['started_monotonic'], 1) for row in rows]
    events += [(row['audit_resource']['completed_monotonic'], -1) for row in rows]
    active = maximum = 0
    for _, change in sorted(events):
        active += change; maximum = max(maximum, active)
    assert active == 0 and maximum <= configured
    resources = {'configured_max_workers': configured, 'user_max_workers': MAX_WORKERS,
                 'worker_processes_observed': len({row['audit_resource']['pid'] for row in rows}),
                 'actual_max_active_tasks': maximum, 'affinity_count_each_worker': MAX_WORKERS,
                 'numeric_threads_each_worker': 1, 'concurrency_basis': 'Actual monotonic task intervals, not CPU utilization'}
    return rows, resources


def expected_matrix(seeds=tuple(range(30))):
    assert list(seeds) == list(range(30))
    return {f'{group}__seed{seed}__{window}__{scenario}':
            {'group': group, 'seed': seed, 'window_id': window, 'scenario': scenario,
             'native_algorithm': GROUPS[group][0], 'target_entropy': GROUPS[group][1],
             'start': account.SPLITS[window][0], 'end_exclusive': account.SPLITS[window][1]}
            for group in GROUPS for seed in seeds for window in ('validation', 'evaluation') for scenario in account.COSTS}


def alpha_trace_audit(rows, target_entropy=-1., expected_updates=None):
    """Rebuild the actual alpha loss/gradient, clipping, updates and clamp chain."""
    assert rows and target_entropy in (0., -1.)
    if expected_updates is not None:
        assert len(rows) == expected_updates
    previous = -1.; worst_objective = worst_gradient = worst_clipped = 0.
    epsilon = np.finfo(np.float32).eps
    for index, row in enumerate(rows):
        target = float(row['target_entropy_actual']); before = float(row['alpha_log_before'])
        logprob = float(row['alpha_logprob_mean']); abs_logprob = float(row['alpha_logprob_abs_mean'])
        objective = float(row['alpha_objective']); gradient = float(row['alpha_gradient_raw'])
        clipped = float(row['alpha_gradient_after_clip']); after = float(row['alpha_log_after_optimizer'])
        clamped = float(row['alpha_log_after_clamp'])
        assert np.isfinite([target, before, logprob, abs_logprob, objective, gradient, clipped, after, clamped]).all()
        assert target == target_entropy and abs_logprob >= abs(logprob) - 1e-5
        assert before == previous and row['alpha_adam_step'] == index + 1
        expected_gradient = target - logprob
        expected_objective = before * expected_gradient
        # Both original objectives and gradients reduce128 FP32 samples. The
        # bound scales with observed mean absolute magnitude; it is unrelated
        # to financial-action or executable-target acceptance thresholds.
        gradient_bound = 8 * epsilon * (abs(target) + abs_logprob) + 1e-7
        loss_bound = 8 * epsilon * max(1., abs(before)) * (abs(target) + abs_logprob) + 1e-7
        objective_error, gradient_error = abs(objective - expected_objective), abs(gradient - expected_gradient)
        assert gradient_error <= gradient_bound, 'Actual alpha backward gradient does not use the chosen target'
        assert objective_error <= loss_bound, 'Actual native alpha objective does not use log_alpha*(T-logprob)'
        norm = np.float32(abs(gradient))
        coefficient = np.minimum(np.float32(1.), np.float32(3.) / np.float32(norm + np.float32(1e-6)))
        expected_clipped = float(np.float32(gradient) * coefficient)
        clipped_error = abs(clipped - expected_clipped)
        assert clipped_error <= 8 * epsilon * max(1., abs(expected_clipped))
        if 'entropy_grad_norm' in row:
            assert abs(float(row['entropy_grad_norm']) - abs(gradient)) <= 8 * epsilon * max(1., abs(gradient))
        assert clamped == float(np.clip(after, -16., 2.))
        if index == 0:
            expected_first = np.float32(before - .0003 * clipped / (abs(clipped) + 1e-8))
            assert abs(after - float(expected_first)) <= 2e-7, 'First actual Adam update differs from its hand calculation'
        previous = clamped
        worst_objective = max(worst_objective, objective_error)
        worst_gradient = max(worst_gradient, gradient_error)
        worst_clipped = max(worst_clipped, clipped_error)
    return {'passed': True, 'actual_alpha_updates': len(rows), 'target_entropy_actual': target_entropy,
            'maximum_alpha_objective_error': worst_objective, 'maximum_alpha_gradient_error': worst_gradient,
            'maximum_clipped_gradient_error': worst_clipped, 'final_alpha_log': previous,
            'native_loss_formula': 'log_alpha*(target_entropy-log_probability)',
            'sb3_entropy_semantic_equivalence_claimed': False}


def recipe_sha(parameters):
    assert parameters == COMMON | {'target_entropy': -1.}
    return account.core.canonical({'schema': 'native-elegantrl-modsac-entropy-minus1-v1', 'parameters': parameters,
                                   'alpha_objective': 'mean(alpha_log*(target_entropy-logprob).detach())'})


def network_sha(checkpoint):
    import hashlib
    digest = hashlib.sha256()
    for module in ('act', 'cri', 'act_target', 'cri_target'):
        for name, tensor in sorted(checkpoint['modules'][module].items()):
            values = tensor.detach().cpu().numpy()
            digest.update((module + ':' + name + str(values.shape) + str(values.dtype)).encode())
            digest.update(values.tobytes())
    digest.update(checkpoint['alpha_log'].detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def entropy_replay_audit(checkpoint, record, market, features, episodes, steps=32768):
    """Audit the new model's actual data, bootstrap, optimizer state and reward."""
    updates = steps - 512; counters = record['counters']; identity = checkpoint['identity']
    assert checkpoint['counters'] == counters and checkpoint['parameters'] == COMMON | {'target_entropy': -1.}
    assert identity['symbol'] == 'ETHUSDT' and identity['capital_quote'] == 10000 and identity['target_entropy'] == -1
    assert pd.Timestamp(identity['training_start']) == pd.Timestamp(account.SPLITS['train'][0])
    assert pd.Timestamp(identity['training_end']) == pd.Timestamp(account.SPLITS['train'][1])
    assert identity['costs'] == account.COSTS['base'] and not identity['protective_stop'] and not identity['filters_enabled']
    assert counters['environment_steps'] == steps and counters['critic_updates'] == counters['entropy_updates'] == updates
    assert counters['truncations'] == steps // 32 and counters['terminals'] == 0
    assert checkpoint['exact_resume_available'] and checkpoint['collector_state'] is not None
    replay = checkpoint['replay']
    assert replay['cur_size'] == replay['writes'] == steps and replay['timeouts'] == steps // 32
    assert replay['samples_drawn'] == updates * 128 and replay['terminals'] == 0
    arrays = [value.detach().cpu().numpy() for value in replay['arrays']]
    obs, action, reward, undone, unmask, nxt = arrays
    assert obs.shape == nxt.shape == (steps, 13) and action.shape == (steps, 1)
    assert all(np.isfinite(value).all() for value in arrays) and (np.abs(action) <= 1).all()
    np.testing.assert_array_equal(undone, np.ones((steps, 1), dtype=np.float32))
    np.testing.assert_array_equal(unmask, np.ones((steps, 1), dtype=np.float32))
    days = pd.DatetimeIndex([day for episode in episodes for day in
                            pd.date_range(episode['start'], episode['end_exclusive'], freq='D', inclusive='left')])
    assert len(days) == steps
    np.testing.assert_allclose(obs[:, :10], features.loc[days].to_numpy(dtype=np.float32), atol=2e-6, rtol=0)
    np.testing.assert_allclose(nxt[:, :10], features.loc[days + pd.Timedelta(days=1)].to_numpy(dtype=np.float32), atol=2e-6, rtol=0)
    wallet = account.training_wallet_reward_audit(market, episodes, obs, nxt, action, reward)
    for name, count in [('cri_optimizer', updates), ('act_optimizer', counters['actor_updates']), ('alpha_optim', updates)]:
        optimizer = checkpoint['optimizers'][name]
        actual = {int(value['step'].item()) for value in optimizer['state'].values() if 'step' in value}
        assert actual == {count}
        for group in optimizer['param_groups']:
            assert group['lr'] == .0003 and group['betas'] == (.9, .999) and group['eps'] == 1e-8
            assert group['weight_decay'] == 0 and not group['amsgrad'] and not group['maximize']
    heads = {name.split('.')[0] for name in checkpoint['modules']['cri'] if name.startswith('decoder_q')}
    assert len(heads) == checkpoint['contract']['critic_heads'] == 8
    assert checkpoint['contract']['target_entropy'] == -1
    extension = checkpoint['entropy_extension']
    assert extension['target_entropy_actual'] == -1 and extension['recipe_sha256'] == recipe_sha(checkpoint['parameters'])
    assert extension['network_sha256'] == network_sha(checkpoint) == checkpoint['parameter_sha256']
    return {'passed': True, 'actual_samples_checked': steps, 'actual_timeouts': steps // 32,
            'causal_training_and_terminal_next_features_checked': True, 'time_limit_bootstrap_preserved': True,
            'actual_optimizer_states_checked': True, 'wallet_and_reward': wallet}


def alpha_diagnostics_audit(checkpoint, native_record, rows):
    diagnostics = native_record['entropy_diagnostics']
    assert checkpoint['entropy_extension']['diagnostics'] == diagnostics
    assert diagnostics['updates_observed'] == len(rows)
    for field, counter in [('alpha_upper_clamp_touched', 'upper_clamp_touches'),
                           ('alpha_lower_clamp_touched', 'lower_clamp_touches'), ('alpha_clamp_changed', 'clamp_changes')]:
        assert diagnostics[counter] == sum(bool(row[field]) for row in rows)
    for row in rows:
        before, after = row['alpha_log_after_optimizer'], row['alpha_log_after_clamp']
        assert row['alpha_clamp_changed'] == (before != after)
        assert row['alpha_upper_clamp_touched'] == (before >= 2.)
        assert row['alpha_lower_clamp_touched'] == (before <= -16.)
    assert float(checkpoint['alpha_log'].item()) == rows[-1]['alpha_log_after_clamp'] == diagnostics['alpha_log_final']
    probes = diagnostics['logprob_probes']; assert len(probes) == 2
    assert [row['global_critic_update_index'] for row in probes] == [0, len(rows) - 1]
    epsilon = np.finfo(np.float32).eps; worst = 0.
    for probe in probes:
        lp = np.asarray(probe['current_logprobs_float32'], dtype=np.float32)
        assert lp.shape == (128,) and np.isfinite(lp).all()
        row = rows[probe['global_critic_update_index']]
        for name, value in probe.items():
            if name not in ('global_critic_update_index', 'current_logprobs_float32'):
                assert row[name] == value
        mean, magnitude = float(lp.astype(np.float64).mean()), float(np.abs(lp.astype(np.float64)).mean())
        error = abs(row['alpha_gradient_raw'] - (-1 - mean)); worst = max(worst, error)
        assert error <= 8 * epsilon * (1 + magnitude) + 1e-7
        expected = row['alpha_log_before'] * (-1 - mean)
        assert abs(row['alpha_objective'] - expected) <= 8 * epsilon * max(1., abs(row['alpha_log_before'])) * (1 + magnitude) + 1e-7
    return {'passed': True, 'actual_complete_logprob_batches': 2, 'maximum_full_batch_gradient_error': worst,
            'upper_clamp_touches': diagnostics['upper_clamp_touches'], 'lower_clamp_touches': diagnostics['lower_clamp_touches'],
            'clamp_changes': diagnostics['clamp_changes'], 'final_alpha_log': diagnostics['alpha_log_final'],
            'final_alpha': diagnostics['alpha_final']}


def mechanism_probe_audit(directory):
    directory = Path(directory); receipt = read(directory / 'paired_alpha_probe.json')
    with np.load(directory / 'paired_alpha_probe.npz', allow_pickle=False) as arrays:
        old, new = arrays['old_current_logprobs'], arrays['new_current_logprobs']
    assert old.shape == new.shape == (128,) and old.dtype == new.dtype == np.float32
    assert np.isfinite(old).all()
    np.testing.assert_array_equal(old, new)
    mean = float(old.astype(np.float64).mean())
    assert receipt['control_target'] == 0 and receipt['candidate_target'] == -1
    assert receipt['native_gradient_updates_per_variant'] == 1
    assert abs(receipt['control_alpha_gradient'] - -mean) <= 1e-6
    assert abs(receipt['candidate_alpha_gradient'] - (-1 - mean)) <= 1e-6
    difference = receipt['candidate_alpha_gradient'] - receipt['control_alpha_gradient']
    assert difference == receipt['gradient_difference'] and abs(difference + 1) <= 1e-6
    assert receipt['initial_modules_optimizers_replay_and_rng_exact'] and receipt['passed']
    trace = alpha_trace_audit([receipt['candidate_trace']], -1., 1)
    expected_control = float(np.float32(-1 - .0003 * receipt['control_alpha_gradient'] / (abs(receipt['control_alpha_gradient']) + 1e-8)))
    assert abs(receipt['control_alpha_log_after'] - expected_control) <= 2e-7
    assert receipt['control_alpha_log_after'] < -1 < receipt['candidate_trace']['alpha_log_after_optimizer']
    assert receipt['private_requests'] == receipt['real_orders'] == 0
    return {'passed': True, 'same_actual_logprob_batch_exact': True, 'batch_size': 128,
            'observed_gradient_difference': difference, 'expected_gradient_difference': -1.,
            'first_actual_adam_directions_opposite': True, 'candidate_trace': trace,
            'source_files_sha256': file_hashes(directory), 'validation_or_year_performance_used': False}


def verify_protocol(output):
    output = Path(output); p = read(output / 'protocol.json'); plan = p['plan']
    smoke = plan['role'] == 'diagnostic_smoke'
    assert plan['role'] in ('diagnostic_smoke', 'fixed_entropy_ablation')
    assert plan['seeds'] == ([3] if smoke else list(range(30))) and plan['steps'] == (1024 if smoke else 32768)
    assert read(output / 'protocol_receipt.json')['protocol_sha256'] == sha(output / 'protocol.json')
    assert p['plan_sha256'] == sha(output / 'study_plan.json') and read(output / 'study_plan.json') == plan
    assert plan['symbol'] == 'ETHUSDT' and plan['capital'] == 10000 and not plan['filters_enabled']
    assert plan['train'] == account.SPLITS['train'] and plan['validation'] == account.SPLITS['validation'] and plan['evaluation'] == account.SPLITS['evaluation']
    assert plan['shared_parameters'] == COMMON and plan['only_changed_learning_parameter'] == {'target_entropy': {'from': 0., 'to': -1.}}
    for group, (native, target) in GROUPS.items():
        assert plan['groups'][group]['native_algorithm'] == native and plan['groups'][group]['target_entropy'] == target
    assert plan['episode_days'] == 32 and plan['cash_floor'] == .05 and plan['max_asset_weight'] == .95
    assert plan['rebalance_band'] == .025 and plan['drawdown_penalty'] == .25 and not plan['protective_stop']
    assert plan['costs'] == account.COSTS and plan['training_costs'] == account.COSTS['base']
    assert plan['target_gate_threshold'] == 1.9e-6 and plan['independent_math_threshold'] == 2e-12
    assert plan['raw_action_threshold_diagnostic'] == 2e-6 and plan['raw_action_status_never_hidden']
    assert plan['cpu_affinity_count'] == plan['cpu_pool_limit'] == 77 and plan['threads_per_worker'] == 1
    assert not plan['parameter_search'] and not plan['seed_selection'] and plan['no_train_validation_merge']
    assert not plan['fresh_holdout'] and plan['test_year_already_observed'] and plan['private_requests'] == plan['real_orders'] == 0
    assert plan['alpha_formula_unchanged'] == 'mean(alpha_log*(target_entropy-logprob).detach())'
    assert 'not semantic SB3 entropy alignment' in plan['entropy_sign_caveat']
    assert len(p['resources']['affinity']) == 77 and p['resources']['affinity_count'] == 77
    assert sorted(os.sched_getaffinity(0)) == p['resources']['affinity']
    for name, digest in p['source_sha256'].items():
        assert sha(output / 'frozen_source' / name) == digest
        if not (smoke and name == 'sac_runtime/modsac_entropy_audit.py'):
            assert sha(account.ROOT / name) == digest
    assert p['dataset']['dataset_sha256'] == '415d74119995d2814d7cd900e01373ae059715e3b471748cebf744eb4c4ee705'
    assert sha(p['dataset']['path']) == p['dataset']['dataset_sha256']
    assert sha(Path(p['dataset']['path']).parent / 'manifest.json') == p['dataset']['manifest_sha256']
    assert sha(p['portable_market']['path']) == p['portable_market']['sha256']
    source = Path(p['old_source']['directory'])
    assert p['old_source']['final_audit_sha256'] == OLD_AUDIT_SHA == sha(source / 'independent_final_audit.json')
    assert p['old_source']['auditor_source_sha256'] == 'f7a22c95883e3a3bc52ae56542946cecf66e6c8f1bfdeff4f0051006451fdd5e'
    assert sha(source / 'protocol.json') == p['old_source']['protocol_sha256']
    assert sha(source / 'summary.json') == p['old_source']['summary_sha256']
    assert sha(source / 'economic_inference_revision.json') == p['old_source']['revision_sha256']
    return p


def preflight_data(p):
    import pickle
    market, features = account.market_and_features(str(Path(p['portable_market']['path']).resolve()))
    with gzip.open(p['dataset']['path'], 'rb') as stream:
        original = pickle.load(stream)
    expected = pd.concat([original['hourly_' + name]['ETHUSDT'].rename(name) for name in ('open', 'high', 'low', 'close', 'volume')], axis=1)
    assert market.index.equals(expected.index)
    np.testing.assert_array_equal(market.to_numpy(), expected.to_numpy())
    quality, _ = account.quality_and_starts(market, features)
    assert quality['eligible_windows'] == 1217 and quality['covered_training_days'] == 1403
    assert quality['eligible_dates_sha256'] == p['eligible_dates_sha256']
    for key, value in quality.items():
        if key != 'eligible_dates_sha256': assert value == p['training_window_quality'][key]
    before = features.index <= pd.Timestamp(account.SPLITS['train'][1])
    cropped = account.core.features(market.loc[market.index < pd.Timestamp(account.SPLITS['train'][1])])
    np.testing.assert_array_equal(features.loc[before], cropped.reindex(features.index[before]))
    changed = market.copy(); after = changed.index >= pd.Timestamp(account.SPLITS['train'][1])
    changed.loc[after, ['open', 'high', 'low', 'close']] *= 7; changed.loc[after, 'volume'] *= 11
    np.testing.assert_array_equal(features.loc[before], account.core.features(changed).loc[before])
    for window in ('validation', 'evaluation'):
        start, end = account.SPLITS[window]
        assert np.isfinite(market.loc[pd.date_range(start, end, freq='h', inclusive='left')]).all().all()
        assert np.isfinite(features.loc[pd.date_range(start, end, freq='D', inclusive='left')]).all().all()
    return {'passed': True, 'rows': len(market), 'missing_cells': int(market.isna().sum().sum()), 'quality': quality,
            'source_values_and_nans_exact': True, 'training_future_truncation_and_perturbation_equal': True}


def comparison_model_check(output, group, seed):
    output = Path(output); p = read(output / 'protocol.json'); folder = output / 'models' / group / f'seed{seed}'
    comparison = read(folder / 'comparison_manifest.json'); manifest = read(folder / 'manifest.json')
    native, target = GROUPS[group]
    assert comparison['group'] == comparison['algorithm'] == group and comparison['native_algorithm'] == native
    assert comparison['target_entropy'] == target and comparison['seed'] == seed
    assert comparison['trained_symbol'] == 'ETHUSDT' and comparison['capital'] == 10000
    assert comparison['comparison_protocol_sha256'] == sha(output / 'protocol.json')
    assert comparison['source_manifest_sha256'] == sha(folder / 'manifest.json')
    assert comparison['model_sha256'] == sha(folder / comparison['model_file']) == manifest['model_sha256']
    assert comparison['new_training_this_study'] == (group == 'modsac_m1') and comparison['source_reused'] == (group != 'modsac_m1')
    assert comparison['parameters'] == manifest['parameters'] | {'target_entropy': target}
    assert comparison['comparison_recipe_sha256'] == account.core.canonical({'native_algorithm': native, 'parameters': comparison['parameters']})
    assert comparison['native_recipe_sha256'] == manifest.get('recipe_sha256')
    if group != 'modsac_m1':
        origin = p['old_models'][f'{group}/seed{seed}']; source = Path(origin['directory'])
        for name, digest in origin['source_files_sha256'].items():
            assert sha(source / name) == sha(folder / name) == digest
        assert comparison['model_sha256'] == origin['model_sha256']
        ancestor = read(Path(p['old_source']['directory']) / 'independent_final_audit.json')
        prior = next(row for row in ancestor['model_checks'] if row['algorithm'] == native and row['seed'] == seed)
        assert comparison['model_sha256'] == prior['model_sha256']
        assert prior['economic_acceptance']['original_raw_passed'] == (not (group == 'modsac0' and seed == 29))
    return {'group': group, 'native_algorithm': native, 'seed': seed, 'target_entropy': target,
            'model_sha256': comparison['model_sha256'], 'comparison_manifest_sha256': sha(folder / 'comparison_manifest.json'),
            'manifest_sha256': sha(folder / 'manifest.json'), 'record_sha256': sha(folder / 'record.json'),
            'new_training_this_study': group == 'modsac_m1', 'old_weights_and_evidence_exact': group != 'modsac_m1',
            'files_sha256': file_hashes(folder), 'passed': True}


def reused_case_audit(output, canonical_id):
    output = Path(output); p = read(output / 'protocol.json'); origin = p['old_cases'][canonical_id]
    source, copied = Path(origin['source_directory']), output / 'accounts' / canonical_id
    for name, digest in origin['source_files_sha256'].items():
        assert sha(source / name) == sha(copied / name) == digest
    alias = read(copied / 'comparison_case.json'); group = canonical_id.split('__')[0]
    old = read(copied / 'summary.json'); seed = old['seed']
    old_meta = read(copied / 'metadata.json')
    assert not old['protective_stop'] and not old.get('risk_locked', False)
    assert not old_meta['protective_stop'] and not old_meta.get('risk_locked', False)
    assert alias['canonical_run_id'] == canonical_id and alias['group'] == group and alias['source_reused']
    assert alias['native_algorithm'] == GROUPS[group][0] and alias['target_entropy'] == GROUPS[group][1]
    assert alias['source_run_id'] == old['run_id'] == origin['source_run_id']
    assert alias['source_directory'] == origin['source_directory']
    assert alias['source_files_sha256'] == origin['source_files_sha256']
    assert alias['comparison_protocol_sha256'] == sha(output / 'protocol.json')
    model = comparison_model_check(output, group, seed)
    assert model['model_sha256'] == old['model_sha256']
    definition = account.expected_matrix()[old['run_id']]
    checked = account.audit_case((p['old_source']['directory'], old['run_id'], definition))
    assert checked['summary_sha256'] == sha(copied / 'summary.json')
    return {**checked, 'run_id': canonical_id, 'group': group, 'algorithm': group,
            'native_algorithm': GROUPS[group][0], 'target_entropy': GROUPS[group][1],
            'source_run_id': old['run_id'], 'new_execution_this_study': False, 'source_reused': True,
            'files_sha256': file_hashes(copied), 'copied_files_byte_verified_before_full_ledger_audit': True}


def numeric_model_audit(output, group, seed):
    output = Path(output); folder = output / 'models' / group / f'seed{seed}'
    comparison = read(folder / 'comparison_manifest.json'); native = GROUPS[group][0]
    with np.load(folder / 'action_parity.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    numerical, _, _ = economic.check_probe_arrays(arrays)
    assert numerical['economic_target_passed']
    certificate = read(folder / 'inference_registration.json')
    assert certificate['passed'] == numerical['original_raw_passed']
    assert certificate['original_gpu32_daily_to_cpu64_output_max_error'] == numerical['raw_max_error']
    assert certificate['source_model_sha256'] == comparison['model_sha256'] == sha(folder / comparison['model_file'])
    state = mathematics.checkpoint_actor(str(folder / comparison['model_file']), native)
    cpu, gpu, obs = arrays['cpu64_daily_actions_raw'], arrays['gpu64_daily_actions_raw'], arrays['observations_float32']
    assert obs.shape == (65, 13) and obs.dtype == np.float32 and np.isfinite(obs).all()
    np.testing.assert_array_equal(arrays['cpu64_daily_api_actions_float32'], cpu.astype(np.float32))
    math_error = float(np.max(np.abs(mathematics.mathematical_actor(state, native, obs) - cpu)))
    assert max(math_error, float(np.max(np.abs(cpu - gpu))), float(np.max(np.abs(cpu - arrays['cpu64_batch_actions_raw']))),
               float(np.max(np.abs(gpu - arrays['gpu64_batch_actions_raw'])))) <= 2e-12
    digest = mathematics.actor_digest(state)
    assert digest == certificate['source_actor_sha256_before'] == certificate['source_actor_sha256_after']
    for name in ('cpu64_certificate', 'gpu64_certificate'):
        assert certificate[name]['source_actor_sha256'] == digest
        assert certificate[name]['promoted_actor_sha256'] == mathematics.actor_digest(state, True)
        assert certificate[name]['promoted_roundtrip_exact'] and certificate[name]['original_actor_unchanged']
    registered = read(folder / 'comparison_target_registration.json')
    assert registered['passed'] and registered['target_tolerance'] == 1.9e-6 and registered['math_tolerance'] == 2e-12
    assert registered['raw_gate_passed'] == numerical['original_raw_passed'] and registered['raw_max_error'] == numerical['raw_max_error']
    assert registered['target_max_error'] == numerical['target_max_error'] and registered['math_max_error'] == math_error
    assert registered['group'] == group and registered['seed'] == seed and registered['target_entropy'] == GROUPS[group][1]
    assert registered['comparison_protocol_sha256'] == sha(output / 'protocol.json')
    assert registered['raw_registration_sha256'] == sha(folder / 'inference_registration.json')
    assert registered['arrays_sha256'] == sha(folder / 'action_parity.npz')
    assert len(registered['affinity']) == 77 and registered['threads'] == 1
    if group == 'modsac0' and seed == 29:
        assert not numerical['original_raw_passed']
    return {**numerical, 'independent_math_raw_max_error': math_error,
            'comparison_target_registration_sha256': sha(folder / 'comparison_target_registration.json')}


def new_model_audit(output, seed):
    output = Path(output); p = read(output / 'protocol.json'); folder = output / 'models/modsac_m1' / f'seed{seed}'
    comparison = comparison_model_check(output, 'modsac_m1', seed)
    manifest, record, complete = (read(folder / name) for name in ('manifest.json', 'record.json', 'complete.json'))
    steps = p['plan']['steps']; updates = steps - 512
    assert manifest['algorithm'] == manifest['native_algorithm'] == 'modsac' and manifest['group'] == 'modsac_m1'
    assert manifest['seed'] == seed and manifest['target_entropy'] == record['target_entropy_actual'] == -1.
    assert manifest['capital'] == 10000 and manifest['training'] == account.SPLITS['train'] and manifest['steps'] == steps
    assert manifest['protocol_sha256'] == sha(output / 'protocol.json') and manifest['new_training'] and not manifest['source_reused']
    assert manifest['private_requests'] == manifest['real_orders'] == 0
    assert complete['passed'] and complete['target_gate_passed'] and complete['model_sha256'] == manifest['model_sha256']
    assert complete['manifest_sha256'] == record['manifest_sha256'] == sha(folder / 'manifest.json')
    assert len(record['affinity']) == 77 and record['threads'] == 1 and record['device']['pid'] == record['pid']
    assert record['device']['actual_gpu_uuid'] == record['device']['requested_gpu_uuid'] and record['device']['fresh_interpreter_per_job']
    assert pd.Timestamp(record['maximum_input_hour']) == pd.Timestamp(account.SPLITS['train'][1]) - pd.Timedelta(hours=1)
    native = read(folder / 'native_training_record.json')
    assert native['target_entropy_actual'] == -1 and native['counters'] == record['counters']
    assert native['trace_sha256'] == sha(folder / 'update_trace.jsonl.gz')
    import torch
    payload = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
    assert payload['seed'] == seed and payload['experiment_identity']['comparison_group'] == 'modsac_m1'
    assert payload['experiment_identity']['protocol_sha256'] == sha(output / 'protocol.json')
    assert payload['parameters'] == manifest['parameters'] == COMMON | {'target_entropy': -1.}
    assert manifest['recipe_sha256'] == record['recipe_sha256'] == native['recipe_sha256'] == recipe_sha(payload['parameters'])
    assert manifest['parameter_sha256'] == native['network_sha256'] == network_sha(payload)
    market, features = account.market_and_features(str(Path(p['portable_market']['path']).resolve()))
    quality, eligible = account.quality_and_starts(market, features)
    assert quality['eligible_dates_sha256'] == p['eligible_dates_sha256']
    for name, value in quality.items():
        if name != 'eligible_dates_sha256': assert record['training_window_quality'][name] == value
    episodes = account.check_episodes(record['training_episodes'], eligible, steps)
    assert native['training_episodes'] == payload['training_episodes'] == record['training_episodes']
    old0 = read(output / 'models/modsac0' / f'seed{seed}' / 'record.json')['training_episodes']
    old_complete = [(row['start'], row['end_exclusive']) for row in old0 if row['completed_steps'] == 32]
    assert [(row['start'], row['end_exclusive']) for row in episodes] == old_complete[:steps // 32]
    replay = entropy_replay_audit(payload, record, market, features, episodes, steps)
    with gzip.open(folder / 'update_trace.jsonl.gz', 'rt', encoding='utf-8') as stream:
        trace = [json.loads(line) for line in stream]
    assert len(trace) == updates
    gate = account.core.adaptive_trace_audit(trace, .995, 512)
    assert gate['actor_updates'] == record['counters']['actor_updates'] and gate['alpha_updates'] == updates
    account.near(gate['final_ema'], record['counters']['critic_value'], 1e-10)
    alpha = alpha_trace_audit(trace, -1., updates)
    diagnostics = alpha_diagnostics_audit(payload, native, trace)
    with np.load(folder / 'action_parity.npz', allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['observations_float32'], np.asarray(native['parity_observations'], dtype=np.float32))
        indexes = np.linspace(0, steps - 1, 65, dtype=int)
        np.testing.assert_array_equal(arrays['observations_float32'], payload['replay']['arrays'][0][indexes].cpu().numpy())
    numeric = numeric_model_audit(output, 'modsac_m1', seed)
    assert complete['raw_gate_passed'] == numeric['original_raw_passed']
    return {**comparison, 'full_new_training_audit': True, 'replay': replay, 'trace': gate, 'alpha': alpha,
            'alpha_diagnostics': diagnostics, 'numeric': numeric, 'completed_episode_calendar_equal_to_mod0': True,
            'completed_episodes': len(episodes), 'environment_steps': steps,
            'trace_sha256': sha(folder / 'update_trace.jsonl.gz'), 'native_training_record_sha256': sha(folder / 'native_training_record.json'),
            'alpha_evidence_sha256': sha(folder / 'native_training_record.json'), 'files_sha256': file_hashes(folder)}


def fresh_case_audit(output, run_id):
    output = Path(output); p = read(output / 'protocol.json'); directory = output / 'accounts' / run_id
    row, meta, execution, repeat, alias = (read(directory / name) for name in
        ('summary.json', 'metadata.json', 'execution.json', 'repeat_audit.json', 'comparison_case.json'))
    group, seed = row['group'], row['seed']; native, target = GROUPS[group]
    assert row['run_id'] == run_id and row['algorithm'] == group and row['native_algorithm'] == native
    assert row['target_entropy'] == target and not row['source_reused'] and row['source_run_id'] is None
    window = row['window_id']; scenario = row['scenario']
    bounds = ([account.SPLITS['validation'][0], '2025-01-04T00:00:00Z'] if window == 'smoke_validation' else account.SPLITS[window])
    assert pd.Timestamp(row['start']) == pd.Timestamp(bounds[0]) and pd.Timestamp(row['end_exclusive']) == pd.Timestamp(bounds[1])
    assert row['market'] == 'ethusdt10000' and row['initial_capital'] == row['capital_quote'] == 10000
    assert row['trained_symbol'] == row['evaluation_symbol'] == 'ETHUSDT' and row['quote'] == 'USDT'
    assert not row['filters_enabled'] and not row['protective_stop'] and not row['training_performed']
    assert alias['canonical_run_id'] == run_id and alias['group'] == group and not alias['source_reused']
    assert alias['comparison_protocol_sha256'] == sha(output / 'protocol.json')
    assert meta['group'] == group and meta['native_algorithm'] == native and meta['target_entropy'] == target
    assert meta['trained_symbol'] == meta['evaluation_symbol'] == meta['pair'] == 'ETHUSDT' and meta['cash_symbol'] == 'USDT'
    assert not meta['protective_stop'] and not meta['training_performed'] and not meta['source_identity_changed'] and not meta['transfer']
    assert meta['quantity_model'] == 'fractional units; no historical exchange lot/minimum reconstruction'
    assert meta['cash_floor_target'] == .05 and meta['max_asset_weight_target'] == .95
    assert meta['rebalance_band'] == .025 and meta['drawdown_penalty'] == .25 and not meta['bnb_fee_discount']
    folder = output / 'models' / group / f'seed{seed}'; comparison = read(folder / 'comparison_manifest.json')
    assert row['model_sha256'] == execution['model_sha256'] == comparison['model_sha256'] == sha(folder / comparison['model_file'])
    assert row['model_manifest_sha256'] == sha(folder / 'manifest.json')
    assert row['comparison_model_manifest_sha256'] == sha(folder / 'comparison_manifest.json')
    assert not row['risk_locked']
    assert execution['passed'] and execution['counters_before'] == execution['counters_after']
    assert execution['native_algorithm'] == native and execution['target_entropy'] == target
    assert not execution['training_performed'] and not execution['gpu_initialized']
    assert execution['private_requests'] == execution['real_orders'] == 0 and len(execution['affinity']) == 77 and execution['threads'] == 1
    assert repeat['passed'] and repeat['passes'] == 2 and repeat['actions_equal']
    assert repeat['fingerprints'] == read(directory / 'fingerprints.json')
    assert hashlib.sha256(gzip.decompress((directory / 'equity_1h.csv.gz').read_bytes())).hexdigest() == repeat['fingerprints']['equity']
    for key, filename in [('fills', 'fills.csv'), ('weights', 'weights.csv'), ('boundary_equity', 'boundary_equity.csv')]:
        assert sha(directory / filename) == repeat['fingerprints'][key]
    market, features = account.market_and_features(str(Path(p['portable_market']['path']).resolve()))
    equity = pd.read_csv(directory / 'equity_1h.csv.gz', float_precision='round_trip')
    fills = pd.read_csv(directory / 'fills.csv', float_precision='round_trip'); actions = read(directory / 'actions.json')
    costs = account.COSTS[scenario]
    account.near(meta['fee_rate'], costs['fee']); account.near(meta['slippage'], costs['slippage'])
    result, own, peaks = account.financial_replay(market, equity, fills, *bounds, costs, 'ETHUSDT', 10000., False)
    for key in ('net_return', 'max_drawdown', 'final_equity', 'final_cash', 'final_base_value', 'fees', 'slippage_cost',
                'total_notional', 'turnover', 'net_liquidation_equity', 'net_liquidation_return'):
        account.near(row[key], result[key])
    assert row['fills'] == result['fills'] and row['observed_hours'] == result['observed_hours']
    observations = account.core.observation_audit(features, actions, *bounds, own, peaks)
    quantities = account.check_primary_quantities(market, actions, fills, own, costs)
    state = mathematics.checkpoint_actor(str(folder / comparison['model_file']), native)
    expected_actions = mathematics.mathematical_actor(state, native, np.asarray([item['observation'] for item in actions], dtype=np.float32)).astype(np.float32)
    action_error = float(np.max(np.abs(expected_actions.astype(np.float64) - np.asarray([item['action'] for item in actions], dtype=np.float32).astype(np.float64))))
    assert action_error <= 2e-7
    certificate = execution['uniform_inference']
    assert certificate['source_actor_sha256'] == mathematics.actor_digest(state)
    assert certificate['promoted_actor_sha256'] == mathematics.actor_digest(state, True)
    assert certificate['promoted_roundtrip_exact'] and certificate['original_actor_unchanged']
    exposure = float(np.mean(own[:, 3] / own[:, 0])); account.near(row['average_exposure'], exposure)
    daily = pd.read_csv(directory / 'daily_equity.csv', float_precision='round_trip')
    nav = np.r_[10000., own[23::24, 0]]; dd = np.r_[0., own[23::24, 0] / peaks[23::24] - 1]
    assert pd.DatetimeIndex(pd.to_datetime(daily.timestamp, utc=True)).equals(pd.date_range(*bounds, freq='D'))
    np.testing.assert_allclose(daily.equity, nav, atol=1e-7, rtol=1e-10)
    np.testing.assert_allclose(daily.net_return, nav / 10000 - 1, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(daily.drawdown, dd, atol=1e-10, rtol=1e-10)
    ends = {}
    for stamp, value in zip(pd.to_datetime(equity.timestamp, utc=True), own[:, 0]):
        ends[stamp.strftime('%Y-%m')] = value
    monthly = pd.read_csv(directory / 'monthly_returns.csv', float_precision='round_trip'); values = np.asarray(list(ends.values()))
    assert monthly.month.tolist() == list(ends)
    np.testing.assert_allclose(monthly['return'], values / np.r_[10000., values[:-1]] - 1, atol=1e-10, rtol=1e-10)
    return {'run_id': run_id, 'group': group, 'algorithm': group, 'native_algorithm': native, 'target_entropy': target,
            'seed': seed, 'window_id': window, 'scenario': scenario, 'new_execution_this_study': True, 'source_reused': False,
            'source_run_id': None, 'passed': True, **result, **observations, 'average_exposure': exposure,
            'zero_fills': len(fills) == 0, 'independent_action_api_max_error': action_error,
            'fractional_order_check': quantities, 'summary_sha256': sha(directory / 'summary.json'),
            'execution_sha256': sha(directory / 'execution.json'), 'files_sha256': file_hashes(directory)}


def stored_bindings(output, rows, kind):
    output = Path(output)
    for row in rows:
        directory = (output / 'accounts' / row['run_id'] if kind == 'case' else
                     output / 'models' / row['group'] / f"seed{row['seed']}")
        for name, digest in row['files_sha256'].items():
            assert sha(directory / name) == digest


def canonical_expected(source, group, source_reused, comparison_manifest_sha256):
    expected = dict(source)
    expected.update(run_id=f"{group}__seed{source['seed']}__{source['window_id']}__{source['scenario']}",
                    algorithm=group, group=group, native_algorithm=GROUPS[group][0], target_entropy=GROUPS[group][1],
                    source_run_id=source['run_id'] if source_reused else None, source_reused=source_reused,
                    market='ethusdt10000', role='primary', capital_quote=10000., trained_symbol='ETHUSDT',
                    evaluation_symbol='ETHUSDT', quote='USDT', filters_enabled=False, protective_stop=False,
                    training_performed=False, risk_locked=False, comparison_model_manifest_sha256=comparison_manifest_sha256)
    return expected


def audit_study(output, phase, workers=77):
    output = Path(output).resolve(); resources = bind_resources(); p = verify_protocol(output)
    smoke = p['plan']['role'] == 'diagnostic_smoke'; seeds = p['plan']['seeds']; protocol_sha = sha(output / 'protocol.json')
    receipt = {'at': datetime.now(timezone.utc).isoformat(), 'passed': True, 'phase': phase,
               'protocol_sha256': protocol_sha, 'auditor_source_sha256': sha(__file__), 'resources': resources,
               'private_requests': 0, 'economic_requests': 0, 'fresh_holdout': False, 'live_authorization': False,
               'diagnostic_only': smoke, 'audit_revision_after_diagnostic_training_only': smoke,
               'sb3_entropy_semantic_equivalence_claimed': False}
    if phase == 'preflight':
        receipt.update(data=preflight_data(p), mechanism=mechanism_probe_audit(account.ROOT / 'probe/independent_mechanism'))
    elif phase == 'reuse':
        assert not smoke and len(p['old_cases']) == 240
        models, model_resources = parallel('comparison_model_check', [(str(output), group, seed) for group in ('sac', 'modsac0') for seed in seeds], workers)
        cases, case_resources = parallel('reused_case_audit', [(str(output), run_id) for run_id in p['old_cases']], workers)
        receipt.update(models=len(models), cases=len(cases), accounts=len(cases), model_checks=models, case_checks=cases,
                       reused_models=60, reused_accounts=240, new_trained_models=0, newly_executed_accounts=0,
                       stage_resources={'models': model_resources, 'cases': case_resources})
    else:
        if phase in ('training', 'smoke'):
            if not smoke:
                reused = read(output / 'independent_reuse_audit.json')
                assert reused['passed'] and reused['protocol_sha256'] == protocol_sha and reused['auditor_source_sha256'] == sha(__file__)
                stored_bindings(output, reused['case_checks'], 'case'); stored_bindings(output, reused['model_checks'], 'model')
                models = reused['model_checks']
            else:
                models, _ = parallel('comparison_model_check', [(str(output), group, seed) for group in ('sac', 'modsac0') for seed in seeds], workers)
            new_models, training_resources = parallel('new_model_audit', [(str(output), seed) for seed in seeds], workers)
            models += new_models
            numeric, numeric_resources = parallel('numeric_model_audit', [(str(output), group, seed) for group in GROUPS for seed in seeds], workers)
            for (group, seed), checked in zip([(group, seed) for group in GROUPS for seed in seeds], numeric):
                model = next(row for row in models if row['group'] == group and row['seed'] == seed)
                model['numeric'] = checked
                model['files_sha256'] = file_hashes(output / 'models' / group / f'seed{seed}')
            receipt['stage_resources'] = {'new_training_models': training_resources, 'numeric_models': numeric_resources}
        else:
            training = read(output / 'independent_training_audit.json')
            assert training['passed'] and training['protocol_sha256'] == protocol_sha and training['auditor_source_sha256'] == sha(__file__)
            models = training['model_checks']; stored_bindings(output, models, 'model')
        assert len(models) == len(seeds) * 3 and {(row['group'], row['seed']) for row in models} == {(g, s) for g in GROUPS for s in seeds}
        if not smoke:
            assert next(row for row in models if row['group'] == 'modsac0' and row['seed'] == 29)['numeric']['original_raw_passed'] is False
        receipt.update(models=len(models), new_trained_models=len(seeds), reused_models=2 * len(seeds), model_checks=models,
                       paired_training_episodes=[{'seed': seed, 'completed_calendar_equal': True,
                           'compared_complete_episodes': p['plan']['steps'] // 32} for seed in seeds],
                       original_mod0_seed29_raw_failure_preserved=not smoke,
                       numeric_passed_models=sum(row['numeric']['economic_target_passed'] for row in models),
                       raw_failed_models=sum(not row['numeric']['original_raw_passed'] for row in models))
        if phase in ('final', 'smoke'):
            summaries = read(output / 'summary.json')
            if smoke:
                ids = [f'{group}__seed3__smoke_validation__{scenario}' for group in GROUPS for scenario in account.COSTS]
                cases, case_resources = parallel('fresh_case_audit', [(str(output), run_id) for run_id in ids], workers)
                assert {row['run_id'] for row in summaries} == set(ids) and len(summaries) == 6
            else:
                expected = expected_matrix(); assert len(summaries) == 360 and {row['run_id'] for row in summaries} == set(expected)
                reused = read(output / 'independent_reuse_audit.json')
                assert reused['passed'] and reused['protocol_sha256'] == protocol_sha and reused['auditor_source_sha256'] == sha(__file__)
                stored_bindings(output, reused['case_checks'], 'case')
                cases = reused['case_checks']
                ids = [run_id for run_id, row in expected.items() if row['group'] == 'modsac_m1']
                new_cases, case_resources = parallel('fresh_case_audit', [(str(output), run_id) for run_id in ids], workers)
                cases += new_cases
            indexed = {row['run_id']: row for row in summaries}
            for case in cases:
                raw = read(output / 'accounts' / case['run_id'] / 'summary.json')
                comparison_sha = sha(output / 'models' / case['group'] / f"seed{case['seed']}" / 'comparison_manifest.json')
                expected_row = canonical_expected(raw, case['group'], case['source_reused'], comparison_sha) if case['source_reused'] else raw
                assert indexed[case['run_id']] == expected_row
            distributions = []
            for group, window, scenario in sorted({(row['group'], row['window_id'], row['scenario']) for row in cases}):
                selected = [row for row in cases if (row['group'], row['window_id'], row['scenario']) == (group, window, scenario)]
                assert len(selected) == len(seeds) and {row['seed'] for row in selected} == set(seeds)
                distributions.append({'group': group, 'window_id': window, 'scenario': scenario,
                    **account.core.stability(selected), 'zero_fill_models': sum(row['zero_fills'] for row in selected),
                    'median_average_exposure': float(np.median([row['average_exposure'] for row in selected]))})
            receipt.update(cases=len(cases), accounts=len(cases), newly_executed_accounts=sum(row['new_execution_this_study'] for row in cases),
                           reused_accounts=sum(row['source_reused'] for row in cases), case_checks=cases, stability=distributions,
                           summary_sha256=sha(output / 'summary.json'), fresh_case_resources=case_resources,
                           maximum_equity_absolute_error=max(row['maximum_equity_absolute_error'] for row in cases),
                           maximum_observation_absolute_error=max(row['maximum_observation_absolute_error'] for row in cases),
                           maximum_action_math_absolute_error=max(row['independent_action_api_max_error'] for row in cases))
    write_new(output / f'independent_{phase}_audit.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('preflight', 'reuse', 'training', 'final', 'smoke'), required=True)
    parser.add_argument('--workers', type=int, default=77)
    args = parser.parse_args()
    result = audit_study(args.output, args.phase, args.workers)
    print(json.dumps({key: value for key, value in result.items() if key not in ('model_checks', 'case_checks', 'stability')}, allow_nan=False))
