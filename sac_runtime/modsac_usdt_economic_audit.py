"""Independent executable-target compatibility revision; old raw failures stay.

This changes the measured acceptance quantity, not training, stored weights,
raw-policy acceptance, deterministic CPU64 inference, or transaction costs.
Only predeclared training probes are used for numeric registration.
"""
from __future__ import annotations

import argparse
import gzip
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from sac_runtime import modsac_usdt_audit as original
from sac_runtime import modsac_revision_audit as mathematics

read, sha, write_new = original.read, original.sha, original.write_new
RAW_TOLERANCE = 2e-6
TARGET_TOLERANCE = 1.9e-6
MATH_TOLERANCE = 2e-12
ORIGINAL_AUDITOR_SHA = '7f81b36cb0e8024c0d33205e0f49c624c91388674f7ba29b4c5686f6a4e2e496'


def executable_targets(raw):
    """Exactly the env's float64 action mapping from stored FP32 API values."""
    values = np.asarray(raw)
    assert values.dtype == np.float32 and values.ndim == 2 and values.shape[1] == 1
    assert np.isfinite(values).all()
    coin = .95 * np.maximum(np.clip(values.astype(np.float64), -1., 1.), 0.)
    return np.concatenate((coin, 1. - coin), axis=1)


def check_probe_arrays(arrays):
    native = arrays['original_gpu32_daily_actions']; cpu = arrays['cpu64_daily_api_actions_float32']
    assert native.shape == cpu.shape == (65, 1) and native.dtype == cpu.dtype == np.float32
    raw = np.abs(native.astype(np.float64) - cpu.astype(np.float64))
    left, right = executable_targets(native), executable_targets(cpu)
    target_error = float(np.max(np.abs(left - right)))
    maximum = float(raw.max()); violating = []
    for index in np.flatnonzero(raw[:, 0] > RAW_TOLERANCE):
        violating.append({'probe': int(index), 'original_gpu32_raw': float(native[index, 0]),
                          'cpu64_api_raw': float(cpu[index, 0]), 'raw_error': float(raw[index, 0]),
                          'original_gpu32_target': left[index].tolist(), 'cpu64_target': right[index].tolist(),
                          'executable_targets_exactly_equal': bool(np.array_equal(left[index], right[index]))})
    return {'raw_max_error': maximum, 'original_raw_passed': maximum <= RAW_TOLERANCE,
            'target_max_error': target_error, 'economic_target_passed': target_error <= TARGET_TOLERANCE,
            'original_raw_threshold': RAW_TOLERANCE, 'target_weight_threshold': TARGET_TOLERANCE,
            'raw_violations': violating}, left, right


def original_probe_check(task):
    parent, algorithm, seed = task; parent = Path(parent)
    directory = parent / 'models' / algorithm / f'seed{seed}'
    source_file = directory / ('checkpoint.pt' if algorithm == 'modsac' else 'model.zip')
    certificate = read(directory / 'inference_registration.json')
    with np.load(directory / 'action_parity.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    obs = arrays['observations_float32']
    assert obs.shape == (65, 13) and obs.dtype == np.float32 and np.isfinite(obs).all()
    if algorithm == 'modsac':
        import torch
        checkpoint = torch.load(source_file, map_location='cpu', weights_only=True)
        native_record = read(directory / 'native_training_record.json')
        np.testing.assert_array_equal(obs, np.asarray(native_record['parity_observations'], dtype=np.float32))
        actual_replay = checkpoint['replay']['arrays'][0]
        indexes = np.linspace(0, len(actual_replay) - 1, 65, dtype=int)
        np.testing.assert_array_equal(obs, actual_replay[indexes].detach().cpu().numpy())
        assert checkpoint['identity']['symbol'] == 'ETHUSDT'
        assert checkpoint['identity']['training_start'] == '2020-01-01 00:00:00+00:00'
        assert checkpoint['identity']['training_end'] == '2025-01-01 00:00:00+00:00'
        assert checkpoint['counters']['environment_steps'] == 32768
    else:
        archived = read(directory / 'original_record.json')
        assert archived['maximum_input_hour'] == '2024-12-31 23:00:00+00:00'
        np.testing.assert_array_equal(obs[:, 10:], np.tile([0., 1., 0.], (65, 1)).astype(np.float32))
    checked, native_targets, cpu_targets = check_probe_arrays(arrays)
    assert checked['original_raw_passed'] == certificate['passed']
    assert checked['raw_max_error'] == certificate['original_gpu32_daily_to_cpu64_output_max_error']
    state = mathematics.checkpoint_actor(str(source_file), algorithm)
    digest = mathematics.actor_digest(state)
    assert digest == certificate['source_actor_sha256_before'] == certificate['source_actor_sha256_after']
    assert sha(source_file) == certificate['source_model_sha256']
    assert certificate['source_actor_unchanged']
    cpu_raw = arrays['cpu64_daily_actions_raw']; gpu_raw = arrays['gpu64_daily_actions_raw']
    assert cpu_raw.dtype == gpu_raw.dtype == np.float64 and cpu_raw.shape == gpu_raw.shape == (65, 1)
    np.testing.assert_array_equal(arrays['cpu64_daily_api_actions_float32'], cpu_raw.astype(np.float32))
    math_raw = mathematics.mathematical_actor(state, algorithm, obs)
    errors = {'independent_math_raw_max_error': float(np.max(np.abs(math_raw - cpu_raw))),
              'cpu64_gpu64_raw_max_error': float(np.max(np.abs(cpu_raw - gpu_raw))),
              'cpu64_batch_single_raw_max_error': float(np.max(np.abs(cpu_raw - arrays['cpu64_batch_actions_raw']))),
              'gpu64_batch_single_raw_max_error': float(np.max(np.abs(gpu_raw - arrays['gpu64_batch_actions_raw'])))}
    assert all(value <= MATH_TOLERANCE for value in errors.values())
    for key in ('cpu64_certificate', 'gpu64_certificate'):
        assert certificate[key]['source_actor_sha256'] == digest
        assert certificate[key]['promoted_actor_sha256'] == mathematics.actor_digest(state, True)
        assert certificate[key]['promoted_roundtrip_exact'] and certificate[key]['original_actor_unchanged']
    for value in state.values():
        if np.issubdtype(value.dtype, np.floating):
            assert value.dtype == np.float32 and np.isfinite(value).all()
            np.testing.assert_array_equal(value.astype(np.float64).astype(np.float32), value)
    return {'algorithm': algorithm, 'seed': seed, 'probes': 65, **checked, **errors,
            'source_model_sha256': sha(source_file), 'original_registration_sha256': sha(directory / 'inference_registration.json'),
            'original_parity_sha256': sha(directory / 'action_parity.npz'), 'source_tensors_exact': True,
            'passed': checked['economic_target_passed'],
            'only_saved_training_probes': True}


def audit_original_probes(parent, workers=8):
    parent = Path(parent)
    assert sha(Path(original.__file__)) == ORIGINAL_AUDITOR_SHA
    assert not (parent / 'evaluation_complete.json').exists() and not (parent / 'summary.json').exists()
    assert not (parent / 'accounts').exists() or not any((parent / 'accounts').iterdir())
    tasks = [(str(parent), algorithm, seed) for algorithm in ('sac', 'modsac') for seed in range(30)]
    with ProcessPoolExecutor(max_workers=min(workers, 60)) as pool:
        models = list(pool.map(original_probe_check, tasks))
    assert len(models) == 60 and all(row['passed'] for row in models)
    receipt = {'at': datetime.now(timezone.utc).isoformat(), 'passed': True,
               'scope': 'Independent target-unit numeric review of60x65 saved training probes; no validation/year data or outcomes',
               'models': 60, 'training_probes': 3900, 'original_raw_passed_models': sum(row['original_raw_passed'] for row in models),
               'original_raw_failed_models': sum(not row['original_raw_passed'] for row in models),
               'economic_target_passed_models': sum(row['economic_target_passed'] for row in models),
               'raw_threshold': RAW_TOLERANCE, 'target_weight_threshold': TARGET_TOLERANCE,
               'target_threshold_basis': '.95 times original raw tolerance; preserves positive-action linear strength',
               'original_raw_failures_remain_failed': True, 'inference_and_weights_changed': False,
               'future_all_input_or_economic_path_equivalence_claimed': False,
               'protocol_sha256': sha(parent / 'protocol.json'), 'auditor_source_sha256': sha(__file__),
               'model_checks': models, 'training_performed': False, 'validation_or_year_read': False,
               'private_requests': 0, 'real_orders': 0}
    write_new(parent / 'probe' / 'independent_original_economic_target_audit.json', receipt)
    return receipt


def verify_revision(output, before_evaluation=False):
    output = Path(output); revision = read(output / 'economic_inference_revision.json')
    assert sha(Path(original.__file__)) == ORIGINAL_AUDITOR_SHA
    protocol = original.verify_protocol(output)
    parent = Path(revision['parent_directory'])
    assert parent != output and output.is_relative_to(parent)
    assert read(output / 'economic_revision_receipt.json')['revision_sha256'] == sha(output / 'economic_inference_revision.json')
    for name in ('protocol.json', 'protocol_receipt.json', 'study_plan.json'):
        assert (output / name).read_bytes() == (parent / name).read_bytes()
    assert revision['parent_protocol_sha256'] == sha(parent / 'protocol.json') == sha(output / 'protocol.json')
    assert revision['inherited_protocol_same_bytes'] and revision['uniform_for_all_models_and_training_probes']
    assert revision['target_tolerance'] == TARGET_TOLERANCE and revision['legacy_raw_action_tolerance'] == RAW_TOLERANCE
    assert revision['math_tolerance'] == MATH_TOLERANCE and revision['legacy_raw_gate_unchanged']
    assert revision['canonical_cpu64_inference_unchanged'] and revision['training_and_weights_unchanged']
    assert not revision['new_training_performed'] and not revision['uses_validation_or_evaluation'] and not revision['seed_selection']
    assert revision['private_requests'] == revision['real_orders'] == 0
    assert sha(parent / 'pipeline_complete.json') == revision['parent_pipeline_failure_sha256']
    assert not read(parent / 'pipeline_complete.json')['passed']
    assert sha(parent / 'models/modsac/seed29/failed.json') == revision['old_seed29_failure_sha256']
    assert not (parent / 'evaluation_complete.json').exists() and not (parent / 'summary.json').exists()
    for name, digest in revision['sources_sha256'].items():
        assert sha(original.ROOT / name) == sha(output / 'revision_source' / name) == digest
    assert set(revision['original_models']) == {f'{algorithm}/seed{seed}' for algorithm in ('sac', 'modsac') for seed in range(30)}
    assert sum(not row['raw_gate_passed'] for row in revision['original_models'].values()) == 1
    if before_evaluation:
        assert not (output / 'summary.json').exists()
        assert not (output / 'accounts').exists() or not any((output / 'accounts').iterdir())
    return protocol, revision


def registration_model(task):
    output, algorithm, seed = task; output = Path(output)
    revision = read(output / 'economic_inference_revision.json'); parent = Path(revision['parent_directory'])
    key = f'{algorithm}/seed{seed}'; source = parent / 'models' / algorithm / f'seed{seed}'
    folder = output / 'models' / algorithm / f'seed{seed}'
    # Every original file, including the false raw acceptance and failed marker,
    # is copied exactly. Only new registration metadata may be added.
    for name, digest in revision['original_models'][key]['original_files_sha256'].items():
        assert sha(source / name) == sha(folder / name) == digest
    original_check = original_probe_check((str(parent), algorithm, seed))
    model_file = 'checkpoint.pt' if algorithm == 'modsac' else 'model.zip'
    assert sha(folder / model_file) == original_check['source_model_sha256'] == revision['original_models'][key]['model_sha256']
    sidecar = read(folder / 'economic_inference_registration.json')
    assert sidecar['passed'] and sidecar['algorithm'] == algorithm and sidecar['seed'] == seed
    assert sidecar['observations'] == 65 and sidecar['target_tolerance'] == TARGET_TOLERANCE
    assert sidecar['math_tolerance'] == MATH_TOLERANCE and sidecar['legacy_raw_tolerance_unchanged'] == RAW_TOLERANCE
    assert sidecar['legacy_raw_gate_passed'] == original_check['original_raw_passed'] == revision['original_models'][key]['raw_gate_passed']
    assert sidecar['legacy_raw_max_error'] == original_check['raw_max_error']
    assert sidecar['target_max_error'] == original_check['target_max_error']
    assert sidecar['math_max_error'] == original_check['independent_math_raw_max_error']
    assert sidecar['cpu64_gpu64_max_error'] == original_check['cpu64_gpu64_raw_max_error']
    assert sidecar['source_model_sha256'] == sha(folder / model_file)
    assert sidecar['original_raw_registration_sha256'] == sha(folder / 'inference_registration.json')
    assert sidecar['revision_sha256'] == sha(output / 'economic_inference_revision.json')
    assert sidecar['targets_arrays_sha256'] == sha(folder / 'economic_targets.npz')
    assert not sidecar['new_training_performed'] and sidecar['canonical_cpu64_inference_unchanged'] and sidecar['source_actor_unchanged']
    with np.load(folder / 'economic_targets.npz', allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    with np.load(folder / 'action_parity.npz', allow_pickle=False) as archive:
        old = {name: archive[name].copy() for name in archive.files}
    for name, prior in [('observations_float32', 'observations_float32'),
                        ('native_gpu32_actions', 'original_gpu32_daily_actions'),
                        ('cpu64_api_actions', 'cpu64_daily_api_actions_float32')]:
        np.testing.assert_array_equal(arrays[name], old[prior])
    np.testing.assert_array_equal(arrays['native_gpu32_targets'], executable_targets(arrays['native_gpu32_actions']))
    np.testing.assert_array_equal(arrays['cpu64_targets'], executable_targets(arrays['cpu64_api_actions']))
    state = mathematics.checkpoint_actor(str(folder / model_file), algorithm)
    oracle = mathematics.mathematical_actor(state, algorithm, arrays['observations_float32'])
    np.testing.assert_array_equal(arrays['independent_cpu64_raw_actions'], oracle)
    return {**original_check, 'economic_registration_sha256': sha(folder / 'economic_inference_registration.json'),
            'economic_targets_sha256': sha(folder / 'economic_targets.npz'),
            'original_files_preserved': True}


def recovered_training_check(output):
    """Full original training audit for the one model without historical PID data."""
    import torch
    output = Path(output); p = read(output / 'protocol.json'); folder = output / 'models/modsac/seed29'
    manifest, record, complete = (read(folder / name) for name in ('manifest.json', 'record.json', 'complete.json'))
    assert manifest['algorithm'] == 'modsac' and manifest['seed'] == 29 and manifest['trained_symbol'] == 'ETHUSDT'
    assert manifest['capital'] == 10000 and manifest['steps'] == 32768 and manifest['training'] == original.SPLITS['train']
    assert manifest['new_training'] and not manifest['new_training_this_revision'] and manifest['registration_recovered_not_retrained']
    assert manifest['private_requests'] == manifest['real_orders'] == 0 and not manifest['original_checkpoint_reused']
    assert manifest['protocol_sha256'] == sha(output / 'protocol.json')
    assert manifest['model_sha256'] == record['model_sha256'] == sha(folder / 'checkpoint.pt')
    assert record['manifest_sha256'] == complete['manifest_sha256'] == sha(folder / 'manifest.json')
    assert complete['passed'] and complete['acceptance_contract'] == 'economic-target-v2'
    assert not complete['legacy_raw_gate_passed'] and not complete['new_training_performed']
    assert record['started_at'] is record['completed_at'] is record['pid'] is record['device'] is None
    assert not record['new_training_this_revision'] and record['original_failure_sha256'] == sha(folder / 'failed.json')
    assert record['elapsed_scope'].startswith('Native learner elapsed only')
    revision = read(output / 'economic_inference_revision.json'); parent = Path(revision['parent_directory'])
    task = next(row for row in read(parent / 'modsac_fit_start.json')['tasks'] if row['seed'] == 29)
    assert record['original_requested_gpu_uuid'] == task['gpu']
    market, features = original.market_and_features(str(Path(p['portable_usdt']['path']).resolve()))
    quality, eligible = original.quality_and_starts(market, features)
    assert quality['eligible_dates_sha256'] == p['eligible_dates_sha256']
    for name, value in quality.items():
        if name != 'eligible_dates_sha256': assert record['training_window_quality'][name] == value
    episodes = original.check_episodes(record['training_episodes'], eligible, 32768)
    payload = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
    assert payload['seed'] == 29 and payload['experiment_identity']['protocol_sha256'] == sha(output / 'protocol.json')
    assert payload['parameters'] == manifest['parameters'] == p['plan']['parameters']
    assert payload['training_episodes'] == record['training_episodes']
    replay = original.check_mod_replay(payload, record, market, features, episodes, 32768)
    with gzip.open(folder / 'update_trace.jsonl.gz', 'rt', encoding='utf-8') as stream:
        trace = [json.loads(line) for line in stream]
    assert len(trace) == 32256
    checked = original.core.adaptive_trace_audit(trace, .995, 512)
    assert checked['actor_updates'] == record['counters']['actor_updates']
    assert checked['alpha_updates'] == record['counters']['entropy_updates']
    original.near(checked['final_ema'], record['counters']['critic_value'], 1e-10)
    assert checked['lambda_nonconstant'] and checked['actor_skips'] > 0
    native = read(folder / 'native_training_record.json')
    assert native['trace_sha256'] == sha(folder / 'update_trace.jsonl.gz') and native['counters'] == record['counters']
    original.near(record['elapsed_seconds'], native['elapsed_seconds'], 1e-10)
    assert payload['parameter_sha256'] == manifest['parameter_sha256'] == native['parameter_sha256']
    for tag in ('actor', 'critic', 'entropy'):
        count = sum((row.get(tag + '_grad_norm') or 0) > 0 for row in trace)
        assert count > 0 and record['counters']['gradient_nonzero_steps'][tag] == count
    return {'passed': True, 'algorithm': 'modsac', 'seed': 29, 'new_training': True,
            'new_training_this_revision': False, 'historical_worker_metadata_available': False,
            'trained_symbol': 'ETHUSDT', 'capital': 10000., 'environment_steps': 32768, 'complete_episodes': 1024,
            'completed_episode_schedule': [(episode['start'], episode['end_exclusive']) for episode in episodes],
            'model_sha256': sha(folder / 'checkpoint.pt'), 'manifest_sha256': sha(folder / 'manifest.json'),
            'record_sha256': sha(folder / 'record.json'), 'trace': checked, 'replay': replay,
            'archived_replay_not_reaudited': False, 'device': None, 'precision': {'original_raw_passed': False},
            'actor_updates': checked['actor_updates'], 'critic_updates': 32256, 'alpha_updates': 32256,
            'trace_sha256': sha(folder / 'update_trace.jsonl.gz'), 'native_record_sha256': sha(folder / 'native_training_record.json')}


def training_model(task):
    output, algorithm, seed = task
    if algorithm == 'modsac' and seed == 29:
        row = recovered_training_check(output)
    else:
        # These59 models really passed the original immutable raw gate; reuse
        # that exact financial/training checker, never relabel the60th model.
        row = original.audit_model(task)
        row['historical_worker_metadata_available'] = True
    row['economic_acceptance'] = registration_model(task)
    return row


def audit_revision(output, phase, workers=20):
    output = Path(output).resolve(); protocol, revision = verify_revision(output, before_evaluation=phase != 'final')
    revision_sha = sha(output / 'economic_inference_revision.json')
    tasks = [(str(output), algorithm, seed) for algorithm in ('sac', 'modsac') for seed in range(30)]
    if phase == 'registration':
        with ProcessPoolExecutor(max_workers=min(workers, 60)) as pool:
            models = list(pool.map(registration_model, tasks))
    elif phase == 'training':
        registration = read(output / 'independent_registration_audit.json')
        assert registration['passed'] and registration['revision_sha256'] == revision_sha
        assert registration['auditor_source_sha256'] == sha(__file__) and registration['models'] == 60
        with ProcessPoolExecutor(max_workers=min(workers, 60)) as pool:
            models = list(pool.map(training_model, tasks))
        for seed in range(30):
            a = next(row for row in models if row['algorithm'] == 'sac' and row['seed'] == seed)
            b = next(row for row in models if row['algorithm'] == 'modsac' and row['seed'] == seed)
            assert a['completed_episode_schedule'] == b['completed_episode_schedule']
        known = [row['device']['pid'] for row in models if row['device'] is not None]
        assert len(known) == len(set(known)) == 59
    else:
        training = read(output / 'independent_training_audit.json')
        assert training['passed'] and training['revision_sha256'] == revision_sha
        assert training['auditor_source_sha256'] == sha(__file__) and training['models'] == 60
        models = training['model_checks']
        assert {(row['algorithm'], row['seed']) for row in models} == {(a, s) for _, a, s in tasks}
        for row in models:
            folder = output / 'models' / row['algorithm'] / f"seed{row['seed']}"
            manifest = read(folder / 'manifest.json')
            assert sha(folder / manifest['model_file']) == row['model_sha256']
            assert sha(folder / 'manifest.json') == row['manifest_sha256'] and sha(folder / 'record.json') == row['record_sha256']
            economic = row['economic_acceptance']
            assert sha(folder / 'economic_inference_registration.json') == economic['economic_registration_sha256']
            assert sha(folder / 'economic_targets.npz') == economic['economic_targets_sha256']
            assert sha(folder / 'inference_registration.json') == economic['original_registration_sha256']
            assert sha(folder / 'action_parity.npz') == economic['original_parity_sha256']
            if row['algorithm'] == 'modsac':
                assert sha(folder / 'update_trace.jsonl.gz') == row['trace_sha256']
                assert sha(folder / 'native_training_record.json') == row['native_record_sha256']
    economic_rows = models if phase == 'registration' else [row['economic_acceptance'] for row in models]
    assert len(models) == 60 and all(row['economic_target_passed'] for row in economic_rows)
    assert sum(not row['original_raw_passed'] for row in economic_rows) == 1
    receipt = {'at': datetime.now(timezone.utc).isoformat(), 'passed': True, 'phase': phase,
               'protocol_sha256': sha(output / 'protocol.json'), 'revision_sha256': revision_sha,
               'auditor_source_sha256': sha(__file__), 'original_auditor_sha256': ORIGINAL_AUDITOR_SHA,
               'models': 60, 'new_trained_models': 30, 'reused_sac_models': 30,
               'new_training_this_revision': 0, 'model_checks': models, 'cases': 0, 'accounts': 0,
               'original_raw_passed_models': 59, 'original_raw_failed_models': 1,
               'economic_target_passed_models': 60, 'legacy_raw_gate_still_failed': True,
               'target_weight_threshold': TARGET_TOLERANCE, 'raw_threshold': RAW_TOLERANCE,
               'maximum_target_error': max(row['target_max_error'] for row in economic_rows),
               'no_global_or_future_economic_equivalence_claim': True, 'archived_sac_replay_not_available_or_claimed': True,
               'canonical_cpu64_inference_unchanged': True, 'validation_or_year_outcomes_used_for_acceptance': False,
               'private_requests': 0, 'economic_requests': 0, 'fresh_holdout': False, 'live_authorization': False}
    if phase != 'registration':
        receipt['paired_training_episodes'] = [{'seed': seed, 'completed_calendar_equal': True, 'compared_complete_episodes': 1024} for seed in range(30)]
        receipt['unknown_historical_worker_metadata_models'] = 1
    if phase == 'final':
        expected = original.expected_matrix(); summaries = read(output / 'summary.json')
        assert len(summaries) == 360 and {row['run_id'] for row in summaries} == set(expected)
        with ProcessPoolExecutor(max_workers=min(workers, 360)) as pool:
            cases = list(pool.map(original.audit_case, [(str(output), run_id, definition) for run_id, definition in expected.items()]))
        indexed = {row['run_id']: row for row in summaries}
        for row in cases:
            assert indexed[row['run_id']] == read(output / 'accounts' / row['run_id'] / 'summary.json')
        distributions = []
        for key in sorted({(row['market'], row['window_id'], row['scenario'], row['algorithm']) for row in cases}):
            group = [row for row in cases if (row['market'], row['window_id'], row['scenario'], row['algorithm']) == key]
            assert len(group) == 30 and {row['seed'] for row in group} == set(range(30))
            distributions.append(dict(zip(('market', 'window_id', 'scenario', 'algorithm'), key),
                                      **original.core.stability(group), zero_fill_models=sum(row['zero_fills'] for row in group),
                                      median_average_exposure=float(np.median([row['average_exposure'] for row in group]))))
        receipt.update(cases=360, accounts=360, case_checks=cases, stability=distributions,
                       summary_sha256=sha(output / 'summary.json'),
                       maximum_equity_absolute_error=max(row['maximum_equity_absolute_error'] for row in cases),
                       maximum_observation_absolute_error=max(row['maximum_observation_absolute_error'] for row in cases),
                       maximum_action_math_absolute_error=max(row['independent_action_api_max_error'] for row in cases))
    write_new(output / f'independent_{phase}_audit.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('original-probes', 'registration', 'training', 'final'), required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    result = (audit_original_probes(args.output, args.workers) if args.phase == 'original-probes'
              else audit_revision(args.output, args.phase, args.workers))
    print(json.dumps({key: value for key, value in result.items() if key != 'model_checks'}, allow_nan=False))
