"""Replay signed V22 models into the fixed continuation window with overlap checks."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from backtest_v22_365d import save_csv
from prepare_v22_365d_inputs import FIELDS, TRAIN_START, sha, validate
from v22_threshold_predictions import ARCHIVE, OUTPUT, HOUR, OBSERVATIONS, archived_inputs, fit_week, make_frames
import xgboost_long_risk_gate_v22 as v22


def validate_signed_prefix(original, extended):
    for pair in v22.PAIRS:
        if original[pair]['features'] != extended[pair]['features']:
            raise ValueError(f'{pair}: signed features changed')
        weeks = extended[pair]['weeks']
        previous = original[pair]['weeks']
        if len(weeks) < len(previous):
            raise ValueError(f'{pair}: incomplete signed prefix')
        for old, new in zip(previous, weeks):
            for key in ('fold', 'model_sha256', 'entry_threshold', 'train_cutoff', 'test_start', 'test_end'):
                if old[key] != new[key]:
                    raise ValueError(f'{pair} fold {old["fold"]}: signed {key} changed')
        if any(a['test_end'] != b['test_start'] or a['fold'] + 1 != b['fold'] for a, b in zip(weeks, weeks[1:])):
            raise ValueError(f'{pair}: gap or overlap in signed weeks')


def run(output, archive, release_id):
    inputs = output / 'inputs'
    signed = output / 'signed_reference'
    portable = signed / 'portable_models.tar.gz'
    lock = json.loads((signed / 'shadow_lock.json').read_text(encoding='utf-8'))
    if sha(signed / 'models/xgboost_long_risk_gate_v22_weekly.joblib') != lock['model_sha256']:
        raise ValueError('signed joblib hash mismatch')
    original, _, reference = archived_inputs(archive)
    old_scores = pd.read_csv(reference, float_precision='round_trip')
    data = json.loads((inputs / 'market_data_manifest.json').read_text(encoding='utf-8'))
    start, end = data['holdout_start'], data['holdout_end_exclusive']
    if start != int(old_scores.signal_ts.max()) + HOUR:
        raise ValueError('extension does not immediately follow archived scores')
    candles = {}
    for pair in v22.PAIRS:
        candles[pair] = pd.read_csv(inputs / f'binance_{pair}_5m.csv', usecols=FIELDS)
        validate(candles[pair], TRAIN_START, data['data_end_exclusive'])
    panel = v22.build_inference_panel(candles)
    rows, audits, parity = [], [], {}
    with tarfile.open(portable) as model_file:
        metadata = json.load(model_file.extractfile('portable_manifest.json'))
        if metadata['source_joblib_sha256'] != lock['model_sha256']:
            raise ValueError('portable export not bound to signed joblib')
        validate_signed_prefix(original, metadata['pairs'])
        for pair, item in metadata['pairs'].items():
            overlap_start = original[pair]['weeks'][-1]['test_start']
            test = panel[panel.pair.eq(pair) & panel.signal_ts.between(overlap_start, end, inclusive='left')]
            blocks = []
            for week in item['weeks']:
                block = test[test.signal_ts.between(week['test_start'], week['test_end'], inclusive='left')]
                if block.empty:
                    continue
                raw = model_file.extractfile(week['ubj_file']).read()
                if hashlib.sha256(raw).hexdigest() != week['model_sha256']:
                    raise ValueError(f'{pair}: invalid UBJ hash')
                model = XGBClassifier(n_jobs=1)
                model.load_model(bytearray(raw))
                probe = np.zeros((1, len(item['features'])), dtype=np.float32)
                if abs(model.predict_proba(probe, validate_features=False)[0, 1] - week['zero_probe_probability']) > 1e-7:
                    raise ValueError(f'{pair}: portable model probe mismatch')
                scored = block[OBSERVATIONS].copy()
                scored['probability'] = model.predict_proba(block[item['features']])[:, 1].astype('float64')
                scored['threshold'] = week['entry_threshold']
                scored['fold'] = week['fold']
                scored['week_start'] = week['test_start']
                scored['provenance'] = 'ORIGINAL_SIGNED_WEEK'
                blocks.append(scored)
                audits.append({'pair': pair, **{key: week[key] for key in
                               ('fold', 'test_start', 'test_end', 'train_cutoff', 'entry_threshold', 'model_sha256')}})
            scored = pd.concat(blocks).sort_values('signal_ts')
            if not np.array_equal(scored.signal_ts, np.arange(overlap_start, end, HOUR)):
                raise ValueError(f'{pair}: missing or duplicated signed hourly predictions')
            check = scored[scored.signal_ts.lt(start)].merge(old_scores[old_scores.pair.eq(pair)],
                        on=['pair', 'signal_ts'], suffixes=('_new', '_old'), validate='one_to_one')
            error = float((check.probability_new - check.probability_old).abs().max())
            flips = int(((check.probability_new >= check.threshold_new) !=
                         (check.probability_old >= check.threshold_old)).sum())
            if len(check) != (start - overlap_start) // HOUR or error > 1e-7 or flips:
                raise ValueError(f'{pair}: archived overlap validation failed: {len(check)}, {error}, {flips}')
            parity[pair] = {'overlap_rows': len(check), 'maximum_probability_error': error,
                            'threshold_crossing_mismatches': flips,
                            'verified_original_weeks': len(original[pair]['weeks'])}
            rows.append(scored[scored.signal_ts.ge(start)])
    predictions = output / 'predictions'
    predictions.mkdir(exist_ok=True)
    temp = predictions / '.signed_extension.csv.gz'
    save_csv(temp, pd.concat(rows, ignore_index=True))
    result = predictions / 'signed_extension.csv.gz'
    os.replace(temp, result)
    audit = {'release_id': release_id, 'source_model_sha256': lock['model_sha256'],
             'portable_archive_sha256': sha(portable), 'training_performed': False,
             'prediction_sha256': sha(result), 'data_start': start, 'end_exclusive': end,
             'historical_prefix_parity': parity, 'weeks': audits}
    (predictions / 'signed_extension_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    return audit


def native14_cutoff_sensitivity(output, archive, workers):
    """Replace only the predeclared native-14 control's weeks with a different signed cutoff."""
    directory = output / 'predictions'
    native_audit = json.loads((directory / 'native14_training_audit.json').read_text(encoding='utf-8'))
    old_path = directory / 'corrected_native14d.csv.gz'
    if sha(old_path) != native_audit['outputs_sha256'][old_path.name]:
        raise ValueError('native14 predictions do not match training manifest')
    original = pd.read_csv(old_path, float_precision='round_trip')
    signed = json.loads((directory / 'signed_extension_audit.json').read_text(encoding='utf-8'))
    old = {(row['pair'], row['fold']): row for row in native_audit['weeks']}
    changed = [w for w in signed['weeks'] if w['train_cutoff'] != old[w['pair'], w['fold']]['train_cutoff']]
    if not changed:
        raise ValueError('no signed cutoff differences')
    config, _, _ = archived_inputs(archive)
    frames, _, _ = make_frames(output / 'inputs')

    def score(week):
        return fit_week({**week, 'provenance': 'SIGNED_STAGING_SENSITIVITY'}, config[week['pair']],
                        frames[week['pair']], signed['end_exclusive'], native_audit['xgboost_threads_per_fit'], (14,))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        replacements = list(pool.map(score, changed))
    blocks, audits = [], []
    for scores, audit, _ in replacements:
        blocks.append(scores.rename(columns={'threshold_14d': 'threshold'})[original.columns])
        audits.append({**audit, 'primary_train_cutoff': old[audit['pair'], audit['fold']]['train_cutoff']})
    changes = pd.concat(blocks)
    keys = ['pair', 'signal_ts']
    if changes.duplicated(keys).any() or not pd.MultiIndex.from_frame(changes[keys]).isin(pd.MultiIndex.from_frame(original[keys])).all():
        raise ValueError('signed cutoff sensitivity changed the scoring schedule')
    result = original.set_index(keys)
    result.update(changes.set_index(keys))
    result = result.reset_index()[original.columns]
    result = result.astype({'fold': 'int64', 'week_start': 'int64'})
    path = directory / 'sensitivity_native14d_signed_cutoffs.csv.gz'
    save_csv(path, result)
    evidence = {'hypothesis': 'post-hoc training cutoff sensitivity; primary results kept separately',
                'native_source_sha256': sha(old_path), 'signed_model_sha256': signed['source_model_sha256'],
                'rows': len(result), 'replaced_rows': len(changes), 'prediction_sha256': sha(path), 'weeks': audits}
    (directory / 'sensitivity_native14d_signed_cutoffs_audit.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--release-id')
    group.add_argument('--native14-cutoff-sensitivity', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.native14_cutoff_sensitivity:
        print(native14_cutoff_sensitivity(args.output, args.archive, args.workers)['replaced_rows'])
    else:
        print(json.dumps(run(args.output, args.archive, args.release_id)['historical_prefix_parity']))
