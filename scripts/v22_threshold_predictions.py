"""Generate paired, research-only weekly scores and calibration-window thresholds."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
from uuid import uuid4

import numpy as np
import pandas as pd
import xgboost

from backtest_v22_365d import STRUCTURE, save_csv
import optimize_xgboost_grid_risk_gate_v7 as labels
from prepare_v22_365d_inputs import FIELDS, TRAIN_START, sha, validate
import retrain_xgboost_long_risk_gate_250d_v19 as frozen_training
import xgboost_long_risk_gate_v22 as v22
import xgboost_long_risk_gate_v22_features as features


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'results/backtests/v22_365d_20261017'
OUTPUT = ROOT / 'results/backtests/v22_threshold_research'
DAY = 86_400
HOUR = 3_600
WEEK = 7 * DAY
WINDOWS = (14, 28)
KEYS = ['pair', 'signal_ts']
OBSERVATIONS = [*KEYS, 'last_complete_4h_ts', *STRUCTURE]


def archived_inputs(archive):
    manifest = json.loads((archive / 'artifact_manifest.json').read_text(encoding='utf-8'))
    reference = archive / 'hourly_predictions.csv.gz'
    schedule = archive / 'weekly_model_audit.json'
    portable = archive / 'inputs/portable_models.tar.gz'
    for path, expected in [(reference, manifest['artifacts'][reference.name]),
                           (schedule, manifest['artifacts'][schedule.name]),
                           (portable, manifest['input_hashes'][portable.name])]:
        if sha(path) != expected:
            raise ValueError(f'archive hash mismatch: {path.name}')
    with tarfile.open(portable) as models:
        config = json.load(models.extractfile('portable_manifest.json'))['pairs']
    for pair in v22.PAIRS:
        if tuple(config[pair]['features']) != v22.FEATURES[pair] or config[pair]['target'] != 'long_event_72h':
            raise ValueError(f'frozen feature/target mismatch for {pair}')
    return config, json.loads(schedule.read_text(encoding='utf-8')), reference


def weekly_schedule(audits, end):
    """Preserve all archived cutoffs. Additional offline weeks use 13h of staging."""
    result = []
    for pair in v22.PAIRS:
        weeks = sorted((w for w in audits if w['pair'] == pair), key=lambda w: w['test_start'])
        for previous, current in zip(weeks, weeks[1:]):
            if previous['test_end'] != current['test_start'] or previous['fold'] + 1 != current['fold']:
                raise ValueError(f'non-contiguous archived schedule: {pair}')
        previous = weeks[-1]
        while previous['test_end'] < end:
            start = previous['test_end']
            previous = {'pair': pair, 'test_start': start, 'test_end': start + WEEK,
                        'train_cutoff': start - 13 * HOUR, 'fold': previous['fold'] + 1,
                        'provenance': 'RESEARCH_SCHEDULE_ONLY'}
            weeks.append(previous)
        result.extend(w for w in weeks if w['test_start'] < end)
    return result


def make_frames(candle_dir):
    from v22_asof_training import research_target_frame

    candles = {}
    ends = set()
    for pair in v22.PAIRS:
        path = candle_dir / f'binance_{pair}_5m.csv'
        bars = pd.read_csv(path, usecols=FIELDS)
        end = int(bars.timestamp.iloc[-1]) + 300
        validate(bars, TRAIN_START, end)
        candles[pair] = bars
        ends.add(end)
    if len(ends) != 1:
        raise ValueError('currency pairs must share the last closed 5m candle')
    last_close = ends.pop()
    if last_close % HOUR:
        raise ValueError('input must end at a closed UTC hour')

    # Label every actual hour before selecting feature-complete rows. Omitted
    # feature rows must never compress the future 12/24/72-hour label windows.
    hourly = []
    for pair, bars in features.hourly_bars(candles).items():
        atr = features.add_momentum_features(bars).atr_pct
        open_ts = bars.index.astype('int64') // 10**9
        hourly.append(pd.DataFrame({'pair': pair, 'bar_open_ts': open_ts,
                                    'signal_ts': open_ts + HOUR, 'atr_pct': atr.to_numpy()}))
    labeled = labels.relabel_panel(pd.concat(hourly, ignore_index=True), candles)
    inference = v22.build_inference_panel(candles)
    frames, onset_rows = {}, []
    for pair in v22.PAIRS:
        target = research_target_frame(labeled, 'long_event_72h', pair)
        onsets = target.loc[target.onset.eq(True), KEYS].copy()
        onset_rows.append(onsets)
        frames[pair] = inference[inference.pair.eq(pair)].merge(
            target[[*KEYS, 'target', 'event_uniqueness', 'label_ready_ts', 'training_protocol']],
            on=KEYS, how='left', validate='one_to_one').sort_values('signal_ts').reset_index(drop=True)
    return frames, pd.concat(onset_rows, ignore_index=True), last_close


def calibration_thresholds(calibration, cutoff, quantile, windows=WINDOWS):
    thresholds, audit = {}, {}
    for days in windows:
        scores = calibration.loc[calibration.signal_ts.ge(cutoff - days * DAY), 'probability']
        if scores.empty or not np.isfinite(scores).all():
            raise ValueError(f'incomplete {days}-day calibration window')
        threshold = float(scores.quantile(quantile, interpolation='linear'))
        thresholds[days] = threshold
        audit[f'rows_{days}d'] = len(scores)
        audit[f'unique_scores_{days}d'] = scores.nunique()
        audit[f'ties_at_threshold_{days}d'] = int(scores.eq(threshold).sum())
        audit[f'calibration_threshold_{days}d'] = threshold
    return thresholds, audit


def fit_week(week, config, frame, end, threads, windows=WINDOWS):
    from v22_asof_training import fit_research_week

    pair = week['pair']
    start, cutoff = week['test_start'], week['train_cutoff']
    stop = min(end, week['test_end'])
    if not start - 48 * HOUR <= cutoff <= start:
        raise ValueError(f'unexpected training cutoff for {pair} fold {week["fold"]}')
    test = frame.loc[frame.signal_ts.between(start, stop, inclusive='left')]
    if not np.array_equal(test.signal_ts, np.arange(start, stop, HOUR)):
        raise ValueError(f'incomplete hourly scoring inputs for {pair} fold {week["fold"]}')
    model, calibration, audit = fit_research_week(
        frame, cutoff, config['config'], config['features'],
        calibration_days=max(windows), xgb_threads=threads)
    probability = model.predict_proba(test[config['features']])[:, 1].astype('float64')
    quantile = v22.GATES[pair].entry_quantile
    thresholds, score_audit = calibration_thresholds(calibration, cutoff, quantile, windows)
    result = test[OBSERVATIONS].copy()
    result['probability'] = probability
    for days, threshold in thresholds.items():
        result[f'threshold_{days}d'] = threshold
    result['fold'] = week['fold']
    result['week_start'] = start
    result['provenance'] = 'OFFLINE_RESEARCH_ASOF'
    raw = bytes(model.get_booster().save_raw(raw_format='ubj'))
    audit = {**audit, **score_audit, 'pair': pair, 'fold': week['fold'], 'week_start': start,
             'train_cutoff': cutoff, 'week_end': week['test_end'], 'scored_until_exclusive': stop,
             'reference_schedule_source': week['provenance'], 'entry_quantile': quantile,
             'model_sha256': hashlib.sha256(raw).hexdigest()}
    calibration = calibration.assign(pair=pair, fold=week['fold'], train_cutoff=cutoff)
    return result, audit, calibration


def run(candle_dir, archive, output, end, workers, threads, *, native14=False):
    if workers < 1 or threads < 1:
        raise ValueError('worker and thread counts must be positive')
    config, previous_weeks, reference = archived_inputs(archive)
    frames, onsets, last_close = make_frames(candle_dir)
    end = last_close if end is None else end
    if end > last_close or end % HOUR or end <= min(w['test_start'] for w in previous_weeks):
        raise ValueError('prediction end must be in the available hourly window')
    schedule = weekly_schedule(previous_weeks, end)
    windows = (14,) if native14 else WINDOWS
    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'predictions'
    destination.mkdir(exist_ok=True)
    staging = destination / f'.staging-{uuid4().hex}'
    staging.mkdir()
    try:
        def train(week):
            return fit_week(week, config[week['pair']], frames[week['pair']], end, threads, windows)

        batches, audits, calibration_batches = [], [], []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, (batch, audit, calibration) in enumerate(pool.map(train, schedule), start=1):
                batches.append(batch)
                audits.append(audit)
                calibration_batches.append(calibration)
                if i % 10 == 0 or i == len(schedule):
                    print(f'Completed {i}/{len(schedule)} weekly fits', flush=True)
        all_scores = pd.concat(batches, ignore_index=True).sort_values(KEYS)
        if all_scores[KEYS].duplicated().any() or not all_scores.probability.between(0, 1).all():
            raise ValueError('invalid out-of-week predictions')
        for days in windows:
            export = all_scores.rename(columns={f'threshold_{days}d': 'threshold'})
            cols = [*OBSERVATIONS, 'probability', 'threshold', 'fold', 'week_start', 'provenance']
            name = 'corrected_native14d' if native14 else f'corrected_{days}d'
            save_csv(staging / f'{name}.csv.gz', export[cols])
        if not native14:
            shutil.copyfile(reference, staging / 'archived_reference.csv.gz')
            save_csv(staging / 'ground_truth_onsets.csv', onsets.sort_values(KEYS))
        prefix = 'native14_' if native14 else ''
        save_csv(staging / f'{prefix}weekly_calibration_scores.csv.gz',
                 pd.concat(calibration_batches, ignore_index=True).sort_values(['pair', 'fold', 'signal_ts']))
        from v22_asof_training import __file__ as asof_file
        evidence = {
            'schema': 'v22-threshold-native14-asof-v1' if native14 else 'v22-threshold-paired-asof-v1',
            'offline_only': True,
            'prediction_end_exclusive': end, 'last_observed_close': last_close,
            'archive_prediction_sha256': sha(reference),
            'inputs_sha256': {p: sha(candle_dir / f'binance_{p}_5m.csv') for p in v22.PAIRS},
            'source_sha256': {Path(f).name: sha(f) for f in
                              [__file__, asof_file, v22.__file__, features.__file__, labels.__file__,
                               frozen_training.__file__, frozen_training.tune.__file__]},
            'scores_per_currency': all_scores.groupby('pair').size().to_dict(),
            'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'xgboost': xgboost.__version__},
            'xgboost_threads_per_fit': threads, 'workers': workers,
            'holdout_days': max(windows), 'calibration_windows_days': windows,
            'shared_model_between_windows': not native14, 'quantile_interpolation': 'linear',
            'frozen_configs': {p: config[p]['config'] for p in v22.PAIRS},
            'features': {p: config[p]['features'] for p in v22.PAIRS}, 'weeks': audits,
            'outputs_sha256': {p.name: sha(p) for p in sorted(staging.iterdir())}}
        audit_file = staging / f'{prefix}training_audit.json'
        audit_file.write_text(json.dumps(evidence, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
        for path in list(staging.iterdir()):
            if path != audit_file:
                os.replace(path, destination / path.name)
        os.replace(audit_file, destination / audit_file.name)
    finally:
        shutil.rmtree(staging)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--candle-dir', type=Path, default=OUTPUT / 'inputs')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--end', help='exclusive evaluation end, for example 2026-11-14T00:00:00Z')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--native14', action='store_true', help='fit the 14-day-only training holdout control')
    args = parser.parse_args()
    end = int(pd.Timestamp(args.end).timestamp()) if args.end else None
    print(run(args.candle_dir, args.archive, args.output, end, args.workers, args.threads,
              native14=args.native14), flush=True)


if __name__ == '__main__':
    main()
