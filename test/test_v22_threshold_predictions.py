from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import v22_asof_training as asof
import v22_threshold_predictions as driver
from v22_threshold_signed_extension import validate_signed_prefix


def test_windows_are_nested_use_identical_scores_and_keep_ties():
    cutoff = 100 * driver.DAY
    times = np.arange(cutoff - 28 * driver.DAY, cutoff - 106 * driver.HOUR, driver.HOUR)
    calibration = pd.DataFrame({'signal_ts': times, 'probability': np.where(
        times < cutoff - 14 * driver.DAY, .9, .4)})
    thresholds, audit = driver.calibration_thresholds(calibration, cutoff, .98)
    assert thresholds == {14: .4, 28: .9}
    assert audit['rows_14d'] == 230 and audit['rows_28d'] == 566
    assert audit['ties_at_threshold_14d'] == 230


def test_week_schedule_preserves_actual_training_cutoffs_and_future_staging():
    weeks = [{'pair': pair, 'test_start': 60 * driver.DAY, 'test_end': 67 * driver.DAY,
              'fold': 47, 'provenance': 'ORIGINAL_SIGNED_WEEK', 'train_cutoff': 60 * driver.DAY - 16 * driver.HOUR}
             for pair in driver.v22.PAIRS]
    result = driver.weekly_schedule(weeks, 68 * driver.DAY)
    for pair in driver.v22.PAIRS:
        archived, forward = [w for w in result if w['pair'] == pair]
        assert archived['train_cutoff'] == archived['test_start'] - 16 * driver.HOUR
        assert forward['provenance'] == 'RESEARCH_SCHEDULE_ONLY'
        assert forward['train_cutoff'] == forward['test_start'] - 13 * driver.HOUR


def test_pairing_fits_once_and_scores_only_the_held_out_week(monkeypatch):
    start = 65 * driver.DAY
    frame = pd.DataFrame(dict.fromkeys(driver.OBSERVATIONS, [0., 0.]))
    frame['pair'] = driver.v22.PAIRS[0]
    frame['signal_ts'] = [start, start + driver.HOUR]
    frame['sample_feature'] = [1., 2.]
    fits = []

    class Model:
        def predict_proba(self, frame):
            assert frame.sample_feature.tolist() == [1., 2.]
            return np.array([[.9, .1], [.8, .2]])

        def get_booster(self):
            return self

        def save_raw(self, raw_format):
            return b'research'

    def fit(frame, cutoff, config, features, *, calibration_days, xgb_threads):
        fits.append((calibration_days, xgb_threads))
        calibration = pd.DataFrame({'signal_ts': [cutoff - 20 * driver.DAY, cutoff - 6 * driver.DAY],
                                    'probability': [.9, .4]})
        return Model(), calibration, {}

    monkeypatch.setattr(asof, 'fit_research_week', fit)
    week = {'pair': driver.v22.PAIRS[0], 'test_start': start, 'test_end': start + driver.WEEK,
            'train_cutoff': start, 'fold': 10, 'provenance': 'ORIGINAL_SIGNED_WEEK'}
    config = {'config': {}, 'features': ['sample_feature']}
    rows, _, calibration = driver.fit_week(week, config, frame, start + 2 * driver.HOUR, 1)
    assert fits == [(28, 1)]
    assert calibration.probability.tolist() == [.9, .4]
    assert rows.probability.tolist() == [.1, .2]
    assert rows.threshold_14d.tolist() == [.4, .4]
    assert rows.threshold_28d.tolist() == pytest.approx([.89, .89])
    native, _, _ = driver.fit_week(week, config, frame, start + 2 * driver.HOUR, 1, (14,))
    assert fits[-1] == (14, 1)
    assert native.threshold_14d.tolist() == [.4, .4]
    assert 'threshold_28d' not in native
    with pytest.raises(ValueError, match='incomplete hourly'):
        driver.fit_week(week, config, frame.iloc[:1], start + 2 * driver.HOUR, 1)


def test_signed_prefix_rejects_changes_to_prior_hash_threshold_or_schedule():
    original_week = dict(fold=1, model_sha256='first-model', entry_threshold=.4, train_cutoff=0,
                         test_start=0, test_end=driver.WEEK)
    new_week = dict(fold=2, model_sha256='second-model', entry_threshold=.5,
                    train_cutoff=driver.WEEK, test_start=driver.WEEK, test_end=2*driver.WEEK)
    original = {pair: dict(features=['atr'], weeks=[original_week.copy()]) for pair in driver.v22.PAIRS}
    extended = {pair: dict(features=['atr'], weeks=[original_week.copy(), new_week.copy()]) for pair in driver.v22.PAIRS}
    validate_signed_prefix(original, extended)
    first = extended[driver.v22.PAIRS[0]]['weeks'][0]
    for key, changed in dict(model_sha256='other', entry_threshold=.401, train_cutoff=-3600).items():
        first[key] = changed
        with pytest.raises(ValueError, match=key):
            validate_signed_prefix(original, extended)
        first[key] = original_week[key]
    extended[driver.v22.PAIRS[0]]['weeks'][1]['test_start'] += driver.HOUR
    with pytest.raises(ValueError, match='gap or overlap'):
        validate_signed_prefix(original, extended)
