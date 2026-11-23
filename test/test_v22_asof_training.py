from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v22_asof_training as research
from retrain_xgboost_long_risk_gate_250d_v19 import DAY, HOUR


def panel(hours: int = 2400) -> pd.DataFrame:
    hour = np.arange(hours)
    return pd.DataFrame({
        "pair": "BTC-FDUSD", "signal_ts": hour * HOUR,
        "target_long_72h": (hour % 96 < 26).astype(float), "feature": np.cos(hour / 10),
    })


def target(data: pd.DataFrame) -> pd.DataFrame:
    return research.research_target_frame(data, "long_event_72h", "BTC-FDUSD")


def test_last_hour_of_persistence_can_change_the_label_at_107_hours():
    data = panel(300)
    data["target_long_72h"] = 0.0
    data.loc[124:131, "target_long_72h"] = 1.0
    expected_negative = target(data)
    data.loc[135, "target_long_72h"] = 1.0
    expected_positive = target(data)
    assert expected_negative.loc[100, "target"] == 0 and expected_positive.loc[100, "target"] == 1
    assert expected_positive.loc[124, "onset"] and expected_positive.loc[100, "event_uniqueness"] == 1 / 25
    assert expected_positive.loc[100, "label_ready_ts"] == expected_positive.loc[124, "onset_ready_ts"] == 207 * HOUR
    for last_hour in (196, 206, 207, 214):
        cutoff = last_hour * HOUR
        prefix = target(data.loc[data.signal_ts.le(cutoff)])
        for value, ready in (("target", "label_ready_ts"), ("event_uniqueness", "label_ready_ts"), ("onset", "onset_ready_ts")):
            settled = prefix[ready].le(cutoff)
            pd.testing.assert_series_equal(prefix.loc[settled, value], expected_positive.loc[prefix.index[settled], value])
            assert prefix.loc[~settled, value].isna().all()


def test_missing_or_duplicate_hour_cannot_shorten_label_window():
    data = panel()
    with pytest.raises(ValueError, match="contiguous"):
        target(data.drop(index=[220]))
    with pytest.raises(ValueError, match="contiguous"):
        target(pd.concat([data, data.iloc[[220]]], ignore_index=True))
    data.loc[220, "target_long_72h"] = np.nan
    with pytest.raises(ValueError, match="missing 72h"):
        target(data)


@pytest.mark.parametrize(("days", "expected_calibration_hours"), [(14, 230), (28, 566)])
def test_weekly_split_purges_both_boundaries_and_preserves_calendar_window(days, expected_calibration_hours):
    cutoff = 96 * DAY
    frame = target(panel())
    parts = research.split_research_week(frame, cutoff, calibration_days=days)
    assert parts.calibration.signal_ts.min() == cutoff - days * DAY
    assert parts.early_stop.signal_ts.min() == cutoff - (days + 14) * DAY
    assert parts.development.label_ready_ts.max() == parts.calibration.signal_ts.min() - HOUR
    assert parts.early_train.label_ready_ts.max() == parts.early_stop.signal_ts.min() - HOUR
    assert parts.calibration.label_ready_ts.max() == cutoff
    assert len(parts.calibration) == expected_calibration_hours
    assert parts.calibration.index.intersection(parts.development.index).empty


def test_expected_schema_and_fit_use_the_purged_calibration_rows():
    cutoff = 96 * DAY
    frame = target(panel())
    with pytest.raises(ValueError, match="construct labels"):
        research.split_research_week(frame.drop(columns="training_protocol"), cutoff)
    config = dict(n_estimators=5, learning_rate=.15, max_depth=2, min_child_weight=1, subsample=1,
                  colsample_bytree=1, gamma=0, reg_alpha=0, reg_lambda=1, max_bin=32, uses_early_stopping=True)
    model, scores, audit = research.fit_research_week(frame, cutoff, config, ["feature"], calibration_days=28, xgb_threads=1)
    assert audit["training_protocol"] == research.TRAINING_PROTOCOL
    assert audit["early_train_last_label_ready_ts"] < audit["early_stop_first_ts"]
    assert audit["development_last_label_ready_ts"] < audit["calibration_first_ts"]
    assert audit["calibration_last_label_ready_ts"] == cutoff
    assert len(scores) == audit["calibration_rows"] == 566
    np.testing.assert_allclose(scores.probability, model.predict_proba(frame.loc[scores.index, ["feature"]])[:, 1])
