from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_v23_channel as study


def frame(seed):
    rng = np.random.default_rng(seed)
    count = 1000
    idx = pd.Index(np.arange(count) * 3600, name="signal_ts")
    close = 110 * np.exp(np.cumsum(rng.normal(0, 0.002, count)))
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": rng.uniform(1, 3, count),
        },
        index=idx,
    )


def test_features_are_equal_when_the_future_of_both_assets_is_modified():
    a, b = frame(31), frame(14)
    whole = study.features(a, b)[0]
    short = study.features(a.iloc[:800], b.iloc[:800])[0]
    pd.testing.assert_frame_equal(short, whole.loc[short.index], check_exact=True)
    for item in (a, b):
        item.loc[item.index[800] :, ["open", "high", "low", "close"]] *= 3.5
    edited = study.features(a, b)[0]
    pd.testing.assert_frame_equal(short, edited.loc[short.index], check_exact=True)
    assert np.isfinite(short.to_numpy()).all()


def test_terminal_move_and_underwater_occupancy_both_required():
    close = frame(1).close
    t = 250
    close.iloc[t] = 100
    horizon = 72
    close.iloc[t + 1 : t + 1 + horizon] = 95
    vol = pd.Series(0.001, index=close.index)
    assert study.labels(close, vol, horizon).iloc[t] == 1
    close.iloc[t + 1 : t + 41] = 101
    assert study.labels(close, vol, horizon).iloc[t] == 0
    close.iloc[t + 1 : t + horizon] = 95
    close.iloc[t + horizon] = 100
    result = study.labels(close, vol, horizon)
    assert result.iloc[t] == 0
    assert result.iloc[-horizon:].isna().all()


def test_every_forecast_hour_covered_once_and_november_cutoff_is_frozen():
    windows = list(study.fold_windows())
    ticks = np.concatenate([np.arange(start, end, 3600) for _, start, end in windows])
    np.testing.assert_array_equal(ticks, np.arange(study.FIRST, study.END, 3600))
    assert windows[-1][1:] == (study.utc("2026-10-31T16:00Z"), study.END)
    assert windows[-2][2] == study.FREEZE
    samples = np.arange(study.FIRST - 500 * study.DAY, study.END, 3600)
    for horizon in study.FAMILIES.values():
        for _, cutoff, _ in windows:
            fit, cal = study.split_times(samples, cutoff, horizon)
            assert samples[fit][-1] + horizon * 3600 < samples[cal][0]
            assert samples[cal][-1] + horizon * 3600 < cutoff
            assert not (fit & cal).any()
