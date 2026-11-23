import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v23_channel_geometry import HORIZON, channel_geometry, geometry_targets


def series(log_prices):
    return pd.Series(np.exp(log_prices), index=np.arange(len(log_prices), dtype=np.int64) * 3600)


def test_past_fit_and_fully_observed_future_are_both_required():
    t = np.arange(340)
    close = series(8 - t * .001)
    target = geometry_targets(close)
    assert target.iloc[:168].isna().all()
    assert target.iloc[168:-HORIZON].eq(1).all()
    assert target.iloc[-HORIZON:].isna().all()
    assert geometry_targets(series(8 + t * .001)).dropna().eq(0).all()
    assert geometry_targets(series(np.full(340, 8.))).dropna().eq(0).all()


def test_reversal_changes_label_but_not_available_features():
    t = np.arange(340)
    logs = 8 - t * .001
    close = series(logs)
    reversed_close = series(np.where(t <= 240, logs, logs[240]+.003*(t-240)))
    pd.testing.assert_frame_equal(channel_geometry(close).iloc[:241], channel_geometry(reversed_close).iloc[:241])
    assert geometry_targets(close).iat[240] == 1
    assert geometry_targets(reversed_close).iat[240] == 0
    assert geometry_targets(reversed_close).iloc[:193].equals(geometry_targets(close).iloc[:193])
    with pytest.raises(ValueError, match="contiguous"):
        geometry_targets(close.drop(close.index[208]))
