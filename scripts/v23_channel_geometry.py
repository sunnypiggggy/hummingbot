"""Trailing price-channel geometry and a matured 48-hour continuation target."""
from __future__ import annotations

import numpy as np
import pandas as pd


LOOKBACK = 168
HORIZON = 48


def _log_prices(close):
    if (not isinstance(close.index, pd.Index) or not pd.api.types.is_integer_dtype(close.index)
            or not np.all(np.diff(close.index.to_numpy(np.int64)) == 3600)):
        raise ValueError("expected contiguous closed hourly observations indexed in Unix seconds")
    values = close.to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("invalid hourly close")
    return pd.Series(np.log(values), index=close.index)


def channel_geometry(close):
    """Causal OLS on log closes, with the midpoint valued at the last closed hour."""
    price = _log_prices(close)
    x = np.arange(LOOKBACK, dtype=float) - (LOOKBACK - 1) / 2
    xx = np.dot(x, x)
    slope = pd.Series(np.nan, index=price.index, dtype=float)
    if len(price) >= LOOKBACK:
        windows = np.lib.stride_tricks.sliding_window_view(price.to_numpy(), LOOKBACK)
        slope.iloc[LOOKBACK-1:] = np.einsum("ij,j->i", windows - windows[:, -1:], x) / xx
    roll = price.rolling(LOOKBACK, min_periods=LOOKBACK)
    var_sum = roll.var(ddof=0) * LOOKBACK
    return pd.DataFrame({"slope_1h": slope, "mid_at_close": roll.mean() + slope * (LOOKBACK-1)/2,
                         "r2": (slope.pow(2) * xx / var_sum.where(var_sum > 1e-15)).fillna(0).where(slope.notna()).clip(0,1),
                         "vol_1h": price.diff().rolling(LOOKBACK).std(ddof=0)}, index=price.index)


def geometry_targets(close):
    """At least 32 of 48 future closes must remain below the *current* fitted midpoint.

    The last 12-hour mean must also reach the fitted line projected 24 hours
    forward. Neither forward condition is an input to inference.
    """
    geometry = channel_geometry(close)
    price = np.log(close.astype(float))
    change = geometry.slope_1h * (LOOKBACK - 1)
    cutoff = np.maximum(np.log(1.025), .65 * geometry.vol_1h * np.sqrt(LOOKBACK))
    down = (change <= -cutoff) & (geometry.r2 >= .25)
    future = pd.concat([price.shift(-h) for h in range(1,HORIZON+1)], axis=1)
    persists = future.lt(geometry.mid_at_close, axis=0).sum(axis=1).ge(32)
    tail = future.iloc[:,-12:].mean(axis=1, skipna=False)
    continues = tail <= geometry.mid_at_close + 24 * geometry.slope_1h
    known = geometry.vol_1h.notna() & future.iloc[:,-1].notna()
    return (down & persists & continues).astype(float).where(known).rename("geometry")
