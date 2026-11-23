"""Generate the BTC-only research protection state without any other model or asset."""

from __future__ import annotations

import numpy as np
import pandas as pd


HOUR = 3600
ACTION_DELAY = 300


def price_conditions(btc):
    close, high = btc.close, btc.high
    ema48 = close.ewm(span=48, adjust=False, min_periods=48).mean()
    ema168 = close.ewm(span=168, adjust=False, min_periods=168).mean()
    ema200 = close.ewm(span=200, adjust=False, min_periods=200).mean()
    return pd.DataFrame({
        "weak": close.lt(ema168) & ema168.lt(ema168.shift(24)),
        "quick": close.gt(ema48).rolling(12).sum().eq(12) & ema48.gt(ema48.shift(12)),
        "confirmed": close.gt(ema200).rolling(24).sum().eq(24) & close.gt(high.shift(1).rolling(20).max()),
    })


def score_to_state(rows, conditions, quantile, recovery):
    """Apply the selected BTC price recovery to a consecutive closed-hour score stream."""
    ts = rows.signal_ts.to_numpy()
    if (not len(ts) or not np.issubdtype(ts.dtype, np.integer) or ts[0] % HOUR
            or not np.all(np.diff(ts) == HOUR) or rows.fold.isna().any()):
        raise ValueError("Nonconsecutive BTC scores or missing model fold")
    values = rows[["score", quantile]].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Invalid BTC-only score or threshold")
    flags = conditions.loc[ts, ["weak", recovery]]
    if not all(dtype == bool for dtype in flags.dtypes):
        raise ValueError("BTC price conditions must be known")
    active, hot, last_fold = False, 0, None
    path = np.zeros(len(ts), dtype=bool)
    for i, ((score, entry), fold, (weak, recovered)) in enumerate(zip(values, rows.fold, flags.to_numpy())):
        if fold != last_fold:
            hot = 0
        last_fold = fold
        if active:
            if recovered:
                active, hot = False, 0
        else:
            hot = hot + 1 if score > entry else 0
            if hot >= 2 and weak:
                active, hot = True, 0
        path[i] = active
    return path
