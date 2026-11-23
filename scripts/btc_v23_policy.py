"""BTC-only pause policy used by the verified Grid/DCA replay and live producer."""

from __future__ import annotations

import numpy as np


def bounded_state(breaks, recovered, recovery_hours, max_hours, fast=None, fast_hours=0, *, eligible=None):
    if fast is None:
        fast = np.zeros(len(breaks), dtype=bool)
    elif fast_hours < 1:
        raise ValueError("Fast recovery requires confirmation")
    if eligible is None:
        eligible = np.ones(len(breaks), dtype=bool)
    state = np.zeros(len(breaks), dtype=bool)
    expires, streak, fast_streak = 0, 0, 0
    for i, (broken, rebound, sharp, can_enter) in enumerate(zip(breaks, recovered, fast, eligible, strict=True)):
        if broken and (i < expires or can_enter):
            expires, streak, fast_streak = i + max_hours, 0, 0
        elif i < expires:
            streak = streak + 1 if rebound else 0
            fast_streak = fast_streak + 1 if sharp else 0
            if streak >= recovery_hours or (fast_hours and fast_streak >= fast_hours):
                expires = i
        state[i] = i < expires
    return state


def grid_admission_evidence(scores, threshold, market):
    hot = scores.ge(threshold).rolling(24, min_periods=24).sum()
    highs = market.high.rolling(72).max()
    lower_high = (100 * (1 - highs / highs.shift(72))).loc[scores.index]
    volatility = (100 * np.log(market.close).diff().rolling(24).std(ddof=0) * np.sqrt(24)).loc[scores.index]
    return hot, lower_high, volatility


def grid_entry_allowed(evidence, profile):
    hot, lower_high, volatility = evidence
    qualified = hot.ge(profile["score_hours"])
    if "lower_high_pct" in profile:
        qualified |= lower_high.ge(profile["lower_high_pct"]) & volatility.le(profile["max_vol_pct"])
    return qualified


def focused_price_conditions(market):
    price = market.close
    ema96 = price.ewm(span=96, adjust=False, min_periods=96).mean()
    ema168 = price.ewm(span=168, adjust=False, min_periods=168).mean()
    broken = price.lt(ema168) & price.lt(market.low.shift(1).rolling(20).min())
    depth = 100 * (1 - price / market.high.shift(1).rolling(14 * 24).max())
    weekly = 100 * price.pct_change(7 * 24)
    rebound = 100 * (price / market.low.shift(1).rolling(72).min() - 1)
    recovery = price.ge(ema96) & ema96.diff(24).gt(0)
    return broken, depth, weekly, rebound, recovery
