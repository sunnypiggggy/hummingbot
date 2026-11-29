"""BTC-only pause policy used by the verified Grid/DCA replay and live producer."""

from __future__ import annotations

import numpy as np


STABLE_OR_REBOUND = "stable-or-rebound"


def _ema96(close):
    return close.ewm(span=96, adjust=False, min_periods=96).mean()


def anchored_protection_path(challenger_state, anchor_state, btc_close):
    """Delay an anchored recovery by one hour if the challenger and BTC price agree."""
    index = challenger_state.index
    if (not len(index) or not index.equals(anchor_state.index)
            or not np.issubdtype(index.to_numpy().dtype, np.integer)
            or not np.all(np.diff(index) == 3600)):
        raise ValueError("BTC v23 protection timelines must share every closed hour")
    market_index = btc_close.index.to_numpy()
    if (not np.issubdtype(market_index.dtype, np.integer) or not np.all(np.diff(market_index) == 3600)):
        raise ValueError("BTC v23 recovery requires consecutive closed BTC prices")
    causal_close = btc_close.loc[:index[-1]]
    close = causal_close.reindex(index)
    ema = _ema96(causal_close).reindex(index)
    if not (np.isfinite(causal_close.to_numpy()).all() and np.isfinite(close.to_numpy()).all()
            and np.isfinite(ema.to_numpy()).all()):
        raise ValueError("BTC v23 recovery requires complete, finite prices and a warm EMA96")
    price_weak = close.lt(ema).to_numpy()
    result = challenger_state.copy()
    for strategy in ("grid", "dca"):
        challenger = challenger_state[strategy].to_numpy()
        anchor = anchor_state[strategy].to_numpy()
        if challenger.dtype != np.dtype(bool) or anchor.dtype != np.dtype(bool):
            raise ValueError("BTC v23 protection decisions must contain complete boolean states")
        result["anchor_" + strategy] = anchor
        result["challenger_" + strategy] = challenger
        recovery_edge = anchor_state[strategy].shift(fill_value=False).to_numpy() & ~anchor
        result[strategy] = anchor | (recovery_edge & challenger & price_weak)
    return result


def bounded_state(breaks, recovered, recovery_hours, max_hours, fast=None, fast_hours=0, *, eligible=None,
                  expiry_recovery=None):
    if fast is None:
        fast = np.zeros(len(breaks), dtype=bool)
    elif fast_hours < 1:
        raise ValueError("Fast recovery requires confirmation")
    if eligible is None:
        eligible = np.ones(len(breaks), dtype=bool)
    confirm_at_expiry = expiry_recovery is not None
    if not confirm_at_expiry:
        expiry_recovery = np.zeros(len(breaks), dtype=bool)
    duration = len(breaks) if max_hours is None else max_hours
    state = np.zeros(len(breaks), dtype=bool)
    active, expires, streak, fast_streak = False, 0, 0, 0
    steps = zip(breaks, recovered, fast, eligible, expiry_recovery, strict=True)
    for i, (broken, rebound, sharp, can_enter, confirms_expiry) in enumerate(steps):
        if not confirm_at_expiry and i >= expires:
            active = False
        if broken and (active or can_enter):
            active, expires, streak, fast_streak = True, i + duration, 0, 0
        elif active:
            streak = streak + 1 if rebound else 0
            fast_streak = fast_streak + 1 if sharp else 0
            if (streak >= recovery_hours or (fast_hours and fast_streak >= fast_hours)
                    or (confirm_at_expiry and i >= expires and confirms_expiry)):
                active = False
        state[i] = active and (confirm_at_expiry or i < expires)
    return state


def price_confirmed_recovery(market, weak, max_rebound_pct):
    """Require two closed hours satisfying the same BTC stabilization or rebound condition."""
    close = market.close
    prior_low20 = market.low.shift(1).rolling(20).min()
    prior_low72 = market.low.shift(1).rolling(72).min()
    not_high_risk = weak.score.lt(weak.q95)
    stable = close.gt(close.shift(1).rolling(4).mean()) & close.ge(prior_low20)
    rebound = (100 * (close / prior_low72 - 1)).ge(max_rebound_pct / 2) & close.gt(prior_low20)
    return ((stable.loc[weak.index] & not_high_risk).rolling(2).sum().eq(2)
            | (rebound.loc[weak.index] & not_high_risk).rolling(2).sum().eq(2))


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
    ema96 = _ema96(price)
    ema168 = price.ewm(span=168, adjust=False, min_periods=168).mean()
    broken = price.lt(ema168) & price.lt(market.low.shift(1).rolling(20).min())
    depth = 100 * (1 - price / market.high.shift(1).rolling(14 * 24).max())
    weekly = 100 * price.pct_change(7 * 24)
    rebound = 100 * (price / market.low.shift(1).rolling(72).min() - 1)
    recovery = price.ge(ema96) & ema96.diff(24).gt(0)
    return broken, depth, weekly, rebound, recovery
