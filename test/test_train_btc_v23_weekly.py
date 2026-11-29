"""Regression tests for the BTC-only weekly training and promotion evidence."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import train_btc_v23_weekly as weekly


def test_weekly_cutoffs_use_mature_labels_and_leave_latest_weights_out_of_november():
    for as_of in (weekly.START_HOUR, weekly.START_HOUR + weekly.WEEK):
        folds = list(weekly.weekly_windows(as_of))
        assert folds[0][1] <= weekly.clock.FIRST
        assert all(cutoff == start - weekly.ACTIVATION_DELAY for cutoff, start, _ in folds[:-1])
        assert all(left[2] == right[1] for left, right in zip(folds, folds[1:]))
        assert all(f[0] % weekly.WEEK == as_of % weekly.WEEK for f in folds)
        assert folds[-1] == (as_of, as_of, as_of + weekly.HOUR)
        assert weekly.replay.END < folds[-1][1]
        times = np.arange(as_of - 422 * weekly.clock.DAY, as_of + 12 * weekly.HOUR, weekly.HOUR)
        for horizon in (weekly.btc.HORIZON, weekly.persistence.HORIZONS["weak120"]):
            fit, cal = weekly.clock.split_times(times, as_of, horizon)
            assert times[fit][-1] + horizon * weekly.HOUR < times[cal][0]
            assert times[cal][-1] + horizon * weekly.HOUR < as_of
    with pytest.raises(ValueError, match="Sunday"):
        list(weekly.weekly_windows(weekly.START_HOUR + weekly.HOUR))


def test_market_source_checks_closed_end_and_pinned_prefix(tmp_path):
    a = weekly.START_HOUR
    data = pd.DataFrame(
        dict(open=[10., 11., 12.], high=[11., 12., 13.], low=[9., 10., 11.],
             close=[10.5, 11.5, 12.5], volume=[3., 4., 5.]),
        index=pd.Index([a - 2 * weekly.HOUR, a - weekly.HOUR, a], name="signal_ts"),
    )
    ref = SimpleNamespace(seed=data.iloc[:-1].copy())
    p = tmp_path / "market.csv.gz"
    data.to_csv(p)
    pd.testing.assert_frame_equal(weekly.checked_market(ref, a, p), data, check_dtype=False)

    with pytest.raises(ValueError, match="does not end"):
        weekly.checked_market(ref, a + weekly.HOUR, p)

    data.iloc[0, data.columns.get_loc("volume")] += 1
    data.to_csv(p)
    with pytest.raises(AssertionError):
        weekly.checked_market(ref, a, p)


@pytest.fixture
def replay_result():
    metrics, protection = [], []
    for gate in ("native", "current_v23", "candidate"):
        for strategy in ("grid", "dca"):
            for cost in (2, 4):
                for period in ("pre_incident", "full", *weekly.replay.LEGS):
                    metrics.append(dict(strategy=strategy, gate_id=gate, slippage_bps=cost, period=period,
                                        net_pnl=1., max_drawdown_pct=1., btc_exposure_mean_quote=.1))
                for leg in weekly.replay.LEGS:
                    protection.append(dict(strategy=strategy, gate_id=gate, slippage_bps=cost, leg=leg,
                                           state="applied_v23", hours=72., latency_hours=0.))
    hours = pd.Index(np.concatenate([np.arange(a, b, weekly.replay.BAR) for a, b in weekly.OCTOBER_GAPS]))
    states = {("candidate", "grid"): pd.DataFrame({"combined_risk_off": True}, index=hours)}
    return pd.DataFrame(metrics), pd.DataFrame(protection), states


def test_replay_gate_rejects_each_kind_of_regression(replay_result):
    receipts, protection, states = replay_result
    assert all(weekly.acceptance(*replay_result).values())
    receipts.loc[receipts.gate_id.eq("candidate") & receipts.strategy.eq("grid")
                 & receipts.period.eq("pre_incident") & receipts.slippage_bps.eq(4), "net_pnl"] -= 1.
    receipts.loc[receipts.gate_id.eq("candidate") & receipts.strategy.eq("dca")
                 & receipts.period.eq("full") & receipts.slippage_bps.eq(2), "max_drawdown_pct"] += 1.
    receipts.loc[receipts.gate_id.eq("candidate") & receipts.strategy.eq("grid")
                 & receipts.period.eq("nov12_drop"), "btc_exposure_mean_quote"] += .1
    protection.loc[protection.gate_id.eq("candidate") & protection.strategy.eq("dca")
                   & protection.leg.eq("nov18_drop"), "hours"] -= 1.
    states["candidate", "grid"].iloc[0, 0] = False
    assert weekly.acceptance(*replay_result) == {
        "historical_grid_noninferior": False, "historical_dca_noninferior": False,
        "november_grid_protection": False, "november_dca_protection": False, "october_grid_protection": False,
    }
