from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_v23_channel as audit
import audit_v23_regime as regime


@pytest.mark.parametrize("family,horizon", [("72h", 72), ("120h", 120), ("geometry", 48)])
def test_labels_need_complete_forward_path_and_stay_fixed_after_maturity(family, horizon):
    ts = np.arange(800) * audit.HOUR
    close = pd.Series(np.exp(8 - 0.0006 * np.arange(len(ts))), index=ts)
    full = audit.label_outcomes(close, family)
    prefix = audit.label_outcomes(close.iloc[:500], family)
    assert prefix.iloc[:168].isna().all() and prefix.iloc[-horizon:].isna().all()
    assert prefix.iloc[168:-horizon].eq(1).all()
    pd.testing.assert_series_equal(prefix.iloc[:-horizon], full.iloc[: 500 - horizon])
    changed = close.copy()
    changed.iloc[500:] = changed.iloc[500:] * 1.8
    compared = audit.label_outcomes(changed, family)
    assert full.iloc[499] != compared.iloc[499]
    pd.testing.assert_series_equal(full.iloc[: 500 - horizon], compared.iloc[: 500 - horizon])


def test_labels_reject_gaps_and_purge_inclusive_boundary():
    close = pd.Series(np.ones(500), index=np.arange(500) * audit.HOUR).drop(200 * audit.HOUR)
    with pytest.raises(ValueError, match="hourly gap"):
        audit.label_outcomes(close, "72h")
    cutoff = 500 * audit.DAY
    y = pd.Series(0.0, index=np.arange(0, cutoff, audit.HOUR))
    train, cal = audit.split_labels(y, cutoff, 72)
    assert train.index[-1] + 73 * audit.HOUR == cutoff - 56 * audit.DAY
    assert cal.index[-1] + 73 * audit.HOUR == cutoff
    assert list(audit.fold_schedule())[-1] == (audit.FREEZE, audit.END)


def test_true_close_first_executable_five_minutes_later_and_signal_is_not_sale():
    ts = np.arange(-1, 75) * audit.HOUR
    hourly = pd.Series((ts >= 0) & (ts < 36 * audit.HOUR), index=ts)
    out = audit.episode_coverage(hourly, 0, 72 * audit.HOUR)
    assert out == {"first_effective": 300, "active_hours": 36.0, "captured": True}
    constant_hold = dict(
        ts=np.array([0, 300, 600]),
        BTC_base=np.ones(3),
        BTC_price=np.array([100.0, 80.0, 90.0]),
        BTC_equity=np.array([150.0, 130.0, 140.0]),
        ETH_equity=np.full(3, 50.0),
    )
    result = audit.marks(constant_hold, 0.0, 0, 600)
    assert result["btc_exposure_mean_quote"] == 85.0 and result["net_pnl"] == -10.0
    assert result["max_drawdown_pct"] == pytest.approx(10.0)
    with pytest.raises(ValueError, match="not boolean"):
        audit.episode_coverage(hourly.astype(str), 0, 72 * audit.HOUR)


def test_cross_asset_confirmation_applies_at_activation_and_counters_reset_at_fold():
    t = np.arange(45) * audit.HOUR
    df = pd.DataFrame({"fold": ["x"] + ["y"] * 44, "q95": 0.75, "q90": 0.5, "score": [0.9] * 4 + [0.2] * 41}, index=t)
    allowed = np.full(len(t), False)
    allowed[2:4] = True
    crosses = audit.independent_switch(df, allowed, "q95", "cross_asset")
    channel = audit.independent_switch(df, allowed, "q95", "channel")
    assert crosses[crosses].index[0] == t[2] and channel[channel].index[0] == t[3]
    assert crosses[crosses].index[-1] == t[25]


def test_selection_rejects_holdout_and_q90_cannot_place_a_primary_winner():
    items = []
    for s in audit.STRATEGIES:
        for cost in (2, 4):
            items.append(
                dict(
                    strategy=s,
                    period="development",
                    gate_id="native",
                    action="none",
                    cost=cost,
                    net_pnl=0.0,
                    max_drawdown_pct=2.0,
                    incremental=False,
                )
            )
            for gate, _, q, _ in audit.gate_ids():
                for action in ("exit", "pause"):
                    items.append(
                        dict(
                            strategy=s,
                            period="development",
                            gate_id=gate,
                            action=action,
                            cost=cost,
                            net_pnl=5.0 if q == "q90" else -1.0,
                            max_drawdown_pct=1.0,
                            incremental=True,
                        )
                    )
    dev = pd.DataFrame(items)
    score = audit.candidate_scores(dev)
    assert len(score) == 84 and sum(r["primary"] for r in score) == 56
    assert not any(r["eligible"] and r["primary"] for r in score)
    assert any(r["eligible"] for r in score)
    bad = dev.copy()
    bad.loc[0, "period"] = "november"
    with pytest.raises(ValueError, match="later outcome"):
        audit.candidate_scores(bad)


def test_fixed_peak_target_and_mature_observations_only():
    index = np.arange(1150) * audit.HOUR
    market = pd.DataFrame({"close": np.full(len(index), 90.0), "high": np.full(len(index), 100.0)}, index=index)
    # If the threshold moved with future highs, a 98 close would qualify. The time-t fixed 97 barrier excludes it.
    market.loc[index[851:], "close"] = 98.0
    market.loc[index[851:], "high"] = 140.0
    y = regime.underwater_target(market)
    assert y.iat[800] == 0 and y.iat[852] == 1 and y.iloc[-168:].isna().all()
    short = regime.underwater_target(market.iloc[:1020])
    pd.testing.assert_series_equal(short.iloc[:-168], y.iloc[:852])
    preds = pd.Series(np.linspace(0, 1, len(y)), index=index)
    metrics = regime.roc_report(y, preds, index[852], index[-1])
    assert metrics["roc_auc"] is None and metrics["negative_hours"] == 0


def test_regime_strict_entry_and_price_only_recovery_then_fresh_two_hour_entry():
    t = np.arange(12) * audit.HOUR
    score = pd.DataFrame(
        {
            "score": [0.5, 0.6, 0.6, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
            "cut": 0.5,
            "fold": ["x"] * 4 + ["y"] * 8,
        },
        index=t,
    )
    recover = pd.Series(False, index=t)
    recover.iloc[6] = True
    eth = pd.Series([False, False, True] + [True] * 9, index=t)
    single = regime.independent_regime_switch(score, eth, recover, "cut")
    joint = regime.independent_regime_switch(score, eth, recover, "cut", both_hours=True)
    assert list(single.iloc[:9]) == [False, False, True, True, True, True, False, False, True]
    assert not joint.iloc[:6].any()
    # Recovery eligibility is only checked while active. A later entry requires two eligible hours.
    assert joint.iat[7]


def test_model_coverage_can_leave_owned_exposure_unchanged():
    start = audit.DROPS["nov12"][0]
    end = start + 72 * audit.HOUR
    ts = np.arange(start - audit.DAY, end + 300, 300)
    active = pd.Series(True, index=np.arange(start - audit.DAY - audit.HOUR, end, audit.HOUR))
    own = dict(ts=ts, BTC_base=np.full(len(ts), 0.00001), BTC_price=np.full(len(ts), 75000.0))
    fills = pd.DataFrame(columns=["bar_open", "ts", "quantity", "side", "reason"])
    row = regime.leg_detail(active, own, own, fills, 0.00001, start, end)
    assert row["captured"] and row["model_coverage_hours"] == 72 and row["captured_but_no_lower_mean"]
    assert row["first_direct_model_sale_in_episode"] is None and row["active_hours_one_lot_smaller"] == 0
