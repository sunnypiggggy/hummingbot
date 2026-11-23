from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_v23_channel as study


def fixture(values):
    return pd.DataFrame(dict(signal_ts=np.arange(len(values))*3600, score=values, fold=0,
                             q90=.7, q95=.8, q98=.9))


def test_entry_minimum_duration_and_strict_recovery_survive_rollover():
    data = fixture([.81]*4+[.1]*20+[.7]+[.1]*7)
    data.loc[1:, "fold"] = 1  # first high in the prior fold cannot arm the new fold
    data.loc[26:, "fold"] = 2  # active across folds, previous low streak discarded
    states = study.state_path(data, "q95", "plain", np.ones(len(data), bool))
    assert not states[:2].any() and states[2:31].all() and not states[31:].any()
    assert study.state_path(fixture([.9,.9]+[.1]*28), "q98", "plain", np.ones(30,bool))[24:27].tolist() == [True,False,False]


def test_cross_asset_checks_latest_eth_and_channel_needs_two_eligible_highs():
    data = fixture([.9]*5)
    qualify = np.array([False,True,False,True,True])
    assert study.state_path(data, "q95", "cross_asset", qualify).tolist() == [False,True,True,True,True]
    assert study.state_path(data, "q95", "channel", qualify).tolist() == [False,False,False,False,True]
    bad = data.drop(index=2)
    with pytest.raises(ValueError,match="non-contiguous"):
        study.state_path(bad,"q95","plain",np.ones(len(bad),bool))


def test_gate_observed_after_five_minutes_and_leg_uses_true_bar_overlap(monkeypatch):
    start, end = 86400, 4*86400
    monkeypatch.setattr(study, "START", start)
    monkeypatch.setattr(study, "END", end)
    monkeypatch.setattr(study, "LEGS", ["leg"])
    monkeypatch.setitem(study.WINDOWS, "leg", (start, end))
    times = np.arange(start-3600,end,3600)
    ml = (times >= start+23*3600) & (times < start+59*3600)
    native = (times >= start-3600) & (times < start+2*3600)
    src = pd.DataFrame(dict(signal_ts=times, applied_v23=ml, native_risk_off=native, combined_risk_off=native|ml))
    bars = study.bar_gates(src)
    assert bars.applied_v23.idxmax() == start+23*3600+300
    data = {"BTC_base": np.ones(len(bars)+1)}
    sale_at = start+23*3600+300
    fills = pd.DataFrame([dict(ts=sale_at,bar_open=sale_at,side="SELL",kind="TAKER",
                               reason="BTC_PRICE_PROTECTION",pair="BTC-FDUSD",quantity=.001)])
    rows = pd.DataFrame(study.coverage_rows("grid","g","exit",2,(data,fills,None),bars)).set_index("state")
    assert rows.loc["applied_v23","hours"] == 36 and rows.loc["applied_v23","captured"]
    assert rows.loc["applied_v23","latency_hours"] == pytest.approx(23+1/12)
    assert rows.loc["incremental","first_actual_sell_ts"] == sale_at
    assert rows.loc["native_risk_off","hours"] == pytest.approx(2+1/12)
    assert not rows.loc["native_risk_off","captured"]


def test_one_shared_gate_can_lock_different_actions_but_cannot_use_q90_or_holdout():
    protocol = {"universe":{"72h":["plain"]},"primary":["q95","q98"],"sensitivity_only":["q90"]}
    rows = []
    for gate,_,q,_ in study.gate_configs(protocol):
        for strategy in ("dca","grid"):
            for action in ("pause","exit"):
                for cost in (2,4):
                    correct = (strategy == "grid") == (action == "pause")
                    gain = 99. if q == "q90" else 2. if q == "q95" and correct else -1.
                    rows.append(dict(strategy=strategy,gate_id=gate,action=action,slippage_bps=cost,
                                     period="development",incremental_hours=1.,return_gain_pct=gain,
                                     drawdown_improvement_pp=1.,noninferior=gain>0))
    frame = pd.DataFrame(rows)
    ranking, chosen = study.lock_development(frame,protocol)
    assert chosen["locked_candidate"] == "72h_q95_plain__grid_pause__dca_exit"
    assert chosen["primary_count"] == 8 and chosen["eligible_primary_count"] == 1
    assert ranking.dev_pass.sum() == 5
    zero = frame.assign(incremental_hours=0.)
    assert study.lock_development(zero,protocol)[1]["locked_candidate"] is None
    with pytest.raises(ValueError,match="only read the development"):
        study.lock_development(pd.concat([frame,frame.assign(period="november")]),protocol)
