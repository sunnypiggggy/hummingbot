from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import evaluate_v23_regime as regime


def forecast(values):
    return pd.DataFrame(dict(signal_ts=3600*np.arange(len(values)),score=values,fold="f",
                             q90=.70,q975=.80,q99=.90,q995=.95))


def test_two_strict_highs_and_independent_price_recovery_across_fold():
    scores = forecast([.80,.81,.81,.1,.1,.1,.1,.82,.85])
    scores.loc[3:,"fold"] = "g"
    market = np.zeros(len(scores),bool)
    market[6] = True
    got = regime.regime_state_path(scores,"q975","plain",np.ones(len(scores),bool),market)
    assert got.tolist()==[False,False,True,True,True,True,False,False,True]
    scores.loc[2:,"fold"]="g"
    assert not regime.regime_state_path(scores,"q975","plain",np.ones(len(scores),bool),market)[2]


def test_latest_eth_confirmation_and_two_simultaneous_joint_tail_hours_differ():
    data=forecast([.99]*6)
    market=np.zeros(len(data),bool)
    qualification=np.array([False,True,False,False,True,True])
    cross=regime.regime_state_path(data,"q99","cross_asset",qualification,market)
    joint=regime.regime_state_path(data,"q90","joint_tail",qualification,market)
    assert cross.tolist()==[False,True,True,True,True,True]
    assert joint.tolist()==[False,False,False,False,False,True]


def test_recovery_requires_24_contemporaneous_ema_closes_and_prior_20_high_breakout():
    closes = np.r_[np.full(250,100.), np.full(22,101.), 102.,103.,105.]
    data = pd.DataFrame(dict(close=closes,high=closes.copy()))
    data.loc[260,"high"]=103.  # touch is not a breakout
    data.loc[274,"high"]=110.  # current high must not enter the preceding 20-hour range
    calc=regime.recovery_from_hours(data)
    assert calc.above_ema200_hours24.iloc[272]==23
    assert not calc.price_recovered.iloc[272]
    assert calc.above_ema200_hours24.iloc[273]==24 and not calc.price_recovered.iloc[273]
    assert calc.previous20_high.iloc[274]==103 and calc.price_recovered.iloc[274]
    pd.testing.assert_frame_equal(regime.recovery_from_hours(data.iloc[:-1]),calc.iloc[:-1])


def test_unusable_score_or_hour_rejected():
    data=forecast([.9]*5)
    data.loc[3,"q995"]=.1
    with pytest.raises(ValueError,match="invalid out-of-sample"):
        regime.regime_state_path(data,"q99","plain",np.ones(5,bool),np.zeros(5,bool))
