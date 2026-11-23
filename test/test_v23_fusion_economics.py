from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from evaluate_v23_fusion import both_model_state


def scores():
    return pd.DataFrame(dict(signal_ts=np.arange(9)*3600,geometry_score=.9,geometry_q95=.8,
                             underwater_score=.99,underwater_q975=.98,geometry_fold="g",underwater_fold="u",
                             eth_native_at_confirmation=False,price_recovered=False))


def test_each_model_must_beat_its_own_threshold_for_two_hours_and_eth_confirms_latest():
    rows=scores()
    rows.loc[0,"underwater_score"]=.98
    rows.loc[2,"geometry_score"]=.8
    rows.loc[[1,3,4],"eth_native_at_confirmation"]=True
    rows.loc[6:,"geometry_score"]=.1
    rows.loc[8,"price_recovered"]=True
    eligible,state=both_model_state(rows)
    assert eligible.tolist()==[False,True,False,True,True,True,False,False,False]
    assert state.tolist()==[False,False,False,False,True,True,True,True,False]


@pytest.mark.parametrize("model",["geometry_fold","underwater_fold"])
def test_either_model_rollover_resets_entry_streak_but_preserves_active_state(model):
    rows=scores()
    rows.eth_native_at_confirmation=True
    rows.loc[1:,model]="new"
    rows.loc[3:,model]="next"
    assert both_model_state(rows)[1].tolist()==[False,False,True,True,True,True,True,True,True]
