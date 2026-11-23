from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from backtest_v23_exit_confirmation import HOUR, confirmation_path


def test_confirmation_ignores_trigger_close_resets_on_reclaim_and_latches_until_recovery():
    ts = np.arange(37)*HOUR
    lows = np.full(len(ts),100.)
    close = np.full(len(ts),101.)
    close[24:32] = [99.,98.,100.,98.,97.,96.,95.,101.]
    close[34:37] = [99.,98.,98.]
    lows = np.minimum(lows,close)
    btc = pd.DataFrame({"low":lows,"close":close},index=ts)
    rows = pd.DataFrame({"signal_ts":ts[23:],"v23_active":[False]+[True]*8+[False,False]+[True]*3})
    # The second episode uses a new low after the first recovered.
    btc.loc[ts[34],"close"] = btc.loc[ts[34],"low"] = 94.
    result = confirmation_path(rows,btc,4)
    assert result.iloc[1:9].confirmation_hours.tolist() == [0,1,0,1,2,3,4,4]
    assert result.iloc[1:9].support.tolist() == [100.]*8
    assert result.loc[result.exit_confirmed,"signal_ts"].tolist() == [ts[30],ts[31]]
    assert result.loc[result.episode_start,"signal_ts"].tolist() == [ts[24],ts[34]]
    assert result.loc[result.signal_ts.eq(ts[34]),"support"].iat[0] == 95.
    with pytest.raises(ValueError,match="one causal"):
        confirmation_path(rows.drop(index=3),btc,4)
