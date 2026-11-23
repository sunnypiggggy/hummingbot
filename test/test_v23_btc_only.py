from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_v23_btc_only import FEATURES, HOUR, HORIZON, btc_features, labels, load_hourly
from v23_btc_only_gate import ACTION_DELAY, price_conditions, score_to_state


def btc_market():
    i = np.arange(4100)
    close = 62_000 * np.exp(.00004 * i + .05*np.sin(i/145) + .008*np.cos(i/9))
    return pd.DataFrame(dict(open=close, high=close*1.002, low=close*.998, close=close, volume=200+i%36),
                        index=pd.Index(i*HOUR, name="signal_ts"))


def test_btc_only_features_and_confirmation_are_causal(tmp_path):
    btc = btc_market()
    path = tmp_path / "BTCFDUSD_1h.csv"
    btc.to_csv(path)
    own = load_hourly(path)
    cutoff = own.index[-201]
    close = own.loc[:cutoff]
    assert btc_features(own).columns.tolist() == FEATURES
    assert not any("relative" in f or "cross" in f or "eth" in f or "correlation" in f for f in FEATURES)
    pd.testing.assert_frame_equal(btc_features(own).loc[:cutoff], btc_features(close))
    pd.testing.assert_frame_equal(price_conditions(own).loc[:cutoff], price_conditions(close))
    last_mature = cutoff-HORIZON*HOUR
    pd.testing.assert_frame_equal(labels(own).loc[:last_mature], labels(close).loc[:last_mature])
    assert labels(close).tail(HORIZON).isna().all().all()
    own.drop(own.index[200]).to_csv(path)
    with pytest.raises(ValueError, match="not consecutive"):
        load_hourly(path)


def test_btc_only_entry_recovery_and_weeks():
    ts = np.arange(11)*HOUR
    rows = pd.DataFrame({
        "signal_ts": ts, "score": [.9, .9, .8, .9, .9, .9, .9, .1, .9, .9, .1],
        "q975": .8, "fold": [0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
    })
    conditions = pd.DataFrame({"weak": [True]*9+[False, True],
                               "quick": [False]*6+[True]+[False]*4,
                               "confirmed": [False]*7+[True]+[False]*3}, index=ts)
    expected = [False]*4+[True]*2+[False]*5
    np.testing.assert_array_equal(score_to_state(rows, conditions, "q975", "quick"), expected)
    np.testing.assert_array_equal(score_to_state(rows, conditions, "q975", "confirmed"),
                                  [False]*4+[True]*3+[False]*4)
    assert ts[np.where(expected)[0][0]] + ACTION_DELAY == 4*HOUR+300
    with pytest.raises(ValueError, match="Nonconsecutive"):
        score_to_state(rows.drop(index=5), conditions, "q975", "quick")
    with pytest.raises(KeyError):
        score_to_state(rows, conditions.drop(index=5*HOUR), "q975", "quick")
