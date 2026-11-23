from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_v22_threshold_research import HOUR, reconstructed_equity, score_events


def test_onset_hour_warning_is_distinct_from_active_protection():
    onset = 24 * HOUR
    signal_ts = np.arange(0, onset + 1, HOUR)
    scores = pd.DataFrame({"pair": "BTC-FDUSD", "rule": "ge", "signal_ts": signal_ts,
                           "qualifies": signal_ts == onset, "candidate_refreshed": signal_ts == onset,
                           "tie": signal_ts == onset, "risk_off": signal_ts == onset})
    market = pd.DataFrame({"close": 100., "low": 99.}, index=np.arange(0, onset + 72 * HOUR, 300))
    record = score_events(scores, pd.DataFrame({"pair": ["BTC-FDUSD"], "signal_ts": [onset]}),
                          {"BTC-FDUSD": market}, onset, onset + HOUR).iloc[0]
    assert record.score_hit and record.first_score_lead_hours == 0
    assert not record.risk_off_in_force_at_onset
    assert record.price_72h_worst_low_pct == pytest.approx(-1)


def test_maker_close_and_next_market_open_have_distinct_ledger_bars():
    bars = pd.DataFrame({"open": [10., 12.], "close": [11., 12.]}, index=[0, 300])
    fills = pd.DataFrame({"side": ["BUY", "SELL"], "kind": ["MAKER", "TAKER"], "ts": [300, 300],
                          "price": [9., 12.], "quantity": [1., 2.], "notional": [9., 24.], "fee": [.1, .2]})
    equity = reconstructed_equity(bars, fills, 100., 1.)
    np.testing.assert_allclose(equity, [106.9, 112.7])
