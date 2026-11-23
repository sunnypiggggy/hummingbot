from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v23_missed_episode_replay import missed_at_entry


def test_ownership_is_fixed_at_the_start_of_each_complete_episode():
    frame = pd.DataFrame({
        "signal_ts": np.arange(10) * 3600,
        "v23_active": [True, True, False, True, True, True, False, True, True, False],
        "native_risk_off": [False, False, False, True, False, False, False, False, True, False],
    })
    expected = [False, False, False, False, False, False, False, True, True, False]
    np.testing.assert_array_equal(missed_at_entry(frame), expected)
    for end in range(1, len(frame) + 1):
        np.testing.assert_array_equal(missed_at_entry(frame.iloc[:end]), expected[:end])


def test_gap_or_unknown_native_state_cannot_imply_a_missed_episode():
    frame = pd.DataFrame({"signal_ts": [0, 7200], "v23_active": [False, True], "native_risk_off": [False, False]})
    with pytest.raises(ValueError, match="consecutive"):
        missed_at_entry(frame)
    frame["signal_ts"] = [0, 3600]
    frame["native_risk_off"] = [False, None]
    with pytest.raises(ValueError, match="native_risk_off"):
        missed_at_entry(frame)
