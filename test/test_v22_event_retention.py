from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_v22_event_retention as audit


def test_same_hour_notice_is_not_prior_execution_and_unmature_hours_are_excluded(monkeypatch):
    h = 3600
    times = pd.Index(np.arange(-24, 201) * h)
    monkeypatch.setitem(audit.economy.WINDOWS, "sample", (0, 200 * h))
    truth = pd.DataFrame(
        {
            "onset": times.isin([50 * h, 118 * h]),
            "onset_ready_ts": times + 83 * h,
            "label_ready_ts": times + 107 * h,
            "target": ((times >= 26 * h) & (times <= 50 * h)) | ((times >= 94 * h) & (times <= 118 * h)),
        },
        index=times,
    )
    native = pd.Series(times == 50 * h, index=times)
    extended = native | times.isin([51 * h, 93 * h, 94 * h, 118 * h])
    found = audit.metrics(truth, extended, native, "sample")
    assert (found["mature_events"], found["events_hit"], found["native_gate_hits"]) == (1, 1, 1)
    assert found["strictly_before_onset_hits"] == 0
    assert found["mature_hours"] == 94
    assert found["added_non_event_protected_hours"] == 2
