from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_btc_november_overlay_png import MARK_COUNT, WINDOW_END, WINDOW_START, _chart_events


def test_comparison_retains_window_carry_in_and_keeps_signal_separate_from_fills():
    index = np.arange(WINDOW_START - 4 * 3600, WINDOW_END + 3600, 3600)
    inherited = WINDOW_START - 3 * 3600
    old_release = WINDOW_START + 3600
    new_trigger = WINDOW_START + 2 * 3600
    backstop = WINDOW_START + 3 * 3600
    release = WINDOW_START + 5 * 3600
    final_trade = release + 1200
    old_state = (inherited <= index) & (index < old_release)
    weak = old_state | ((new_trigger <= index) & (index < backstop))
    backup = (backstop <= index) & (index < release)
    state = pd.Series(weak | backup, index=index)
    branch = pd.DataFrame({"grid_persistence": weak, "previous_pause": backup}, index=index)
    scores = {
        "weak": pd.DataFrame({"score": .8, "q95": .7}, index=index),
        "backstop": pd.DataFrame({"score": .7, "q99": .6}, index=index),
    }
    marks = [
        {"action": "exit", "qty": .003, "price": 80000., "reason": "BTC_PRICE_PROTECTION", "ts": inherited + 300},
        {"action": "exit", "qty": .001, "price": 75000., "reason": "BTC_PRICE_PROTECTION", "ts": new_trigger + 300},
        {"action": "exit", "qty": 0, "price": None, "reason": "BTC_PRICE_PROTECTION", "ts": backstop + 300},
        {"action": "recovery", "qty": .001, "price": 69000., "reason": "REENTRY", "ts": final_trade},
    ]

    events = _chart_events(state, marks, variant="v23", strategy="grid", branch=branch, scores=scores)

    assert MARK_COUNT == 6337
    assert [(item["kind"], item["timestamp"]) for item in events] == [
        ("carry_in", WINDOW_START), ("signal_off", old_release + 300),
        ("signal_on", new_trigger + 300), ("sell", new_trigger + 300),
        ("backstop_on", backstop + 300), ("weak_off", backstop + 300),
        ("signal_off", release + 300), ("buy", final_trade), ("cutoff", WINDOW_END),
    ]
    assert events[0]["source_timestamp"] == inherited + 300
    assert "窗口首次触发" in events[2]["text"]
    assert "后备接续保护" in events[4]["text"]
    assert events[3]["quantity_btc"] == .001
    assert all(item["version"] == "v23" for item in events)
