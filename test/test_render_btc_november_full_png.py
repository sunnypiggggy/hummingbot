from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from render_btc_november_full_png import WINDOW_END, WINDOW_START, _lifecycle, _protecting_branch, _timeline_text


def test_full_window_keeps_model_release_separate_from_book_reentry():
    index = np.arange(WINDOW_START - 3 * 3600, WINDOW_END + 3600, 3600)
    onset = WINDOW_START - 2 * 3600
    release = WINDOW_START + 3600
    retry = release + 3600
    state = pd.Series((onset <= index) & (index < release), index=index)
    weak = pd.Series((onset <= index) & (index < WINDOW_START), index=index)
    backstop = pd.Series((WINDOW_START <= index) & (index < release), index=index)
    candidate = pd.Series((WINDOW_START <= index) & (index < release), index=index)
    frames = {"weak": pd.DataFrame({"score": .98, "q95": .9}, index=index),
              "backstop": pd.DataFrame({"score": .999, "q99": .99}, index=index)}
    changes, events = _lifecycle(
        state,
        [{"action": "exit", "qty": .001, "price": 80000., "reason": "BTC_PRICE_PROTECTION", "ts": onset + 300},
         {"action": "recovery", "qty": .0007, "price": 70000., "reason": "REENTRY", "ts": retry + 300}],
        variant="v23", strategy="grid", branch=pd.DataFrame({"grid_persistence": weak, "previous_pause": backstop}),
        protective_scores=frames, challenger=candidate,
    )
    assert WINDOW_END - WINDOW_START == 14 * 86400
    assert changes == [(onset + 300, True), (release + 300, False)]
    assert events[0]["kind"] == "signal_on"
    assert events[1]["kind"] == "sell"
    model_release, reentry, cutoff = events[-3:]
    assert (model_release["kind"], model_release["timestamp"]) == ("signal_off", release + 300)
    assert (reentry["kind"], reentry["timestamp"]) == ("buy", retry + 300)
    assert (cutoff["kind"], cutoff["timestamp"]) == ("cutoff", WINDOW_END)
    assert any(item["kind"] == "backstop_on" for item in events)
    assert any(item["kind"] == "weak_off" for item in events)
    assert any("另一通道仍保护" in text for text in _timeline_text(events))


def test_chart_uses_signed_candidate_recovery_path_instead_of_legacy_expiry():
    legacy_branch = object()
    verified_branch = object()
    anchor = SimpleNamespace(state_for_market=lambda market: legacy_branch)
    model = SimpleNamespace(
        anchor=anchor, seed=object(), state=verified_branch,
        manifest={"policy": {"max_hours_since_confirmed_break": 120}},
    )
    assert _protecting_branch(model) is legacy_branch
    model.manifest["policy"]["weak_release_mode"] = "stable-or-rebound"
    assert _protecting_branch(model) is verified_branch
    del model.manifest["policy"]["weak_release_mode"]
    model.manifest["policy"]["max_hours_since_confirmed_break"] = None
    assert _protecting_branch(model) is verified_branch
