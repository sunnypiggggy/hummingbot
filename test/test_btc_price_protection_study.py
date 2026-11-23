"""Verify the published period and episode accounting and the pre-holdout action lock."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import backtest_btc_price_protection as study


def test_continuous_marks_and_boundary_fills_belong_to_one_period(monkeypatch):
    start = study.START
    split, end = start + 600, start + 1200
    monkeypatch.setattr(study, "WINDOWS", {"left": (start, split), "right": (split, end), "all": (start, end)})
    marks = dict(ts=np.arange(start, end + 300, 300), BTC_equity=np.array([200., 205., 198., 201., 199.]),
                 ETH_equity=np.array([200., 200., 203., 204., 204.]), BTC_base=np.array([1., 2., 3., 4., 5.]),
                 BTC_price=np.full(5, 100.))
    # At one wall-clock timestamp a maker filled in the closing bar, then a taker sold at the next open.
    fills = pd.DataFrame({"ts": [split, split], "bar_open": [split - 300, split],
                          "fee": [.25, .75], "slippage_cost": [0., .5], "side":["BUY","SELL"],
                          "kind":["MAKER","TAKER"], "reason":["LIMIT","V22_RISK_OFF"], "pair":["BTC-FDUSD"]*2})
    events = pd.DataFrame({"ts": [split, split], "pair": ["BTC-FDUSD", "BTC-FDUSD"],
                           "kind": ["EXIT_COMPLETE", "REENTRY"], "reason":["V22_RISK_OFF","REENTRY"]})
    rows = pd.DataFrame(study.summarize("grid", "D", 2, marks, fills, events)).set_index("period")
    assert rows.loc["left", "initial_equity"] == 420.  # includes the 20 FDUSD reserve
    assert rows.loc["left", "final_equity"] == rows.loc["right", "initial_equity"] == 421.
    assert rows.loc["left", "net_pnl"] + rows.loc["right", "net_pnl"] == rows.loc["all", "net_pnl"] == 3.
    assert rows.loc["right", "max_drawdown_pct"] == pytest.approx(100 * 2 / 425)
    assert rows.loc["left", ["fills", "fees", "slippage", "exits"]].tolist() == [1, .25, 0., 0]
    assert rows.loc["right", ["fills", "fees", "slippage", "exits"]].tolist() == [1, .75, .5, 1]
    assert rows.loc["right", "btc_owned_mean"] == 4.5
    np.testing.assert_array_equal(rows.btc_leg_pnl + rows.eth_leg_pnl, rows.net_pnl)


def test_episode_retains_carry_in_open_end_unfilled_overlay_and_v22_overlap(monkeypatch):
    start = study.START
    end = start + 3 * 3600
    monkeypatch.setattr(study, "END", end)
    hours = start + np.arange(-2, 3) * 3600
    hourly = pd.DataFrame(dict(signal_ts=hours, arm="A", risk_off=[False, False, False, True, True],
                               price_protection=[True, True, False, True, True]))
    opens = np.full(36, 100.)
    marks = {"BTC_equity": np.linspace(200., 210., 37), "BTC_base": np.ones(37),
             "BTC_price": np.full(37, 100.)}
    ref = dict(marks, BTC_equity=np.linspace(200., 205., 37))
    second = start + 3900
    fills = pd.DataFrame({
        "pair": ["BTC-FDUSD"] * 3, "ts": [start, start + 300, second],
        "bar_open": [start, start + 300, second], "side": ["SELL", "BUY", "SELL"],
        "reason": ["BTC_PRICE_PROTECTION", "REENTRY", "V22_RISK_OFF"], "quantity": [.5, .5, 1.],
        "notional": [49., 51., 99.], "fee": [.05, .05, .1], "price":[98.,102.,99.],
        "slippage_cost":[.01,.02,.03],
    })
    first, last = study.episode_rows("grid", "D", 2, marks, fills, ref, hourly, opens)
    assert first["carried_in"] and not first["open_at_cutoff"]
    assert first["window_entry_time"] == study.local(start)
    assert first["comparison_end_time"] == study.local(start + 300)
    assert first["direct_sell_btc"] == .5 and first["buy_btc"] == 0
    assert first["sold_btc_recovery_value_minus_net_proceeds"] == pytest.approx(1.05)
    assert last["open_at_cutoff"] and last["recovery_signal_time"] is None
    assert last["baseline_v22_at_trigger"] and last["first_eligible_time"] == study.local(second)
    assert last["direct_sell_btc"] == 0 and last["all_sell_btc"] == 1.
    expected = (marks["BTC_equity"][-1] - marks["BTC_equity"][13]) - (ref["BTC_equity"][-1] - ref["BTC_equity"][13])
    assert last["btc_leg_pnl_difference_vs_A"] == expected


def test_diagnostic_b_and_holdout_winner_cannot_replace_locked_selection():
    def rows(strategy, period, bps, metrics):
        return [dict(strategy=strategy, arm=arm, period=period, slippage_bps=bps, net_pnl=gain, max_drawdown_pct=dd)
                for arm, (gain, dd) in zip("ABCD", metrics)]

    choice = pd.DataFrame(rows("grid", "selection", 2, [(10, 4), (50, 1), (10, 3), (12, 3)])
                          + rows("dca", "selection", 2, [(10, 4), (50, 1), (11, 4), (9, 3)]))
    locked = study.select_actions(choice)
    assert locked == {"grid": "D", "dca": "A"}
    evaluation = pd.DataFrame([r for s in ("grid", "dca") for cost in (2, 4)
                               for r in rows(s, "holdout", cost, [(10, 4), (50, 1), (20, 2), (9, 3)])])
    with pytest.raises(ValueError, match="selection period"):
        study.select_actions(pd.concat([choice, evaluation], ignore_index=True))
    result = study.assess(evaluation, locked)
    assert not result["grid"]["passed_holdout"] and result["grid"]["eligible_forward"] is None
    assert not result["dca"]["passed_holdout"] and result["dca"]["eligible_forward"] is None
