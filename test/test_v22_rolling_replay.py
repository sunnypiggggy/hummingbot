import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v22_rolling_replay as replay


def parameters():
    positions = {"grid": {"maximum_extra_inventory_hold_seconds": 172800},
                 "dca": {"cooldown_seconds": 1800, "stop_loss_pct": .05}}
    risk = {}
    for s, pair_loss, portfolio_loss, pair_dd, portfolio_dd in (
        ("grid", 6, 24, .03, .06), ("dca", 16, 32, .08, .08)
    ):
        rules = {"strategy_loss_breaker": {"loss_limit_quote": pair_loss, "cooldown_seconds": 21600},
                 "strategy_drawdown_breaker": {"drawdown_limit_pct": pair_dd, "cooldown_seconds": 21600},
                 "portfolio_loss_breaker": {"loss_limit_quote": portfolio_loss, "cooldown_seconds": 43200},
                 "portfolio_drawdown_breaker": {"drawdown_limit_pct": portfolio_dd, "cooldown_seconds": 43200},
                 "position_protection": {"healthy_cycles_before_reentry": 3, **positions[s]}}
        risk[s] = {"enabled": {name: True for name in (*rules, "v22_weekly_buy_gate")}, "parameters": rules}
    pairs = {}
    for p, preset in replay.grid.PARAMS.items():
        pairs[p] = {"runtime_available": True, "effective": {
            "grid_levels": 18, "grid_range": preset["range"], "take_profit": preset["tp"],
            "minimum_order_quote": 10, "order_refresh_seconds": 7200, "move_threshold": .015,
            "min_grid_move_seconds": 1800}}
    grid = {"application_state": "APPLIED", "pairs": pairs,
            "configured": {"capital_limit_quote": 420, "strategy_budget_quote": 400,
                           "side_budget_quote": 100, "pair_budget_quote": 200, "reserve_quote": 20, "fee_rate": 0}}
    dca = {p: {"application_state": "APPLIED", "effective": {
        "trading_pair": p, "long_only_enabled": True, "total_amount_quote": 190, "dca_spreads": [.01, .02, .04, .08],
        "dca_amounts": [.1, .2, .3, .4], "buy_spreads": [0], "buy_amounts_pct": [1], "cooldown_time": 15,
        "stop_loss": .05, "take_profit": .02, "time_limit": 18000, "time_limit_from_first_fill": True,
        "executor_refresh_time": 18000, "stop_loss_on_partial_fills": True,
        "take_profit_order_type": "LIMIT"}} for p in replay.PAIRS["dca"]}
    return {"grid": grid, "dca": dca, "risks": risk}


@pytest.fixture
def sample(monkeypatch):
    monkeypatch.setattr(replay, "ROWS", 36)
    start = 100 * 3600
    end = start + replay.BAR * replay.ROWS
    prices, filters, sigs = {}, {}, []
    times = np.arange(start, end, replay.BAR)
    for i, pair in enumerate((*replay.PAIRS["grid"], *replay.PAIRS["dca"])):
        price = 100. + i + .03 * np.arange(len(times))
        prices[pair] = pd.DataFrame(dict(timestamp=times, open=price, high=price+1, low=price-1, close=price, volume=10.))
        filters[pair] = dict(step_size=.0001, market_step_size=.0001, tick_size=.01, minimum_notional=5.)
    for pair in replay.PAIRS["grid"]:
        for i, ts in enumerate(range(start-3600, end, 3600)):
            sigs.append(dict(pair=pair, signal_ts=ts, risk_off=i == 0, probability=.011, threshold=.02))
    return ({"window_start": start, "window_end": end, "parameter_snapshot": parameters()},
            prices, pd.DataFrame(sigs), filters)


def test_all_four_independent_marks_pngs_and_optional_audit(sample, tmp_path):
    result = replay.render_replay(*sample, tmp_path, keep_raw=True)
    assert {r["pair"] for r in result["images"]} == set(sample[1])
    assert len(result["metrics"]) == 4 and len(result["artifacts"]) == 8
    for row in result["images"]:
        with Image.open(tmp_path / row["path"]) as img:
            assert img.format == "PNG" and img.size == (1440, 2400)
        assert replay.sha256_file(tmp_path / row["path"]) == row["sha256"]
        assert row["points"] == 36 and row["risk_off_hours"] == 1/12
        assert row["initial_equity"] == (200 if row["strategy"] == "grid" else 190)
        raw = pd.read_csv(tmp_path / f"{row['strategy']}_{row['pair'].replace('-', '').lower()}_5m.csv.gz")
        np.testing.assert_allclose(raw.equity, raw.quote + raw.base * raw.price)
        assert raw.model_signal_ts.iat[0] == sample[0]["window_start"] - 3600
        assert raw.model_signal_ts.iat[1] == sample[0]["window_start"]
        assert raw.price.iat[0] == sample[1][row["pair"]].close.iat[0]
        assert row["final_equity"] == pytest.approx(raw.equity.iat[-1])
        dd = (1 - raw.equity / np.maximum.accumulate(np.r_[row["initial_equity"], raw.equity])[1:]) * 100
        np.testing.assert_allclose(raw.drawdown_pct, dd, atol=1e-10)


def test_window_requires_full_103680_bars():
    assert replay.ROWS == 103680
    with pytest.raises(ValueError, match="complete days"):
        replay.window_data({}, None, {}, 0, 359*86400)


@pytest.mark.parametrize("fault", ["gap", "gate_gap", "gate_duplicate", "gate_unavailable", "bad_filter"])
def test_incomplete_or_invalid_inputs_fail_before_trading(sample, fault):
    req, frames, gates, rules = sample
    if fault == "gap":
        frames["BTC-USDT"] = frames["BTC-USDT"].iloc[:-1]
    elif fault == "gate_gap":
        gates = gates.iloc[1:]
    elif fault == "gate_duplicate":
        gates = pd.concat([gates, gates.iloc[:1]])
    elif fault == "gate_unavailable":
        gates["risk_off"] = gates.risk_off.astype(object)
        gates.loc[0, "risk_off"] = None
    else:
        rules["ETH-FDUSD"]["minimum_notional"] = 20.
    with pytest.raises(ValueError):
        replay.window_data(frames, gates, rules, req["window_start"], req["window_end"])


def test_unsupported_risk_or_order_settings_fail():
    snapshot = parameters()
    snapshot["risks"]["grid"]["parameters"]["portfolio_loss_breaker"]["loss_limit_quote"] = 30
    with pytest.raises(ValueError, match="portfolio_loss_breaker"):
        replay.check_params(snapshot)
    snapshot = parameters()
    snapshot["dca"]["BTC-USDT"]["effective"]["stop_loss"] = .135
    with pytest.raises(ValueError, match="stop_loss"):
        replay.check_params(snapshot)


def test_round_trip_cannot_hide_intrabar_oversell():
    # The final balances alone would balance: two units sold and then repurchased.
    # The initial 200 quote buys only one unit of base at startup.
    start = 7200
    candles = pd.DataFrame({"timestamp": [start], "open": [100.], "close": [100.]})
    curve = pd.DataFrame({"ts": [start+300], "price": [100.], "equity": [200.],
                          "base": [1.], "quote": [100.], "risk_off": [False]})
    h = pd.DataFrame({"signal_ts": [3600], "risk_off": [False]})
    fills = pd.DataFrame({"ts": [start+300]*2, "kind": ["MAKER"]*2, "price": [100.]*2,
                          "quantity": [2.]*2, "side": ["SELL", "BUY"], "notional": [200.]*2,
                          "fee": [0.]*2, "slippage_cost": [0.]*2})
    with pytest.raises(ValueError, match="overdraft"):
        replay.audit_path(curve, fills, candles, h, "BTC-FDUSD", 200., .0001)
