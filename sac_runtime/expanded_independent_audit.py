"""Independent price/ledger/observation audit of the frozen expanded SAC study.

This file does not import the runner, environment, ledger, or reporting module.
It never loads a learner or performs model inference. It checks actual saved
fills against source candles and closed-form single-asset target sizing.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def near(left, right, *, atol=1e-8):
    if not np.isclose(float(left), float(right), atol=atol, rtol=1e-10):
        raise AssertionError(f"Value mismatch: {left!r} != {right!r}")


def stamp(value):
    value = pd.Timestamp(value)
    assert value.tzinfo is not None
    return value.tz_convert("UTC")


def load_market(symbol, path):
    path = Path(path)
    if symbol == "ETHFDUSD":
        receipt = read(path.parent / "portable_csv_receipt.json")
        expected = receipt["csv_gz_sha256"]
        source = receipt["dataset_sha256"]
        assert receipt["symbol"] == symbol
        if "uncompressed_csv_sha256" in receipt:
            assert hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest() == receipt["uncompressed_csv_sha256"]
    else:
        receipts = read(path.parent / "receipt.json")
        receipt = next(row for row in receipts if row["symbol"] == symbol)
        expected, source = receipt["sha256"], receipt["source_pickle_sha256"]
        assert receipt["round_trip_all_values_equal"] and not receipt["quote_substitution"]
    assert digest(path) == expected
    frame = pd.read_csv(path, index_col=0, float_precision="round_trip")
    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
    frame.index = pd.to_datetime(frame.index, utc=True)
    assert not frame.index.has_duplicates and frame.index.is_monotonic_increasing
    assert frame.index.equals(pd.date_range(frame.index[0], frame.index[-1], freq="h", name=frame.index.name))
    closes = frame.loc[frame.index.hour == 23, "close"].copy()
    closes.index = closes.index.normalize()
    days = frame.resample("D").size().index
    closes = closes.reindex(days).where(lambda values: np.isfinite(values) & values.gt(0))
    good_volume = np.isfinite(frame.volume) & frame.volume.ge(0)
    volume = frame.volume.where(good_volume).resample("D").sum(min_count=24)
    volume = volume.where(good_volume.resample("D").sum().eq(24))
    returns = closes.pct_change(fill_method=None)
    features = pd.concat([
        returns / .1, (closes / closes.shift(7) - 1) / .3,
        (closes / closes.shift(30) - 1) / .5, closes / closes.shift(90) - 1,
        (closes / closes.shift(180) - 1) / 2,
        (closes / closes.rolling(20, min_periods=20).mean() - 1) / .2,
        (closes / closes.rolling(60, min_periods=60).mean() - 1) / .35,
        (closes / closes.rolling(200, min_periods=200).mean() - 1) / .5,
        returns.rolling(30, min_periods=30).std(ddof=1) / .1,
        (volume / volume.rolling(30, min_periods=30).mean() - 1) / 2,
    ], axis=1)
    features.index = features.index + pd.Timedelta(days=1)
    return {"frame": frame, "features": features.clip(-10, 10).astype(np.float32),
            "csv_path": str(path.resolve()), "csv_sha256": expected,
            "source_pickle_sha256": source, "rows": len(frame)}


def financial_fingerprints(folder):
    return {"equity": hashlib.sha256(gzip.decompress((folder / "equity_1h.csv.gz").read_bytes())).hexdigest(),
            "fills": digest(folder / "fills.csv"), "weights": digest(folder / "weights.csv"),
            "boundary_equity": digest(folder / "boundary_equity.csv")}


def filtered_quantity(requested, reference, side, slip, filters):
    assert np.isfinite(requested) and requested >= 0
    step = Decimal(filters["step_size"])
    quantity = float((Decimal(str(requested)) / step).to_integral_value(rounding=ROUND_DOWN) * step)
    price = reference * (1 + slip if side == "BUY" else 1 - slip)
    if quantity < float(filters["min_qty"]) or quantity * price < float(filters["min_notional"]):
        return 0.
    return quantity


def check_target_orders(case, market, filters, actions, weights, balances, trades, baseline):
    """Use closed forms, rather than the environment's NAV bisection solver."""
    start = stamp(case["start"])
    capital, fee, slip = case["capital"], case["fee"], case["slip"]
    trade_map = {(row.timestamp, row.side): row for row in trades}
    assert len(trade_map) == len(trades), "Duplicate same-side order in one hourly slot"
    checked = set()
    for day_number, day in enumerate(pd.date_range(start, case["end_exclusive"], freq="D", inclusive="left")):
        previous = None if day_number == 0 else balances[day_number * 24 - 1]
        cash, owned = (capital, 0.) if previous is None else (previous[0], previous[1])
        prior_price = float(market.at[day - pd.Timedelta(hours=1), "close"])
        nav = cash + owned * prior_price
        actual_weight = owned * prior_price / nav
        if baseline == "cash" or (baseline == "buy_hold95" and day_number > 0):
            target = None
        elif baseline == "buy_hold95":
            target = .95
        else:
            target = float(actions[day_number]["target_weights"][0])
        force_exit = target is not None and target <= 1e-12 and actual_weight > 0
        execute = target is not None and (force_exit or abs(target - actual_weight) >= .025)
        assert bool(weights.rebalanced.iloc[day_number]) == bool(execute), (
            case["id"], baseline, str(day), target, actual_weight, owned,
            bool(weights.rebalanced.iloc[day_number]), bool(execute))
        if target is None:
            assert pd.isna(weights.target_weight.iloc[day_number])
        else:
            near(weights.target_weight.iloc[day_number], target, atol=1e-12)
        expected = []
        if execute:
            price0 = float(market.at[day, "open"])
            initial, held = cash + owned * price0, owned * price0
            sell_cost = 1 - (1 - slip) * (1 - fee)
            reduction = max(0., (held - target * initial) / (1 - target * sell_cost))
            qty = filtered_quantity(min(reduction / price0, owned), price0, "SELL", slip, filters)
            if qty:
                expected.append((day, "SELL", qty))
                cash += qty * price0 * (1 - slip) * (1 - fee)
                owned -= qty
            time1 = day + pd.Timedelta(hours=1)
            price1 = float(market.at[time1, "open"])
            initial, held = cash + owned * price1, owned * price1
            buy_cost = (1 + slip) * (1 + fee) - 1
            desired = max(0., (target * initial - held) / (1 + target * buy_cost))
            reserve = max(.05, 1 - target)
            affordable = max(0., (cash - reserve * initial) / (1 + buy_cost - reserve * buy_cost))
            qty = filtered_quantity(min(desired, affordable) / price1, price1, "BUY", slip, filters)
            if qty:
                expected.append((time1, "BUY", qty))
        for at, side, quantity in expected:
            assert (at, side) in trade_map, f"Missing expected {side} at {at}"
            near(trade_map[at, side].qty, quantity, atol=1e-10)
            checked.add((at, side))
        assert not any((day + pd.Timedelta(hours=hour), side) in trade_map and
                       (day + pd.Timedelta(hours=hour), side) not in checked
                       for hour, side in ((0, "SELL"), (1, "BUY"))), "Unexpected target trade"
    assert len(checked) == len(trades)
    return len(checked)


def audit_account(folder, case, market_info, filters, *, baseline=None):
    summary, meta = read(folder / "summary.json"), read(folder / "metadata.json")
    capital, symbol = float(case["capital"]), case["symbol"]
    fee, slip = case["fee"], case["slip"]
    start, end = stamp(case["start"]), stamp(case["end_exclusive"])
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    days = pd.date_range(start, end, freq="D", inclusive="left")
    market = market_info["frame"]
    selected = market.loc[hours]
    assert np.isfinite(selected.to_numpy()).all()
    assert (selected[["open", "high", "low", "close"]] > 0).all().all() and (selected.volume >= 0).all()
    assert (selected.high >= selected[["open", "close", "low"]].max(axis=1)).all()
    assert (selected.low <= selected[["open", "close", "high"]].min(axis=1)).all()
    assert np.isfinite(market_info["features"].loc[days].to_numpy()).all()
    assert meta["pair"] == symbol and meta["cash_symbol"] == case["quote"] == meta["fee_asset"]
    assert meta["filters_enabled"] and meta["filter_assumptions"] == filters
    assert meta["protective_stop"] is False and not meta["risk_locked"] and meta["risk_events"] == []
    near(meta["initial_capital"], capital)
    near(meta["fee_rate"], fee); near(meta["slippage"], slip)
    assert not meta["maker_annual_validated"] and meta["maker_annual_return"] is None
    equity = pd.read_csv(folder / "equity_1h.csv.gz", float_precision="round_trip")
    equity.timestamp = pd.to_datetime(equity.timestamp, utc=True)
    assert equity.timestamp.tolist() == hours.tolist()
    fills = pd.read_csv(folder / "fills.csv", float_precision="round_trip")
    fills.timestamp = pd.to_datetime(fills.timestamp, utc=True)
    assert fills.timestamp.is_monotonic_increasing
    assert ((fills.timestamp >= start) & (fills.timestamp < end)).all()
    weights = pd.read_csv(folder / "weights.csv", float_precision="round_trip")
    assert pd.to_datetime(weights.date, utc=True).tolist() == days.tolist()
    assert set(weights.asset_key) == {symbol}
    cash, quantity, fees, slippage, notional, cursor = capital, 0., 0., 0., 0., 0
    trades, nav, balances = list(fills.itertuples(index=False)), [], []
    for at in hours:
        while cursor < len(trades) and trades[cursor].timestamp == at:
            fill = trades[cursor]
            assert fill.asset_key == symbol and fill.reason in ("target_increase", "target_reduction")
            assert (fill.side == "BUY" and at.hour == 1) or (fill.side == "SELL" and at.hour == 0)
            reference = float(market.at[at, "open"])
            price = reference * (1 + slip if fill.side == "BUY" else 1 - slip)
            near(fill.reference_price, reference); near(fill.price, price)
            value, commission = fill.qty * price, fill.qty * price * fee
            assert fill.qty >= float(filters["min_qty"]) and value >= float(filters["min_notional"]) - 1e-8
            near(fill.qty / float(filters["step_size"]), round(fill.qty / float(filters["step_size"])), atol=1e-7)
            near(fill.fee, commission); near(fill.notional, value)
            if fill.side == "BUY":
                cash -= value + commission; quantity += fill.qty
            else:
                assert fill.qty <= quantity + 1e-12
                cash += value - commission; quantity -= fill.qty
                # The recorded economic ledger removes a residual below1e-14
                # units after a full sale. Preserve that declared inventory
                # precision rather than inventing a phantom force-exit order.
                if abs(quantity) <= 1e-14:
                    quantity = 0.
            assert cash >= -1e-8 and quantity >= -1e-12
            near(fill.cash_after, cash); near(fill.quantity_after, quantity, atol=1e-10)
            fees += commission; slippage += fill.qty * abs(price - reference); notional += value
            cursor += 1
        base = quantity * float(market.at[at, "close"])
        nav.append(cash + base); balances.append((cash, quantity, base))
    assert cursor == len(trades)
    nav, balances = np.asarray(nav), np.asarray(balances)
    maximum_error = float(np.max(np.abs(nav - equity.equity.to_numpy())))
    assert maximum_error < max(1e-8, capital * 1e-11)
    np.testing.assert_allclose(equity.cash, balances[:, 0], rtol=1e-11, atol=1e-8)
    np.testing.assert_allclose(equity.base_value, balances[:, 2], rtol=1e-11, atol=1e-8)
    np.testing.assert_allclose(equity.exposure, balances[:, 2] / nav, rtol=1e-10, atol=1e-10)
    peaks = np.maximum.accumulate(np.r_[capital, nav])[1:]
    near(summary["net_return"], nav[-1] / capital - 1)
    near(summary["max_drawdown"], np.min(nav / peaks - 1))
    near(summary["final_equity"], nav[-1]); near(summary["net_pnl"], nav[-1] - capital)
    near(summary["fees"], fees); near(summary["slippage_cost"], slippage)
    near(summary["total_notional"], notional); near(summary["turnover"], notional / capital)
    near(summary["average_exposure"], np.mean(balances[:, 2] / nav))
    near(summary["net_liquidation_return"], (balances[-1, 0] + balances[-1, 2] * (1 - slip) * (1 - fee)) / capital - 1)
    assert summary["fills"] == len(trades) and summary["observed_hours"] == len(hours)
    boundary = pd.read_csv(folder / "boundary_equity.csv", float_precision="round_trip")
    assert pd.to_datetime(boundary.timestamp, utc=True).tolist() == pd.date_range(start, end, freq="D").tolist()
    np.testing.assert_allclose(boundary.equity, np.r_[capital, nav[23::24]], rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(weights.actual_weight, (balances[:, 2] / nav)[23::24], rtol=1e-10, atol=1e-10)
    hourly_nav = pd.Series(nav, index=hours)
    daily_nav = hourly_nav.resample("D").last()
    monthly_nav = daily_nav.resample("ME").last()
    monthly_return = monthly_nav.pct_change()
    monthly_return.iloc[0] = monthly_nav.iloc[0] / capital - 1
    monthly = pd.read_csv(folder / "monthly_returns.csv", float_precision="round_trip")
    assert monthly.month.tolist() == monthly_nav.index.strftime("%Y-%m").tolist()
    np.testing.assert_allclose(monthly["return"], monthly_return, rtol=1e-10, atol=1e-10)
    actions, maximum_obs_error = [], 0.
    if baseline is None:
        actions = read(folder / "actions.json")
        assert [stamp(row["date"]) for row in actions] == days.tolist()
        assert meta["trained_symbol"] == "ETHUSDT" and meta["evaluation_symbol"] == symbol
        assert meta["model_training_identity"]["symbol"] == "ETHUSDT" and meta["model_training_identity"]["seed"] == 3
        assert not meta["training_performed"] and not meta["source_model_identity_changed"]
        assert meta["closed_loop_inference"] and meta["selected_after_observing_test_return"]
        assert not meta["untouched_forward_test"]
        for number, (day, action) in enumerate(zip(days, actions)):
            if number == 0:
                own = np.array([0., 1., 0.])
            else:
                i = number * 24 - 1
                own = np.array([balances[i, 2] / nav[i], balances[i, 0] / nav[i], max(0., 1 - nav[i] / peaks[i])])
            observation = np.r_[market_info["features"].loc[day].to_numpy(), own].astype(np.float32)
            error = float(np.max(np.abs(observation - np.asarray(action["observation"]))))
            maximum_obs_error = max(maximum_obs_error, error)
            assert error < 2e-6
            target = .95 * max(float(np.clip(action["action"][0], -1, 1)), 0)
            np.testing.assert_allclose(action["target_weights"], [target, 1 - target], rtol=0, atol=1e-12)
    else:
        assert meta["baseline"] == baseline and meta["model_free"]
        if baseline == "cash":
            assert not trades
            np.testing.assert_array_equal(nav, np.full(len(nav), capital))
        else:
            assert len(trades) <= 1 and (not trades or trades[0].side == "BUY")
    checked_orders = check_target_orders(case, market, filters, actions, weights, balances, trades, baseline)
    fingerprint = financial_fingerprints(folder)
    assert fingerprint == read(folder / "fingerprints.json")
    return {"run_id": summary["run_id"], "symbol": symbol, "baseline": baseline,
            "hours": len(hours), "observations": len(actions), "fills": len(trades),
            "target_orders_independently_sized": checked_orders, "fees": fees,
            "net_return": float(nav[-1] / capital - 1), "max_drawdown": float(np.min(nav / peaks - 1)),
            "maximum_equity_absolute_error": maximum_error, "maximum_observation_absolute_error": maximum_obs_error,
            "fingerprints": fingerprint}


def audit(output, markets):
    output = Path(output).resolve()
    spec, summaries, baselines = read(output / "protocol.json"), read(output / "summary.json"), read(output / "baseline_summary.json")
    assert read(output / "protocol_receipt.json")["protocol_sha256"] == digest(output / "protocol.json")
    complete = read(output / "execution_complete.json")
    assert complete["passed"] and complete["accounts"] == 38 and complete["baseline_accounts"] == 76
    assert spec["research_only"] and not spec["live_authorization"] and not spec["training_performed"]
    assert not spec["protective_stop"] and not spec["source_model_identity_changed"]
    assert spec["seed"] == 3 and spec["trained_symbol"] == "ETHUSDT"
    assert stamp(spec["training_end"]) == stamp("2025-01-01T00:00:00Z")
    assert spec["selected_after_observing_test_return"] and not spec["untouched_forward_test"]
    assert not spec["actual_account_commission_verified"] and not spec["maker_annual_validated"] and spec["maker_annual_return"] is None
    source = spec["inputs"]["source_usdt"]["models"]["3"]
    checkpoint = Path(source["directory"]) / "model.zip"
    if not checkpoint.exists():
        checkpoint = Path(__file__).resolve().parents[1] / "results/backtests/eth_rl_seed_stability_20261031/training/ETHUSDT/sac/seed3/checkpoint/model.zip"
    assert digest(checkpoint) == source["model_sha256"] == spec["model_sha256"]
    assert stamp(source["maximum_training_input_hour"]) < stamp(spec["training_end"])
    declared_costs = {"zero_fee_base": {"fee": 0., "slippage": .0002}, "zero_fee_stress": {"fee": 0., "slippage": .0005},
                      "original_base": {"fee": .001, "slippage": .0002}, "original_stress": {"fee": .002, "slippage": .0005}}
    assert spec["costs"] == declared_costs
    windows = [("2025-01-01", "2025-10-23"), ("2025-10-23", "2026-10-23"),
               ("2025-01-01", "2026-10-31"), ("2026-10-23", "2026-10-31")]
    expected = {(s, a, b, 200., c) for s in ("ETHFDUSD", "ETHUSDT") for a, b in windows for c in declared_costs}
    expected |= {("BTCUSDT", "2025-10-23", "2026-10-23", 200., c) for c in declared_costs}
    expected |= {(s, "2025-10-23", "2026-10-23", 10000., "zero_fee_base") for s in ("ETHFDUSD", "ETHUSDT")}
    actual = {(c["symbol"], stamp(c["start"]).strftime("%Y-%m-%d"), stamp(c["end_exclusive"]).strftime("%Y-%m-%d"), c["capital"], c["scenario"]) for c in spec["cases"]}
    assert actual == expected and len(spec["cases"]) == 38
    assert len(summaries) == 38 and len(baselines) == 76
    assert {r["run_id"] for r in summaries} == {c["id"] for c in spec["cases"]}
    assert {(r["parent_run_id"], r["baseline"]) for r in baselines} == {(c["id"], b) for c in spec["cases"] for b in ("cash", "buy_hold95")}
    market_data = {symbol: load_market(symbol, path) for symbol, path in markets.items()}
    assert set(market_data) == {"ETHFDUSD", "ETHUSDT", "BTCUSDT"}
    checked, baseline_matches = [], 0
    for item in spec["cases"]:
        case = dict(item, fee=declared_costs[item["scenario"]]["fee"], slip=declared_costs[item["scenario"]]["slippage"])
        assert case["days"] == (stamp(case["end_exclusive"]) - stamp(case["start"])).days
        market = market_data[case["symbol"]]
        assert item["dataset"]["sha256"] in (market["source_pickle_sha256"], market["csv_sha256"])
        folder = output / "accounts" / case["id"]
        result = audit_account(folder, case, market, spec["filters"][case["symbol"]])
        assert read(folder / "summary.json") == next(row for row in summaries if row["run_id"] == case["id"])
        repeat, execution = read(folder / "repeat_audit.json"), read(folder / "execution.json")
        assert repeat["passed"] and repeat["fresh_execution"] and repeat["passes"] == 2
        assert repeat["fingerprints"] == repeat["repeat_fingerprints"] == result["fingerprints"]
        assert execution["learner_counters_before"] == execution["learner_counters_after"] == [32768, 32256]
        assert execution["original_identity_before"] == execution["original_identity_after"]
        assert execution["original_identity_before"]["symbol"] == "ETHUSDT" and execution["original_identity_before"]["seed"] == 3
        assert execution["model_sha256"] == source["model_sha256"] and execution["parameter_sha256_after"] == source["parameter_sha256"]
        assert execution["new_evaluation_decisions"] == case["days"] * 2 and execution["new_account_runs"] == 2
        assert not execution["training_performed"] and not execution["gpu_initialized"]
        if case.get("baseline_fingerprints"):
            assert result["fingerprints"] == case["baseline_fingerprints"]
            baseline_matches += 1
        checked.append(result)
        for baseline in ("cash", "buy_hold95"):
            folder = output / "baselines" / case["id"] / baseline
            assert read(folder / "summary.json") == next(row for row in baselines if row["parent_run_id"] == case["id"] and row["baseline"] == baseline)
            checked.append(audit_account(folder, case, market, spec["filters"][case["symbol"]], baseline=baseline))
    assert baseline_matches == 4
    receipt = {"at": datetime.now(timezone.utc).isoformat(), "passed": True,
        "scope": "Independent source-price replay, closed-form target sizing, full hourly NAV and causal13-observation audit; no original runner/environment/ledger/reporting calls",
        "accounts": 38, "baseline_accounts": 76, "original_annual_four_cost_fingerprints_matching": baseline_matches,
        "independently_reconstructed_hours": sum(r["hours"] for r in checked),
        "independently_checked_observations": sum(r["observations"] for r in checked),
        "fills_checked": sum(r["fills"] for r in checked),
        "maximum_equity_absolute_error": max(r["maximum_equity_absolute_error"] for r in checked),
        "maximum_observation_absolute_error": max(r["maximum_observation_absolute_error"] for r in checked),
        "negative_cash_or_inventory": False, "training_performed": False, "source_model_identity_changed": False,
        "selected_after_observing_test_return": True, "untouched_forward_test": False,
        "maker_execution_validated": False, "account_maker_commission_verified": False,
        "markets": [{k: v for k, v in data.items() if k not in ("frame", "features")} | {"symbol": symbol} for symbol, data in market_data.items()],
        "protocol_sha256": digest(output / "protocol.json"), "summary_sha256": digest(output / "summary.json"),
        "baseline_summary_sha256": digest(output / "baseline_summary.json"), "audit_source_sha256": digest(__file__), "cases": checked}
    with (output / "independent_financial_audit.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("cases", "markets")}, ensure_ascii=False, indent=2))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--market", action="append", required=True, help="SYMBOL=portable CSV.gz path; provide all three")
    args = parser.parse_args()
    markets = dict(value.split("=", 1) for value in args.market)
    audit(args.output, markets)


if __name__ == "__main__":
    main()
