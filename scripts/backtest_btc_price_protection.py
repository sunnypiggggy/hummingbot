"""Offline BTC continuation study; selection and assessment operate on disjoint dates."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import backtest_grid_v22_recovery_counters_2026 as grid
from replay_v22_365d import dca_replay
from v22_rolling_replay import audit_path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/backtests/btc_price_protection_20261122"
ZONE = "Asia/Taipei"
BAR = 300


def timestamp(date):
    return int(pd.Timestamp(date, tz=ZONE).timestamp())


def local(ts):
    return pd.Timestamp(int(ts), unit="s", tz="UTC").tz_convert(ZONE).isoformat()


START, APR, JUL, OCT, END = [timestamp(day + " 17:00") for day in
                            ("2025-11-27", "2026-04-01", "2026-07-01", "2026-10-23", "2026-11-22")]
WINDOWS = {"baseline_period": (START, APR), "selection": (APR, JUL), "holdout": (JUL, OCT),
           "incident": (OCT, END), "full": (START, END),
           "nov12_drop": (timestamp("2026-11-12 10:00"), timestamp("2026-11-15 10:00")),
           "nov18_drop": (timestamp("2026-11-18 14:00"), timestamp("2026-11-21 14:00"))}
PAIRS = {"grid": ("BTC-FDUSD", "ETH-FDUSD"), "dca": ("BTC-USDT", "ETH-USDT")}
CAPITAL = {"grid": 420., "dca": 380.}
SEED = {"grid": 200., "dca": 190.}
ACTIONS = {"A": "none", "B": "none", "C": "pause", "D": "exit"}
REFERENCE = "060a41fe6a38c5c318c8acc840df1fba447aa271"
# The two research engines used in the accepted rolling Bot worker image.
REFERENCE_HASH = {"backtest_grid_v22_recovery_counters_2026.py":
                  "4681c54d72ab1e8400cf05f53eeb13f2101852be46ea11f0bc36a7731392ca3e",
                  "replay_v22_365d.py": "97cefb6f0759213d2cc6419f8fb5283418ecaf929532ebc6c4e808232150cd3b"}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_engine(name, directory):
    path = directory / name
    if sha(path) != REFERENCE_HASH[name]:
        raise ValueError(f"unexpected reference engine {name}")
    spec = importlib.util.spec_from_file_location("frozen_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_book(task, *, price_exit_field=None):
    strategy, arm, bps, inputs, destination, reference = task
    if price_exit_field is not None and (strategy!="grid" or arm!="D"):
        raise ValueError("Separate exit confirmation is only supported for the Grid exit replay")
    pairs = PAIRS[strategy]
    market = {p: pd.read_csv(inputs / (p.replace("-", "") + "_5m.csv.gz"), float_precision="round_trip")
              for p in pairs}
    raw_filters = json.loads((inputs / "filters.json").read_text(encoding="utf-8"))
    filters = {p:{k:float(raw_filters[p][k]) for k in ("step_size","tick_size","market_step_size","minimum_notional")}
               for p in pairs}
    gate_arm = "B" if arm == "B" else "A"
    hourly = pd.read_csv(inputs / "hourly.csv.gz", float_precision="round_trip")
    hourly = hourly.loc[hourly.arm.eq(gate_arm)].copy()
    for field in ("risk_off", "price_protection"):
        if not hourly[field].isin([True, False]).all():
            raise ValueError(f"non-boolean {field}")
    required = np.arange(START, END, BAR)
    for pair, data in market.items():
        if not np.array_equal(data.timestamp, required):
            raise ValueError(f"incomplete or unordered market for {pair}")
        grid.validate_frame(data, pair)
    for p in ("BTC-FDUSD", "ETH-FDUSD"):
        series = hourly[hourly.pair.eq(p)].sort_values("signal_ts")
        observed = series.loc[series.signal_ts.between(START - 3600, END - 3600), "signal_ts"]
        if not np.array_equal(observed, np.arange(START - 3600, END, 3600)):
            raise ValueError(f"missing gate in {p}")
    is_reference = arm == "reference"
    grid_run, dca_run = grid.replay_grid, dca_replay
    extras = {}
    if is_reference:
        grid_reference = frozen_engine("backtest_grid_v22_recovery_counters_2026.py", reference)
        grid_run = grid_reference.replay_grid
        if strategy == "dca":
            dca_reference = frozen_engine("replay_v22_365d.py", reference)
            dca_reference.grid = grid_reference
            dca_run = dca_reference.dca_replay
    else:
        extras = {"price_action": ACTIONS[arm], "slippage_bps": bps}
    if strategy == "grid":
        if price_exit_field is not None:
            extras["price_exit_field"] = price_exit_field
        curve, fills, events, _ = grid_run(market, hourly, filters, gate_arm, START, END, **extras)
    else:
        curve, fills, events, _ = dca_run(market, hourly, filters, "with_v22", **extras)

    run = destination / f"{strategy}_{arm}_{bps}bps"
    run.mkdir()
    if fills.empty:
        fills = pd.DataFrame(columns=["pair", "ts", "side", "price", "quantity", "fee", "slippage_cost", "reason", "kind", "notional"])
    if events.empty:
        events = pd.DataFrame(columns=["pair", "ts", "kind", "reason"])
    # Maker trades belong to the bar ending at ts; takers execute at the open.
    fills["bar_open"] = fills.ts - np.where(fills.kind.eq("MAKER"), BAR, 0)
    fills.to_csv(run / "fills.csv.gz", index=False, float_format="%.17g")
    events.to_csv(run / "events.csv.gz", index=False, float_format="%.17g")
    data = {"ts": np.r_[START, required + BAR]}
    for pair in pairs:
        asset = pair.split("-")[0]
        own = curve.loc[curve.pair.eq(pair)].reset_index(drop=True)
        trades = fills.loc[fills.pair.eq(pair)]
        gate = hourly.loc[hourly.pair.eq(asset + "-FDUSD")]
        seed = SEED[strategy]
        path = audit_path(own, trades, market[pair], gate, pair, seed, filters[pair]["step_size"])
        opening = float(market[pair].open.iat[0])
        initial_base = grid.quantize(seed * .5 / opening, filters[pair]["step_size"])
        for field, value in (("equity", seed), ("base", initial_base), ("price", opening)):
            data[asset + "_" + field] = np.r_[value, path[field].to_numpy()]
        if arm in ("C", "D"):
            gate_state = gate.set_index("signal_ts").price_protection
            expected = gate_state.loc[path.model_signal_ts].to_numpy(bool)
            np.testing.assert_array_equal(own.price_protection, expected)
            buys = trades.loc[trades.side.eq("BUY"), "bar_open"].to_numpy(np.int64)
            if len(buys) and expected[(buys - START) // BAR].any():
                raise ValueError(f"{strategy} {pair} bought during price protection")
    np.savez_compressed(run / "balances.npz", **data)
    return run.name


def read_book(run):
    with np.load(run / "balances.npz", allow_pickle=False) as f:
        values = dict(f)
    return values, pd.read_csv(run / "fills.csv.gz", float_precision="round_trip"), pd.read_csv(run / "events.csv.gz")


def check_reference(root, strategy):
    actual = read_book(root / f"{strategy}_A_2bps")
    frozen = read_book(root / f"{strategy}_reference_2bps")
    for name, values in frozen[0].items():
        np.testing.assert_array_equal(actual[0][name], values)
    for left, right, fields in [(actual[1], frozen[1], ["pair", "ts", "side", "kind", "price", "quantity",
                                                        "fee", "slippage_cost", "reason"]),
                                (actual[2], frozen[2], ["pair", "ts", "kind", "reason"])]:
        pd.testing.assert_frame_equal(left[fields], right[fields], check_exact=True, check_dtype=False)
    return {"marks_per_pair": len(actual[0]["ts"]) - 1, "fills": len(actual[1]), "events": len(actual[2])}


def summarize(strategy, arm, bps, data, fills, events):
    reserve = CAPITAL[strategy] - 2 * SEED[strategy]
    equity = reserve + data["BTC_equity"] + data["ETH_equity"]
    rows = []
    for label, (start, end) in WINDOWS.items():
        sl = slice((start - START) // BAR, (end - START) // BAR + 1)
        values = equity[sl]
        selected = fills[fills.bar_open.between(start, end, inclusive="left")]
        exits = events[events.ts.between(start, end, inclusive="left") & events.kind.eq("EXIT_COMPLETE")]
        sells = selected.loc[selected.side.eq("SELL")]
        completed = exits[["pair","ts","reason"]].drop_duplicates()
        exit_sales = sells.loc[sells.kind.eq("TAKER")].merge(completed, on=["pair","ts","reason"])
        seconds = data["ts"][sl]
        assert seconds[0] == start and seconds[-1] == end
        held = data["BTC_base"][sl][1:]
        prices = data["BTC_price"][sl][1:]
        rows.append(dict(strategy=strategy, arm=arm, slippage_bps=bps, period=label,
                         initial_equity=values[0], final_equity=values[-1], net_pnl=values[-1] - values[0],
                         max_drawdown_pct=100 * (1 - values / np.maximum.accumulate(values)).max(),
                         btc_leg_pnl=data["BTC_equity"][sl][-1] - data["BTC_equity"][sl][0],
                         eth_leg_pnl=data["ETH_equity"][sl][-1] - data["ETH_equity"][sl][0], exits=len(exits),
                         btc_exits=int(exits.pair.str.startswith("BTC").sum()), fills=len(selected),
                         exit_sell_fills=len(exit_sales), sell_fills=len(sells),
                         btc_owned_mean=held.mean(), btc_exposure_mean_quote=np.mean(held * prices),
                         fees=selected.fee.sum(), slippage=selected.slippage_cost.sum()))
    return rows


def episodes(gate, field):
    state = gate.sort_index()[field].astype(bool)
    changes = state[state.ne(state.shift(fill_value=False))]
    onset = None
    for ts, active in changes.items():
        if active:
            onset = int(ts)
        elif onset is not None:
            if ts + BAR > START and onset + BAR < END:
                yield onset, int(ts)
            onset = None
    if onset is not None and onset + BAR < END:
        yield onset, None


def episode_rows(strategy, arm, bps, data, trades, reference, hourly, candle_opens):
    """All transitions, including overlaps and zero-inventory or truncated episodes."""
    gate_arm = "B" if arm == "B" else "A"
    field = "price_protection" if arm in ("C", "D") else "risk_off"
    gate = hourly[hourly.arm.eq(gate_arm)].set_index("signal_ts")
    original = hourly[hourly.arm.eq("A")].set_index("signal_ts").risk_off
    own = trades.loc[trades.pair.eq(PAIRS[strategy][0])]
    rows = []
    intervals = list(episodes(gate, field))
    for n, (trigger, recovered) in enumerate(intervals):
        left = max(START, trigger + BAR)
        right = END if recovered is None else min(END, recovered + BAR)
        a, b = (left - START) // BAR, (right - START) // BAR
        opening = candle_opens[a]
        closing = candle_opens[b] if right < END else data["BTC_price"][-1]
        inside = own[own.bar_open.between(left, right, inclusive="left")]
        sells = inside[inside.side.eq("SELL")]
        reason = "BTC_PRICE_PROTECTION" if field == "price_protection" else "V22_RISK_OFF"
        direct = sells[sells.reason.eq(reason)]
        next_entry = intervals[n + 1][0] + BAR if n + 1 < len(intervals) else END
        reentries = own.loc[own.bar_open.between(right, next_entry, inclusive="left") &
                            own.side.eq("BUY") & own.reason.eq("REENTRY")] if len(direct) else own.iloc[:0]
        reentry = reentries.iloc[0] if len(reentries) else None
        phase_start = gate.index.min()
        base_path, original_path = data["BTC_equity"], reference["BTC_equity"]
        delta = (base_path[b] - base_path[a]) - (original_path[b] - original_path[a])
        observed_gate = max(trigger, int(original.index.min()))
        rows.append(dict(strategy=strategy, arm=arm, slippage_bps=bps, signal=field,
                         signal_time=local(trigger), first_eligible_time=local(trigger + BAR),
                         window_entry_time=local(left), recovery_signal_time=local(recovered) if recovered else None,
                         comparison_end_time=local(right), carried_in=trigger + BAR < START,
                         first_observed_active_without_prior_hour=bool(trigger == phase_start),
                         open_at_cutoff=recovered is None or recovered + BAR > END,
                         baseline_v22_at_trigger=bool(original.at[observed_gate]),
                         owned_btc_before_action=data["BTC_base"][a], baseline_owned_btc=reference["BTC_base"][a],
                         direct_sell_btc=direct.quantity.sum(), all_sell_btc=sells.quantity.sum(),
                         buy_btc=inside.loc[inside.side.eq("BUY"), "quantity"].sum(),
                         first_direct_sell_time=local(direct.ts.iloc[0]) if len(direct) else None,
                         direct_sell_fees=direct.fee.sum(), direct_sell_slippage=direct.slippage_cost.sum(),
                         next_reentry_time=local(reentry.ts) if reentry is not None else None,
                         next_reentry_quantity=reentry.quantity if reentry is not None else None,
                         next_reentry_price=reentry.price if reentry is not None else None,
                         next_reentry_fee=reentry.fee if reentry is not None else None,
                         owned_btc_at_end=data["BTC_base"][b], execution_market_return_pct=(closing/opening-1)*100,
                         sold_btc_recovery_value_minus_net_proceeds=(direct.quantity*closing-direct.notional+direct.fee).sum(),
                         btc_leg_pnl_difference_vs_A=delta))
    return rows


def qualifies(row, baseline):
    return bool(row.net_pnl >= baseline.net_pnl and row.max_drawdown_pct < baseline.max_drawdown_pct)


def select_actions(selection):
    if set(selection.period) != {"selection"} or set(selection.slippage_bps) != {2}:
        raise ValueError("only the 2bps selection period may choose the action")
    locks = {}
    for strategy, group in selection.groupby("strategy"):
        g = group.set_index("arm")
        passed = [arm for arm in ("C", "D") if qualifies(g.loc[arm], g.loc["A"])]
        locks[strategy] = min(passed, key=lambda arm: (g.loc[arm].max_drawdown_pct,
                                                     -g.loc[arm].net_pnl, arm)) if passed else "A"
    return locks


def assess(summary, locked):
    results = {}
    for strategy, chosen in locked.items():
        g = summary[(summary.strategy == strategy) & (summary.period == "holdout")].set_index(["slippage_bps","arm"])
        passed = chosen != "A" and qualifies(g.loc[(2,chosen)], g.loc[(2,"A")])
        stress, stress_base = g.loc[(4,chosen)], g.loc[(4,"A")]
        normal, base = g.loc[(2,chosen)], g.loc[(2,"A")]
        reversal = ((normal.net_pnl > base.net_pnl and stress.net_pnl < stress_base.net_pnl)
                    or (normal.max_drawdown_pct < base.max_drawdown_pct
                        and stress.max_drawdown_pct > stress_base.max_drawdown_pct))
        results[strategy] = {"locked": chosen, "passed_holdout": passed,
                             "eligible_forward": chosen if passed else None,
                             "stress_reversal": bool(reversal),
                             "stress_passes_same_criteria": bool(chosen != "A" and qualifies(stress, stress_base))}
    return results


def sensitivity(frame):
    rows = []
    for (strategy, period), group in frame.groupby(["strategy", "period"]):
        g = group.set_index(["slippage_bps","arm"])
        for arm in ("B", "C", "D"):
            row = dict(strategy=strategy, period=period, arm=arm)
            for cost in (2, 4):
                candidate, base = g.loc[(cost, arm)], g.loc[(cost, "A")]
                row[f"pnl_advantage_{cost}bps"] = candidate.net_pnl - base.net_pnl
                row[f"drawdown_improvement_pp_{cost}bps"] = base.max_drawdown_pct - candidate.max_drawdown_pct
            for metric in ("pnl_advantage", "drawdown_improvement_pp"):
                row[f"{metric}_reversed"] = row[f"{metric}_2bps"] > 1e-9 and row[f"{metric}_4bps"] < -1e-9
            rows.append(row)
    return pd.DataFrame(rows)


def run(inputs, output, reference, workers):
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((inputs / "input_manifest.json").read_text(encoding="utf-8"))
    names = {"filters.json", "hourly.csv.gz"} | {
        p.replace("-", "") + "_5m.csv.gz" for pairs in PAIRS.values() for p in pairs}
    if (manifest["start"], manifest["end_exclusive"], manifest["execution_lag_seconds"]) != (START, END, BAR):
        raise ValueError("invalid study window or execution delay")
    if any(sha(inputs / k) != manifest["sha256"].get(k) for k in names):
        raise ValueError("study input digest mismatch")
    hourly = pd.read_csv(inputs / "hourly.csv.gz", float_precision="round_trip")
    btc = hourly.loc[hourly.pair.eq("BTC-FDUSD")]
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        if reference is None:
            reference = stage / "frozen"
            reference.mkdir()
            for name in REFERENCE_HASH:
                (reference / name).write_bytes(subprocess.check_output(["git","show",REFERENCE+":scripts/"+name],cwd=ROOT))
        tasks = [(strategy, arm, bps, inputs, stage, reference) for strategy in PAIRS
                 for arm in (*ACTIONS, "reference") for bps in ((2,) if arm == "reference" else (2,4))]
        with ProcessPoolExecutor(max_workers=min(len(tasks), workers)) as pool:
            for run_name in pool.map(run_book, tasks):
                print("audited", run_name, flush=True)
        proof = {s:check_reference(stage,s) for s in PAIRS}
        summary, details = [], []
        for strategy in PAIRS:
            btc_pair = PAIRS[strategy][0].replace("-", "")
            opens = pd.read_csv(inputs / (btc_pair + "_5m.csv.gz"), usecols=["open"], float_precision="round_trip").open.to_numpy()
            for bps in (2,4):
                reference_marks = read_book(stage / f"{strategy}_A_{bps}bps")[0]
                for arm in ACTIONS:
                    book = read_book(stage / f"{strategy}_{arm}_{bps}bps")
                    summary.extend(summarize(strategy, arm, bps, *book))
                    details.extend(episode_rows(strategy, arm, bps, book[0], book[1], reference_marks, btc, opens))
        frame = pd.DataFrame(summary)
        selection = frame.loc[(frame.period == "selection") & (frame.slippage_bps == 2)]
        locks = select_actions(selection)
        write_json(stage / "selection_lock.json", {"rule": "net_pnl >= A and max_drawdown_pct < A; tie-break lower drawdown then higher pnl then arm name",
                   "period": [local(APR), local(JUL)], "cost_bps": 2, "locked_actions": locks,
                   "scores":selection[["strategy", "arm", "net_pnl", "max_drawdown_pct"]].to_dict("records")})
        result = assess(frame, locks)
        frame.to_csv(stage / "portfolio.csv", index=False)
        pd.DataFrame(details).to_csv(stage / "episodes.csv", index=False)
        sensitivity(frame).to_csv(stage / "cost_sensitivity.csv", index=False)
        write_json(stage / "decision.json", {"selection_window": [local(APR),local(JUL)],
                   "holdout_window":[local(JUL),local(OCT)],"results":result,
                   "selection_lock_sha256":sha(stage / "selection_lock.json"),
                   "reference_commit":REFERENCE,"reference_checks":proof,
                   "input_hashes":{p.name:sha(p) for p in sorted(inputs.glob("*")) if p.is_file()},
                   "full_window":[local(START),local(END)]})
        books = output / "books"
        books.mkdir(exist_ok=True)
        for strategy in PAIRS:
            for arm in ACTIONS:
                for bps in (2,4):
                    p = stage / f"{strategy}_{arm}_{bps}bps"
                    dst = books / p.name
                    dst.mkdir(exist_ok=True)
                    for artifact in p.iterdir():
                        artifact.replace(dst / artifact.name)
        for name in ("portfolio.csv","episodes.csv","cost_sensitivity.csv","selection_lock.json","decision.json"):
            (stage / name).replace(output / name)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DEFAULT / "inputs")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    args = parser.parse_args()
    run(args.inputs, args.output, args.reference_dir, args.workers)
