"""Offline, continuous Grid/DCA replay and development-only selection for the v23 extension."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import backtest_btc_price_protection as base


STUDY = base.ROOT / "results/backtests/v23_channel_20261122"
PROTOCOL = STUDY / "economics/protocol.json"
PROTOCOL_SHA256 = "89ccd37bcd27439850ee88776426fa98579ea1c22731092558106ed33baa7078"
WARM = base.ROOT / "results/backtests/v22_threshold_research/inputs/binance_BTC-FDUSD_5m.csv"
START, END, BAR = base.START, base.END, base.BAR
NOV = base.timestamp("2026-11-01 00:00")
WINDOWS = {
    "development": (START, base.JUL), "holdout": (base.JUL, base.OCT),
    "pre_incident": (START, base.OCT), "pre_nov": (START, NOV), "november": (NOV, END),
    "full": (START, END), "baseline_period": (START, base.APR), "spring": (base.APR, base.JUL),
    "incident": (base.OCT, END), **{k: v for k, v in base.WINDOWS.items() if k.endswith("_drop")},
    "jan_feb": (base.timestamp("2026-01-01 08:00"), base.timestamp("2026-03-01 08:00")),
    "may_june": (base.timestamp("2026-05-01 08:00"), base.timestamp("2026-07-01 08:00")),
}
HISTORICAL = ("holdout", "pre_incident", "pre_nov")
LEGS = ("nov12_drop", "nov18_drop")
ACTIONS = {"pause": "C", "exit": "D"}
TOL = 1e-9


def read_frame(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def write_frame(frame, path):
    base.grid.save_csv(path, frame)


def gate_configs(protocol):
    thresholds = protocol["primary"] + protocol["sensitivity_only"]
    return [(f"{family}_{threshold}_{confirm}", family, threshold, confirm)
            for family, methods in protocol["universe"].items()
            for threshold in thresholds for confirm in methods]


def channel_confirmation(warm_path, current_path, earliest):
    fields = ["timestamp", "close"]
    warm = read_frame(warm_path, usecols=fields)
    now = read_frame(current_path, usecols=fields)
    bars = pd.concat([warm[warm.timestamp < START], now], ignore_index=True)
    if not np.all(np.diff(bars.timestamp) == BAR) or bars.timestamp.iat[0] > earliest - 840 * 3600:
        raise ValueError("BTC channel confirmation needs continuous real candles and five EMA spans of prehistory")
    hourly = bars.groupby((bars.timestamp // 3600 + 1) * 3600).close.agg(["size", "last"])
    close = hourly.loc[hourly["size"].eq(12), "last"]
    ema = close.ewm(span=168, adjust=False, min_periods=168).mean()
    below = close.lt(ema)
    return below & ema.lt(ema.shift(24)) & below.rolling(72, min_periods=72).sum().ge(48)


def state_path(scores, entry_threshold, method, qualification):
    """A missing mandatory hourly score or ambiguous calibration is a failed experiment."""
    times = scores.signal_ts.to_numpy(dtype=np.int64)
    if len(scores) == 0 or times[0] % 3600 or not np.all(np.diff(times) == 3600):
        raise ValueError("non-contiguous hourly predictions")
    values = scores[["score", "q90", "q95", "q98"]].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values < 0).any() or (values > 1).any()
            or (np.diff(values[:, 1:], axis=1) < 0).any() or scores.fold.isna().any()):
        raise ValueError("invalid model scores, fold, or calibration")
    qualify = np.asarray(qualification)
    if qualify.dtype != bool or len(qualify) != len(scores):
        raise ValueError("confirmation availability must be explicit")
    active = False
    entered_at = None
    hot = cold = 0
    last_fold = None
    states = np.zeros(len(times), dtype=bool)
    for i, (ts, score, entry, recovery, fold) in enumerate(zip(
        times, values[:, 0], scores[entry_threshold], scores.q90, scores.fold
    )):
        if fold != last_fold:
            hot = cold = 0
        last_fold = fold
        if active:
            cold = cold + 1 if score < recovery else 0
            if ts - entered_at >= 24 * 3600 and cold >= 6:
                active = False
                hot = cold = 0
        else:
            eligible_high = score >= entry and (method != "channel" or qualify[i])
            hot = hot + 1 if eligible_high else 0
            if hot >= 2 and qualify[i]:
                active = True
                entered_at = ts
                hot = cold = 0
        states[i] = active
    return states


def build_signals(predictions, native, protocol, channel):
    native = native.loc[native.arm.eq("A")].copy()
    required = np.arange(START - 3600, END, 3600)
    native_by_pair = {}
    for pair in base.PAIRS["grid"]:
        rows = native[native.pair.eq(pair)].set_index("signal_ts").sort_index()
        if rows.index.has_duplicates or not rows.risk_off.isin([True, False]).all() or not np.isin(required, rows.index).all():
            raise ValueError(f"missing signed native {pair} gate")
        native_by_pair[pair] = rows.risk_off
    all_rows = []
    for gate_id, family, threshold, method in gate_configs(protocol):
        for pair in base.PAIRS["grid"]:
            if pair == "ETH-FDUSD" and method != "plain":
                continue  # ETH predictions are scored in shadow, once for each family and quantile.
            rows = predictions[predictions.pair.eq(pair) & predictions.family.eq(family)].sort_values("signal_ts").copy()
            if rows.empty or not np.isin(required, rows.signal_ts).all() or rows.signal_ts.min() > START - 7 * 86400:
                raise ValueError(f"incomplete warm-up or execution predictions for {pair}/{family}")
            if method == "channel":
                qualify = channel.loc[rows.signal_ts].to_numpy(bool)
            elif method == "cross_asset":
                eth = native_by_pair["ETH-FDUSD"].reindex(rows.signal_ts)
                if eth[eth.index >= native_by_pair["ETH-FDUSD"].index.min()].isna().any():
                    raise ValueError("unexpected signed ETH gap in cross-asset confirmation")
                qualify = eth.eq(True).to_numpy(bool)
            else:
                qualify = np.ones(len(rows), dtype=bool)
            rows["confirmation_eligible"] = qualify
            rows["v23_active"] = state_path(rows, threshold, method, qualify)
            rows["threshold_id"], rows["confirmation"], rows["gate_id"] = threshold, method, gate_id
            rows = rows.loc[rows.signal_ts.isin(native_by_pair[pair].index)].copy()
            rows["native_risk_off"] = native_by_pair[pair].loc[rows.signal_ts].to_numpy(bool)
            rows["applied_v23"] = rows.v23_active & (pair == "BTC-FDUSD")
            rows["combined_risk_off"] = rows.native_risk_off | rows.applied_v23
            rows["first_eligible_ts"] = rows.signal_ts + BAR
            all_rows.append(rows[["pair","signal_ts","first_eligible_ts","family","threshold_id","confirmation","gate_id",
                                  "fold","score","q90","q95","q98","confirmation_eligible","v23_active",
                                  "native_risk_off","applied_v23","combined_risk_off"]])
    return pd.concat(all_rows, ignore_index=True)


def prepare_inputs(source, staging, native, signals, gate_ids):
    native = native.loc[native.arm.eq("A")].copy()
    btc = native.pair.eq("BTC-FDUSD")
    for gate_id in gate_ids:
        folder = staging / gate_id
        folder.mkdir()
        for name in ["filters.json", *(p.replace("-", "") + "_5m.csv.gz" for pairs in base.PAIRS.values() for p in pairs)]:
            try:
                (folder / name).hardlink_to(source / name)
            except OSError:
                shutil.copyfile(source / name, folder / name)
        gate = signals[signals.gate_id.eq(gate_id) & signals.pair.eq("BTC-FDUSD")].set_index("signal_ts")
        matched = native.loc[btc & native.signal_ts.between(START-3600,END-3600),"signal_ts"]
        if not matched.isin(gate.index).all():
            raise ValueError(f"missing executable {gate_id} signals")
        subset = native.loc[native.signal_ts.isin(gate.index)].copy()
        subset["price_protection"] = subset.pair.eq("BTC-FDUSD") & subset.signal_ts.map(gate.v23_active)
        write_frame(subset, folder / "hourly.csv.gz")


def economic_book(task):
    strategy, gate_id, action, bps, inputs, root = task
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        name = base.run_book((strategy, ACTIONS[action], bps, inputs, stage, None))
        path = root / f"{strategy}_{gate_id}_{action}_{bps}bps"
        (stage / name).rename(path)
    return path.name


def bar_gates(hourly):
    mono = hourly.sort_values("signal_ts").set_index("signal_ts")
    opens = np.arange(START, END, BAR)
    src = ((opens - BAR) // 3600) * 3600
    gates = mono.loc[src, ["native_risk_off", "applied_v23", "combined_risk_off"]].copy()
    gates.index = opens
    gates["incremental"] = gates.applied_v23 & ~gates.native_risk_off
    return gates


def book_metrics(strategy, gate_id, action, bps, book, gate, windows):
    data, fills, events = book
    if not np.array_equal(data["ts"], np.arange(START, END+BAR, BAR)):
        raise ValueError("unusable balance timestamp grid")
    capital = base.CAPITAL[strategy]
    total = capital - 2*base.SEED[strategy] + data["BTC_equity"] + data["ETH_equity"]
    btc = fills.loc[fills.pair.eq(base.PAIRS[strategy][0])]
    rows = []
    for label in windows:
        lo, hi = WINDOWS[label]
        left, right = (lo-START)//BAR, (hi-START)//BAR
        marks = total[left:right+1]
        last = slice(left+1,right+1)
        local_fills = fills[fills.bar_open.between(lo, hi, inclusive="left")]
        asset_fills = btc[btc.bar_open.between(lo, hi, inclusive="left")]
        actual_sells = asset_fills[asset_fills.side.eq("SELL")]
        ml_sells = actual_sells[actual_sells.reason.eq("BTC_PRICE_PROTECTION")]
        state = gate.iloc[left:right]
        inc = state.loc[state.incremental]
        rows.append(dict(strategy=strategy, gate_id=gate_id, action=action, slippage_bps=bps, period=label,
                         currency="FDUSD" if strategy == "grid" else "USDT",
                         initial_equity=marks[0], final_equity=marks[-1], net_pnl=marks[-1]-marks[0],
                         max_drawdown_pct=float((100*(1-marks/np.maximum.accumulate(marks))).max()),
                         btc_leg_pnl=data["BTC_equity"][right]-data["BTC_equity"][left],
                         eth_leg_pnl=data["ETH_equity"][right]-data["ETH_equity"][left],
                         btc_exposure_mean_quote=float(np.mean(data["BTC_base"][last]*data["BTC_price"][last])),
                         btc_owned_mean=float(np.mean(data["BTC_base"][last])), fills=len(local_fills),
                         fees=local_fills.fee.sum(), slippage_cost=local_fills.slippage_cost.sum(),
                         btc_fees=asset_fills.fee.sum(), btc_sell_fills=len(actual_sells), btc_ml_sell_fills=len(ml_sells),
                         btc_ml_sold=ml_sells.quantity.sum(), btc_ml_sell_fees=ml_sells.fee.sum(),
                         btc_ml_sell_slippage=ml_sells.slippage_cost.sum(),
                         native_hours=state.native_risk_off.sum()/12, ml_hours=state.applied_v23.sum()/12,
                         combined_hours=state.combined_risk_off.sum()/12, incremental_hours=len(inc)/12))
    return rows


def coverage_rows(strategy, gate_id, action, bps, book, states):
    data, fills, _ = book
    btc = fills[fills.pair.eq(base.PAIRS[strategy][0]) & fills.side.eq("SELL")]
    out = []
    for leg in LEGS:
        lo, hi = WINDOWS[leg]
        within = states.loc[(states.index >= lo) & (states.index < hi)]
        sold_leg = btc[btc.bar_open.between(lo, hi, inclusive="left")]
        for label, active in within.items():
            active_bars = active[active].index
            first = int(active_bars[0]) if len(active_bars) else None
            latency = (first-lo)/3600 if first is not None else None
            hours = len(active_bars)/12
            eligible_sales = sold_leg[sold_leg.bar_open.isin(active_bars)]
            ml_sales = eligible_sales[eligible_sales.reason.eq("BTC_PRICE_PROTECTION")]
            prev = states.loc[states.index < lo, label]
            already_active = bool(first == lo and len(prev) and prev.iat[-1])
            changes = states.index[states[label] & ~states[label].shift(fill_value=False)]
            onset = int(changes[changes <= first][-1]) if first is not None else None
            # At START the active signal can be carried in from the pre-window state history.
            first_sale = eligible_sales.iloc[0] if len(eligible_sales) else None
            out.append(dict(strategy=strategy, gate_id=gate_id, action=action, slippage_bps=bps, leg=leg,
                            state=label, hours=hours, first_effective_in_window=first, latency_hours=latency,
                            carried_into_leg=already_active, effective_episode_start=onset,
                            signal_for_episode_start=onset-BAR if onset is not None else None,
                            btc_owned_at_first_effective=(data["BTC_base"][(first-START)//BAR] if first is not None else None),
                            first_actual_sell_ts=int(first_sale.ts) if first_sale is not None else None,
                            first_actual_sell_reason=first_sale.reason if first_sale is not None else None,
                            first_actual_sell_quantity=float(first_sale.quantity) if first_sale is not None else None,
                            first_ml_sell_ts=int(ml_sales.ts.iloc[0]) if len(ml_sales) else None,
                            direct_ml_sold=ml_sales.quantity.sum(),
                            captured=bool(latency is not None and latency <= 24 and hours >= 36)))
    return out


def comparison(metrics):
    keys = ["strategy", "slippage_bps", "period"]
    fields = ["net_pnl", "max_drawdown_pct", "btc_exposure_mean_quote"]
    baseline = metrics.loc[metrics.gate_id.eq("native"), keys+fields].rename(
        columns={c: "baseline_"+c for c in fields})
    result = metrics.merge(baseline, on=keys, how="left", validate="many_to_one")
    if result[["baseline_"+c for c in fields]].isna().any().any():
        raise ValueError("missing native portfolio scenario")
    result["pnl_gain"] = result.net_pnl-result.baseline_net_pnl
    result["return_gain_pct"] = 100*result.pnl_gain/result.strategy.map(base.CAPITAL)
    result["drawdown_improvement_pp"] = result.baseline_max_drawdown_pct-result.max_drawdown_pct
    result["exposure_reduction"] = result.baseline_btc_exposure_mean_quote-result.btc_exposure_mean_quote
    result["noninferior"] = (result.pnl_gain >= -TOL) & (result.drawdown_improvement_pp >= -TOL)
    return result


def joint_candidates(protocol):
    for gate_id, family, threshold, confirm in gate_configs(protocol):
        for grid_action, dca_action in itertools.product(ACTIONS, repeat=2):
            yield {"candidate_id": f"{gate_id}__grid_{grid_action}__dca_{dca_action}",
                   "gate_id": gate_id, "family": family, "threshold_id": threshold, "confirmation": confirm,
                   "grid_action": grid_action, "dca_action": dca_action, "primary": threshold in protocol["primary"]}


def pair_of_rows(indexed, candidate, bps, period):
    return [indexed.loc[(strategy, candidate["gate_id"], candidate[strategy+"_action"], bps, period)] for strategy in base.PAIRS]


def lock_development(dev_metrics, protocol):
    if set(dev_metrics.period) != {"development"} or set(dev_metrics.slippage_bps) != {2,4}:
        raise ValueError("selection may only read the development period at both costs")
    indexed = dev_metrics.set_index(["strategy","gate_id","action","slippage_bps","period"], verify_integrity=True)
    rows = []
    for c in joint_candidates(protocol):
        normal, stress = (pair_of_rows(indexed, c, bps, "development") for bps in (2,4))
        used = all(r.incremental_hours > 0 for r in normal)
        passing = used and all(r.noninferior for r in normal)
        ret = min(r.return_gain_pct for r in normal)
        dd = min(r.drawdown_improvement_pp for r in normal)
        rows.append(dict(**c, dev_used=used, dev_pass=passing, dev_min_return_gain_pct=ret,
                         dev_min_drawdown_improvement_pp=dd, dev_worst_margin=0. if passing else min(0., ret, dd),
                         dev_stress_pass=all(r.noninferior for r in stress),
                         dev_stress_min_return_gain_pct=min(r.return_gain_pct for r in stress)))
    ranking = pd.DataFrame(rows).sort_values(
        ["dev_pass","dev_worst_margin","dev_min_return_gain_pct","dev_min_drawdown_improvement_pp",
         "dev_stress_pass","dev_stress_min_return_gain_pct","candidate_id"],
        ascending=[False,False,False,False,False,False,True], kind="stable").reset_index(drop=True)
    primary = ranking[ranking.primary]
    feasible = primary[primary.dev_pass]
    return ranking, {
        "locked_candidate": str(feasible.candidate_id.iat[0]) if len(feasible) else None,
        "closest_primary_development": str(primary.candidate_id.iat[0]),
        "eligible_primary_count": int(len(feasible)), "primary_count": int(len(primary)),
        "sensitivity_count": int((~ranking.primary).sum()),
        "information_cutoff": base.local(base.JUL), "selection_period": "development",
        "protocol_sha256": PROTOCOL_SHA256,
    }


def evaluate_candidates(metrics, coverage, ranking, lock):
    indexed = metrics.set_index(["strategy","gate_id","action","slippage_bps","period"], verify_integrity=True)
    legs = coverage.set_index(["strategy","gate_id","action","slippage_bps","leg","state"], verify_integrity=True)
    result = []
    for c in ranking.to_dict("records"):
        out = dict(c)
        for bps, prefix in [(2, ""), (4, "stress_")]:
            tests = {period: all(r.noninferior for r in pair_of_rows(indexed, c, bps, period))
                     for period in ("development", *HISTORICAL, "november")}
            tests["november_exposure_lower"] = all(r.exposure_reduction > TOL
                                                    for r in pair_of_rows(indexed, c, bps, "november"))
            for state in ("combined_risk_off", "applied_v23", "incremental"):
                tests["capture_both_"+state] = all(
                    legs.loc[(s,c["gate_id"],c[s+"_action"],bps,leg,state)].captured
                    for s in base.PAIRS for leg in LEGS)
            tests["past_all"] = all(tests[p] for p in ("development",*HISTORICAL)) and bool(c["dev_used"])
            tests["all_requirements"] = (tests["past_all"] and tests["november"] and
                                         tests["november_exposure_lower"] and tests["capture_both_combined_risk_off"])
            out.update({prefix+k: bool(v) for k,v in tests.items()})
        locked = c["candidate_id"] == lock["locked_candidate"]
        out.update(locked=locked, retrospective=not locked,
                   stress_reversal=bool(out["all_requirements"] and not out["stress_all_requirements"]),
                   robust_complete=bool(out["all_requirements"] and out["stress_all_requirements"]))
        result.append(out)
    return pd.DataFrame(result)


def compute_metrics(source, destination, ids, gate_arrays, windows, include_coverage):
    metrics, legs = [], []
    for strategy, cost in itertools.product(base.PAIRS, (2,4)):
        for gid, action in [("native","none"), *itertools.product(ids,ACTIONS)]:
            path = (source / "books" / f"{strategy}_A_{cost}bps" if gid == "native" else
                    destination / "books" / f"{strategy}_{gid}_{action}_{cost}bps")
            book = base.read_book(path)
            state = gate_arrays[gid]
            metrics.extend(book_metrics(strategy,gid,action,cost,book,state,windows))
            if include_coverage:
                legs.extend(coverage_rows(strategy,gid,action,cost,book,state))
    return comparison(pd.DataFrame(metrics)), pd.DataFrame(legs)


def eth_shadow(signals):
    eth = signals.loc[signals.pair.eq("ETH-FDUSD")]
    rows = []
    for gid, score in eth.groupby("gate_id"):
        bars = bar_gates(score.assign(applied_v23=score.v23_active))
        assert not score.applied_v23.any() and score.native_risk_off.equals(score.combined_risk_off)
        for name, (lo,hi) in WINDOWS.items():
            window = bars.loc[(bars.index >= lo) & (bars.index < hi)]
            rows.append(dict(gate_id=gid, period=name, native_executed_hours=window.native_risk_off.sum()/12,
                             ml_shadow_hours=window.applied_v23.sum()/12,
                             ml_shadow_outside_native_hours=window.incremental.sum()/12))
    return pd.DataFrame(rows)


def run(predictions_path, source, warm, out, protocol_path, workers, reuse=False):
    if base.sha(protocol_path) != PROTOCOL_SHA256:
        raise ValueError("protocol changed after predeclaration")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    out.mkdir(exist_ok=True, parents=True)
    if (out/"protocol.json").resolve() != protocol_path.resolve():
        shutil.copyfile(protocol_path, out/"protocol.json")
    meta = {"protocol_sha256": PROTOCOL_SHA256, "predictions_sha256":base.sha(predictions_path),
            "warmup_sha256":base.sha(warm), "source_inputs":{
                p.name:base.sha(p) for p in sorted((source/"inputs").iterdir()) if p.is_file()},
            "scripts":{p.name:base.sha(p) for p in (Path(__file__),Path(base.__file__),Path(base.grid.__file__),
                Path(base.ROOT/"scripts/replay_v22_365d.py"),Path(base.ROOT/"scripts/v22_rolling_replay.py"))},
            "native_books":{f"{s}_A_{c}bps/{p.name}":base.sha(p) for s,c in itertools.product(base.PAIRS,(2,4))
                             for p in sorted((source/"books"/f"{s}_A_{c}bps").iterdir()) if p.is_file()}}
    manifest = out/"replay_inputs.json"
    if reuse:
        if not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8")) != meta:
            raise ValueError("cached books are not bound to the same inputs and execution code")
    elif (out/"books").exists() and any((out/"books").iterdir()):
        raise ValueError("economic books exist; reuse matching evidence or choose a new output")
    base.write_json(manifest, meta)
    predictions = read_frame(predictions_path)
    native = read_frame(source/"inputs/hourly.csv.gz")
    channel = channel_confirmation(warm, source/"inputs/BTCFDUSD_5m.csv.gz", int(predictions.signal_ts.min()))
    signals = build_signals(predictions, native, protocol, channel)
    write_frame(signals, out/"signals.csv.gz")
    write_frame(eth_shadow(signals), out/"eth_shadow.csv")
    btc = signals[signals.pair.eq("BTC-FDUSD")]
    ids = [c[0] for c in gate_configs(protocol)]
    gate_arrays = {gid:bar_gates(btc.loc[btc.gate_id.eq(gid)]) for gid in ids}
    native_state = gate_arrays[ids[0]].copy()
    native_state["incremental"] = native_state["applied_v23"] = False
    native_state["combined_risk_off"] = native_state.native_risk_off
    gate_arrays["native"] = native_state
    books = out/"books"
    books.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        staging = Path(temp)
        prepare_inputs(source/"inputs", staging, native, signals, ids)
        jobs = [(strategy,gid,action,cost,staging/gid,books)
                for strategy,gid,action,cost in itertools.product(base.PAIRS,ids,ACTIONS,(2,4))
                if not (reuse and (books/f"{strategy}_{gid}_{action}_{cost}bps"/"balances.npz").exists())]
        if jobs:
            with ProcessPoolExecutor(max_workers=min(max(1,workers),len(jobs))) as pool:
                for number, name in enumerate(pool.map(economic_book,jobs), 1):
                    print(f"{number}/{len(jobs)} {name}", flush=True)
    dev, _ = compute_metrics(source,out,ids,gate_arrays,["development"],False)
    ranking, lock = lock_development(dev, protocol)
    write_frame(ranking, out/"selection_candidates.csv")
    base.write_json(out/"selection_lock.json", lock)
    metrics, legs = compute_metrics(source,out,ids,gate_arrays,WINDOWS,True)
    decision = evaluate_candidates(metrics,legs,ranking,lock)
    write_frame(metrics,out/"metrics.csv")
    write_frame(legs,out/"coverage.csv")
    write_frame(decision,out/"candidate_assessment.csv")
    base.write_json(out/"decision.json", {
        **lock, "audited_experimental_books":len(ids)*2*2*2, "audited_native_books":4,
        "selected": json.loads(decision[decision.locked].to_json(orient="records")),
        "retrospective_only_all_requirements":decision.loc[decision.retrospective & decision.all_requirements,"candidate_id"].tolist(),
        "retrospective_only_all_both_costs":decision.loc[decision.retrospective & decision.robust_complete,"candidate_id"].tolist(),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions",type=Path,default=STUDY/"training/predictions.csv.gz")
    parser.add_argument("--source",type=Path,default=base.DEFAULT)
    parser.add_argument("--output",type=Path,default=STUDY/"economics")
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--warm",type=Path,default=WARM)
    parser.add_argument("--workers",type=int,default=min(8,os.cpu_count() or 1))
    parser.add_argument("--reuse",action="store_true",help="Resume only matching audited books")
    args=parser.parse_args()
    run(args.predictions,args.source,args.warm,args.output,args.protocol,args.workers,args.reuse)
