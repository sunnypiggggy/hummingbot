"""Second, independently trained BTC channel hypothesis, isolated from the first v23 study."""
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

import evaluate_v23_channel as prior


base = prior.base
PROTOCOL = prior.STUDY / "economics_regime/protocol.json"
PROTOCOL_SHA = "5d06616ed9a79171ce9558eefeda9e6dcb6d035d5f6ccf23df9eb5a934ecd58d"
JOINT_PROTOCOL = prior.STUDY / "economics_joint_stress/protocol.json"
JOINT_SHA = "639b545babc5e57b403689753e34485753ce9135b5ccc3c5858e275afde0bd09"
SOURCE_FAMILY = "underwater168h"


def price_recovery(warm_path, market_path, earliest):
    fields = ["timestamp", "high", "close"]
    warm = prior.read_frame(warm_path, usecols=fields)
    now = prior.read_frame(market_path, usecols=fields)
    bars = pd.concat([warm.loc[warm.timestamp < prior.START], now], ignore_index=True)
    if bars.timestamp.iat[0] > earliest-1000*3600 or not np.all(np.diff(bars.timestamp) == prior.BAR):
        raise ValueError("incomplete real 5m market or less than five EMA spans of prehistory")
    hours = bars.groupby((bars.timestamp//3600+1)*3600).agg(
        size=("close","size"), close=("close","last"), high=("high","max"))
    return recovery_from_hours(hours.loc[hours["size"].eq(12), ["close","high"]])


def recovery_from_hours(hours):
    hours = hours.copy()
    hours["ema200"] = hours.close.ewm(span=200, adjust=False, min_periods=200).mean()
    hours["above_ema200_hours24"] = hours.close.gt(hours.ema200).rolling(24, min_periods=24).sum()
    hours["previous20_high"] = hours.high.shift(1).rolling(20,min_periods=20).max()
    hours["price_recovered"] = hours.above_ema200_hours24.eq(24) & hours.close.gt(hours.previous20_high)
    return hours


def regime_state_path(data, quantile, method, eth_available, recovery):
    ts = data.signal_ts.to_numpy(dtype="int64")
    values = data[["score","q90","q975","q99","q995"]].to_numpy(float)
    if (not len(ts) or ts[0]%3600 or not np.all(np.diff(ts)==3600) or data.fold.isna().any() or
            not np.isfinite(values).all() or (values<0).any() or (values>1).any() or
            (np.diff(values[:,1:],axis=1)<0).any()):
        raise ValueError("invalid out-of-sample model scores, quantiles, folds, or hourly timeline")
    eth_available, recovery = np.asarray(eth_available), np.asarray(recovery)
    if method not in ("plain","cross_asset","joint_tail") or any(flags.dtype!=bool or len(flags)!=len(ts)
                                                    for flags in (eth_available,recovery)):
        raise ValueError("invalid or unobserved market qualification")
    active, high, previous_fold = False, 0, None
    states = np.zeros(len(ts),bool)
    for i, (score, threshold, fold) in enumerate(zip(data.score, data[quantile], data.fold)):
        if fold != previous_fold:
            high = 0
        previous_fold = fold
        if active:
            if recovery[i]:
                active = False
                high = 0
        else:
            qualifies = score > threshold and (method != "joint_tail" or eth_available[i])
            high = high+1 if qualifies else 0
            if high >= 2 and (method == "plain" or eth_available[i]):
                active = True
                high = 0
        states[i] = active
    return states


def build_signals(predictions, native, protocol, markets, tail_ranks=None):
    if set(predictions.family) != {SOURCE_FAMILY}:
        raise ValueError("wrong forecast family for independently trained regime experiment")
    expected = np.arange(prior.START-3600, prior.END, 3600)
    signed = {}
    for pair in base.PAIRS["grid"]:
        series = (native.loc[native.arm.eq("A") & native.pair.eq(pair)]
                  .set_index("signal_ts").risk_off.sort_index())
        if series.index.has_duplicates or not series.isin([True,False]).all() or not np.isin(expected,series.index).all():
            raise ValueError(f"signed v22 gate gap: {pair}")
        signed[pair] = series
    results = []
    for gid, family, threshold, method in prior.gate_configs(protocol):
        for pair in base.PAIRS["grid"]:
            if pair=="ETH-FDUSD" and method=="cross_asset":
                continue
            rows = predictions.loc[predictions.pair.eq(pair)].sort_values("signal_ts").copy()
            if rows.empty or rows.signal_ts.min()>prior.START-7*86400 or not np.isin(expected,rows.signal_ts).all():
                raise ValueError(f"insufficient pre-window model history: {pair}")
            candles = markets[pair].loc[rows.signal_ts]
            if candles[["close","high","ema200","previous20_high","above_ema200_hours24"]].isna().any().any():
                raise ValueError("hourly market recovery unavailable")
            eth = signed["ETH-FDUSD"].reindex(rows.signal_ts)
            if eth.loc[eth.index >= signed["ETH-FDUSD"].index.min()].isna().any():
                raise ValueError("missing signed ETH signal after first observed hour")
            qualification = eth.eq(True).to_numpy(bool) if method=="cross_asset" else np.ones(len(rows),bool)
            if method=="joint_tail":
                ranks = tail_ranks.loc[rows.signal_ts]
                if ranks.isna().any().any() or not ((ranks>=0)&(ranks<=1)).all().all():
                    raise ValueError("unavailable causal BTC/ETH tail ranks")
                for name in ranks:
                    rows[name] = ranks[name].to_numpy()
                qualification = ranks.ge(.975).all(axis=1).to_numpy(bool)
            if method=="joint_tail" and pair=="ETH-FDUSD":
                rows["v23_active"] = False  # ETH is a confirming input and has no experimental economic action.
            else:
                rows["v23_active"] = regime_state_path(rows,threshold,method,qualification,candles.price_recovered)
            rows["confirmation_eligible"] = qualification
            rows["source_family"], rows["family"], rows["gate_id"] = SOURCE_FAMILY, family, gid
            rows["threshold_id"], rows["confirmation"] = threshold, method
            for field in candles:
                rows[field] = candles[field].to_numpy()
            rows = rows.loc[rows.signal_ts.isin(signed[pair].index)].copy()
            rows["native_risk_off"] = signed[pair].loc[rows.signal_ts].to_numpy(bool)
            rows["applied_v23"] = rows.v23_active & (pair=="BTC-FDUSD")
            rows["combined_risk_off"] = rows.native_risk_off | rows.applied_v23
            rows["first_eligible_ts"] = rows.signal_ts+prior.BAR
            results.append(rows)
    return pd.concat(results,ignore_index=True)


def realized_inventory_effects(source, destination, gate_arrays, ids):
    """Link incremental gate hours to owned, marked inventory and independently identifiable lot-sized differences."""
    filters = json.loads((source/"inputs/filters.json").read_text(encoding="utf-8"))
    rows, episodes = [], []
    for strategy, bps in itertools.product(base.PAIRS,(2,4)):
        pair = base.PAIRS[strategy][0]
        min_quote = float(filters[pair]["minimum_notional"])
        native, _, _ = base.read_book(source/"books"/f"{strategy}_A_{bps}bps")
        for gid, action in itertools.product(ids,prior.ACTIONS):
            data, fills, _ = base.read_book(destination/"books"/f"{strategy}_{gid}_{action}_{bps}bps")
            if not np.array_equal(data["BTC_price"],native["BTC_price"]):
                raise ValueError("candidate and native BTC marks differ")
            difference = (native["BTC_base"][1:]-data["BTC_base"][1:])*data["BTC_price"][1:]
            state = gate_arrays[gid]
            incremental = state.incremental.to_numpy(bool)
            sells = fills[fills.pair.eq(pair)&fills.reason.eq("BTC_PRICE_PROTECTION")&fills.side.eq("SELL")]
            for label,(lo,hi) in prior.WINDOWS.items():
                first,stop = (lo-prior.START)//prior.BAR, (hi-prior.START)//prior.BAR
                values = difference[first:stop][incremental[first:stop]]
                rows.append(dict(strategy=strategy, gate_id=gid, action=action, slippage_bps=bps, period=label,
                                 exchange_min_notional=min_quote, incremental_hours=len(values)/12,
                                 incremental_lower_by_tradable_amount_hours=(values>=min_quote-prior.TOL).sum()/12,
                                 incremental_higher_by_tradable_amount_hours=(values<=-min_quote+prior.TOL).sum()/12,
                                 incremental_mean_btc_value_reduction=float(values.mean()) if len(values) else None))
            mask = state.applied_v23.to_numpy(bool)
            entries = np.flatnonzero(mask & ~np.r_[False,mask[:-1]])
            releases = np.flatnonzero(~mask & np.r_[False,mask[:-1]])
            for left in entries:
                after = releases[releases>left]
                right = int(after[0]) if len(after) else len(mask)
                lo,hi = prior.START+int(left)*prior.BAR,prior.START+right*prior.BAR
                actual = sells[sells.bar_open.between(lo,hi,inclusive="left")]
                qty = data["BTC_base"][left]
                opening_price = data["BTC_price"][left]
                episodes.append(dict(strategy=strategy,gate_id=gid,action=action,slippage_bps=bps,
                                     episode_first_open=lo,episode_end_open=hi,left_censored=left==0,right_censored=right==len(mask),
                                     native_at_entry=bool(state.native_risk_off.iat[left]),
                                     owned_btc_before=qty,owned_btc_previous_mark_value=qty*opening_price,
                                     native_owned_btc_before=native["BTC_base"][left],
                                     incremental_hours=incremental[left:right].sum()/12,
                                     direct_sell_ts=int(actual.ts.iat[0]) if len(actual) else None,
                                     direct_sell_btc=actual.quantity.sum(),direct_sell_fees=actual.fee.sum(),
                                     direct_sell_slippage=actual.slippage_cost.sum()))
    return pd.DataFrame(rows), pd.DataFrame(episodes)


def run(predictions_path, source, warm_folder, out, protocol_path, workers, reuse=False, joint=False):
    protocol_sha = JOINT_SHA if joint else PROTOCOL_SHA
    if base.sha(protocol_path)!=protocol_sha:
        raise ValueError("second-round economic protocol differs from frozen version")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    training_manifest = predictions_path.with_name("training_manifest.json")
    training = json.loads(training_manifest.read_text(encoding="utf-8"))
    if training["predictions_sha256"]!=base.sha(predictions_path):
        raise ValueError("independent training predictions do not match finalized manifest")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"protocol.json").resolve()!=protocol_path.resolve():
        shutil.copyfile(protocol_path,out/"protocol.json")
    warm = {p:warm_folder/f"binance_{p}_5m.csv" for p in base.PAIRS["grid"]}
    sources = (Path(__file__),Path(prior.__file__),Path(base.__file__),Path(base.grid.__file__),
               base.ROOT/"scripts/replay_v22_365d.py",base.ROOT/"scripts/v22_rolling_replay.py")
    meta = {"protocol_sha256":protocol_sha,"predictions_sha256":training["predictions_sha256"],
            "training_manifest_sha256":base.sha(training_manifest),"source_family":SOURCE_FAMILY,
            "scripts":{p.name:base.sha(p) for p in sources},"warmup":{p:base.sha(f) for p,f in warm.items()},
            "source_inputs":{p.name:base.sha(p) for p in sorted((source/"inputs").iterdir()) if p.is_file()},
            "native_books":{f"{s}_A_{c}bps/{p.name}":base.sha(p) for s,c in itertools.product(base.PAIRS,(2,4))
                            for p in sorted((source/"books"/f"{s}_A_{c}bps").iterdir()) if p.is_file()}}
    ranks = None
    if joint:
        rank_files = {p:predictions_path.parent/"features"/(p.replace("-","")+".csv.gz") for p in warm}
        meta["joint_rank_source_sha256"] = {p:base.sha(f) for p,f in rank_files.items()}
        ranks = pd.concat({p.split("-")[0].lower()+"_drawdown_rank_365d":
                               prior.read_frame(f,usecols=["signal_ts","drawdown_rank_365d"]).set_index("signal_ts").drawdown_rank_365d
                           for p,f in rank_files.items()},axis=1)
        if ranks.index.has_duplicates:
            raise ValueError("duplicate hourly tail-rank observation")
    manifest = out/"replay_inputs.json"
    books = out/"books"
    if reuse:
        if not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8"))!=meta:
            raise ValueError("cached results do not match the current regime source")
    elif books.exists() and any(books.iterdir()):
        raise ValueError("regime output exists; use verified resume or select fresh output")
    base.write_json(manifest,meta)
    books.mkdir(exist_ok=True)
    preds = prior.read_frame(predictions_path)
    native = prior.read_frame(source/"inputs/hourly.csv.gz")
    markets = {p:price_recovery(f,source/"inputs"/(p.replace("-","")+"_5m.csv.gz"),int(preds.signal_ts.min()))
               for p,f in warm.items()}
    signals = build_signals(preds,native,protocol,markets,ranks)
    prior.write_frame(signals,out/"signals.csv.gz")
    prior.write_frame(prior.eth_shadow(signals),out/"eth_shadow.csv")
    btc = signals[signals.pair.eq("BTC-FDUSD")]
    ids = [c[0] for c in prior.gate_configs(protocol)]
    gates = {gid:prior.bar_gates(btc[btc.gate_id.eq(gid)]) for gid in ids}
    baseline = gates[ids[0]].copy()
    baseline["incremental"] = baseline["applied_v23"] = False
    baseline["combined_risk_off"] = baseline.native_risk_off
    gates["native"] = baseline
    with TemporaryDirectory(dir=out) as temp:
        staging = Path(temp)
        prior.prepare_inputs(source/"inputs",staging,native,signals,ids)
        jobs = [(s,g,a,c,staging/g,books) for s,g,a,c in itertools.product(base.PAIRS,ids,prior.ACTIONS,(2,4))
                if not (reuse and (books/f"{s}_{g}_{a}_{c}bps"/"balances.npz").exists())]
        if jobs:
            with ProcessPoolExecutor(max_workers=min(max(1,workers),len(jobs))) as pool:
                for i, name in enumerate(pool.map(prior.economic_book,jobs),1):
                    print(f"{i}/{len(jobs)} {name}",flush=True)
    dev,_ = prior.compute_metrics(source,out,ids,gates,["development"],False)
    ranking,lock = prior.lock_development(dev,protocol)
    lock["protocol_sha256"] = protocol_sha
    prior.write_frame(ranking,out/"selection_candidates.csv")
    base.write_json(out/"selection_lock.json",lock)
    metrics,legs = prior.compute_metrics(source,out,ids,gates,prior.WINDOWS,True)
    results = prior.evaluate_candidates(metrics,legs,ranking,lock)
    exposure,events = realized_inventory_effects(source,out,gates,ids)
    prior.write_frame(metrics,out/"metrics.csv")
    prior.write_frame(legs,out/"coverage.csv")
    prior.write_frame(exposure,out/"exposure_deltas.csv")
    prior.write_frame(events,out/"regime_episodes.csv")
    prior.write_frame(results,out/"candidate_assessment.csv")
    base.write_json(out/"decision.json", {
        **lock,"audited_experimental_books":len(ids)*8,"audited_native_books":4,
        "selected":json.loads(results.loc[results.locked].to_json(orient="records")),
        "retrospective_only_all_requirements":results.loc[results.retrospective&results.all_requirements,"candidate_id"].tolist(),
        "retrospective_only_all_both_costs":results.loc[results.retrospective&results.robust_complete,"candidate_id"].tolist(),
    })


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions",type=Path,default=prior.STUDY/"regime_training/predictions.csv.gz")
    parser.add_argument("--source",type=Path,default=base.DEFAULT)
    parser.add_argument("--joint-stress",action="store_true",help="Separate predeclared two-asset tail qualification")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--protocol",type=Path)
    parser.add_argument("--warm-folder",type=Path,default=prior.WARM.parent)
    parser.add_argument("--workers",type=int,default=min(8,os.cpu_count() or 1))
    parser.add_argument("--reuse",action="store_true")
    args=parser.parse_args()
    proto = args.protocol or (JOINT_PROTOCOL if args.joint_stress else PROTOCOL)
    run(args.predictions,args.source,args.warm_folder,args.output or proto.parent,proto,args.workers,args.reuse,args.joint_stress)
