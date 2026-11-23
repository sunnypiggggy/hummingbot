"""The single, final, post-incident geometry/underwater fusion study."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import evaluate_v23_regime as regime
from evaluate_v23_regime import prior, base


PROTOCOL = prior.STUDY/"economics_fusion/protocol.json"
FROZEN = "8e54ed5eb2942d5dec103969f67329e26841b06f667dbd54ba8de0a5ae013a2c"
GATE = "fusion_fixed_cross_asset"


def both_model_state(data):
    ts = data.signal_ts.to_numpy(np.int64)
    if not len(ts) or ts[0]%3600 or not np.all(np.diff(ts)==3600):
        raise ValueError("fusion requires aligned contiguous closed-hour scores")
    score_columns = ["geometry_score","geometry_q95","underwater_score","underwater_q975"]
    scores = data[score_columns].to_numpy(float)
    if (not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any() or
            data[["geometry_fold","underwater_fold"]].isna().any().any()):
        raise ValueError("fusion threshold or fold unavailable")
    eligible = (scores[:,0]>scores[:,1]) & (scores[:,2]>scores[:,3])
    signed = data.eth_native_at_confirmation.to_numpy()
    recovery = data.price_recovered.to_numpy()
    if signed.dtype!=bool or recovery.dtype!=bool:
        raise ValueError("fusion confirmation and recovery must be explicit booleans")
    active, consecutive, previous = False,0,None
    outcome = np.zeros(len(data),bool)
    for i,fold in enumerate(zip(data.geometry_fold,data.underwater_fold)):
        if fold!=previous:
            consecutive=0
        previous=fold
        if active:
            if recovery[i]:
                active=False
                consecutive=0
        else:
            consecutive=consecutive+1 if eligible[i] else 0
            if consecutive>=2 and signed[i]:
                active=True
                consecutive=0
        outcome[i]=active
    return eligible,outcome


def verified_scores(path,family,quantile,prefix):
    manifest_path=path.with_name("training_manifest.json")
    metadata=json.loads(manifest_path.read_text(encoding="utf-8"))
    digest=base.sha(path)
    if metadata["predictions_sha256"]!=digest:
        raise ValueError(f"unbound frozen model forecasts: {family}")
    data=prior.read_frame(path,usecols=["pair","signal_ts","family","score",quantile,"fold"])
    rows=data.loc[data.family.eq(family)].drop(columns="family")
    keys=["pair","signal_ts"]
    if rows.empty or rows.duplicated(keys).any():
        raise ValueError(f"missing or duplicate forecasts: {family}")
    renamed=rows.rename(columns={c:prefix+"_"+c for c in ["score",quantile,"fold"]})
    return renamed,{"predictions_sha256":digest,"training_manifest_sha256":base.sha(manifest_path)}


def signals_for_replay(geometry, underwater, native, market):
    joint=geometry.merge(underwater,on=["pair","signal_ts"],validate="one_to_one",how="outer",indicator=True)
    if not joint._merge.eq("both").all():
        raise ValueError("unmatched model hour in fusion experiment")
    native=native.loc[native.arm.eq("A")]
    eth=native[native.pair.eq("ETH-FDUSD")].set_index("signal_ts").risk_off.sort_index()
    result=[]
    for pair in base.PAIRS["grid"]:
        rows=joint[joint.pair.eq(pair)].sort_values("signal_ts").drop(columns="_merge").copy()
        required=np.arange(prior.START-3600,prior.END,3600)
        if rows.empty or rows.signal_ts.min()>prior.START-7*86400 or not np.isin(required,rows.signal_ts).all():
            raise ValueError("missing warm-up or executable prediction")
        signed=native.loc[native.pair.eq(pair)].set_index("signal_ts").risk_off.sort_index()
        if (signed.index.has_duplicates or not signed.isin([True,False]).all() or not np.isin(required,signed.index).all()):
            raise ValueError("native model gate incomplete")
        eth_seen=eth.reindex(rows.signal_ts)
        if eth_seen[eth_seen.index>=eth.index.min()].isna().any():
            raise ValueError("unexpected missing native ETH confirmation")
        rows["eth_native_at_confirmation"]=eth_seen.eq(True).to_numpy(bool)
        rows["price_recovered"]=market.price_recovered.loc[rows.signal_ts].to_numpy(bool)
        for field in ("close","ema200","previous20_high","above_ema200_hours24"):
            rows["btc_"+field]=market[field].loc[rows.signal_ts].to_numpy()
        rows["simultaneous_high"],state=both_model_state(rows)
        rows["applied_v23"]=state if pair=="BTC-FDUSD" else False
        rows["v23_active"]=rows.applied_v23
        rows["gate_id"],rows["family"],rows["threshold_id"],rows["confirmation"]=GATE,"fusion","fixed","cross_asset"
        rows["confirmation_eligible"]=rows.eth_native_at_confirmation
        rows["fold"]=rows.geometry_fold.astype(str)+"|"+rows.underwater_fold.astype(str)
        rows=rows[rows.signal_ts.isin(signed.index)].copy()
        rows["native_risk_off"]=signed.loc[rows.signal_ts].to_numpy(bool)
        rows["combined_risk_off"]=rows.native_risk_off|rows.applied_v23
        rows["first_eligible_ts"]=rows.signal_ts+prior.BAR
        result.append(rows)
    return pd.concat(result,ignore_index=True)


def run(gfile,ufile,source,warm,out,protocol_path,workers,reuse=False):
    if base.sha(protocol_path)!=FROZEN:
        raise ValueError("fusion gate differs from frozen single hypothesis")
    protocol=json.loads(protocol_path.read_text(encoding="utf-8"))
    if base.sha(Path(regime.__file__))!=protocol["frozen_second_engine_sha256"]:
        raise ValueError("second-round economic engine provenance mismatch")
    geom,g_proof=verified_scores(gfile,"geometry","q95","geometry")
    underwater,u_proof=verified_scores(ufile,"underwater168h","q975","underwater")
    out.mkdir(exist_ok=True,parents=True)
    if protocol_path.resolve()!=(out/"protocol.json").resolve():
        shutil.copyfile(protocol_path,out/"protocol.json")
    scripts=[Path(__file__),Path(regime.__file__),Path(prior.__file__),Path(base.__file__),Path(base.grid.__file__),
             base.ROOT/"scripts/replay_v22_365d.py",base.ROOT/"scripts/v22_rolling_replay.py"]
    meta={"protocol_sha256":FROZEN,"geometry_model":g_proof,"underwater_model":u_proof,"warmup_sha256":base.sha(warm),
          "scripts":{p.name:base.sha(p) for p in scripts},
          "source_inputs":{p.name:base.sha(p) for p in sorted((source/"inputs").iterdir()) if p.is_file()},
          "native_books":{f"{s}_A_{c}bps/{p.name}":base.sha(p) for s,c in itertools.product(base.PAIRS,(2,4))
                          for p in sorted((source/"books"/f"{s}_A_{c}bps").iterdir()) if p.is_file()}}
    manifest=out/"replay_inputs.json"
    books=out/"books"
    if reuse:
        if not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8"))!=meta:
            raise ValueError("cached fusion books do not match source")
    elif books.exists() and any(books.iterdir()):
        raise ValueError("fusion books already exist")
    base.write_json(manifest,meta)
    native=prior.read_frame(source/"inputs/hourly.csv.gz")
    market=regime.price_recovery(warm,source/"inputs/BTCFDUSD_5m.csv.gz",int(geom.signal_ts.min()))
    signals=signals_for_replay(geom,underwater,native,market)
    prior.write_frame(signals,out/"signals.csv.gz")
    gates={GATE:prior.bar_gates(signals[signals.pair.eq("BTC-FDUSD")])}
    original=gates[GATE].copy()
    original["incremental"]=original["applied_v23"]=False
    original["combined_risk_off"]=original.native_risk_off
    gates["native"]=original
    books.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        staging=Path(temp)
        prior.prepare_inputs(source/"inputs",staging,native,signals,[GATE])
        jobs=[(s,GATE,a,c,staging/GATE,books) for s,a,c in itertools.product(base.PAIRS,prior.ACTIONS,(2,4))
              if not (reuse and (books/f"{s}_{GATE}_{a}_{c}bps"/"balances.npz").exists())]
        if jobs:
            with ProcessPoolExecutor(max_workers=min(max(1,workers),len(jobs))) as pool:
                for item in pool.map(prior.economic_book,jobs):
                    print("audited",item,flush=True)
    dev,_=prior.compute_metrics(source,out,[GATE],gates,["development"],False)
    ranking,lock=prior.lock_development(dev,protocol)
    lock["protocol_sha256"]=FROZEN
    prior.write_frame(ranking,out/"selection_candidates.csv")
    base.write_json(out/"selection_lock.json",lock)
    metrics,coverage=prior.compute_metrics(source,out,[GATE],gates,prior.WINDOWS,True)
    results=prior.evaluate_candidates(metrics,coverage,ranking,lock)
    exposure,episodes=regime.realized_inventory_effects(source,out,gates,[GATE])
    for frame,name in [(metrics,"metrics"),(coverage,"coverage"),(results,"candidate_assessment"),
                       (exposure,"exposure_deltas"),(episodes,"regime_episodes")]:
        prior.write_frame(frame,out/(name+".csv"))
    base.write_json(out/"decision.json",{
        **lock,"audited_experimental_books":8,"audited_native_books":4,
        "selected":json.loads(results.loc[results.locked].to_json(orient="records")),
        "retrospective_only_all_requirements":results.loc[results.retrospective&results.all_requirements,"candidate_id"].tolist(),
        "retrospective_only_all_both_costs":results.loc[results.retrospective&results.robust_complete,"candidate_id"].tolist()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry",type=Path,default=prior.STUDY/"training/predictions.csv.gz")
    parser.add_argument("--underwater",type=Path,default=prior.STUDY/"regime_training/predictions.csv.gz")
    parser.add_argument("--source",type=Path,default=base.DEFAULT)
    parser.add_argument("--warm",type=Path,default=prior.WARM)
    parser.add_argument("--output",type=Path,default=PROTOCOL.parent)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--reuse",action="store_true")
    args=parser.parse_args()
    run(args.geometry,args.underwater,args.source,args.warm,args.output,args.protocol,args.workers,args.reuse)
