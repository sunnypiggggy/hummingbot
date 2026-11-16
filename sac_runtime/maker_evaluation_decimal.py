"""Frozen seed3 maker research orchestration; public data and simulated orders only."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import gzip
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd

from sac_runtime.cross_pair_evaluation import load_frozen_model, usdt_identity
from sac_runtime.data import load, now, sha
from sac_runtime.maker_research_decimal import MakerConfig, MakerResearchEngine, iso, micros
from sac_runtime.research import FdusdSACEnv

ROOT = Path(__file__).resolve().parents[1]
SEED = 3
MODEL_SHA256 = "d442fe44211b90f4fa08291da01efac4180358d77e7be25ce26c25189fb70569"
SOURCES = ("sac_runtime/maker_research.py", "sac_runtime/maker_research_decimal.py", "sac_runtime/maker_evaluation_decimal.py", "scripts/run_eth_sac_maker_decimal.py",
           "sac_runtime/research.py", "sac_runtime/data.py", "sac_runtime/cross_pair_evaluation.py", "sac_runtime/rerun_no_protection.py")
CSV_COLUMNS = {
    "hourly":["timestamp","mark_time_us","price","equity","cash","base_qty","base_value","exposure","drawdown"],
    "minute_marks":["timestamp_us","price","equity","cash","base_qty","drawdown"],
    "orders":["order_id","intent_id","side","price","qty","filled_qty","submitted_us","active_at_us","accepted_at_us",
        "cancel_requested_us","cancel_ack_us","status","quote_source_trade_id","quote_source_id","quote_timestamp_us","quote_exchange_timestamp_us"],
    "fills":["fill_id","order_id","intent_id","trade_id","timestamp_us","exchange_timestamp_us","trade_price","trade_qty","buyer_maker",
        "qty","price","fee","maker","cash_after","base_after"],
    "intents":["intent_id","day","decision_us","side","reference_price","reference_timestamp_us","reference_source","reference_source_id",
        "planned_qty","filled_qty","eligible","not_before_us","expires_us","status","closed_us","unfilled_qty"],
}
for _name,_columns in {
    "hourly":["price_ticks","equity_micro","cash_micro","base_lots"],
    "minute_marks":["price_ticks","equity_micro","cash_micro","base_lots"],
    "orders":["price_ticks","qty_lots","filled_lots","remaining_lots","eligible_print_atoms","liquidity_credit_subatoms"],
    "fills":["qty_lots","price_ticks","notional_micro","cash_micro_after","base_lots_after","source_price_ticks","source_qty_atoms","credit_before_subatoms"],
    "intents":["planned_lots","filled_lots","unfilled_lots","filled_at_expiry_lots","unfilled_at_expiry_lots","reference2_ticks","target_weight_decimal"],
}.items():
    CSV_COLUMNS[_name].extend(_columns)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(value,stream,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
        stream.write("\n")


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("utf-8")


def fingerprints(result):
    result_hash = hashlib.sha256(canonical(result)).hexdigest()
    return {"result":result_hash,**{name:hashlib.sha256(canonical(result[name])).hexdigest()
        for name in ("actions","intents","orders","fills","hourly","minute_marks","summary","config","numeric_contract")}}


def _check_prespec(spec):
    expected = {"seed":3,"model_sha256":MODEL_SHA256,"capital_fdusd":200,"initial_eth":0,
        "protective_stop":False,"risk_locked":False,"training_performed":False,"maker_fee_assumption":0,
        "additional_taker_slippage":0,"real_orders":0,"private_requests":0,"deployment_authorized":False}
    if any(spec.get(key)!=value for key,value in expected.items()):
        raise ValueError("Prespecification changed frozen policy, funds, fees or simulation-only boundary")
    if spec["main_period"] != ["2025-10-23T00:00:00Z","2026-10-23T00:00:00Z"]:
        raise ValueError("Original365-day period required")
    MakerConfig(**spec["base_execution"])
    scenarios=spec["annual_proxy_scenarios"]
    expected_ids={"primary","participation_low","participation_high","offset_1bps","offset_5bps","latency_1000ms","reprice_60s"}
    if {s["id"] for s in scenarios} != expected_ids or len(scenarios)!=7:
        raise ValueError("All seven prespecified proxy scenarios must be retained")


def _safe_child(parent, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Data files must remain within the selected source directory")
    candidate=(Path(parent).resolve()/path).resolve()
    if not candidate.is_relative_to(Path(parent).resolve()):
        raise ValueError("Data path escapes selected source")
    return candidate


def _tape_days(directory, start, end):
    directory=Path(directory).resolve()
    manifest_path=directory/"aggtrades_manifest.json"
    manifest,receipt=read(manifest_path),read(directory/"aggtrades_manifest_receipt.json")
    expected=pd.date_range(start,end,freq="D",inclusive="left").strftime("%Y-%m-%d").tolist()
    if (manifest.get("symbol")!="ETHFDUSD" or manifest.get("market")!="spot" or
            manifest.get("interpolated") is not False or manifest.get("historical_bbo") is not False or
            not receipt.get("passed") or receipt["manifest_sha256"]!=sha(manifest_path) or
            [d["date"] for d in manifest["days"]]!=expected or manifest["day_count"]!=365):
        raise ValueError("Complete checksum-verified365-day genuine spot trade tape required")
    days=[]
    for source in manifest["days"]:
        path=_safe_child(directory,source["relative_file"])
        if sha(path)!=source["sha256"]:
            raise ValueError("Daily source tape checksum differs")
        days.append({"date":source["date"],"path":str(path),"sha256":source["sha256"],"rows":source["rows"]})
    return days,{"path":str(manifest_path),"sha256":sha(manifest_path),"receipt_path":str(directory/"aggtrades_manifest_receipt.json"),
                 "receipt_sha256":sha(directory/"aggtrades_manifest_receipt.json"),"rows":manifest["rows"]}


def _book_days(directory, requested):
    directory=Path(directory).resolve()
    receipt_path=directory/"download_receipt.json"
    receipt=read(receipt_path)
    if receipt.get("private_requests")!=0 or receipt.get("economic_requests")!=0 or receipt.get("api_key_used") is not False:
        raise ValueError("Only public, unauthenticated sample files are admitted")
    files=receipt["files"]
    output=[]
    for day in requested:
        pair={kind:[f for f in files if f.get("day")==day and f.get("kind")==kind] for kind in ("quotes","trades")}
        if any(len(rows)!=1 for rows in pair.values()):
            raise ValueError("Missing or duplicate requested real-book pair: "+day)
        item={"date":day}
        for kind,rows in pair.items():
            source=rows[0]
            path=directory/Path(source["path"]).name
            if (source.get("symbol")!="ETHFDUSD" or source.get("exchange")!="binance" or
                    source.get("http_status") not in (200,206) or source.get("checksum_passed") is not True or
                    source.get("md5")!=source.get("provider_md5") or sha(path)!=source["sha256"] or
                    path.stat().st_size!=source.get("bytes") or
                    hashlib.md5(path.read_bytes()).hexdigest()!=source["provider_md5"]):
                raise ValueError("Requested sample provenance/checksum failed: "+day+" "+kind)
            item[kind]={"path":str(path),"sha256":source["sha256"],"md5":source["md5"],"rows":source["rows"],"source_url":source["url"]}
        output.append(item)
    return output,{"path":str(receipt_path),"sha256":sha(receipt_path),"requested_days":requested,
                   "all_download_requested_days":receipt.get("dates"),"all_download_files_passed":receipt.get("passed"),
                   "unselected_download_failures":receipt.get("failures",[])}


def prepare(*, usdt_study, dataset, data_directory, prespecification, output, scopes, sample_days=None):
    output=Path(output).resolve()
    dataset=Path(dataset).resolve()
    data_directory=Path(data_directory).resolve()
    prespecification=Path(prespecification).resolve()
    scopes=sorted(set(scopes))
    if not scopes or not set(scopes)<={"annual_proxy","real_book_samples"}:
        raise ValueError("Explicit supported scope required")
    for protected in (Path(usdt_study).resolve(),dataset,data_directory):
        if output==protected or output.is_relative_to(protected):
            raise ValueError("Never overwrite original model, market data or existing source")
    specification=read(prespecification)
    _check_prespec(specification)
    source=usdt_identity(usdt_study)
    if source["models"]["3"]["model_sha256"]!=MODEL_SHA256:
        raise ValueError("Only the requested original seed3 checkpoint is allowed")
    market,market_manifest=load(dataset)
    cases,source_data=[],{}
    if "annual_proxy" in scopes:
        days,source_data["aggregate_tape"]=_tape_days(data_directory,*specification["main_period"])
        for scenario in specification["annual_proxy_scenarios"]:
            config=asdict(MakerConfig(**(specification["base_execution"]|scenario["overrides"])))
            cases.append({"id":scenario["id"],"scenario_id":scenario["id"],"label":scenario["label"],"scope":"annual_proxy",
                "start":specification["main_period"][0],"end_exclusive":specification["main_period"][1],"config":config,"trade_days":days,
                "evidence_role":"Conditional annual trade-derived quote simulation, not identified actual maker fill probability"})
    if "real_book_samples" in scopes:
        requested=specification["real_book_sampling_rule"]["requested_days"]
        if sample_days:
            if not set(sample_days)<=set(requested) or len(set(sample_days))!=len(sample_days):
                raise ValueError("Sample subset must explicitly name distinct prespecified dates")
            requested=sorted(sample_days)
        days,source_data["real_book"]=_book_days(data_directory/"tardis",requested)
        for source_day in days:
            day=source_day["date"]
            config=asdict(MakerConfig(**(specification["base_execution"]|specification["real_book_sampling_rule"]["execution_overrides"])))
            cases.append({"id":"real_book_"+day,"scenario_id":"primary","label":day+" trueBBO independent200FDUSD", "scope":"real_book_samples",
                "start":day+"T00:00:00Z","end_exclusive":(pd.Timestamp(day,tz="UTC")+pd.Timedelta(days=1)).isoformat(),
                "config":config,"source_day":source_day,"evidence_role":"Independent one-day trueBBO sample, never concatenated into annual returns"})
    for case in cases:
        env=FdusdSACEnv(market,case["start"],case["end_exclusive"],costs={"fee":0.,"slippage":0.},capital=200.,protective_stop=False)
        env.reset(seed=3)
    output.mkdir(parents=True,exist_ok=True)
    if "real_book" in source_data:
        # A completed-file catalog may still grow during unrelated downloads.
        # Freeze the exact reviewed catalog here instead of binding a run to a
        # changing progress file; each admitted market file is pinned separately.
        original=source_data["real_book"]["path"]
        snapshot=output/"frozen_data_manifests/tardis_download_receipt.json"
        write(snapshot,read(original),exclusive=True)
        source_data["real_book"].update(original_path=original,original_sha256=source_data["real_book"]["sha256"],
                                        path=str(snapshot),sha256=sha(snapshot))
    source_names=set(source["deserialization_source_sha256"])|set(SOURCES)
    protocol={"schema":"seed3-ethfdusd-maker-research-decimal-v3","prepared_at":now(),"study_run_uuid":str(uuid.uuid4()),
        "numeric_correction":{"version":"integer-lot-cent-micro-fdusd-v3",
            "reason":"v2 floating wallet/order remainders and proxy tick arithmetic created numerical lot/tick artifacts",
            "v2_results_role":"Preserved diagnostic history; not valid maker execution evidence",
            "economic_units":{"cash":"integer1e-6FDUSD","price":"integer0.01FDUSD","own_quantity":"integer0.0001ETH lot",
                "source_quantity":"integer1e-8ETH atom","participation_credit":"integer1e-11ETH subatom"},
            "target_precision":"Decimal(str(original float .95*max(clip(action),0))) followed by exact rational lot floor",
            "policy_features_and_execution_parameters_changed":False,"no_epsilon_balance_or_grid_repair":True},
        "scopes":scopes,"expected_cases":len(cases),"expected_repeats":len(cases),"cases":cases,
        "seed":3,"model_sha256":MODEL_SHA256,"trained_symbol":"ETHUSDT","evaluation_symbol":"ETHFDUSD",
        "initial_capital":200.,"protective_stop":False,"training_performed":False,"live_authorization":False,
        "maker_fee_assumed_zero":True,"maker_queue_identified":False,"actual_account_commission_verified":False,
        "maker_annual_return_validated":False,"selected_after_observing_annual_return":True,"untouched_forward_test":False,
        "prespecification":{"path":str(prespecification),"sha256":sha(prespecification),"value":specification},
        "dataset":{"directory":str(dataset),"file_sha256":market_manifest["dataset_sha256"],"manifest_sha256":sha(dataset/"manifest.json")},
        "inputs":{"source_usdt":source},"data_sources":source_data,"source_sha256":{n:sha(ROOT/n) for n in sorted(source_names)}}
    output.mkdir(parents=True,exist_ok=True)
    write(output/"protocol.json",protocol,exclusive=True)
    write(output/"protocol_receipt.json",{"at":now(),"protocol_sha256":sha(output/"protocol.json")},exclusive=True)
    for name in source_names:
        destination=output/"frozen_source"/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,destination)
    return protocol


def verify_inputs(output):
    output=Path(output)
    protocol=read(output/"protocol.json")
    if read(output/"protocol_receipt.json")["protocol_sha256"]!=sha(output/"protocol.json"):
        raise ValueError("Frozen protocol changed")
    for name,expected in protocol["source_sha256"].items():
        if sha(ROOT/name)!=expected:
            raise ValueError("Frozen implementation changed: "+name)
    for item in [protocol["prespecification"],*protocol["data_sources"].values()]:
        if sha(item["path"])!=item["sha256"]:
            raise ValueError("Frozen source manifest/prespecification changed")
    dataset=Path(protocol["dataset"]["directory"])
    if sha(dataset/"dataset.pkl.gz")!=protocol["dataset"]["file_sha256"] or sha(dataset/"manifest.json")!=protocol["dataset"]["manifest_sha256"]:
        raise ValueError("Original genuine hourly market changed")
    return protocol


def array_batches(case):
    for day in case["trade_days"]:
        path=Path(day["path"])
        if sha(path)!=day["sha256"]:
            raise ValueError("Pinned daily tape changed")
        with np.load(path,allow_pickle=False) as data:
            arrays={name:data[name] for name in ("T_us","a","p","q","m")}
        if len(arrays["a"])!=day["rows"]:
            raise ValueError("Daily tape row count differs")
        yield arrays


def real_book_events(case):
    source=case["source_day"]
    frames={}
    for kind in ("quotes","trades"):
        item=source[kind]
        path=Path(item["path"])
        if sha(path)!=item["sha256"] or hashlib.md5(path.read_bytes()).hexdigest()!=item["md5"]:
            raise ValueError("Real sample checksum changed")
        frame=pd.read_csv(path,float_precision="round_trip")
        if len(frame)!=item["rows"] or not frame.exchange.eq("binance").all() or not frame.symbol.eq("ETHFDUSD").all():
            raise ValueError("Real sample market or count differs")
        for field in ("timestamp","local_timestamp"):
            if not pd.api.types.is_integer_dtype(frame[field]):
                raise ValueError("Actual microsecond integer clocks required")
        if (np.diff(frame.local_timestamp.to_numpy())<0).any() or (frame.timestamp>frame.local_timestamp).any():
            raise ValueError("Invalid received-event chronology; no timestamp repair permitted")
        if (frame.local_timestamp<micros(case["start"])).any() or (frame.local_timestamp>=micros(case["end_exclusive"])).any():
            raise ValueError("Samples must retain their actual receipt-day coverage")
        if kind=="quotes":
            values=frame[["bid_price","ask_price","bid_amount","ask_amount"]].to_numpy()
            if not np.isfinite(values).all() or (values[:,:2]<=0).any() or (values[:,2:]<0).any() or (frame.bid_price>=frame.ask_price).any():
                raise ValueError("Invalid/crossed actual quotes; no dropping or synthetic replacement")
        else:
            if not frame.side.isin(["buy","sell"]).all() or not np.isfinite(frame[["price","amount"]]).all().all() or (frame[["price","amount"]]<=0).any().any():
                raise ValueError("Unknown aggressor side or invalid actual trade")
        frames[kind]=frame
    q,t=frames["quotes"],frames["trades"]
    quote=q.to_dict("list")
    trade=t.to_dict("list")
    qi=ti=0
    while qi<len(q) or ti<len(t):
        # Deterministic tie convention: a received print precedes a quote update.
        if ti<len(t) and (qi>=len(q) or trade["local_timestamp"][ti]<=quote["local_timestamp"][qi]):
            yield {"kind":"trade","timestamp_us":int(trade["local_timestamp"][ti]),"exchange_timestamp_us":int(trade["timestamp"][ti]),
                "p":float(trade["price"][ti]),"q":float(trade["amount"][ti]),"m":trade["side"][ti]=="sell","event_id":int(trade["id"][ti])}
            ti+=1
        else:
            yield {"kind":"book","timestamp_us":int(quote["local_timestamp"][qi]),"exchange_timestamp_us":int(quote["timestamp"][qi]),
                "bid":float(quote["bid_price"][qi]),"ask":float(quote["ask_price"][qi]),"bid_qty":float(quote["bid_amount"][qi]),
                "ask_qty":float(quote["ask_amount"][qi]),"source_id":case["source_day"]["date"]+":"+str(qi)}
            qi+=1


def market_inputs(dataset,case):
    end=pd.Timestamp(case["end_exclusive"])
    cropped={"assets":dataset["assets"],**{k:v.loc[v.index<end].copy() for k,v in dataset.items() if k.startswith("hourly_")}}
    env=FdusdSACEnv(cropped,case["start"],case["end_exclusive"],costs={"fee":0.,"slippage":0.},capital=200.,protective_stop=False)
    hourly=pd.concat([cropped["hourly_"+field]["ETHFDUSD"].rename(field) for field in ("open","high","low","close","volume")],axis=1)
    return hourly,env._features


def _evaluate(model,dataset,case,*,fast=True,progress_folder=None,pass_number=None):
    hourly,features=market_inputs(dataset,case)
    engine=MakerResearchEngine(hourly=hourly,features=features,policy=model,start=case["start"],end=case["end_exclusive"],config=MakerConfig(**case["config"]))
    if case["scope"]=="annual_proxy":
        def batches():
            for index,arrays in enumerate(array_batches(case)):
                if progress_folder:
                    write(Path(progress_folder)/"progress.json",{"at":now(),"pass":pass_number,"day_index":index,
                        "day":case["trade_days"][index]["date"],"phase":"running_day","total_days":len(case["trade_days"])})
                yield arrays
                if progress_folder:
                    write(Path(progress_folder)/"progress.json",{"at":now(),"pass":pass_number,"day_index":index+1,
                        "day":case["trade_days"][index]["date"],"phase":"completed_day","total_days":len(case["trade_days"])})
        if fast:
            result=engine.run_batches(batches())
            if result["summary"]["economic_balance_cap_reductions"]:
                raise AssertionError("Single-owned-order exact capacity unexpectedly reduced a fill")
            return result
        for arrays in batches():
            engine.feed_arrays(**arrays,use_fast_path=False)
        result=engine.finish()
        if result["summary"]["economic_balance_cap_reductions"]:
            raise AssertionError("Single-owned-order exact capacity unexpectedly reduced a fill")
        return result
    if progress_folder:
        write(Path(progress_folder)/"progress.json",{"at":now(),"pass":pass_number,"phase":"real_book_replay"})
    result=engine.run(real_book_events(case))
    if result["summary"]["economic_balance_cap_reductions"]:
        raise AssertionError("Single-owned-order exact capacity unexpectedly reduced a fill")
    return result


def _save_case(folder,result,row):
    folder=Path(folder)
    if not folder.exists():
        folder.mkdir(parents=True,exist_ok=False)
    if any(p.name not in ("progress.json","first_pass_fingerprints.json","first_pass_summary.json") for p in folder.iterdir()):
        raise FileExistsError("Preserve existing case financial artifacts")
    raw=canonical(result)
    with (folder/"result.json.gz").open("xb") as handle:
        with gzip.GzipFile(filename="",mode="wb",fileobj=handle,mtime=0) as stream:
            stream.write(raw)
    for name in ("actions","intents","orders","fills"):
        write(folder/(name+".json"),result[name],exclusive=True)
    for name in ("hourly","minute_marks","orders","fills","intents"):
        frame=pd.DataFrame(result[name])
        columns=CSV_COLUMNS[name]+sorted(set(frame.columns)-set(CSV_COLUMNS[name]))
        frame.reindex(columns=columns).to_csv(folder/(name+".csv.gz"),index=False,float_format="%.17g",compression={"method":"gzip","mtime":0})
    write(folder/"summary.json",row,exclusive=True)
    write(folder/"fingerprints.json",fingerprints(result),exclusive=True)


def completed_case(folder,case,protocol):
    folder=Path(folder)
    receipt=read(folder/"case_complete.json")
    for name,expected in receipt["files_sha256"].items():
        if sha(folder/name)!=expected:
            raise ValueError("Previously completed case changed: "+case["id"])
    with gzip.open(folder/"result.json.gz","rt",encoding="utf-8") as stream:
        result=json.load(stream)
    actual=fingerprints(result)
    repeated,execution=read(folder/"repeat_audit.json"),read(folder/"execution.json")
    source=protocol["inputs"]["source_usdt"]["models"]["3"]
    if (not receipt["passed"] or receipt["case_id"]!=case["id"] or actual!=read(folder/"fingerprints.json") or
            not repeated["passed"] or actual!=repeated["fingerprints"] or actual!=repeated["repeat_fingerprints"] or
            execution["model_sha256"]!=MODEL_SHA256 or execution["parameter_sha256_after"]!=source["parameter_sha256"] or
            execution["learner_counters_before"]!=[32768,32256] or execution["learner_counters_after"]!=[32768,32256] or
            execution["original_identity_before"]!=execution["original_identity_after"] or execution["training_performed"]):
        raise ValueError("Completed case lacks verified frozen-model and full-repeat evidence")
    return read(folder/"summary.json")


def execute_case(task):
    import torch
    from scripts.single_pair_rl_models import parameter_digest
    torch.set_num_threads(1)
    output,case=Path(task["output"]),task["case"]
    protocol=read(output/"protocol.json")
    folder=output/"cases"/case["id"]
    if folder.exists():
        if task.get("resume") and (folder/"case_complete.json").exists():
            return completed_case(folder,case,protocol)
        raise FileExistsError("Preserve incomplete/unverified case; use a new execution directory: "+case["id"])
    started,timer=now(),time.perf_counter()
    model,pinned,identity=load_frozen_model("source_usdt",SEED,protocol)
    counters=[model.num_timesteps,model._n_updates]
    dataset,_=load(protocol["dataset"]["directory"])
    folder.mkdir(parents=True,exist_ok=False)
    first=_evaluate(model,dataset,case,progress_folder=folder,pass_number=1)
    first_seconds=time.perf_counter()-timer
    write(folder/"first_pass_fingerprints.json",fingerprints(first),exclusive=True)
    write(folder/"first_pass_summary.json",first["summary"],exclusive=True)
    repeated=_evaluate(model,dataset,case,progress_folder=folder,pass_number=2)
    actual,repeat_fp=fingerprints(first),fingerprints(repeated)
    if actual!=repeat_fp or first!=repeated:
        raise AssertionError("Full causal maker replay changed between independent runs")
    if (sha(Path(pinned["directory"])/"model.zip")!=MODEL_SHA256 or parameter_digest(model,"sac")!=pinned["parameter_sha256"] or
            model._single_pair_identity!=identity or [model.num_timesteps,model._n_updates]!=counters or torch.cuda.is_initialized()):
        raise AssertionError("Maker replay altered original model, identity, learner or CPU inference device")
    row=first["summary"]|{"run_id":case["id"],"case_id":case["id"],"scope":case["scope"],"scenario_id":case["scenario_id"],
        "config":case["config"],"stage_days":(pd.Timestamp(case["end_exclusive"])-pd.Timestamp(case["start"])).days,
        "label":case["label"],"seed":3,"model_sha256":MODEL_SHA256,
        "trained_symbol":"ETHUSDT","evidence_role":case["evidence_role"],"first_pass_seconds":first_seconds,"simulation_only":True,
        "selected_after_observing_annual_return":True,"untouched_forward_test":False}
    _save_case(folder,first,row)
    write(folder/"repeat_audit.json",{"passed":True,"fresh_execution":True,"passes":2,"canonical_full_result_equal":True,
        "fingerprints":actual,"repeat_fingerprints":repeat_fp},exclusive=True)
    write(folder/"execution.json",{"started_at":started,"completed_at":now(),"elapsed_seconds":time.perf_counter()-timer,
        "pid":os.getpid(),"device":"cpu","torch_threads":1,"model_sha256":MODEL_SHA256,"parameter_sha256_after":parameter_digest(model,"sac"),
        "original_identity_before":identity,"original_identity_after":model._single_pair_identity,
        "learner_counters_before":counters,"learner_counters_after":[model.num_timesteps,model._n_updates],
        "training_performed":False,"gpu_initialized":False,"new_daily_decisions":2*first["summary"]["daily_decisions"],
        "python":sys.version,"torch":torch.__version__,"stable_baselines3":importlib.metadata.version("stable-baselines3")},exclusive=True)
    write(folder/"case_complete.json",{"passed":True,"case_id":case["id"],"at":now(),
        "files_sha256":{p.name:sha(p) for p in folder.iterdir() if p.is_file()}},exclusive=True)
    return row


def run(output,workers=None,resume=False):
    output=Path(output).resolve()
    protocol=verify_inputs(output)
    if (output/"execution_complete.json").exists():
        if not resume:
            raise FileExistsError("Completed execution is immutable; --resume only verifies and returns it")
        rows=[completed_case(output/"cases"/c["id"],c,protocol) for c in protocol["cases"]]
        if rows!=read(output/"summary.json"):
            # Saved rows are intentionally sorted, while the frozen matrix need not be.
            if sorted(rows,key=lambda r:r["run_id"])!=read(output/"summary.json"):
                raise ValueError("Completed summary changed")
        return read(output/"execution_complete.json")
    cpus=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count()
    workers=min(int(workers or cpus),cpus,len(protocol["cases"]))
    if workers<1:
        raise ValueError("Positive worker count required")
    start_record={"at":now(),"pid":os.getpid(),"workers":workers,"available_cpus":cpus,"resume":bool(resume),"device":"cpu"}
    write(output/("execution_resume_"+str(time.time_ns())+".json" if (output/"execution_start.json").exists() else "execution_start.json"),start_record,exclusive=True)
    rows,failures=[],[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as pool:
        futures={pool.submit(execute_case,{"output":str(output),"case":case,"resume":resume}):case for case in protocol["cases"]}
        for future in as_completed(futures):
            case=futures[future]
            try:
                rows.append(future.result())
            except Exception as error:
                failures.append({"case_id":case["id"],"error_type":type(error).__name__,"error":str(error)})
            write(output/"execution_status.json",{"at":now(),"completed":len(rows),"total":len(futures),"failures":failures})
    if failures:
        raise RuntimeError("Maker scenarios failed; preserve failures and incomplete artifacts, never omit them")
    rows.sort(key=lambda r:r["run_id"])
    write(output/"summary.json",rows,exclusive=True)
    pd.DataFrame(rows).to_csv(output/"summary.csv",index=False,float_format="%.17g")
    verify_inputs(output)
    for case in protocol["cases"]:
        completed_case(output/"cases"/case["id"],case,protocol)
    receipt={"at":now(),"passed":True,"accounts":len(rows),"repeats":len(rows),"scopes":protocol["scopes"],
        "protocol_sha256":sha(output/"protocol.json"),"summary_sha256":sha(output/"summary.json"),
        "actual_new_daily_decisions":sum(2*r["daily_decisions"] for r in rows),"new_hourly_valuations":sum(48*r["daily_decisions"] for r in rows),
        "training_performed":False,"live_authorization":False,"private_requests":0,"real_orders":0,
        "maker_annual_return_validated":False,"untouched_forward_test":False}
    write(output/"execution_complete.json",receipt,exclusive=True)
    return receipt


def benchmark(*, usdt_study,dataset,data_directory,prespecification,day,output):
    import torch
    from scripts.single_pair_rl_models import parameter_digest
    torch.set_num_threads(1)
    output=Path(output).resolve()
    for protected in (Path(usdt_study).resolve(),Path(dataset).resolve(),Path(data_directory).resolve()):
        if output==protected or output.is_relative_to(protected):
            raise ValueError("Benchmark must preserve original models and data")
    specification=read(prespecification)
    _check_prespec(specification)
    source=usdt_identity(usdt_study)
    protocol={"inputs":{"source_usdt":source}}
    model,pinned,identity=load_frozen_model("source_usdt",3,protocol)
    if pinned["model_sha256"]!=MODEL_SHA256:
        raise ValueError("Benchmark candidate differs")
    tape=Path(data_directory).resolve()/"daily"/(day+".npz")
    with np.load(tape,allow_pickle=False) as arrays:
        rows=len(arrays["a"])
    case={"scope":"annual_proxy","start":day+"T00:00:00Z","end_exclusive":(pd.Timestamp(day,tz="UTC")+pd.Timedelta(days=1)).isoformat(),
        "config":asdict(MakerConfig(**specification["base_execution"])),"trade_days":[{"date":day,"path":str(tape),"sha256":sha(tape),"rows":rows}]}
    market,_=load(dataset)
    checks=[]
    for kind,policy in (("native_sac",model),("non_sac_execution_probe",lambda obs:.8)):
        started=time.perf_counter()
        fast=_evaluate(policy,market,case,fast=True)
        fast_seconds=time.perf_counter()-started
        started=time.perf_counter()
        reference=_evaluate(policy,market,case,fast=False)
        reference_seconds=time.perf_counter()-started
        if fast!=reference or fingerprints(fast)!=fingerprints(reference):
            raise AssertionError("Dense-day fast/reference full-result comparison failed: "+kind)
        checks.append({"kind":kind,"fast_seconds":fast_seconds,"reference_seconds":reference_seconds,
            "speedup":reference_seconds/fast_seconds,"full_result_exactly_equal":True,"fingerprints":fingerprints(fast),
            "daily_decisions":fast["summary"]["daily_decisions"],"intents":fast["summary"]["intent_count"],"fills":fast["summary"]["fills"],
            "counts_as_sac_strategy_performance":kind=="native_sac"})
    if (parameter_digest(model,"sac")!=pinned["parameter_sha256"] or model._single_pair_identity!=identity or
            [model.num_timesteps,model._n_updates]!=[32768,32256] or sha(Path(pinned["directory"])/"model.zip")!=MODEL_SHA256 or torch.cuda.is_initialized()):
        raise AssertionError("Benchmark altered original policy")
    receipt={"at":now(),"passed":True,"day":day,"rows":rows,"checks":checks,"full_result_exactly_equal":True,
        "model_sha256":MODEL_SHA256,"model_unchanged":True,"training_performed":False,"private_requests":0,"real_orders":0,
        "source_sha256":{name:sha(ROOT/name) for name in SOURCES},"tape_sha256":sha(tape),
        "limit":"A single day is a correctness/throughput benchmark, not independent strategy validation or guaranteed annual ETA"}
    write(output/"benchmark.json",receipt,exclusive=True)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usdt-study",type=Path)
    parser.add_argument("--dataset",type=Path)
    parser.add_argument("--data-directory",type=Path)
    parser.add_argument("--prespecification",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--scope",choices=("annual_proxy","real_book_samples"),action="append")
    parser.add_argument("--sample-day",action="append")
    parser.add_argument("--workers",type=int)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--run-prepared",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--benchmark-day")
    args=parser.parse_args()
    if args.benchmark_day:
        if not all((args.usdt_study,args.dataset,args.data_directory,args.prespecification)):
            parser.error("Benchmark requires model/data/prespecification paths")
        receipt=benchmark(usdt_study=args.usdt_study,dataset=args.dataset,data_directory=args.data_directory,
            prespecification=args.prespecification,day=args.benchmark_day,output=args.output)
        print(json.dumps(receipt,ensure_ascii=False))
        return
    if not args.run_prepared:
        if not all((args.usdt_study,args.dataset,args.data_directory,args.prespecification,args.scope)):
            parser.error("Preparing requires all frozen sources and explicit --scope")
        prepare(usdt_study=args.usdt_study,dataset=args.dataset,data_directory=args.data_directory,prespecification=args.prespecification,
                output=args.output,scopes=args.scope,sample_days=args.sample_day)
    if not args.prepare_only:
        print(json.dumps(run(args.output,args.workers,args.resume),ensure_ascii=False))


if __name__=="__main__":
    main()
