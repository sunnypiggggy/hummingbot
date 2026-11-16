"""Versioned uniform-precision continuation; original training sources stay frozen.

The original FP32 learner executes unchanged. Its deterministic post-training
checks and all financial inference use the declared uniform FP64 actor copy.
Original CPU32 gate failures remain immutable evidence in the parent study.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from sac_runtime import modsac_experiment as base
from sac_runtime.data import load,now,sha
from sac_runtime.modsac_inference_v2 import create_inference,validate_parity,INFERENCE_CONTRACT

REVISION_SOURCES=("sac_runtime/modsac_inference_v2.py","sac_runtime/modsac_continuation_v2.py",
    "scripts/run_eth_fdusd_modsac_v2.py")


def prepare_revision(parent,output):
    parent,output=Path(parent).resolve(),Path(output).resolve()
    protocol=base.verify(parent)
    if output==parent or not output.is_relative_to(parent):raise ValueError("Use a separate child revision directory")
    output.mkdir(parents=True,exist_ok=True)
    for name in ("protocol.json","protocol_receipt.json","study_plan.json"):
        dest=output/name
        if dest.exists():
            if dest.read_bytes()!=(parent/name).read_bytes():raise ValueError("Preserve inherited scientific protocol")
        else:shutil.copyfile(parent/name,dest)
    if not (output/"frozen_source").exists():shutil.copytree(parent/"frozen_source",output/"frozen_source")
    revision={"schema":"uniform-inference-precision-revision-v2","created_at":now(),"parent":str(parent),
        "parent_protocol_sha256":sha(parent/"protocol.json"),"inherited_protocol_same_bytes":True,
        "reason":"Four completed native FP32 checkpoints exceeded the unchanged2e-6 CPU32/GPU32 action tolerance. Preserve failures; uniformly evaluate exact-promoted FP64 actor copies, with original FP32 observations/actions and the original native GPU32 daily-reference tolerance.",
        "inference_contract":INFERENCE_CONTRACT,"training_sources_unchanged":True,"training_budget_changed":False,
        "costs_and_financial_sources_unchanged":True,"uses_validation_or_evaluation_for_numeric_choice":False,
        "old_pipeline_complete_sha256":sha(parent/"pipeline_complete.json"),
        "old_fit_status_sha256":sha(parent/"tuning_fit_status.json"),
        "sources_sha256":{n:sha(base.ROOT/n) for n in REVISION_SOURCES},
        "old_failure_files_sha256":{p.relative_to(parent).as_posix():sha(p) for p in (parent/"models/tuning").rglob("failed.json")},
        "no_per_seed_precision_selection":True,"private_requests":0,"real_orders":0}
    path=output/"inference_revision_v2.json"
    if path.exists():return verify_revision(output)
    if (parent/"tuning_summary.json").exists() or (parent/"final_fit_start.json").exists():raise ValueError("Freeze numeric revision before validation or final training")
    base.write(path,revision,exclusive=True)
    for name in REVISION_SOURCES:
        dest=output/"revision_source"/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(base.ROOT/name,dest)
    base.write(output/"inference_revision_receipt.json",{"revision_sha256":sha(path)},exclusive=True)
    return revision


def verify_revision(output):
    output=Path(output);revision=base.read(output/"inference_revision_v2.json")
    if base.read(output/"inference_revision_receipt.json")["revision_sha256"]!=sha(output/"inference_revision_v2.json"):raise ValueError("Numeric revision changed")
    if sha(output/"protocol.json")!=revision["parent_protocol_sha256"]:raise ValueError("Scientific protocol changed")
    if revision["inference_contract"]!=INFERENCE_CONTRACT:raise ValueError("Uniform inference contract changed")
    for name,digest in revision["sources_sha256"].items():
        if sha(base.ROOT/name)!=digest or sha(output/"revision_source"/name)!=digest:raise ValueError("Frozen overlay source changed: "+name)
    base.verify(output)
    return revision


@contextmanager
def post_training_inference_scope(budget):
    """Only deterministic post-training calls are adapted; exploration is native."""
    from stable_baselines3 import SAC
    from sac_runtime import modsac_model as mod
    sentinel=object();old_load_descriptor=SAC.__dict__.get("load",sentinel)
    sac_load,mod_load=SAC.load,mod.load_model
    def load_sac(*args,**kwargs):
        raw=sac_load(*args,**kwargs)
        return create_inference(raw,"sac","cpu") if str(kwargs.get("device"))=="cpu" else raw
    def load_mod(*args,**kwargs):
        raw=mod_load(*args,**kwargs)
        return create_inference(raw,"modsac","cpu") if str(kwargs.get("device","cpu"))=="cpu" else raw
    SAC.load=load_sac;mod.load_model=load_mod
    try:yield
    finally:
        if old_load_descriptor is sentinel:delattr(SAC,"load")
        else:SAC.load=old_load_descriptor
        mod.load_model=mod_load


def load_native(folder,protocol,device):
    folder=Path(folder)
    if (folder/"model.zip").exists():
        from stable_baselines3 import SAC
        return SAC.load(folder/"model.zip",device=device),"sac","model.zip"
    from sac_runtime.modsac_model import load_model
    return load_model(folder/"checkpoint.pt",vendor=protocol["vendor"]["directory"],device=device),"modsac","checkpoint.pt"


def certify(folder,output,gpu):
    os.environ["CUDA_VISIBLE_DEVICES"]=gpu
    import torch
    torch.set_num_threads(1)
    folder,output=Path(folder),Path(output);protocol=base.verify(output)
    model,algorithm,model_file=load_native(folder,protocol,"cuda:0")
    if algorithm=="modsac":
        record=base.read(folder/"mod_training_record.json");obs=np.asarray(record["parity_observations"],dtype=np.float32)
    else:
        with np.load(folder/"action_parity.npz",allow_pickle=False) as arrays:obs=arrays["observations"].copy()
    digest=base._digest(model,algorithm);before_file=sha(folder/model_file)
    receipt,arrays=validate_parity(model,algorithm,obs,gpu="cuda:0",source_model_sha256=before_file)
    if not receipt["passed"]:raise AssertionError("Uniform FP64 daily inference failed unchanged numeric limits: "+str(receipt))
    if sha(folder/model_file)!=before_file or base._digest(model,algorithm)!=digest:raise AssertionError("Source checkpoint changed")
    np.savez_compressed(folder/"action_parity_v2.npz",**arrays)
    receipt.update({"revision_sha256":sha(output/"inference_revision_v2.json"),"parameter_sha256":digest,
        "original_checkpoint_unchanged":True,"source_model_file":model_file,
        "source_dtype":"float32","precision_source_sha256":sha(base.ROOT/"sac_runtime/modsac_inference_v2.py")})
    base.write(folder/"inference_registration_v2.json",receipt,exclusive=True)
    return receipt,arrays,model


def recover_one(task):
    os.environ["CUDA_VISIBLE_DEVICES"]=task["gpu"]
    import torch
    torch.set_num_threads(1)
    output,parent=Path(task["output"]),Path(task["parent"]);revision=verify_revision(output)
    protocol=base.verify(output);candidate,seed=task["candidate"],task["seed"]
    source=base.model_directory(parent,"tuning","modsac",candidate,seed)
    dest=base.model_directory(output,"tuning","modsac",candidate,seed)
    if dest.exists():raise FileExistsError("Preserve prior registration attempt")
    shutil.copytree(source,dest)
    original_passed=(source/"complete.json").exists()
    receipt,arrays,model=certify(dest,output,task["gpu"])
    raw_record=base.read(dest/"mod_training_record.json")
    if not original_passed:
        failure=base.read(source/"failed.json")
        if failure["error"]!="CPU/GPU action parity failed":raise ValueError("Only completed parity-gate failures may be registered")
        counters=base.inference_counters(model,"modsac")
        if counters!=raw_record["counters"] or counters["environment_steps"]!=32768 or counters["critic_updates"]!=32256:raise ValueError("Incomplete learner cannot be recovered")
        identity=model.experiment_identity
        expected={"protocol_sha256":sha(output/"protocol.json"),"dataset_sha256":protocol["dataset"]["dataset_sha256"],
            "symbol":"ETHFDUSD","feature_version":"eth-fdusd-daily13-v1","seed":seed,
            "training_window":base.SPLITS["train"],"training_costs":base.COSTS["base"]}
        if identity!=expected:raise ValueError("Checkpoint does not contain the genuine experiment provenance")
        manifest={"algorithm":"modsac","candidate":candidate,"phase":"tuning","seed":seed,
            "symbol":"ETHFDUSD","trained_symbol":"ETHFDUSD","feature_version":"eth-fdusd-daily13-v1","capital":200.,
            "model_file":"checkpoint.pt","model_sha256":sha(dest/"checkpoint.pt"),"parameter_sha256":receipt["parameter_sha256"],
            "training_window":base.SPLITS["train"],"training_costs":base.COSTS["base"],"protective_stop":False,
            "protocol_sha256":sha(output/"protocol.json"),"dataset_sha256":protocol["dataset"]["dataset_sha256"],
            "training_budget":32768,"recipe":model.parameters,"experiment_identity":identity,
            "upstream_commit":protocol["vendor"]["commit"],"cpu_gpu_max_action_error":receipt["original_gpu32_daily_to_cpu64_output_max_error"],
            "new_training":True,"live_authorization":False,"registration_recovered_not_retrained":True,
            "original_cpu32_batch_gate_passed":False,"inference_precision_revision":"v2_uniform_cpu64_math_fp32_io",
            "parity_scope":"65 real training-replay daily single-observation native GPU32 to CPU64 API output; unchanged2e-6"}
        np.savez_compressed(dest/"action_parity.npz",observations=arrays["observations_float32"],
            gpu_actions=arrays["original_gpu32_daily_actions"],cpu_actions=arrays["cpu64_daily_api_actions_float32"])
        base.write(dest/"manifest.json",manifest,exclusive=True)
        training,_=load(protocol["dataset"]["directory"]);cropped=base.crop(training,base.SPLITS["train"][1])
        env=base.FdusdSACEnv(cropped,*base.SPLITS["train"],training=True,record_history=False,protective_stop=False,filters_enabled=True)
        original_tasks=base.read(parent/"tuning_fit_start.json")["tasks"]
        assigned=[t for t in original_tasks if t["algorithm"]=="modsac" and t["candidate"]==candidate and t["seed"]==seed]
        if len(assigned)!=1:raise ValueError("Original training task assignment is ambiguous")
        record={"started_at":None,"completed_at":None,"pid":None,"gpu":None,
            "registration_gpu":task["gpu"],"original_gpu_task_assignment":assigned[0]["gpu"],
            "original_task_assignment_source_sha256":sha(parent/"tuning_fit_start.json"),
            "unknown_metadata_reason":"Original worker exited at post-save CPU32 parity before writing timing/PID metadata; do not invent it.",
            "registration_at":now(),"elapsed_seconds":raw_record["elapsed_seconds"],
            "elapsed_seconds_scope":"Captured actual learner-loop time from original mod_training_record, excludes setup/postsave", 
            "counters":counters,"maximum_input_hour":str(cropped["hourly_close"].index[-1]),
            "maximum_input_hour_basis":"Independently verified original crop/source contract and embedded training interval",
            "training_episodes":raw_record["training_episodes"],"training_window_quality":env.training_window_metadata,
            "training_window_quality_reconstructed_from_same_pinned_training_data":True,
            "manifest_sha256":sha(dest/"manifest.json"),"model_sha256":sha(dest/"checkpoint.pt"),
            "python":None,"packages":base.read(parent/"dependency_source_receipt.json")["packages"],
            "package_provenance":"Unchanged parent dependency receipt, not fabricated past worker capture",
            "original_failure_file":str(source/"failed.json"),"original_failure_sha256":sha(source/"failed.json")}
        base.write(dest/"record.json",record,exclusive=True)
        base.write(dest/"complete.json",{"passed":True,"manifest_sha256":sha(dest/"manifest.json"),"record_sha256":sha(dest/"record.json"),
            "registration_only":True,"original_cpu32_batch_gate_passed":False,
            "files_sha256":{p.name:sha(p) for p in dest.iterdir() if p.is_file()}},exclusive=True)
    manifest=base.verify_model(dest,protocol)
    base.write(dest/"registration_origin.json",{"original_model_directory":str(source),"original_checkpoint_sha256":sha(source/"checkpoint.pt"),
        "copied_checkpoint_sha256":sha(dest/"checkpoint.pt"),"original_cpu32_batch_gate_passed":original_passed,
        "new_training_performed_for_registration":False,"revision_sha256":sha(output/"inference_revision_v2.json")},exclusive=True)
    return manifest|{"elapsed_seconds":base.read(dest/"record.json")["elapsed_seconds"],"counters":raw_record["counters"]}


def recover(parent,output,workers):
    verify_revision(output);output=Path(output);gpus=base.gpu_inventory()
    tasks=[dict(parent=str(parent),output=str(output),candidate=c,seed=s,gpu=gpus[i%2]["uuid"])
        for i,(c,s) in enumerate((c,s) for c in base.CANDIDATES for s in base.TUNING_SEEDS)]
    rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=min(workers,len(tasks)),mp_context=mp.get_context("spawn")) as pool:
        futures={pool.submit(recover_one,t):t for t in tasks}
        for f in as_completed(futures):
            try:rows.append(f.result())
            except Exception as exc:failures.append({"task":futures[f],"error":str(exc)})
            base.write(output/"tuning_registration_status.json",{"at":now(),"completed":len(rows),"total":15,"failures":failures})
    if failures:raise RuntimeError("Uniform registration failed; no validation is allowed")
    base.write(output/"tuning_fit_complete.json",{"at":now(),"passed":True,"models":15,"rows":rows,
        "protocol_sha256":sha(output/"protocol.json"),"new_models_trained_during_registration":0,"reused_complete_native_training":15,
        "original_cpu32_failures_preserved":4,"inference_revision_sha256":sha(output/"inference_revision_v2.json")},exclusive=True)
    return rows


def train_one_v2(task):
    verify_revision(task["output"])
    with post_training_inference_scope(task.get("steps",32768)):
        row=base.train_one(task)
    folder=base.model_directory(task["output"],task["phase"],task["algorithm"],task["candidate"],task["seed"])
    receipt,_,_=certify(folder,task["output"],task["gpu"])
    base.write(folder/"training_acceptance_v2.json",{"passed":True,"raw_training_function_sha256":sha(base.ROOT/"sac_runtime/modsac_experiment.py"),
        "native_fp32_training_unchanged":True,"native_exploration_unchanged":True,
        "postsave_gpu_reference":"Original native GPU32 batched post-save check against CPU64 copy; additional actual daily single-observation gate is mandatory. Original CPU32 compatibility is not falsely claimed.",
        "cpu_inference":"Uniform CPU64 mathematical actor copy, FP32 observation/action API",
        "inference_registration_sha256":sha(folder/"inference_registration_v2.json"),"revision_sha256":sha(Path(task["output"])/"inference_revision_v2.json")},exclusive=True)
    return row


def fit_final(output,workers):
    output=Path(output);verify_revision(output);selection=base.read(output/"selection.json");gpus=base.gpu_inventory()
    tasks=[base.model_task(output,"final",a,"baseline" if a=="sac" else selection["candidate"],s,gpus[i%2]["uuid"])
        for i,(a,s) in enumerate((a,s) for a in ("sac","modsac") for s in base.FINAL_SEEDS)]
    base.write(output/"final_fit_start.json",{"at":now(),"workers":min(workers,60),"tasks":tasks,"gpus":gpus,
        "inference_revision_sha256":sha(output/"inference_revision_v2.json")},exclusive=True)
    rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=min(workers,60),mp_context=mp.get_context("spawn")) as pool:
        futures={pool.submit(train_one_v2,t):t for t in tasks}
        for future in as_completed(futures):
            try:rows.append(future.result())
            except Exception as exc:failures.append({"task":futures[future],"error":str(exc)})
            base.write(output/"final_fit_status.json",{"at":now(),"completed":len(rows),"total":60,"failures":failures})
    if failures:raise RuntimeError("Final training/unchanged precision gate failure retained")
    base.write(output/"final_fit_complete.json",{"passed":True,"at":now(),"models":60,"rows":rows,
        "protocol_sha256":sha(output/"protocol.json"),"inference_revision_sha256":sha(output/"inference_revision_v2.json")},exclusive=True)


def evaluate_one_v2(task):
    verify_revision(task["output"])
    original=base._load_model
    def loader(folder,protocol):
        raw,manifest=original(folder,protocol)
        return create_inference(raw,manifest["algorithm"],"cpu"),manifest
    base._load_model=loader
    try:row=base.evaluate_one(task)
    finally:base._load_model=original
    directory=Path(task["output"])/"accounts"/task["id"]
    base.write(directory/"precision_execution_v2.json",{"passed":True,"uniform_inference_contract":INFERENCE_CONTRACT,
        "revision_sha256":sha(Path(task["output"])/"inference_revision_v2.json"),"summary_sha256":sha(directory/"summary.json"),
        "execution_sha256":sha(directory/"execution.json"),"source_sha256":sha(base.ROOT/"sac_runtime/modsac_continuation_v2.py")},exclusive=True)
    return row


def evaluate(output,phase,workers):
    output=Path(output);verify_revision(output);tasks=base.evaluation_tasks(output,phase)
    rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=min(workers,len(tasks)),mp_context=mp.get_context("spawn")) as pool:
        futures={pool.submit(evaluate_one_v2,t):t for t in tasks}
        for future in as_completed(futures):
            try:rows.append(future.result())
            except Exception as exc:failures.append({"task":futures[future],"error":str(exc)})
            base.write(output/(phase+"_evaluation_status.json"),{"at":now(),"completed":len(rows),"total":len(tasks),"failures":failures})
    if failures:raise RuntimeError("Precision-v2 financial execution failed")
    rows.sort(key=lambda r:r["run_id"]);base.write(output/(phase+"_summary.json"),rows,exclusive=True)
    pd.DataFrame(rows).to_csv(output/(phase+"_summary.csv"),index=False,float_format="%.17g")
    base.write(output/(phase+"_evaluation_complete.json"),{"at":now(),"passed":True,"accounts":len(rows),
        "protocol_sha256":sha(output/"protocol.json"),"summary_sha256":sha(output/(phase+"_summary.json")),
        "inference_revision_sha256":sha(output/"inference_revision_v2.json")},exclusive=True)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","recover","tuning-evaluate","select","final-fit","final-evaluate"))
    p.add_argument("--parent",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--workers",type=int,default=30)
    a=p.parse_args()
    if a.phase=="prepare":prepare_revision(a.parent,a.output)
    if a.phase=="recover":recover(a.parent,a.output,a.workers)
    if a.phase=="tuning-evaluate":evaluate(a.output,"tuning",a.workers)
    if a.phase=="select":base.select(a.output)
    if a.phase=="final-fit":fit_final(a.output,a.workers)
    if a.phase=="final-evaluate":evaluate(a.output,"final",a.workers)


if __name__=="__main__":main()
