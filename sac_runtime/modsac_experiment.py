"""Frozen native ETHFDUSD SAC versus repaired ElegantRL ModSAC research.

No private endpoint, credentials, production state, or trading service is used.
Only the training slice is passed to a learner; selection consumes validation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import uuid

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import pandas as pd

from sac_runtime.data import load, now, sha
from sac_runtime.research import FdusdSACEnv, FEATURE_VERSION, FILTERS, SYMBOL
from scripts.crypto_rl_reporting import clean_json, result_fingerprints, save_result, summarize

ROOT = Path(__file__).resolve().parents[1]
STEPS = 32768
RECIPE = dict(learning_rate=.0003, gamma=.995, buffer_size=100000,
              learning_starts=512, batch_size=128, tau=.005,
              train_freq=1, gradient_steps=1, ent_coef="auto",
              policy_kwargs={"net_arch":[128,128]})
COSTS = {"base":{"fee":.001,"slippage":.0002},"stress":{"fee":.002,"slippage":.0005}}
SPLITS = {"train":["2024-02-21T00:00:00Z","2025-04-23T00:00:00Z"],
          "validation":["2025-04-23T00:00:00Z","2025-10-23T00:00:00Z"],
          "evaluation":["2025-10-23T00:00:00Z","2026-10-23T00:00:00Z"]}
SUBWINDOWS = [["2025-04-23T00:00:00Z","2025-06-23T00:00:00Z"],
              ["2025-06-23T00:00:00Z","2025-08-23T00:00:00Z"],
              ["2025-08-23T00:00:00Z","2025-10-23T00:00:00Z"]]
CANDIDATES = {"tau099":.99,"tau0995":.995,"tau0999":.999}
DEFAULT_CANDIDATE = "tau0995"
TUNING_SEEDS, FINAL_SEEDS = tuple(range(100,105)), tuple(range(30))
SOURCE_FILES = ("sac_runtime/modsac_experiment.py","sac_runtime/modsac_model.py",
    "sac_runtime/modsac_audit.py",
    "scripts/run_eth_fdusd_modsac_comparison.py","sac_runtime/data.py","sac_runtime/research.py",
    "scripts/single_pair_rl_env.py","scripts/btceth_rl_env.py","scripts/crypto_rl_portfolio_env.py",
    "scripts/crypto_rl_data.py","scripts/crypto_rl_reporting.py")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path,value,*,exclusive=False):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    encoded=json.dumps(clean_json(value),ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if exclusive:
        with path.open("x",encoding="utf-8",newline="\n") as stream:stream.write(encoded)
    else:
        temporary=path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
        temporary.write_text(encoded,encoding="utf-8"); temporary.replace(path)


def canonical(value):
    return json.dumps(clean_json(value),sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def plan():
    return {"schema":"eth-fdusd-sac-modsac-30seed-v1","symbol":SYMBOL,"capital":200.,
        "splits":deepcopy(SPLITS),"validation_subwindows":deepcopy(SUBWINDOWS),"costs":deepcopy(COSTS),
        "steps":STEPS,"episode_days":32,"sac_recipe":deepcopy(RECIPE),
        "mod_candidates":dict(CANDIDATES),"default_mod_candidate":DEFAULT_CANDIDATE,
        "tuning_seeds":list(TUNING_SEEDS),"final_seeds":list(FINAL_SEEDS),
        "feature_version":FEATURE_VERSION,"filter_assumptions":dict(FILTERS),
        "protective_stop":False,"cash_floor":.05,"max_asset_weight":.95,"rebalance_band":.025,
        "reward_drawdown_penalty":.25,"selection_uses_evaluation":False,"seed_selection":False,
        "selection":{"utility":"net_return-abs(max_drawdown)","robust_score":"median(utility)-.25*IQR(utility)",
            "candidate_order":["tau0995","tau099","tau0999"],"minimum_score_improvement":.01,
            "paired_better_seeds":3,"positive_base_seeds":3,"stress_median_return_min":0.,
            "stress_p90_drawdown_above_default_max":.02,"nonworse_subwindows":2,
            "no_eligible_alternative":"fallback to tau0995; not a profitability approval"},
        "upstream_commit":"24228304867bdc80165de435a598ef90b1893598",
        "mod_difference":{"num_q_heads":8,"target_entropy":0.,"actor":"ActorFixSAC",
            "actor_update_window":512,"purpose":"Repaired loss EMA used by native reliability gate; whole implementation comparison, not an isolated EMA causal attribution"},
        "train_native_ethfdusd_for_both":True,"no_train_validation_merge":True,
        "test_year_already_observed":True,"fresh_holdout":False,
        "training_costs":dict(COSTS["base"]),"simulation_only":True,"private_requests":0,
        "real_orders":0,"production_deployment_authorized":False,"historical_filter_reconstruction":False}


def freeze_plan(output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    path=output/"study_plan.json"
    if path.exists():
        if read(path)!=plan():raise ValueError("Preserve the frozen scientific plan")
    else:write(path,plan(),exclusive=True)
    return path


def prepare(output,dataset,vendor):
    output,dataset,vendor=map(lambda p:Path(p).resolve(),(output,dataset,vendor))
    if output==dataset or output.is_relative_to(dataset) or output==vendor or output.is_relative_to(vendor):
        raise ValueError("Research output must not overwrite data or upstream code")
    freeze_plan(output)
    _,manifest=load(dataset)
    sources={name:sha(ROOT/name) for name in SOURCE_FILES}
    vendor_files={p.relative_to(vendor).as_posix():sha(p) for p in vendor.rglob("*.py")}
    license_files={p.relative_to(vendor).as_posix():sha(p) for p in vendor.glob("*LICENSE*") if p.is_file()}
    if not vendor_files or not license_files:raise ValueError("Pinned upstream source and license required")
    spec={"prepared_at":now(),"study_uuid":str(uuid.uuid4()),"plan":plan(),"plan_sha256":sha(output/"study_plan.json"),
        "dataset":{"directory":str(dataset),"dataset_sha256":manifest["dataset_sha256"],"manifest_sha256":sha(dataset/"manifest.json")},
        "vendor":{"directory":str(vendor),"commit":plan()["upstream_commit"],"files_sha256":vendor_files,"license_sha256":license_files},
        "source_sha256":sources,"model_count_final":60,"model_count_tuning":15}
    if (output/"protocol.json").exists():
        return verify(output)
    write(output/"protocol.json",spec,exclusive=True)
    write(output/"protocol_receipt.json",{"protocol_sha256":sha(output/"protocol.json")},exclusive=True)
    for name in SOURCE_FILES:
        dest=output/"frozen_source"/name; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(ROOT/name,dest)
    return spec


def verify(output):
    output=Path(output); protocol=read(output/"protocol.json")
    if read(output/"protocol_receipt.json")["protocol_sha256"]!=sha(output/"protocol.json"):raise ValueError("Protocol changed")
    if protocol["plan"]!=plan() or protocol["plan_sha256"]!=sha(output/"study_plan.json"):raise ValueError("Frozen plan changed")
    for name,digest in protocol["source_sha256"].items():
        if sha(ROOT/name)!=digest:raise ValueError("Frozen executable source changed: "+name)
    data=Path(protocol["dataset"]["directory"])
    if sha(data/"dataset.pkl.gz")!=protocol["dataset"]["dataset_sha256"] or sha(data/"manifest.json")!=protocol["dataset"]["manifest_sha256"]:
        raise ValueError("Frozen genuine ETHFDUSD data changed")
    vendor=Path(protocol["vendor"]["directory"])
    for name,digest in (protocol["vendor"]["files_sha256"]|protocol["vendor"]["license_sha256"]).items():
        if sha(vendor/name)!=digest:raise ValueError("Pinned upstream code or license changed")
    return protocol


def crop(dataset,end):
    cutoff=pd.Timestamp(end)
    out={"assets":deepcopy(dataset["assets"])}
    out.update({k:v.loc[v.index<cutoff].copy() for k,v in dataset.items() if k.startswith("hourly_")})
    if out["hourly_close"].index[-1]>=cutoff:raise AssertionError("Future training data")
    return out


def model_directory(output,phase,algorithm,candidate,seed):
    return Path(output)/"models"/phase/algorithm/candidate/f"seed{seed}"


def _seed(seed):
    import torch
    torch.set_num_threads(1)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def _digest(model,algorithm):
    if algorithm=="modsac":
        from sac_runtime.modsac_model import parameter_digest
        return parameter_digest(model)
    digest=hashlib.sha256()
    for key,value in sorted(model.policy.state_dict().items()):
        a=value.detach().cpu().numpy(); digest.update(key.encode());digest.update(str(a.shape).encode());digest.update(a.tobytes())
    return digest.hexdigest()


def _steps(optimizer):
    return sorted({int(v["step"].item()) for v in optimizer.state.values() if "step" in v})


def inference_counters(model,algorithm):
    if algorithm=="modsac":
        from sac_runtime.modsac_model import actual_counters
        return actual_counters(model)
    return {"environment_steps":int(model.num_timesteps),"critic_updates":int(model._n_updates),
        "actor_optimizer_steps":_steps(model.actor.optimizer),"critic_optimizer_steps":_steps(model.critic.optimizer),
        "entropy_optimizer_steps":_steps(model.ent_coef_optimizer)}


def train_one(task):
    os.environ["CUDA_VISIBLE_DEVICES"]=task["gpu"]
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from sac_runtime import modsac_model as mod
    _seed(task["seed"])
    output=Path(task["output"]);protocol=verify(output)
    directory=model_directory(output,task["phase"],task["algorithm"],task["candidate"],task["seed"])
    if directory.exists():raise FileExistsError("Preserve complete or incomplete training attempts: "+str(directory))
    directory.mkdir(parents=True)
    start=time.perf_counter(); started=now(); budget=task.get("steps",STEPS)
    try:
        dataset,_=load(protocol["dataset"]["directory"])
        training=crop(dataset,SPLITS["train"][1])
        env=FdusdSACEnv(training,*SPLITS["train"],training=True,record_history=False,
                       protective_stop=False,filters_enabled=True)
        env.reset(seed=task["seed"])
        identity={"protocol_sha256":sha(output/"protocol.json"),"dataset_sha256":protocol["dataset"]["dataset_sha256"],
            "symbol":SYMBOL,"feature_version":FEATURE_VERSION,"seed":task["seed"],
            "training_window":SPLITS["train"],"training_costs":COSTS["base"]}
        if task["algorithm"]=="sac":
            class Progress(BaseCallback):
                def _on_step(self):
                    if self.num_timesteps%1024==0:
                        write(directory/"progress.json",{"at":now(),"steps":self.num_timesteps,"budget":budget,"pid":os.getpid(),"gpu":task["gpu"]})
                    return True
            model=SAC("MlpPolicy",env,seed=task["seed"],device="cuda:0",verbose=0,**deepcopy(RECIPE))
            model.sac_runtime_identity=identity
            model.learn(total_timesteps=budget,callback=Progress(),progress_bar=False)
            model_file="model.zip"; model.save(directory/model_file)
            model.save_replay_buffer(directory/"replay_buffer.pkl")
            replay=model.replay_buffer
            counters={"environment_steps":int(model.num_timesteps),"critic_updates":int(model._n_updates),
                "actor_updates":_steps(model.actor.optimizer)[0] if model._n_updates else 0,
                "entropy_updates":_steps(model.ent_coef_optimizer)[0] if model._n_updates else 0,
                "replay_size":replay.size(),"truncations":int(replay.timeouts[:replay.size()].sum()),
                "actor_optimizer_steps":_steps(model.actor.optimizer),"critic_optimizer_steps":_steps(model.critic.optimizer),
                "entropy_optimizer_steps":_steps(model.ent_coef_optimizer)}
            torch.save({"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),
                "cuda":torch.cuda.get_rng_state_all(),"env_rng":env.np_random.bit_generator.state,
                "action_space_rng":env.action_space.np_random.bit_generator.state},directory/"rng_state.pt")
            sample_ids=np.linspace(0,replay.size()-1,65,dtype=int)
            probes=replay.observations[sample_ids,0].copy()
            gpu_actions=model.predict(probes,deterministic=True)[0]
            cpu=SAC.load(directory/model_file,device="cpu")
            cpu_actions=cpu.predict(probes,deterministic=True)[0]
        else:
            parameters={k:deepcopy(v) for k,v in RECIPE.items() if k not in ("policy_kwargs","train_freq","gradient_steps","ent_coef")}
            parameters.update(net_dims=[128,128],critic_tau=CANDIDATES[task["candidate"]])
            model=mod.create_model(env,task["seed"],vendor=protocol["vendor"]["directory"],device="cuda:0",
                parameters=parameters,trace_path=directory/"update_trace.jsonl.gz")
            model.experiment_identity=identity
            mod_record=mod.train_model(model,env,steps=budget,seed=task["seed"],progress_path=directory/"progress.json")
            model_file="checkpoint.pt";mod.save_model(model,directory/model_file,include_replay=True)
            counters=mod.actual_counters(model)
            probes=np.asarray(mod_record["parity_observations"],dtype=np.float32)
            gpu_actions=model.predict(probes,deterministic=True)[0]
            cpu=mod.load_model(directory/model_file,vendor=protocol["vendor"]["directory"],device="cpu")
            cpu_actions=cpu.predict(probes,deterministic=True)[0]
            write(directory/"mod_training_record.json",mod_record,exclusive=True)
        error=float(np.max(np.abs(np.asarray(gpu_actions)-np.asarray(cpu_actions))))
        if error>2e-6 or not np.isfinite(cpu_actions).all():raise AssertionError("CPU/GPU action parity failed")
        if counters["environment_steps"]!=budget or counters["critic_updates"]!=max(0,budget-512):
            raise AssertionError("Actual learner budget differs")
        if counters["truncations"]!=budget//32 or counters["replay_size"]!=budget:raise AssertionError("Episode/replay budget differs")
        np.savez_compressed(directory/"action_parity.npz",observations=probes,gpu_actions=gpu_actions,cpu_actions=cpu_actions)
        manifest={"algorithm":task["algorithm"],"candidate":task["candidate"],"phase":task["phase"],"seed":task["seed"],
            "symbol":SYMBOL,"trained_symbol":SYMBOL,"feature_version":FEATURE_VERSION,"capital":200.,
            "model_file":model_file,"model_sha256":sha(directory/model_file),"parameter_sha256":_digest(model,task["algorithm"]),
            "training_window":SPLITS["train"],"training_costs":COSTS["base"],"protective_stop":False,
            "protocol_sha256":sha(output/"protocol.json"),"dataset_sha256":protocol["dataset"]["dataset_sha256"],
            "training_budget":budget,"recipe":RECIPE if task["algorithm"]=="sac" else parameters,
            "experiment_identity":identity,
            "upstream_commit":protocol["vendor"]["commit"] if task["algorithm"]=="modsac" else None,
            "cpu_gpu_max_action_error":error,"new_training":True,"live_authorization":False}
        write(directory/"manifest.json",manifest,exclusive=True)
        record={"started_at":started,"completed_at":now(),"elapsed_seconds":time.perf_counter()-start,
            "pid":os.getpid(),"gpu":task["gpu"],"counters":counters,"maximum_input_hour":str(training["hourly_close"].index[-1]),
            "training_episodes":env.training_episode_history,"training_window_quality":env.training_window_metadata,
            "manifest_sha256":sha(directory/"manifest.json"),"model_sha256":sha(directory/model_file),
            "python":sys.version,"packages":{name:importlib.metadata.version(name) for name in ("torch","stable-baselines3","numpy","pandas","gymnasium")}}
        write(directory/"record.json",record,exclusive=True)
        write(directory/"complete.json",{"passed":True,"manifest_sha256":sha(directory/"manifest.json"),
            "record_sha256":sha(directory/"record.json"),"files_sha256":{p.name:sha(p) for p in directory.iterdir() if p.is_file()}},exclusive=True)
        return manifest|{"elapsed_seconds":record["elapsed_seconds"],"counters":counters}
    except BaseException as exc:
        write(directory/"failed.json",{"at":now(),"type":type(exc).__name__,"error":str(exc)})
        raise


def model_task(output,phase,algorithm,candidate,seed,gpu,**kwargs):
    return dict(output=str(output),phase=phase,algorithm=algorithm,candidate=candidate,seed=seed,gpu=gpu,**kwargs)


def verify_model(directory,protocol):
    directory=Path(directory);receipt=read(directory/"complete.json")
    if not receipt["passed"]:raise ValueError("Incomplete model")
    for name,digest in receipt["files_sha256"].items():
        if sha(directory/name)!=digest:raise ValueError("Completed model changed")
    manifest=read(directory/"manifest.json")
    encoded=(json.dumps(clean_json(protocol),ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if manifest["protocol_sha256"]!=hashlib.sha256(encoded).hexdigest():raise ValueError("Foreign model protocol")
    if manifest["dataset_sha256"]!=protocol["dataset"]["dataset_sha256"]:raise ValueError("Foreign model data")
    return manifest


def gpu_inventory():
    output=subprocess.run(["nvidia-smi","--query-gpu=uuid,memory.free,utilization.gpu","--format=csv,noheader,nounits"],
        capture_output=True,text=True,check=True).stdout
    rows=[line.split(",") for line in output.strip().splitlines()]
    return [{"uuid":r[0].strip(),"free_mib":int(r[1]),"utilization":int(r[2])} for r in rows]


def fit(output,phase,workers,*,resume=False,steps=STEPS):
    protocol=verify(output);output=Path(output)
    complete_path=output/(phase+"_fit_complete.json")
    if complete_path.exists():
        if not resume:raise FileExistsError("Completed training is immutable; --resume verifies it")
        complete=read(complete_path)
        if not complete["passed"] or complete["protocol_sha256"]!=sha(output/"protocol.json"):raise ValueError("Invalid training completion")
        for row in complete["rows"]:
            verify_model(model_directory(output,row["phase"],row["algorithm"],row["candidate"],row["seed"]),protocol)
        return complete["rows"]
    if phase=="tuning":
        definitions=[("modsac",c,s) for c in CANDIDATES for s in TUNING_SEEDS]
    elif phase=="final":
        selection=read(output/"selection.json")
        if selection["uses_evaluation"] or selection["protocol_sha256"]!=sha(output/"protocol.json"):raise ValueError("Invalid selection")
        definitions=[(a,"baseline" if a=="sac" else selection["candidate"],s) for a in ("sac","modsac") for s in FINAL_SEEDS]
    elif phase=="benchmark":
        definitions=[("sac","baseline",1000),("modsac",DEFAULT_CANDIDATE,1000)]
    elif phase=="benchmark_load":
        definitions=[(a,"baseline" if a=="sac" else DEFAULT_CANDIDATE,1000+s)
            for s in range(workers//2) for a in ("sac","modsac")]
    else:raise ValueError("Unknown training phase")
    gpus=gpu_inventory();usable=[g for g in gpus if g["free_mib"]>=2500]
    if len(usable)<2:raise RuntimeError("Both research GPUs must have available memory")
    tasks=[];completed=[]
    for a,c,s in definitions:
        directory=model_directory(output,phase,a,c,s)
        if directory.exists():
            if not resume:raise FileExistsError("Use --resume to verify completed models; incomplete attempts remain preserved")
            completed.append(verify_model(directory,protocol));continue
        tasks.append(model_task(output,phase,a,c,s,usable[len(tasks)%2]["uuid"],steps=steps))
    workers=min(workers,len(tasks),len(os.sched_getaffinity(0))) if tasks else 0
    write(output/(phase+"_fit_start.json"),{"at":now(),"workers":workers,"gpus":gpus,"tasks":tasks,"resume":resume})
    failures=[]
    if tasks:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as pool:
            futures={pool.submit(train_one,t):t for t in tasks}
            for future in as_completed(futures):
                task=futures[future]
                try:completed.append(future.result())
                except Exception as exc:failures.append({"task":task,"error":str(exc)})
                write(output/(phase+"_fit_status.json"),{"at":now(),"completed":len(completed),"total":len(definitions),"failures":failures})
    if failures:raise RuntimeError("Training failure retained; cannot silently omit seed")
    write(output/(phase+"_fit_complete.json"),{"at":now(),"passed":True,"models":len(completed),"rows":completed,
        "protocol_sha256":sha(output/"protocol.json")},exclusive=True)
    return completed


def _load_model(directory,protocol):
    directory=Path(directory);manifest=verify_model(directory,protocol)
    if manifest["algorithm"]=="sac":
        from stable_baselines3 import SAC
        model=SAC.load(directory/manifest["model_file"],device="cpu")
    else:
        from sac_runtime.modsac_model import load_model
        model=load_model(directory/manifest["model_file"],vendor=protocol["vendor"]["directory"],device="cpu")
    if _digest(model,manifest["algorithm"])!=manifest["parameter_sha256"]:raise ValueError("Loaded checkpoint tensors differ")
    embedded=getattr(model,"sac_runtime_identity",None) if manifest["algorithm"]=="sac" else getattr(model,"experiment_identity",None)
    if embedded!=manifest["experiment_identity"]:raise ValueError("Renamed/foreign checkpoint identity")
    return model,manifest


def evaluate_one(task):
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    import torch
    torch.set_num_threads(1)
    output=Path(task["output"]);protocol=verify(output)
    model,manifest=_load_model(task["model_directory"],protocol)
    if manifest["training_budget"]!=STEPS:raise ValueError("Benchmark checkpoint cannot enter performance results")
    digest=_digest(model,manifest["algorithm"])
    learner_before=inference_counters(model,manifest["algorithm"])
    dataset,_=load(protocol["dataset"]["directory"])
    start,end=task["window"]
    if task["phase"]=="tuning" and pd.Timestamp(end)>pd.Timestamp(SPLITS["validation"][1]):raise ValueError("Selection used evaluation")
    def run(record_actions=False):
        env=FdusdSACEnv(dataset,start,end,costs=COSTS[task["scenario"]],protective_stop=False,filters_enabled=True)
        observation,_=env.reset(seed=manifest["seed"]);actions=[]
        while not env._done:
            action=model.predict(observation,deterministic=True)[0]
            if record_actions:
                actions.append({"date":str(env.current_date),"observation":observation.tolist(),"action":np.asarray(action).tolist(),
                    "observation_sha256":hashlib.sha256(np.asarray(observation,dtype="<f4").tobytes()).hexdigest(),
                    "target_weights":env.action_to_weights(action).tolist()})
            observation,_,_,_,_=env.step(action)
        return env.get_result(),actions
    result,actions=run(True);fingerprints=result_fingerprints(result)
    repeated,repeated_actions=run(True)
    if result_fingerprints(repeated)!=fingerprints or actions!=repeated_actions:raise AssertionError("Repeated ledger/actions changed")
    learner_after=inference_counters(model,manifest["algorithm"])
    if _digest(model,manifest["algorithm"])!=digest or learner_before!=learner_after or torch.cuda.is_initialized():raise AssertionError("Inference changed model/learner or initialized GPU")
    meta=result["metadata"]
    if meta["protective_stop"] or meta["risk_locked"] or meta["risk_events"] or meta["cash_symbol"]!="FDUSD":raise AssertionError("Wrong financial scope")
    case=output/"accounts"/task["id"]
    if case.exists():raise FileExistsError("Preserve existing financial artifacts")
    save_result(case,result)
    row,daily,monthly=summarize(result,run_id=task["id"],strategy=manifest["algorithm"],seed=manifest["seed"],
        scenario=task["scenario"],split=task["phase"]+":"+task["window_id"],start=start,end=end,capital=200.,**COSTS[task["scenario"]])
    row.update(algorithm=manifest["algorithm"],candidate=manifest["candidate"],phase=task["phase"],window_id=task["window_id"],
        symbol=SYMBOL,quote="FDUSD",protective_stop=False,model_sha256=manifest["model_sha256"],model_manifest_sha256=sha(Path(task["model_directory"])/"manifest.json"),
        skipped_orders=len(meta["skipped_orders"]),risk_locked=False,training_performed=False)
    daily.to_csv(case/"daily_equity.csv",index=False,float_format="%.17g")
    monthly.to_csv(case/"monthly_returns.csv",index=False,float_format="%.17g")
    write(case/"actions.json",actions,exclusive=True);write(case/"summary.json",row,exclusive=True)
    write(case/"repeat_audit.json",{"passed":True,"fresh_executions":2,"actions_equal":True,"fingerprints":fingerprints},exclusive=True)
    write(case/"execution.json",{"model_sha256_before":manifest["model_sha256"],"model_sha256_after":sha(Path(task["model_directory"])/manifest["model_file"]),
        "parameter_sha256_before":digest,"parameter_sha256_after":_digest(model,manifest["algorithm"]),"device":"cpu",
        "learner_counters_before":learner_before,"learner_counters_after":learner_after,
        "training_performed":False,"gpu_initialized":False,"private_requests":0,"real_orders":0},exclusive=True)
    return row


def evaluation_tasks(output,phase):
    output=Path(output)
    if phase=="tuning":
        models=[("modsac",c,s) for c in CANDIDATES for s in TUNING_SEEDS]
        windows={"validation":SPLITS["validation"],**{f"sub{i}":v for i,v in enumerate(SUBWINDOWS)}}
    else:
        selection=read(output/"selection.json")
        if selection["uses_evaluation"]:raise ValueError("Invalid selection")
        models=[(a,"baseline" if a=="sac" else selection["candidate"],s) for a in ("sac","modsac") for s in FINAL_SEEDS]
        windows={"validation":SPLITS["validation"],"evaluation":SPLITS["evaluation"]}
    return [{"output":str(output),"phase":phase,"window_id":wid,"window":window,"scenario":scenario,
        "id":f"{phase}__{scenario}__{a}__{c}__seed{s}__{wid}","model_directory":str(model_directory(output,phase,a,c,s))}
        for a,c,s in models for scenario in COSTS for wid,window in windows.items()]


def evaluate(output,phase,workers,*,resume=False):
    output=Path(output);verify(output)
    complete_path=output/(phase+"_evaluation_complete.json")
    if complete_path.exists():
        complete=read(complete_path)
        if not resume or not complete["passed"]:raise FileExistsError("Completed evaluation is immutable")
        if complete["summary_sha256"]!=sha(output/(phase+"_summary.json")) or complete["protocol_sha256"]!=sha(output/"protocol.json"):
            raise ValueError("Completed evaluation changed")
        return read(output/(phase+"_summary.json"))
    if not read(output/(phase+"_fit_complete.json"))["passed"]:raise ValueError("Training stage incomplete")
    if phase=="final" and not (output/"selection.json").exists():raise ValueError("Freeze validation selection before yearly evaluation")
    tasks=evaluation_tasks(output,phase);rows=[];pending=[];failures=[]
    for task in tasks:
        folder=output/"accounts"/task["id"]
        if folder.exists():
            if not resume or not (folder/"summary.json").exists() or not read(folder/"repeat_audit.json")["passed"]:raise FileExistsError("Preserve incomplete case")
            rows.append(read(folder/"summary.json"))
        else:pending.append(task)
    if pending:
        with ProcessPoolExecutor(max_workers=min(workers,len(pending)),mp_context=mp.get_context("spawn")) as pool:
            futures={pool.submit(evaluate_one,t):t for t in pending}
            for future in as_completed(futures):
                try:rows.append(future.result())
                except Exception as exc:failures.append({"task":futures[future],"error":str(exc)})
                write(output/(phase+"_evaluation_status.json"),{"at":now(),"completed":len(rows),"total":len(tasks),"failures":failures})
    if failures:raise RuntimeError("Financial evaluation failure; no omission allowed")
    rows.sort(key=lambda r:r["run_id"])
    write(output/(phase+"_summary.json"),rows,exclusive=True)
    pd.DataFrame(rows).to_csv(output/(phase+"_summary.csv"),index=False,float_format="%.17g")
    write(output/(phase+"_evaluation_complete.json"),{"at":now(),"passed":True,"accounts":len(rows),"protocol_sha256":sha(output/"protocol.json"),
        "summary_sha256":sha(output/(phase+"_summary.json"))},exclusive=True)
    return rows


def selection_from_rows(rows):
    frame=pd.DataFrame(rows)
    if set(frame.phase)!={"tuning"} or set(frame.seed)!=set(TUNING_SEEDS) or set(frame.candidate)!=set(CANDIDATES):raise ValueError("Selection admits tuning seeds and all candidates only")
    if set(frame.window_id)!={"validation","sub0","sub1","sub2"} or set(frame.scenario)!=set(COSTS) or len(frame)!=120:raise ValueError("Incomplete validation matrix")
    if set(frame.algorithm)!={"modsac"}:raise ValueError("Only the declared ModSAC candidates are tunable")
    keys=["candidate","seed","scenario","window_id"]
    expected={(c,s,cost,w) for c in CANDIDATES for s in TUNING_SEEDS for cost in COSTS for w in ("validation","sub0","sub1","sub2")}
    if frame.duplicated(keys).any() or set(frame[keys].itertuples(index=False,name=None))!=expected:raise ValueError("Duplicate or omitted validation account")
    windows={"validation":SPLITS["validation"],**{f"sub{i}":v for i,v in enumerate(SUBWINDOWS)}}
    for row in frame.itertuples():
        if [pd.Timestamp(row.start),pd.Timestamp(row.end_exclusive)]!=list(map(pd.Timestamp,windows[row.window_id])):
            raise ValueError("Selection window changed")
    if not np.isfinite(frame[["net_return","max_drawdown"]].to_numpy(dtype=float)).all() or (frame.max_drawdown>0).any():
        raise ValueError("Finite net returns and nonpositive drawdowns required")
    if (pd.to_datetime(frame.end_exclusive,utc=True)>pd.Timestamp(SPLITS["validation"][1])).any():raise ValueError("Yearly evaluation leaked into parameter selection")
    metrics={}
    for candidate in CANDIDATES:
        full=frame[(frame.candidate==candidate)&(frame.window_id=="validation")]
        base=full[full.scenario=="base"].sort_values("seed")
        stress=full[full.scenario=="stress"].sort_values("seed")
        if len(base)!=5 or len(stress)!=5:raise ValueError("One result per fixed seed required")
        utility=base.net_return.to_numpy()-np.abs(base.max_drawdown.to_numpy())
        metrics[candidate]={"utilities":utility.tolist(),"robust_score":float(np.median(utility)-.25*(np.quantile(utility,.75)-np.quantile(utility,.25))),
            "positive_base_seeds":int((base.net_return>0).sum()),"stress_median_return":float(stress.net_return.median()),
            "stress_p90_drawdown":float(np.quantile(np.abs(stress.max_drawdown),.9)),
            "subwindow_median_utilities":[float((g.net_return-np.abs(g.max_drawdown)).median()) for i in range(3)
                for g in [frame[(frame.candidate==candidate)&(frame.scenario=="base")&(frame.window_id==f"sub{i}")]]]}
    default=metrics[DEFAULT_CANDIDATE];gates={};eligible=[]
    for candidate,metric in metrics.items():
        gates[candidate]={"score_improvement":metric["robust_score"]>=default["robust_score"]+.01,
            "paired_better_seeds":int(np.sum(np.asarray(metric["utilities"])>np.asarray(default["utilities"])))>=3,
            "positive_base_seeds":metric["positive_base_seeds"]>=3,"stress_nonnegative":metric["stress_median_return"]>=0,
            "stress_drawdown":metric["stress_p90_drawdown"]<=default["stress_p90_drawdown"]+.02,
            "nonworse_subwindows":sum(a>=b for a,b in zip(metric["subwindow_median_utilities"],default["subwindow_median_utilities"]))>=2}
        if candidate!=DEFAULT_CANDIDATE and all(gates[candidate].values()):eligible.append(candidate)
    order=plan()["selection"]["candidate_order"]
    selected=sorted(eligible,key=lambda c:(-metrics[c]["robust_score"],order.index(c)))[0] if eligible else DEFAULT_CANDIDATE
    return {"candidate":selected,"critic_tau":CANDIDATES[selected],"fallback_to_default":not bool(eligible),
        "uses_evaluation":False,"seed_selection":False,"metrics":metrics,"gates":gates,"eligible_alternatives":eligible,
        "fallback_is_profitability_approval":False}


def select(output):
    output=Path(output);verify(output)
    audit=read(output/"independent_tuning_audit.json")
    if (not audit["passed"] or audit["protocol_sha256"]!=sha(output/"protocol.json") or
            audit["summary_sha256"]!=sha(output/"tuning_summary.json")):
        raise ValueError("Independent validation audit is mandatory before selection")
    receipt=read(output/"tuning_evaluation_complete.json")
    if not receipt["passed"] or receipt["summary_sha256"]!=sha(output/"tuning_summary.json"):raise ValueError("Validation evidence changed")
    result=selection_from_rows(read(output/"tuning_summary.json"))
    if (output/"selection.json").exists():
        old=read(output/"selection.json")
        if any(old[k]!=v for k,v in result.items()) or old["validation_summary_sha256"]!=sha(output/"tuning_summary.json"):
            raise ValueError("Frozen selection evidence changed")
        if read(output/"selection_receipt.json")["selection_sha256"]!=sha(output/"selection.json"):raise ValueError("Selection changed")
        return old
    result.update(at=now(),protocol_sha256=sha(output/"protocol.json"),validation_summary_sha256=sha(output/"tuning_summary.json"))
    write(output/"selection.json",result,exclusive=True)
    write(output/"selection_receipt.json",{"selection_sha256":sha(output/"selection.json"),"created_before_final_fit":not (output/"final_fit_start.json").exists()},exclusive=True)
    return result


def independent_audit(output,phase,workers):
    output=Path(output);protocol=verify(output)
    target=output/("independent_"+phase+"_audit.json")
    if target.exists():
        receipt=read(target)
        if (not receipt["passed"] or receipt["protocol_sha256"]!=sha(output/"protocol.json") or
                receipt["summary_sha256"]!=sha(output/(phase+"_summary.json"))):
            raise ValueError("Completed independent audit no longer matches results")
        return receipt
    hourly=Path(protocol["dataset"]["directory"])/"hourly_ethfdusd.csv.gz"
    log=output/("independent_"+phase+"_audit_"+str(time.time_ns())+".log")
    with log.open("x",encoding="utf-8") as stream:
        result=subprocess.run([sys.executable,"-m","sac_runtime.modsac_audit","--output",str(output),
            "--hourly",str(hourly),"--phase",phase,"--workers",str(workers)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError("Independent audit failed; preserve evidence and do not advance: "+str(log))
    return read(target)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze-plan","prepare","benchmark","benchmark-load","tune-fit","tune-evaluate","tune-audit","select","final-fit","final-evaluate","final-audit","all"))
    p.add_argument("--output",type=Path,required=True);p.add_argument("--dataset",type=Path);p.add_argument("--vendor",type=Path)
    p.add_argument("--workers",type=int,default=12);p.add_argument("--eval-workers",type=int,default=24);p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.phase=="freeze-plan":print(freeze_plan(a.output));return
    if a.phase in ("prepare","all"):
        if a.dataset is None or a.vendor is None:p.error("Preparing requires --dataset and --vendor")
        prepare(a.output,a.dataset,a.vendor)
    if a.phase=="prepare":return
    if a.phase=="benchmark":fit(a.output,"benchmark",min(2,a.workers),steps=1024);return
    if a.phase=="benchmark-load":fit(a.output,"benchmark_load",a.workers,steps=1024);return
    if a.phase in ("tune-fit","all"):fit(a.output,"tuning",a.workers,resume=a.resume)
    if a.phase in ("tune-evaluate","all"):evaluate(a.output,"tuning",a.eval_workers,resume=a.resume)
    if a.phase in ("tune-audit","all"):independent_audit(a.output,"tuning",a.eval_workers)
    if a.phase in ("select","all"):print(json.dumps(select(a.output)))
    if a.phase in ("final-fit","all"):fit(a.output,"final",a.workers,resume=a.resume)
    if a.phase in ("final-evaluate","all"):evaluate(a.output,"final",a.eval_workers,resume=a.resume)
    if a.phase in ("final-audit","all"):independent_audit(a.output,"final",a.eval_workers)


if __name__=="__main__":main()
