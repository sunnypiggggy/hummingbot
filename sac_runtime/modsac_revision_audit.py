"""Independent mathematical/source audit of the uniform CPU64 inference revision.

This module does not replace the frozen first auditor. Original CPU32 failures
remain failures; any accepted CPU64 scope is separately identified and bound.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import io
import json
import math
from pathlib import Path
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from sac_runtime.modsac_audit import read,sha,write_new

MATH_TOLERANCE=2e-12
API_MATH_TOLERANCE=2e-7


def gelu(value):
    # Exact GELU formula used by pinned nn.GELU(approximate='none').
    value=np.asarray(value,dtype=np.float64)
    return .5*value*(1+np.vectorize(math.erf,otypes=[np.float64])(value/math.sqrt(2)))


def linear(value,state,name):
    weight=np.asarray(state[name+'.weight'],dtype=np.float64)
    bias=np.asarray(state[name+'.bias'],dtype=np.float64)
    assert weight.ndim==2 and bias.shape==(weight.shape[0],)
    # Explicit C-loop contraction avoids depending on a local vendor BLAS DLL
    # and uses a separately implemented reduction from the Torch predictor.
    return np.einsum('...j,ij->...i',value,weight,optimize=False)+bias


def mathematical_actor(state,algorithm,observations):
    """Independent NumPy forward, with exact frozen activation/order semantics."""
    values=np.asarray(observations,dtype=np.float32).astype(np.float64)
    single=values.shape==(13,)
    if single:values=values[None,:]
    assert values.ndim==2 and values.shape[1]==13 and np.isfinite(values).all()
    if algorithm=='modsac':
        values=gelu(linear(values,state,'encoder_s.0'))
        values=linear(values,state,'encoder_s.2')
        result=np.tanh(linear(values,state,'decoder_a_avg.0'))
    elif algorithm=='sac':
        values=np.maximum(linear(values,state,'latent_pi.0'),0)
        values=np.maximum(linear(values,state,'latent_pi.2'),0)
        result=np.tanh(linear(values,state,'mu'))
    else:raise AssertionError('Only the two fixed native architectures are admitted')
    assert result.shape==(len(values),1) and np.isfinite(result).all()
    return result[0] if single else result


@lru_cache(maxsize=100)
def checkpoint_actor(path,algorithm):
    """Read reviewed source tensors, never a high-precision predictor helper."""
    import torch
    path=Path(path)
    if algorithm=='modsac':
        saved=torch.load(path,map_location='cpu',weights_only=True)
        state=saved['modules']['act']
    else:
        with zipfile.ZipFile(path) as archive:
            saved=torch.load(io.BytesIO(archive.read('policy.pth')),map_location='cpu',weights_only=True)
        state={key.removeprefix('actor.'):value for key,value in saved.items() if key.startswith('actor.')}
    return {key:value.detach().cpu().numpy() for key,value in state.items()}


def actor_digest(state,promote=False):
    import hashlib
    digest=hashlib.sha256()
    for name,raw in sorted(state.items()):
        array=np.asarray(raw)
        if promote and np.issubdtype(array.dtype,np.floating):array=array.astype(np.float64)
        digest.update((name+str(array.shape)+str(array.dtype)).encode());digest.update(array.tobytes())
    return digest.hexdigest()


def check_revision(output):
    output=Path(output);revision=read(output/'inference_revision_v2.json')
    assert read(output/'inference_revision_receipt.json')['revision_sha256']==sha(output/'inference_revision_v2.json')
    parent=Path(revision['parent'])
    assert revision['parent_protocol_sha256']==sha(parent/'protocol.json')==sha(output/'protocol.json')
    for name in ('protocol.json','protocol_receipt.json','study_plan.json'):assert (parent/name).read_bytes()==(output/name).read_bytes()
    assert revision['inherited_protocol_same_bytes'] and revision['training_sources_unchanged']
    assert not revision['training_budget_changed'] and revision['costs_and_financial_sources_unchanged']
    assert not revision['uses_validation_or_evaluation_for_numeric_choice'] and revision['no_per_seed_precision_selection']
    assert revision['private_requests']==revision['real_orders']==0
    assert sha(parent/'pipeline_complete.json')==revision['old_pipeline_complete_sha256']
    assert sha(parent/'tuning_fit_status.json')==revision['old_fit_status_sha256']
    assert len(revision['old_failure_files_sha256'])==4
    for name,digest in revision['old_failure_files_sha256'].items():assert sha(parent/name)==digest
    for name,digest in revision['sources_sha256'].items():
        assert sha(output/'revision_source'/name)==digest
        assert sha(ROOT/name)==digest
    contract=revision['inference_contract']
    assert contract['version']=='fixed-checkpoint-fp64-deterministic-inference-v2'
    assert contract['algorithms']==['sac','modsac'] and contract['uniform_for_all_algorithms_and_seeds']
    assert contract['native_gpu32_daily_action_tolerance']==2e-6 and contract['float64_cross_device_and_batch_tolerance']==2e-12
    assert contract['training_parameters_changed'] is False
    return revision


def audit_model(task):
    folder,algorithm,revision_sha,contract=task;folder=Path(folder)
    manifest=read(folder/'manifest.json');certificate=read(folder/'inference_registration_v2.json')
    checkpoint=folder/manifest['model_file'];checkpoint_sha=sha(checkpoint)
    assert certificate['passed'] and certificate['algorithm']==manifest['algorithm']==algorithm
    assert certificate['contract']==contract and certificate['revision_sha256']==revision_sha
    assert certificate['source_model_sha256']==manifest['model_sha256']==checkpoint_sha
    assert certificate['source_model_file']==manifest['model_file'] and certificate['source_dtype']=='float32'
    assert certificate['original_checkpoint_unchanged'] and certificate['source_actor_unchanged']
    assert certificate['parameter_sha256']==manifest['parameter_sha256']
    assert certificate['private_requests']==certificate['real_orders']==0
    with np.load(folder/'action_parity_v2.npz',allow_pickle=False) as arrays:data={k:arrays[k].copy() for k in arrays.files}
    obs=data['observations_float32'];assert obs.shape==(65,13) and obs.dtype==np.float32
    if algorithm=='modsac':
        original=read(folder/'mod_training_record.json')['parity_observations']
        np.testing.assert_array_equal(obs,np.asarray(original,dtype=np.float32))
    else:
        with np.load(folder/'action_parity.npz',allow_pickle=False) as old:np.testing.assert_array_equal(obs,old['observations'])
    native,cpu,gpu,cb,gb,api=(data[k] for k in ('original_gpu32_daily_actions','cpu64_daily_actions_raw','gpu64_daily_actions_raw',
        'cpu64_batch_actions_raw','gpu64_batch_actions_raw','cpu64_daily_api_actions_float32'))
    assert native.shape==cpu.shape==gpu.shape==cb.shape==gb.shape==api.shape==(65,1)
    assert native.dtype==api.dtype==np.float32 and cpu.dtype==gpu.dtype==cb.dtype==gb.dtype==np.float64
    assert all(np.isfinite(a).all() for a in (native,cpu,gpu,cb,gb,api))
    np.testing.assert_array_equal(api,cpu.astype(np.float32))
    errors={'original_gpu32_daily_to_cpu64_output_max_error':float(np.max(np.abs(native.astype(np.float64)-api.astype(np.float64)))),
        'cpu64_gpu64_raw_max_error':float(np.max(np.abs(cpu-gpu))),
        'cpu64_single_batch_raw_max_error':float(np.max(np.abs(cpu-cb))),
        'gpu64_single_batch_raw_max_error':float(np.max(np.abs(gpu-gb)))}
    for name,value in errors.items():assert value==certificate[name]
    assert errors['original_gpu32_daily_to_cpu64_output_max_error']<=2e-6
    assert max(value for name,value in errors.items() if name!='original_gpu32_daily_to_cpu64_output_max_error')<=MATH_TOLERANCE
    state=checkpoint_actor(str(checkpoint),algorithm)
    source_digest=actor_digest(state);promoted_digest=actor_digest(state,True)
    assert certificate['source_actor_sha256_before']==certificate['source_actor_sha256_after']==source_digest
    for tag in ('cpu64_certificate','gpu64_certificate'):
        c=certificate[tag]
        assert c['algorithm']==algorithm and c['contract']==contract and c['promoted_roundtrip_exact'] and c['original_actor_unchanged']
        assert c['source_actor_sha256']==source_digest and c['promoted_actor_sha256']==promoted_digest
        assert c['source_tensor_count']==len(state)
    for value in state.values():
        if np.issubdtype(value.dtype,np.floating):
            assert value.dtype==np.float32
            np.testing.assert_array_equal(value.astype(np.float64).astype(np.float32),value)
    mathematical=mathematical_actor(state,algorithm,obs)
    math_error=float(np.max(np.abs(mathematical-cpu)))
    assert math_error<=MATH_TOLERANCE,'CPU64 predictor differs from independent GELU/ReLU mathematical forward'
    assert sha(checkpoint)==checkpoint_sha
    return {'passed':True,'algorithm':algorithm,'candidate':manifest['candidate'],'seed':manifest['seed'],
        'model_sha256':checkpoint_sha,**errors,'independent_mathematical_raw_max_error':math_error,
        'registration_sha256':sha(folder/'inference_registration_v2.json'),'parity_arrays_sha256':sha(folder/'action_parity_v2.npz')}


def audit_origin(folder,parent):
    folder=Path(folder);parent=Path(parent);origin=read(folder/'registration_origin.json');manifest=read(folder/'manifest.json')
    source=Path(origin['original_model_directory'])
    assert source.is_relative_to(parent/'models/tuning')
    assert origin['new_training_performed_for_registration'] is False
    assert origin['original_checkpoint_sha256']==origin['copied_checkpoint_sha256']==sha(source/'checkpoint.pt')==sha(folder/'checkpoint.pt')
    passed=(source/'complete.json').is_file()
    assert origin['original_cpu32_batch_gate_passed']==passed
    for name in ('checkpoint.pt','mod_training_record.json','update_trace.jsonl.gz'):
        assert (source/name).read_bytes()==(folder/name).read_bytes()
    if passed:
        for name in ('manifest.json','record.json','complete.json','action_parity.npz'):
            assert (source/name).read_bytes()==(folder/name).read_bytes()
    else:
        assert (source/'failed.json').read_bytes()==(folder/'failed.json').read_bytes()
        assert not manifest['original_cpu32_batch_gate_passed'] and manifest['registration_recovered_not_retrained']
        assert manifest['inference_precision_revision']=='v2_uniform_cpu64_math_fp32_io'
        record=read(folder/'record.json')
        assert record['started_at'] is None and record['completed_at'] is None and record['pid'] is None
        assert record['original_failure_sha256']==sha(source/'failed.json')
        assert record['elapsed_seconds_scope'].startswith('Captured actual learner-loop')
    return {'candidate':manifest['candidate'],'seed':manifest['seed'],'original_cpu32_gate_passed':passed,
        'original_failure_preserved':not passed,'copied_weights_and_training_evidence_identical':True,
        'registration_origin_sha256':sha(folder/'registration_origin.json')}


def audit_case_precision(task):
    folder,model_folder,algorithm,revision_sha,contract=task;folder=Path(folder);model_folder=Path(model_folder)
    certificate=read(folder/'precision_execution_v2.json')
    assert certificate['passed'] and certificate['revision_sha256']==revision_sha and certificate['uniform_inference_contract']==contract
    assert certificate['summary_sha256']==sha(folder/'summary.json') and certificate['execution_sha256']==sha(folder/'execution.json')
    manifest=read(model_folder/'manifest.json');actions=read(folder/'actions.json')
    obs=np.asarray([row['observation'] for row in actions],dtype=np.float32)
    actual=np.asarray([row['action'] for row in actions],dtype=np.float32)
    state=checkpoint_actor(str(model_folder/manifest['model_file']),algorithm)
    expected=mathematical_actor(state,algorithm,obs).astype(np.float32)
    error=float(np.max(np.abs(expected.astype(np.float64)-actual.astype(np.float64))))
    assert error<=API_MATH_TOLERANCE,'Recorded financial actions are not the uniform CPU64 mathematical policy'
    return {'run_id':folder.name,'passed':True,'actual_observations':len(actions),
        'independent_action_api_max_error':error,'precision_execution_sha256':sha(folder/'precision_execution_v2.json')}


def audit_precision_revision(output,phase,workers=20):
    output=Path(output).resolve();revision=check_revision(output);revision_sha=sha(output/'inference_revision_v2.json')
    if phase in ('registration','tuning'):
        stage='tuning';definitions=[('modsac',c,s) for c in ('tau099','tau0995','tau0999') for s in range(100,105)]
    else:
        stage='final';selected=read(output/'selection.json')['candidate']
        definitions=[(a,'baseline' if a=='sac' else selected,s) for a in ('sac','modsac') for s in range(30)]
    fit=read(output/(stage+'_fit_complete.json'));assert fit['passed'] and fit['models']==len(definitions)
    tasks=[(str(output/'models'/stage/a/c/f'seed{s}'),a,revision_sha,revision['inference_contract']) for a,c,s in definitions]
    with ProcessPoolExecutor(max_workers=min(workers,len(tasks))) as pool:models=list(pool.map(audit_model,tasks))
    origins=[]
    if stage=='tuning':
        origins=[audit_origin(t[0],revision['parent']) for t in tasks]
        assert sum(not x['original_cpu32_gate_passed'] for x in origins)==4
    else:
        for task in tasks:
            training=read(Path(task[0])/'training_acceptance_v2.json')
            assert training['passed'] and training['revision_sha256']==revision_sha
            assert training['native_fp32_training_unchanged'] and training['native_exploration_unchanged']
            assert training['inference_registration_sha256']==sha(Path(task[0])/'inference_registration_v2.json')
    cases=[]
    if phase in ('tuning','final'):
        summaries=read(output/(stage+'_summary.json'))
        assert len(summaries)==(120 if stage=='tuning' else 240)
        cases=[(str(output/'accounts'/row['run_id']),str(output/'models'/stage/row['algorithm']/row['candidate']/f'seed{row["seed"]}'),
            row['algorithm'],revision_sha,revision['inference_contract']) for row in summaries]
        with ProcessPoolExecutor(max_workers=min(workers,len(cases))) as pool:cases=list(pool.map(audit_case_precision,cases))
    receipt={'at':datetime.now(timezone.utc).isoformat(),'passed':True,'phase':phase,'models':len(models),'cases':len(cases),
        'model_checks':models,'registration_origins':origins,'case_checks':cases,
        'original_cpu32_gate_not_relabelled':True,'uniform_precision_for_all_algorithms_and_seeds':True,
        'source_weights_unchanged':True,'training_sources_unchanged':True,
        'inference_revision_sha256':revision_sha,'protocol_sha256':sha(output/'protocol.json'),
        'fit_complete_sha256':sha(output/(stage+'_fit_complete.json')),
        'auditor_source_sha256':sha(__file__),'mathematical_raw_tolerance':MATH_TOLERANCE,
        'recorded_api_mathematical_tolerance':API_MATH_TOLERANCE,'native_gpu32_daily_action_tolerance':2e-6,
        'private_requests':0,'economic_requests':0}
    if phase in ('tuning','final'):receipt['summary_sha256']=sha(output/(stage+'_summary.json'))
    write_new(output/('independent_'+phase+'_precision_audit.json'),receipt)
    return receipt


def recorded_cpu32_failure_audit(probe):
    """Recompute the original failed tolerance checks; never relabel as passing."""
    probe=Path(probe);recorded=read(probe/'parity_failure_diagnosis.json');rows=[]
    for row in recorded:
        source=probe/('parity_diagnosis_'+row['candidate']+'.npz')
        with np.load(source,allow_pickle=False) as data:
            assert data['observations'].shape==(65,13)
            batch=float(np.max(np.abs(data['gpu_batch']-data['cpu_batch'])))
            single=float(np.max(np.abs(data['gpu_single']-data['cpu_single'])))
        assert batch==row['max_batch_cpu_gpu_difference'] and single==row['max_actual_single_cpu_gpu_difference']
        assert row['threshold_unchanged']==2e-6 and batch>2e-6 and single>2e-6
        assert row['single_path_passes'] is False and row['source_checkpoint_preserved'] is True
        rows.append({'candidate':row['candidate'],'original_batch_passed':False,'original_single_passed':False,
            'max_batch_error':batch,'max_single_error':single,'source_arrays_sha256':sha(source)})
    return {'at':datetime.now(timezone.utc).isoformat(),'passed':True,
        'scope':'Diagnostic arithmetic verified; original CPU32 acceptance is still failed',
        'rows':rows,'source_diagnosis_sha256':sha(probe/'parity_failure_diagnosis.json'),
        'auditor_source_sha256':sha(__file__),'private_requests':0,'economic_requests':0}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=('registration','tuning','final-training','final'),default='final')
    parser.add_argument('--workers',type=int,default=20)
    args=parser.parse_args()
    if args.probe:
        receipt=recorded_cpu32_failure_audit(args.probe);write_new(args.output,receipt)
    else:receipt=audit_precision_revision(args.output,args.phase,args.workers)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('model_checks','case_checks')},ensure_ascii=False))


if __name__=='__main__':main()
