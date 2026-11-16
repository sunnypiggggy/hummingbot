"""Five-group native ModSAC entropy comparison, with validation-only selection."""
from __future__ import annotations
import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime,timezone
import gzip
import hashlib
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from sac_runtime.data import sha
from sac_runtime.modsac_report import read,write
from scripts.crypto_rl_reporting import clean_json

LABELS={'sac':'原SAC','modsac0':'ModSAC · 目标熵0','modsac_p025':'ModSAC · 目标熵+0.25',
        'modsac_p05':'ModSAC · 目标熵+0.5','modsac_p1':'ModSAC · 目标熵+1'}
TARGETS={'sac':-1.,'modsac0':0.,'modsac_p025':.25,'modsac_p05':.5,'modsac_p1':1.}
SHORT={'sac':'原SAC','modsac0':'Mod0','modsac_p025':'Mod+0.25','modsac_p05':'Mod+0.5','modsac_p1':'Mod+1'}
NEW_GROUPS=('modsac_p025','modsac_p05','modsac_p1')
COSTS={'base':{'fee':.001,'slippage':.0002},'stress':{'fee':.002,'slippage':.0005}}
SPLITS={'train':['2020-01-01T00:00:00Z','2025-01-01T00:00:00Z'],'validation':['2025-01-01T00:00:00Z','2025-10-23T00:00:00Z'],'evaluation':['2025-10-23T00:00:00Z','2026-10-23T00:00:00Z']}

def distribution(frame):
    result=[]
    for (window,cost,group),rows in frame.groupby(['window_id','scenario','algorithm'],sort=True):
        if len(rows)!=30 or set(rows.seed)!=set(range(30)) or rows.seed.duplicated().any():
            raise ValueError('Thirty predeclared seeds per group/window/cost required')
        r=rows.net_return.to_numpy(float);d=np.abs(rows.max_drawdown.to_numpy(float))
        if not np.isfinite(np.r_[r,d]).all():raise ValueError('Missing performance is not zero')
        p10,q1,median,q3,p90=np.quantile(r,[.1,.25,.5,.75,.9])
        result.append(dict(key=f'{window}:{cost}:{group}',window_id=window,scenario=cost,algorithm=group,
            algorithm_label=LABELS[group],seeds=30,mean_return=float(r.mean()),median_return=float(median),
            q1_return=float(q1),q3_return=float(q3),p10_return=float(p10),p90_return=float(p90),min_return=float(r.min()),
            max_return=float(r.max()),std_return=float(r.std(ddof=1)),iqr_return=float(q3-q1),
            positive_seeds=int((r>0).sum()),negative_seeds=int((r<0).sum()),flat_seeds=int((r==0).sum()),
            median_drawdown=float(np.median(d)),p90_drawdown=float(np.quantile(d,.9)),worst_drawdown=float(d.max()),
            zero_trade_seeds=int(rows.fills.eq(0).sum()),median_average_exposure=float(rows.average_exposure.median()),
            median_fees=float(rows.fees.median())))
    return result

def matched_rows(frame):
    result=[]
    for (window,cost),rows in frame.groupby(['window_id','scenario']):
        indexed={a:rows[rows.algorithm.eq(a)].set_index('seed') for a in LABELS}
        if any(set(v.index)!=set(range(30)) or len(v)!=30 for v in indexed.values()):raise ValueError('All fixed paired seeds required')
        for seed in range(30):
            row=dict(key=f'{window}:{cost}:{seed}',window_id=window,scenario=cost,seed=seed)
            for a,v in indexed.items():row.update({a+'_return':float(v.loc[seed].net_return),a+'_drawdown':abs(float(v.loc[seed].max_drawdown))})
            for group in NEW_GROUPS:
                row[group+'_return_difference']=row[group+'_return']-row['modsac0_return']
            result.append(row)
    return result


def reviewed_snapshot(root):
    root=Path(root).resolve()
    protocol=read(root/'protocol.json');plan=protocol['plan']
    audit=read(root/'independent_final_audit.json')
    training=read(root/'independent_training_audit.json')
    preflight=read(root/'independent_preflight_audit.json')
    fit=read(root/'fit_complete.json');complete=read(root/'evaluation_complete.json')
    selection=read(root/'validation_selection.json')
    selection_audit=read(root/'independent_selection_audit.json')
    validation_audit=read(root/'independent_validation_audit.json')
    protocol_sha=sha(root/'protocol.json');summary_sha=sha(root/'summary.json')
    expected_parameters=dict(learning_rate=.0003,gamma=.995,net_dims=[128,128],batch_size=128,
        buffer_size=100000,learning_starts=512,tau=.005,critic_tau=.995)
    if (plan['seeds']!=list(range(30)) or plan['steps']!=32768 or plan['shared_parameters']!=expected_parameters or
        plan['only_changed_learning_parameter']!={'target_entropy':{'from':0.,'to':[.25,.5,1.]}} or
        plan['capital']!=10000 or plan['symbol']!='ETHUSDT' or plan['filters_enabled'] or plan['protective_stop'] or
        plan['costs']!=COSTS or plan['cpu_affinity_count']!=77 or plan['cpu_pool_limit']!=77 or
        plan['threads_per_worker']!=1 or not plan['parameter_search'] or plan['seed_selection'] or not plan['no_train_validation_merge'] or
        plan['target_gate_threshold']!=1.9e-6 or plan['independent_math_threshold']!=2e-12):
        raise ValueError('Only the requested numeric entropy change and77CPU research scope are admitted')
    for window,bounds in SPLITS.items():
        if [pd.Timestamp(x) for x in plan[window]]!=[pd.Timestamp(x) for x in bounds]:raise ValueError('Frozen study dates changed')
    if not all(x['passed'] for x in (audit,training,preflight,fit,complete,selection,selection_audit,validation_audit)):
        raise ValueError('Full actual model, financial and independent gates required')
    if any(x['protocol_sha256']!=protocol_sha for x in (audit,training,preflight,complete)):
        raise ValueError('Actual independent evidence must bind this exact protocol')
    auditor_sha=protocol['source_sha256']['sac_runtime/modsac_entropy_positive_audit.py']
    if any(x['auditor_source_sha256']!=auditor_sha for x in (audit,training,preflight)):
        raise ValueError('The actual auditor must match the predeclared frozen source')
    if (any(x['protocol_sha256']!=protocol_sha or x['auditor_source_sha256']!=auditor_sha for x in (selection_audit,validation_audit)) or
        selection_audit['selection_sha256']!=sha(root/'validation_selection.json') or
        validation_audit['summary_sha256']!=sha(root/'validation_summary.json')):
        raise ValueError('The selection and validation audits must bind their actual source and exact inputs')
    if (audit['models']!=150 or audit['cases']!=600 or audit['new_trained_models']!=90 or
        audit['reused_models']!=60 or audit['numeric_passed_models']!=150 or
        not audit['original_mod0_seed29_raw_failure_preserved']):
        raise ValueError('All requested models, accounts and historical raw failure evidence required')
    if (audit['selection_sha256']!=sha(root/'validation_selection.json') or
        audit['selection_audit_sha256']!=sha(root/'independent_selection_audit.json') or
        not audit['annual_evaluation_started_after_independent_selection']):
        raise ValueError('The annual results must follow the exact independently audited validation decision')
    if audit['summary_sha256']!=summary_sha or complete['summary_sha256']!=summary_sha:
        raise ValueError('Reviewed final metrics changed')
    # The independent auditor verifies every native learning parameter, actual
    # target, input date and worker resource record; no new tuning is allowed.
    frame=pd.DataFrame(read(root/'summary.json'))
    if 'group' in frame:frame['algorithm']=frame['group']
    expected={(a,s,w,c) for a in LABELS for s in range(30) for w in ('validation','evaluation') for c in COSTS}
    if (len(frame)!=600 or frame.run_id.duplicated().any() or
        set(zip(frame.algorithm,frame.seed,frame.window_id,frame.scenario))!=expected):
        raise ValueError('All150 fixed models and600 unique accounts are required')
    validation=pd.DataFrame(read(root/'validation_summary.json'))
    if 'group' in validation:validation['algorithm']=validation['group']
    expected_validation={(g,s,'validation',c) for g in LABELS for s in range(30) for c in COSTS}
    if len(validation)!=300 or set(zip(validation.algorithm,validation.seed,validation.window_id,validation.scenario))!=expected_validation:
        raise ValueError('The isolated selection input must contain exactly300 validation accounts')
    if (selection['protocol_sha256']!=protocol_sha or selection['seed_selection'] or selection['annual_values_read'] or
        selection['annual_new_accounts_present']!=0 or not selection['all_candidates_remain_reported'] or
        selection['rule']!=plan['selection_rule'] or selection['validation_summary_sha256']!=sha(root/'validation_summary.json') or
        selection['validation_audit_sha256']!=sha(root/'independent_validation_audit.json') or
        read(root/'validation_selection_receipt.json')['sha256']!=sha(root/'validation_selection.json')):
        raise ValueError('The pre-annual validation-only selection identity changed')
    allowed_inputs=('protocol.json','study_plan.json','validation_summary.json','independent_validation_audit.json')
    if selection['allowed_input_hashes']!={name:sha(root/name) for name in allowed_inputs}:
        raise ValueError('Only the four predeclared validation-selection inputs are admitted')
    candidate_rows=[]
    for group in ('modsac0',*NEW_GROUPS):
        selected=validation[validation.algorithm.eq(group)&validation.scenario.eq('base')]
        candidate_rows.append(dict(group=group,target_entropy=TARGETS[group],seeds=30,
            net_return_median=float(selected.net_return.median()),
            drawdown_median=float(selected.max_drawdown.abs().median()),
            net_return_p10=float(selected.net_return.quantile(.1)),source_case_ids=sorted(selected.run_id)))
    candidate_rows.sort(key=lambda r:(-r['net_return_median'],r['drawdown_median'],-r['net_return_p10'],r['target_entropy']))
    if len(selection['ranked_candidates'])!=4:raise ValueError('Four native ModSAC candidates are required')
    for rank,(expected_row,actual) in enumerate(zip(candidate_rows,selection['ranked_candidates']),1):
        for key,value in expected_row.items():
            if isinstance(value,float):
                if not np.isclose(value,actual[key],atol=2e-12,rtol=0):raise ValueError('Validation ranking does not reconcile')
            elif actual[key]!=value:raise ValueError('Validation candidate membership changed')
        pareto=not any(q['net_return_median']>=expected_row['net_return_median'] and q['drawdown_median']<=expected_row['drawdown_median']
            and (q['net_return_median']>expected_row['net_return_median'] or q['drawdown_median']<expected_row['drawdown_median']) for q in candidate_rows)
        if actual['rank']!=rank or actual['pareto']!=pareto:raise ValueError('Validation ranking/Pareto rule changed')
    if selection['selected_group']!=candidate_rows[0]['group'] or selection['selected_target_entropy']!=candidate_rows[0]['target_entropy']:
        raise ValueError('The locked choice must match the validation-only rule')
    cases={x['run_id']:x for x in audit['case_checks']}
    models={(x['group'],x['seed']):x for x in audit['model_checks']}
    if set(cases)!=set(frame.run_id) or len(models)!=150 or set(models)!={(a,s) for a in LABELS for s in range(30)}:
        raise ValueError('Independent audit matrix is incomplete')
    core=[root/n for n in ('protocol.json','study_plan.json','summary.json','fit_complete.json','evaluation_complete.json',
        'independent_preflight_audit.json','independent_training_audit.json','independent_final_audit.json',
        'validation_summary.json','validation_selection.json','validation_selection_receipt.json',
        'independent_selection_audit.json','independent_validation_audit.json')]
    inputs=list(core);curves=[];months=[];curve_files=[];month_files=[];numeric=[];temperatures=[]
    portable=root/'hourly_ethusdt.csv.gz'
    if sha(portable)!=protocol['portable_market']['sha256']:raise ValueError('Frozen market snapshot changed')
    inputs.append(portable)
    for name,digest in protocol['source_sha256'].items():
        source=root/'frozen_source'/name
        if sha(source)!=digest:raise ValueError('Actual frozen research source changed')
        inputs.append(source)
    for (group,seed),check in models.items():
        folder=root/'models'/group/f'seed{seed}'
        manifest=read(folder/'manifest.json');comparison=read(folder/'comparison_manifest.json')
        if (check['target_entropy']!=TARGETS[group] or comparison['group']!=group or
            comparison['target_entropy']!=check['target_entropy'] or
            comparison['native_algorithm']!=('sac' if group=='sac' else 'modsac') or
            comparison['comparison_protocol_sha256']!=protocol_sha or
            comparison['new_training_this_study']!=(group in NEW_GROUPS)):
            raise ValueError('Actual variant or new/reused model identity changed')
        for name,key in (('comparison_manifest.json','comparison_manifest_sha256'),('manifest.json','manifest_sha256'),('record.json','record_sha256')):
            if sha(folder/name)!=check[key]:raise ValueError('Audited model provenance changed')
            inputs.append(folder/name)
        checkpoint=folder/manifest['model_file']
        if sha(checkpoint)!=check['model_sha256']:raise ValueError('Source weights changed')
        inputs.append(checkpoint)
        precision=check['numeric']
        if not precision['economic_target_passed']:raise ValueError('The predeclared target gate must pass')
        if group=='modsac0' and seed==29 and precision['original_raw_passed']:
            raise ValueError('Do not erase the historical raw failure')
        numeric.append(dict(group=group,seed=seed,algorithm_label=LABELS[group],target_entropy=check['target_entropy'],
            raw_passed=precision['original_raw_passed'],raw_max_error=precision['raw_max_error'],raw_threshold=2e-6,
            target_passed=precision['economic_target_passed'],target_max_error=precision['target_max_error'],
            target_threshold=1.9e-6,independent_math_max_error=precision['independent_math_raw_max_error']))
        if group in NEW_GROUPS:
            alpha=check['alpha'];diagnostics=check['alpha_diagnostics']
            if (not alpha['passed'] or not diagnostics['passed'] or alpha['actual_alpha_updates']!=32256 or
                alpha['target_entropy_actual']!=TARGETS[group] or check['environment_steps']!=32768):
                raise ValueError('The true target must enter every new temperature update')
            temperatures.append(dict(group=group,algorithm_label=LABELS[group],target_entropy=TARGETS[group],
                key=f'{group}:{seed}',seed=seed,updates=alpha['actual_alpha_updates'],**diagnostics))
        for name,digest in check.get('files_sha256',{}).items():
            if sha(folder/name)!=digest:raise ValueError('Audited model evidence changed')
            inputs.append(folder/name)
    for row in frame.to_dict('records'):
        if (row['initial_capital']!=10000 or row['protective_stop'] or row['filters_enabled'] or
            row['trained_symbol']!='ETHUSDT' or row['evaluation_symbol']!='ETHUSDT' or row['quote']!='USDT' or
            row['training_performed'] or row['target_entropy']!=TARGETS[row['algorithm']]):
            raise ValueError('Account scope changed')
        begin,end=SPLITS[row['window_id']]
        if pd.Timestamp(row['start'])!=pd.Timestamp(begin) or pd.Timestamp(row['end_exclusive'])!=pd.Timestamp(end):
            raise ValueError('Frozen dates changed')
        folder=root/'accounts'/row['run_id'];check=cases[row['run_id']]
        required={'summary.json','execution.json','actions.json','metadata.json','equity_1h.csv.gz','daily_equity.csv',
            'monthly_returns.csv','fills.csv','weights.csv','boundary_equity.csv','repeat_audit.json','comparison_case.json'}
        hashes=check['files_sha256']
        if not required.issubset(hashes):raise ValueError('Independent audit must bind plotted financial evidence')
        for name,digest in hashes.items():
            if sha(folder/name)!=digest:raise ValueError('Audited account evidence changed')
            inputs.append(folder/name)
        # Original case evidence remains byte-identical; canonical labels live
        # in comparison_case and top-level summary, never in old model files.
        actual=read(folder/'summary.json');mapping=read(folder/'comparison_case.json')
        for key in ('net_return','max_drawdown','initial_capital','fees','slippage_cost','fills','average_exposure'):
            if row[key]!=actual[key]:raise ValueError('Canonical label mapping changed an economic fact')
        execution=read(folder/'execution.json');repeat=read(folder/'repeat_audit.json')
        if (mapping['group']!=row['algorithm'] or mapping['canonical_run_id']!=row['run_id'] or
            mapping['target_entropy']!=row['target_entropy'] or
            row['model_sha256']!=models[(row['algorithm'],row['seed'])]['model_sha256'] or
            not execution['passed'] or execution['training_performed'] or
            execution['gpu_initialized'] or execution['private_requests'] or execution['real_orders'] or
            execution['counters_before']!=execution['counters_after'] or not repeat['passed'] or repeat['passes']!=2 or
            not repeat['actions_equal'] or execution['model_sha256']!=row['model_sha256']):
            raise ValueError('Actual repeated inference/account identity evidence differs')
        raw=gzip.decompress((folder/'equity_1h.csv.gz').read_bytes())
        if hashlib.sha256(raw).hexdigest()!=repeat['fingerprints']['equity']:raise ValueError('Actual financial path changed')
        marks=pd.read_csv(folder/'equity_1h.csv.gz',float_precision='round_trip')
        times=pd.DatetimeIndex(pd.to_datetime(marks.timestamp,utc=True));nav=marks.equity.to_numpy(float)
        draw=nav/np.maximum.accumulate(np.r_[10000.,nav])[1:]-1
        if not times.equals(pd.date_range(begin,end,freq='h',inclusive='left')):raise ValueError('Incomplete accounting hours')
        if not np.isclose(nav[-1]/10000-1,row['net_return'],atol=1e-10,rtol=0) or not np.isclose(draw.min(),row['max_drawdown'],atol=1e-10,rtol=0):
            raise ValueError('Headline results do not reconcile')
        if row['window_id']=='evaluation':
            daily=pd.read_csv(folder/'daily_equity.csv',float_precision='round_trip')
            daily_nav=np.r_[10000.,nav[23::24]];daily_dd=np.r_[0.,draw[23::24]]
            if (len(daily)!=366 or not pd.DatetimeIndex(pd.to_datetime(daily.timestamp,utc=True)).equals(pd.date_range(begin,end,freq='D')) or
                not np.allclose(daily.equity,daily_nav,atol=1e-8,rtol=0) or not np.allclose(daily.drawdown,daily_dd,atol=1e-10,rtol=0) or
                not np.allclose(daily.net_return,daily_nav/10000-1,atol=1e-10,rtol=0)):
                raise ValueError('Plotted daily values do not reconcile')
            identity={k:row[k] for k in ('algorithm','seed','scenario')}
            curves.extend(dict(identity,timestamp=pd.Timestamp(t).isoformat(),series=LABELS[row['algorithm']]+'(%)',
                return_pct=float((daily_nav[i]/10000-1)*100),drawdown_pct=float(daily_dd[i]*100)) for i,t in enumerate(daily.timestamp))
            monthly=pd.read_csv(folder/'monthly_returns.csv',float_precision='round_trip');endpoints={}
            for stamp,value in zip(times,nav):endpoints[stamp.strftime('%Y-%m')]=value
            values=np.asarray(list(endpoints.values()),float)
            if monthly.month.tolist()!=list(endpoints) or not np.allclose(monthly['return'],values/np.r_[10000.,values[:-1]]-1,atol=1e-10,rtol=0):
                raise ValueError('Monthly endpoints do not reconcile')
            months.extend(dict(identity,month=r['month'],net_return=r['return']) for r in monthly.to_dict('records'))
            curve_files.extend(folder/n for n in ('daily_equity.csv','equity_1h.csv.gz'));month_files.append(folder/'monthly_returns.csv')
    stats=distribution(frame);pairs=matched_rows(frame);rows=frame.to_dict('records')
    independent=read(root/'independent_final_seed_statistics.json')
    script=root/'probe/independent_statistics.py'
    if (not independent['passed'] or independent['protocol_sha256']!=protocol_sha or
        independent['summary_sha256']!=summary_sha or independent['independent_final_audit_sha256']!=sha(root/'independent_final_audit.json') or
        sha(script)!='2d6e6d26548f934661c3613920790aca2f20b51bbd6b42ef70692124632543d2' or
        independent['script_sha256']!=sha(script)):
        raise ValueError('The separately frozen stdlib statistics must bind this accepted study')
    stat_fields={'mean_return':('returns','mean'),'median_return':('returns','median'),
        'q1_return':('returns','q1'),'q3_return':('returns','q3'),'p10_return':('returns','p10'),
        'p90_return':('returns','p90'),'min_return':('returns','min'),'max_return':('returns','max'),
        'std_return':('returns','sample_std'),'iqr_return':('returns','iqr'),
        'median_drawdown':(None,'drawdown_median'),'p90_drawdown':(None,'drawdown_p90'),
        'worst_drawdown':(None,'drawdown_worst'),'positive_seeds':(None,'positive_seeds'),
        'negative_seeds':(None,'negative_seeds'),'flat_seeds':(None,'flat_seeds'),
        'zero_trade_seeds':(None,'zero_trade_seeds'),'median_average_exposure':(None,'median_average_exposure')}
    for window,key in (('validation','validation_distributions'),('evaluation','annual_distributions')):
        evidence=independent[key]
        if len(evidence)!=10:raise ValueError('Independent statistics require every group and cost')
        indexed={(r['group'],r['cost']):r for r in evidence}
        if set(indexed)!={(g,c) for g in LABELS for c in COSTS}:raise ValueError('Independent statistics matrix changed')
        for row in (r for r in stats if r['window_id']==window):
            exact=indexed[(row['algorithm'],row['scenario'])]
            for field,(parent,key) in stat_fields.items():
                value=exact[parent][key] if parent else exact[key]
                if not np.isclose(row[field],value,atol=2e-12,rtol=0):raise ValueError('Report statistics differ from independent stdlib calculations')
    selection_check=independent['validation_selection_check']
    if (not selection_check['passed'] or selection_check['selected_group']!=selection['selected_group'] or
        selection_check['selection_sha256']!=sha(root/'validation_selection.json') or
        selection_check['selection_audit_sha256']!=sha(root/'independent_selection_audit.json') or
        selection_check['verified_new_annual_executions']!=180):
        raise ValueError('The independent selection chronology must agree')
    core.extend([root/'independent_final_seed_statistics.json',script]);inputs.extend(core[-2:])
    for row in rows:row.update(algorithm_label=LABELS[row['algorithm']],algorithm_short=SHORT[row['algorithm']],
        name=LABELS[row['algorithm']]+' / seed'+str(row['seed']),return_pct=row['net_return']*100,drawdown_pct=abs(row['max_drawdown'])*100)
    hashes={str(p):sha(p) for p in dict.fromkeys(inputs)}
    common={'kind':'local-research','label':'ETHUSDT10000 five-group native ModSAC entropy comparison',
        'files':[str(p) for p in core],'fileHashes':{str(p):hashes[str(p)] for p in core},
        'timeRange':'UTC train2020-01-01~2025-01-01;validation~2025-10-23;annual~2026-10-23;left-closed/right-open.',
        'metricDefinitions':[{'label':'收益与回撤','definition':'单模型独立10,000USDT，现金加ETH市值；扣实际模拟手续费/不利滑点，最大回撤包含初始本金及全部小时；期末未强制清仓。'},
            {'label':'seed稳定性','definition':'固定seed0..29，线性分位数、样本标准差、盈利/亏损/零交易数。分别取收益与回撤分布，不是合并账户；同年30seed不是30个独立市场。'},
            {'label':'目标熵符号','definition':'保留ElegantRL原生损失logα*(T−logπ)，实际熵目标H=−T；+1只在熵目标上对应原SB3的−1，不代表算法等价。'}],
        'caveats':['仅新训ModSAC+.25/+.5/+1共90模型；旧SAC30、Mod0的30模型保持原样，旧240账户按字节及独审证据复用。',
            '仅验证集进行预注册候选比较，不选seed、不合并训练验证；年度已被观察，不是新的盲测。',
            '保守成交成本研究：主0.10%手续费+0.02%滑点；压力0.20%+0.05%，不是maker盘口排队模拟。',
            '统一CPU64推理、FP32输入输出；既有raw动作失败保留，有限训练样本的仓位目标兼容不构成未来路径等价保证。',
            '无10%保护、无交易所最小订单过滤，保留原fractional数量规则；没有私有交易请求、实盘授权或部署。']}
    queries={}
    def query(name,data,method,extra=()):
        source=deepcopy(common)
        for p in dict.fromkeys(extra):source['files'].append(str(p));source['fileHashes'][str(p)]=hashes[str(p)]
        queries[name]={'rows':clean_json(data),'source':source,'methods':[{'language':'text','code':method}]}
    query('account_summary',rows,'Five groups x30fixedseeds x2costs xvalidation/year; every canonical account audited against actual saved evidence.')
    query('seed_statistics',stats,'Median/linearquantiles/sample stdev(ddof1)/profit andzero-trade counts pergroup/window/cost; no selected-seed exclusion.')
    query('matched_seeds',pairs,'Same-seed identifiers for five distinct independent models; not an ensemble or paired identical random trajectory claim.')
    query('equity_history',curves,'Each actual366point annual curve independently reconciled to source hourly equity. No synthetic median account.',curve_files)
    query('monthly_returns',months,'Each actual month end reconciled against the independently audited hourly path, including partial October.',month_files)
    query('protocol',[plan],'Predeclared native targets+.25/+.5/+1 only; unchanged native loss and data/transaction scope; selection on validation only.')
    query('numeric_acceptance',numeric,'Per-model raw and executable-target compatibility results; original failures retained. No future-state equivalence proof.')
    query('temperature_diagnostics',temperatures,'Only90 new learners: audited actual alpha loss/backward/clip/Adam/native clamp chain and saved-state diagnostics; no oldMod0 values invented.')
    query('validation_selection',selection['ranked_candidates'],'Only four native ModSAC groups, validation main cost; medianROI desc, medianDD asc, P10ROI desc, native target asc; Pareto separately.')
    query('selection_contract',[selection],'Frozen validation-only decision and independent selection audit; annual results never feed parameter or seed selection.')
    query('audit_evidence',[{'scope':'固定数据与参数预检','result':'通过'},{'scope':'新90模型与旧60原模型身份','result':'通过'},
        {'scope':'完整600账户及真实动作/账本','result':'通过'},
        {'scope':'验证集选参冻结与年度前独审','result':'通过'},
        {'scope':'实际仓位目标兼容门','result':str(audit['numeric_passed_models'])+'/150通过'},
        {'scope':'原始raw动作门诊断','result':str(audit['raw_failed_models'])+'份失败保留；含Mod0 seed29'},
        {'scope':'CPU资源边界','result':'77个CPU绑定，每进程1线程，worker上限77'}],
        'Actual final independent receipts bound to exact protocol, models and financial files; configured limits are not claims of continuous full utilization.')
    return {'surface':'report','status':'reviewed','buildStatus':'complete','title':'ModSAC目标熵对比：原SAC年度收益中位数仍最高',
        'generatedAt':datetime.now(timezone.utc).isoformat(),'filters':[],'queries':queries,
        'report':{'asOf':'2026-10-22','scope':'ethusdt_modsac_entropy_positive','researchOnly':True}}, {'files':hashes,'models':150,'new_models':90,'accounts':600}

def build_report(root, wsl_node):
    from scripts.btceth_rl_report_app import DataRuntime, host_path
    root = Path(root).resolve(); snapshot, inputs = reviewed_snapshot(root)
    dest = root / 'report'; dest.mkdir(exist_ok=True)
    manifest = dest / 'report_input_manifest.json'; write(manifest, inputs)
    for query in snapshot['queries'].values():
        query['source']['files'].append(str(manifest)); query['source']['fileHashes'][str(manifest)] = sha(manifest)
    write(dest / 'reviewed_snapshot.json', snapshot)
    project = dest / 'report_app'; owner = project / '.modsac-entropy-positive-authoring.json'
    if project.exists() and not owner.exists(): raise FileExistsError('Preserve unrelated report project')
    if owner.exists() and any(sha(project / p) != h for p, h in read(owner)['authored_sha256'].items()): raise ValueError('Preserve independent report edits')
    runtime = DataRuntime(build_mode='wsl', wsl_node=wsl_node)
    prep = (runtime.run('data-app.mjs', 'prepare', '--project-dir', project, cwd=dest) if project.exists() else
            runtime.run('prepare-data-app.mjs', '--surface', 'report', '--output', project, '--snapshot', dest / 'reviewed_snapshot.json', cwd=dest))
    if 'src/content/' not in (project / 'AGENTS.md').read_text(encoding='utf-8'): raise ValueError('Unexpected SDK boundary')
    host_path(prep['documentation']['entryPoint']).read_text(encoding='utf-8')
    for topic in ('narrative/reports.md', 'charts/charts.md', 'tables/tables.md', 'controls/controls.md', 'sources/sources.md'):
        (host_path(prep['documentation']['referenceRoot']) / topic).read_text(encoding='utf-8')
    prepared = read(project / 'src/data.json'); snapshot['id'] = prepared['id']
    if 'legacyPresentationTitle' in prepared: snapshot['legacyPresentationTitle'] = prepared['legacyPresentationTitle']
    write(project / 'src/data.json', snapshot)
    targets = {Path(__file__).with_suffix('.jsx'): project / 'src/content/report/ReportContent.jsx',
               Path(__file__).with_suffix('.css'): project / 'src/content/report/modsac-entropy-positive-report.css'}
    for source, target in targets.items(): shutil.copyfile(source, target)
    write(owner, {'authored_sha256': {p.relative_to(project).as_posix(): sha(p) for p in targets.values()}})
    check = runtime.run('data-app.mjs', 'check', '--project-dir', project, '--json', cwd=dest)
    build = runtime.run('data-app.mjs', 'build', '--project-dir', project, '--separate-data', cwd=dest)
    export = runtime.run('data-app.mjs', 'export-html', '--project-dir', project, '--output', project / '.data-app-offline/exports/modsac-entropy-positive.html', cwd=dest)
    shutil.copyfile(project / '.data-app-offline/exports/modsac-entropy-positive.html', dest / 'report.html')
    receipt = {'built': True, 'published': False, 'html_sha256': sha(dest / 'report.html'), 'check': check, 'build': build, 'export': export}
    write(dest / 'report_build.json', receipt); return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True); parser.add_argument('--wsl-node', required=True)
    args = parser.parse_args(); print(build_report(args.root, args.wsl_node))
