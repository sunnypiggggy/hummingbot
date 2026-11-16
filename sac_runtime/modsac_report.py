"""Reviewed ETH-FDUSD SAC/ModSAC distributions and account evidence; offline only."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime,timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from sac_runtime.data import sha
from scripts.crypto_rl_reporting import clean_json

LABELS={'sac':'原SAC','modsac':'修复ModSAC'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean_json(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def distribution(frame):
    """Describe training replicas conditional on one market history."""
    rows=[]
    for (window,scenario,algorithm),g in frame.groupby(['window_id','scenario','algorithm'],sort=True):
        if len(g)!=30 or set(g.seed)!=set(range(30)) or g.seed.duplicated().any():
            raise ValueError('All thirty predeclared models are required per group')
        returns=g.net_return.to_numpy(float);dd=np.abs(g.max_drawdown.to_numpy(float))
        if not np.isfinite(np.r_[returns,dd]).all():raise ValueError('Missing performance is not zero')
        q=np.quantile(returns,[.1,.25,.5,.75,.9])
        rows.append({'key':f'{window}:{scenario}:{algorithm}','window_id':window,'scenario':scenario,'algorithm':algorithm,'algorithm_label':LABELS[algorithm],
            'seeds':30,'mean_return':float(returns.mean()),'median_return':float(q[2]),'q1_return':float(q[1]),'q3_return':float(q[3]),
            'p10_return':float(q[0]),'p90_return':float(q[4]),'min_return':float(returns.min()),'max_return':float(returns.max()),
            'std_return':float(returns.std(ddof=1)),'iqr_return':float(q[3]-q[1]),'positive_seeds':int((returns>0).sum()),
            'negative_seeds':int((returns<0).sum()),'flat_seeds':int((returns==0).sum()),'median_drawdown':float(np.median(dd)),
            'p90_drawdown':float(np.quantile(dd,.9)),'worst_drawdown':float(dd.max()),'zero_trade_seeds':int(g.fills.eq(0).sum()),
            'median_average_exposure':float(g.average_exposure.median()),'median_fees':float(g.fees.median())})
    return rows


def paired_rows(frame):
    result=[]
    for (window,scenario),group in frame.groupby(['window_id','scenario']):
        before=group[group.algorithm.eq('sac')].set_index('seed');after=group[group.algorithm.eq('modsac')].set_index('seed')
        if set(before.index)!=set(range(30)) or set(after.index)!=set(range(30)):raise ValueError('Incomplete model comparison')
        for seed in range(30):
            a,b=before.loc[seed],after.loc[seed]
            result.append({'key':f'{window}:{scenario}:{seed}','window_id':window,'scenario':scenario,'seed':seed,
                'sac_return':float(a.net_return),'modsac_return':float(b.net_return),'return_difference':float(b.net_return-a.net_return),
                'sac_drawdown':abs(float(a.max_drawdown)),'modsac_drawdown':abs(float(b.max_drawdown)),
                'drawdown_difference':abs(float(b.max_drawdown))-abs(float(a.max_drawdown))})
    return result


def reviewed_snapshot(root):
    root=Path(root).resolve();protocol=read(root/'protocol.json');plan=read(root/'study_plan.json')
    selection=read(root/'selection.json');audit=read(root/'independent_final_audit.json')
    tuning_audit=read(root/'independent_tuning_audit.json')
    revision=read(root/'inference_revision_v2.json');revision_sha=sha(root/'inference_revision_v2.json')
    registration_audit=read(root/'independent_registration_precision_audit.json')
    tuning_precision=read(root/'independent_tuning_precision_audit.json')
    final_precision=read(root/'independent_final_precision_audit.json')
    completed=read(root/'final_evaluation_complete.json');fit=read(root/'final_fit_complete.json')
    if not all(r.get('passed') for r in (audit,tuning_audit,completed,fit)):raise ValueError('All models, executions and independent audits must pass')
    if (read(root/'inference_revision_receipt.json')['revision_sha256']!=revision_sha or
            revision['inference_contract']['version']!='fixed-checkpoint-fp64-deterministic-inference-v2' or
            not revision['no_per_seed_precision_selection'] or revision['uses_validation_or_evaluation_for_numeric_choice'] or
            revision['training_budget_changed'] or not revision['training_sources_unchanged']):
        raise ValueError('Only the uniformly frozen numerical revision is admitted')
    for receipt,models,cases in ((registration_audit,15,0),(tuning_precision,15,120),(final_precision,60,240)):
        if (not receipt['passed'] or receipt['inference_revision_sha256']!=revision_sha or
                receipt['protocol_sha256']!=sha(root/'protocol.json') or receipt['models']!=models or receipt['cases']!=cases):
            raise ValueError('Actual registration, numerical policy and financial-action revision audits must pass')
    if (tuning_precision['summary_sha256']!=sha(root/'tuning_summary.json') or
            final_precision['summary_sha256']!=sha(root/'final_summary.json')):raise ValueError('Precision audit refers to different performance records')
    if completed['protocol_sha256']!=sha(root/'protocol.json') or completed['summary_sha256']!=sha(root/'final_summary.json'):
        raise ValueError('Frozen evaluation evidence changed')
    if (plan['symbol']!='ETHFDUSD' or plan['capital']!=200 or plan['protective_stop'] or
            plan['costs']!={'base':{'fee':.001,'slippage':.0002},'stress':{'fee':.002,'slippage':.0005}} or
            plan['final_seeds']!=list(range(30)) or plan['tuning_seeds']!=list(range(100,105)) or
            not plan['train_native_ethfdusd_for_both'] or not plan['no_train_validation_merge']):
        raise ValueError('Requested experiment scope changed')
    if selection['uses_evaluation'] or selection['seed_selection'] or selection['validation_summary_sha256']!=sha(root/'tuning_summary.json'):
        raise ValueError('Only fixed validation evidence may select parameters')
    if read(root/'selection_receipt.json')['selection_sha256']!=sha(root/'selection.json'):
        raise ValueError('Frozen selection changed')
    if (audit['protocol_sha256']!=sha(root/'protocol.json') or audit['summary_sha256']!=sha(root/'final_summary.json') or
            audit['selection_sha256']!=sha(root/'selection.json') or tuning_audit['protocol_sha256']!=sha(root/'protocol.json') or
            tuning_audit['summary_sha256']!=sha(root/'tuning_summary.json')):
        raise ValueError('Independent audits must bind the exact published protocol, results and selection')
    frame=pd.DataFrame(read(root/'final_summary.json'))
    if len(frame)!=240 or frame.run_id.duplicated().any() or set(frame.algorithm)!=set(LABELS) or set(frame.window_id)!={'validation','evaluation'}:
        raise ValueError('All sixty models, two costs and two windows must be reported')
    audited_cases={row['run_id']:row for row in audit['case_checks']}
    if len(audited_cases)!=240 or set(audited_cases)!=set(frame.run_id):raise ValueError('Every published account requires its own independent audit')
    precision_cases={row['run_id']:row for row in final_precision['case_checks']}
    if len(precision_cases)!=240 or set(precision_cases)!=set(frame.run_id):raise ValueError('Every published account requires its own mathematical action audit')
    curves=[];months=[];inputs=[root/name for name in ('protocol.json','study_plan.json','selection.json','selection_receipt.json','tuning_summary.json','final_summary.json','final_evaluation_complete.json','final_fit_complete.json','independent_tuning_audit.json','independent_final_audit.json')]
    inputs.extend(root/name for name in ('inference_revision_v2.json','inference_revision_receipt.json','independent_registration_precision_audit.json','independent_tuning_precision_audit.json','independent_final_precision_audit.json'))
    core_inputs=list(inputs);curve_inputs=[];monthly_inputs=[]
    for record in frame.to_dict('records'):
        if record['symbol']!='ETHFDUSD' or record['initial_capital']!=200 or record['protective_stop'] or record['risk_locked']:
            raise ValueError('A model account changed symbol, budget or protection')
        a,b=plan['splits'][record['window_id']]
        if pd.Timestamp(record['start'])!=pd.Timestamp(a) or pd.Timestamp(record['end_exclusive'])!=pd.Timestamp(b):raise ValueError('Date window mismatch')
        if 'fee_rate' in record and record['fee_rate']!=plan['costs'][record['scenario']]['fee']:raise ValueError('Fee mismatch')
        directory=root/'accounts'/record['run_id'];repeat=read(directory/'repeat_audit.json');execution=read(directory/'execution.json')
        precision_execution=read(directory/'precision_execution_v2.json')
        if (not precision_execution['passed'] or precision_execution['revision_sha256']!=revision_sha or
                precision_execution['summary_sha256']!=sha(directory/'summary.json') or
                precision_execution['execution_sha256']!=sha(directory/'execution.json') or
                precision_cases[record['run_id']]['precision_execution_sha256']!=sha(directory/'precision_execution_v2.json')):
            raise ValueError('Each actual financial account must use the uniform numerical policy')
        audited=audited_cases[record['run_id']]
        if audited['summary_sha256']!=sha(directory/'summary.json') or audited['execution_sha256']!=sha(directory/'execution.json'):
            raise ValueError('These local account records must be the ones independently audited')
        if not repeat['passed'] or repeat['fresh_executions']!=2 or not repeat['actions_equal']:
            raise ValueError('Actual repeated executions and actions are required')
        raw_equity=gzip.decompress((directory/'equity_1h.csv.gz').read_bytes())
        if hashlib.sha256(raw_equity).hexdigest()!=repeat['fingerprints']['equity']:
            raise ValueError('An intermediate hourly value changed after execution')
        for kind,filename in (('fills','fills.csv'),('weights','weights.csv'),('boundary_equity','boundary_equity.csv')):
            if sha(directory/filename)!=repeat['fingerprints'][kind]:raise ValueError('Actual fills or decision evidence changed')
        if (execution['training_performed'] or execution['private_requests'] or execution['real_orders'] or
                execution['model_sha256_before']!=execution['model_sha256_after'] or
                execution['parameter_sha256_before']!=execution['parameter_sha256_after']):raise ValueError('Frozen inference boundary changed')
        marks=pd.read_csv(directory/'equity_1h.csv.gz',float_precision='round_trip')
        stamps=pd.DatetimeIndex(pd.to_datetime(marks.timestamp,utc=True));expected=pd.date_range(a,b,freq='h',inclusive='left')
        if not stamps.equals(expected):raise ValueError('Complete hourly accounting is mandatory')
        nav=marks.equity.to_numpy(float);dd=nav/np.maximum.accumulate(np.r_[200.,nav])[1:]-1
        if not np.isclose(nav[-1]/200-1,record['net_return'],atol=1e-10,rtol=0) or not np.isclose(dd.min(),record['max_drawdown'],atol=1e-10,rtol=0):
            raise ValueError('Performance does not reconcile to all hourly observations')
        record['algorithm_label']=LABELS[record['algorithm']]
        if record['window_id']=='evaluation':
            curve_inputs.extend(directory/name for name in ('daily_equity.csv','equity_1h.csv.gz'))
            monthly_inputs.append(directory/'monthly_returns.csv')
            daily=pd.read_csv(directory/'daily_equity.csv',float_precision='round_trip')
            daily_nav=np.r_[200.,nav[23::24]];daily_dd=np.r_[0.,dd[23::24]]
            if (len(daily)!=366 or not pd.DatetimeIndex(pd.to_datetime(daily.timestamp,utc=True)).equals(pd.date_range(a,b,freq='D')) or
                    not np.allclose(daily.equity,daily_nav,atol=1e-9,rtol=0) or
                    not np.allclose(daily.net_return,daily_nav/200-1,atol=1e-10,rtol=0) or
                    not np.allclose(daily.drawdown,daily_dd,atol=1e-10,rtol=0)):
                raise ValueError('All plotted daily dates, returns and drawdowns must reconcile to hourly evidence')
            for item in daily.to_dict('records'):
                curves.append({**{key:record[key] for key in ('run_id','algorithm','seed','scenario')},'timestamp':pd.Timestamp(item['timestamp']).isoformat(),
                    'series':LABELS[record['algorithm']]+'(%)','return_pct':item['net_return']*100,'drawdown_pct':item['drawdown']*100})
            monthly=pd.read_csv(directory/'monthly_returns.csv',float_precision='round_trip')
            # Independently verify each calendar-month endpoint, not merely the
            # product of returns (which could hide offsetting monthly errors).
            month_ends={}
            for stamp,value in zip(stamps,nav):month_ends[stamp.strftime('%Y-%m')]=value
            expected_months=list(month_ends);endpoints=np.asarray(list(month_ends.values()),float)
            expected_month_returns=endpoints/np.r_[200.,endpoints[:-1]]-1
            if (monthly.month.tolist()!=expected_months or
                    not np.allclose(monthly['return'],expected_month_returns,atol=1e-10,rtol=0)):
                raise ValueError('Each plotted monthly return must reconcile to its actual hourly month end')
            for item in monthly.to_dict('records'):
                months.append({**{key:record[key] for key in ('run_id','algorithm','seed','scenario')},'month':item['month'],'return':item['return']})
        inputs.extend(directory/name for name in ('summary.json','repeat_audit.json','execution.json','precision_execution_v2.json','equity_1h.csv.gz','actions.json','fills.csv','weights.csv','boundary_equity.csv','metadata.json','daily_equity.csv','monthly_returns.csv'))
    rows=frame.to_dict('records')
    for row in rows:
        row.update(algorithm_label=LABELS[row['algorithm']],name=LABELS[row['algorithm']]+' · seed '+str(row['seed']),
            drawdown_pct=abs(row['max_drawdown'])*100,return_pct=row['net_return']*100)
    stats=distribution(frame);pairs=paired_rows(frame)
    model_checks=audit['model_checks']
    if len(model_checks)!=60 or {(m['algorithm'],m['seed']) for m in model_checks}!={(a,s) for a in LABELS for s in range(30)}:
        raise ValueError('Sixty independently audited actual training records required')
    adaptive=[]
    for m in model_checks:
        if m['algorithm']=='modsac':
            trace=m['trace']
            if not trace['passed'] or not trace['lambda_nonconstant'] or not trace['actor_skips']:
                raise ValueError('A repaired model requires real nonconstant reliability and actual actor skips')
            adaptive.append({'seed':m['seed'],'critic_updates':m['critic_updates'],'actor_updates':m['actor_updates'],
                'actor_ratio':m['actor_updates']/m['critic_updates'],'actor_skips':trace['actor_skips'],
                'lambda_min':trace['lambda_min'],'lambda_max':trace['lambda_max'],'final_ema':trace['final_ema'],
                'cpu_gpu_action_max_error':m['cpu_gpu_action_max_error']})
    choices=[]
    for candidate,metric in selection['metrics'].items():
        choices.append({'candidate':candidate,'tau':plan['mod_candidates'][candidate],**metric,'selected':candidate==selection['candidate'],
            'all_alternative_gates':all(selection['gates'][candidate].values()),'default_reference':candidate==plan['default_mod_candidate']})
    inputs=list(dict.fromkeys(inputs));hashes={str(p):sha(p) for p in inputs}
    common={'kind':'local-research','label':'ETH-FDUSD原SAC与修复ModSAC，同数据同资金多seed研究',
        'population':'Each model has its own200FDUSD account; thirty seeds per algorithm; validation and annual periods remain separate.',
        'timeRange':'UTC annual[2025-10-23,2026-10-23); training[2024-02-21,2025-04-23); validation[2025-04-23,2025-10-23).',
        # The complete manifest retains every reviewed file. Keep each UI
        # source scoped to its evidence instead of repeating thousands of
        # unrelated paths in every chart's Sources inspector.
        'files':[str(p) for p in core_inputs],'fileHashes':{str(p):hashes[str(p)] for p in core_inputs},
        'references':[{'title':'固定ElegantRL上游源码','url':'https://github.com/AI4Finance-Foundation/ElegantRL/blob/24228304867bdc80165de435a598ef90b1893598/elegantrl/agents/AgentSAC.py','approvedForReport':True}],
        'metricDefinitions':[
            {'label':'收益','definition':'期末自有FDUSD与ETH按真实小时收盘估值/初始200−1；每笔实际模拟成交分别计手续费与不利滑点。未强制期末清仓。','componentIds':['ms-summary','ms-base','ms-stress','ms-scatter','ms-seeds','ms-curves']},
            {'label':'最大回撤','definition':'包含初始200及每个小时收盘净值的历史峰谷下降；汇总用回撤绝对值。曲线日末抽样，表格仍使用全部小时。','componentIds':['ms-base','ms-stress','ms-scatter','ms-seeds','ms-curves']},
            {'label':'seed稳定性','definition':'30个固定seed的收益中位数、四分位区间、样本标准差、盈利/亏损/零交易计数及回撤分布。不是30次独立市场试验或未来盈利概率。','componentIds':['ms-base','ms-stress','ms-stability','ms-scatter','ms-seeds']},
            {'label':'选参','definition':'只用100—104五个seed在完整验证期和三个预声明子窗口的结果；满足全部更换门槛才改EMA tau，否则默认.995；没有年度收益挑seed。','componentIds':['ms-selection','ms-method']}],
        'caveats':['该365天已在此前研究中观察过，虽然本轮不以年度结果选参，仍不是新的盲测。',
            '本轮原SAC指原算法与固定参数在ETH-FDUSD同训练期重新训练的30份模型；不是把此前ETH-USDT单个高收益权重当作这组基线。',
            '两组训练均为原FP32；统一确定性推理先固定FP32输入，在原权重的FP64副本上计算，再返回FP32动作。原CPU32兼容检查的四份失败保留，未放宽原动作误差门槛或重训替换种子。',
            '三个验证子窗口各自从200FDUSD现金开始独立回放，不把它们的收益相乘或拼作连续资金曲线。',
            '对比整个SB3 SAC与修复ElegantRL ModSAC实现；Q头数、Actor、默认目标熵也不同，收益差不能只归因EMA修复。',
            '这里采用保守taker成交成本，不是Maker零费、真实盘口排队或实盘成交结果。',
            '没有10%保护；没有私有请求、真实订单、实盘部署。',
            '历史最小单与数量步长采用冻结研究假设，未完整重建历次交易规则；收益包括未清算的ETH估值。']}
    queries={}
    def query(key,values,method,extra_files=()):
        source=deepcopy(common)
        for path in extra_files:
            source['files'].append(str(path));source['fileHashes'][str(path)]=hashes[str(path)]
        queries[key]={'rows':clean_json(values),'source':source,'methods':[{'language':'text','code':method}]}
    query('account_summary',rows,'Frozen final-model summaries; all240 accounts, exact repeated inference, independently audited financial records and complete hourly reconciliation.')
    query('seed_statistics',stats,'Group by window,cost,algorithm. Require seeds0..29 exactly once. Use unweighted median/linear quantiles/sample standard deviation across training replicas. Never select a winner seed.')
    query('matched_seeds',pairs,'Join within fixed window and cost on predeclared integer seed; show differences without claiming independent-market or identical-gradient trajectories.')
    query('equity_history',curves,'Actual independent-model daily boundary samples, not a synthetic median/ensemble account. Max drawdown uses all hourly records.',curve_inputs)
    query('monthly_returns',months,'Each actual annual model/account monthly return independently reconciled to hourly month-end marks; partial October boundaries retained.',monthly_inputs)
    query('validation_candidates',choices,'Only the15 tuning models and120 validation-only account results select one ModSAC EMA speed; fixed gates and fallback are recorded before annual execution.')
    query('adaptive_updates',adaptive,'From independent reconstruction of all actual final-model critic loss/EMA/reliability/native actor gates and observed optimizer state counters; not fabricated probe losses.')
    query('protocol',[{'selection_candidate':selection['candidate'],'selected_tau':selection['critic_tau'],'fallback':selection['fallback_to_default'],
        'upstream_commit':plan['upstream_commit'],'training_steps':plan['steps'],'tuning_models':15,'final_models':60,'private_requests':0,'real_orders':0,
        'learning_rate':plan['sac_recipe']['learning_rate'],'discount_gamma':plan['sac_recipe']['gamma'],
        'network':plan['sac_recipe']['policy_kwargs']['net_arch'],'batch_size':plan['sac_recipe']['batch_size'],
        'target_network_tau':plan['sac_recipe']['tau'],'buffer_size':plan['sac_recipe']['buffer_size'],
        'learning_starts':plan['sac_recipe']['learning_starts'],'episode_days':plan['episode_days'],
        'reward_drawdown_penalty':plan['reward_drawdown_penalty']}],
        'Original SAC parameters remain fixed. Selected ModSAC parameter is frozen before final training/evaluation; no validation merging into training.')
    query('audit_evidence',[
        {'scope':'候选模型及验证期财务核验','passed':tuning_audit['passed'],'models':tuning_audit['models'],'accounts':tuning_audit['accounts'],'file':str(root/'independent_tuning_audit.json')},
        {'scope':'最终模型及两档成本、两个窗口财务核验','passed':audit['passed'],'models':audit['models'],'accounts':audit['accounts'],'file':str(root/'independent_final_audit.json')},
        {'scope':'统一推理数学与实际交易动作补审','passed':final_precision['passed'],'models':final_precision['models'],'accounts':final_precision['cases'],'file':str(root/'independent_final_precision_audit.json')}],
        'Numerical/causal/selection/update-trace audit is independent of the environment learner and performance summarize implementation; scope is in the original audit receipt.')
    return {'surface':'report','status':'reviewed','buildStatus':'complete','title':'ETH-FDUSD：原SAC与修复ModSAC，30 seed对比',
        'generatedAt':datetime.now(timezone.utc).isoformat(),'filters':[],'queries':queries,
        'report':{'asOf':'2026-10-22','scope':'eth_fdusd_modsac_sac_30seeds_20261101','researchOnly':True,'realOrders':0,'protectiveStop':False}}, {'files':hashes,'final_models':60,'final_accounts':240}


def build_report(root,wsl_node):
    from scripts.btceth_rl_report_app import DataRuntime,host_path
    root=Path(root).resolve();snapshot,inputs=reviewed_snapshot(root);dest=root/'report';dest.mkdir(exist_ok=True)
    manifest_path=dest/'report_input_manifest.json';write(manifest_path,inputs)
    for query in snapshot['queries'].values():
        query['source']['files'].append(str(manifest_path))
        query['source']['fileHashes'][str(manifest_path)]=sha(manifest_path)
    write(dest/'reviewed_snapshot.json',snapshot)
    project=dest/'report_app';owner=project/'.modsac-authoring.json'
    if project.exists() and not owner.exists():raise FileExistsError('Preserve unrelated report project')
    if owner.exists() and any(sha(project/k)!=v for k,v in read(owner)['authored_sha256'].items()):raise ValueError('Preserve independent authored changes')
    runtime=DataRuntime(build_mode='wsl',wsl_node=wsl_node)
    prep=(runtime.run('data-app.mjs','prepare','--project-dir',project,cwd=dest) if project.exists() else
        runtime.run('prepare-data-app.mjs','--surface','report','--output',project,'--snapshot',dest/'reviewed_snapshot.json',cwd=dest))
    if 'src/content/' not in (project/'AGENTS.md').read_text(encoding='utf-8'):raise ValueError('Unexpected SDK edit boundary')
    docs=prep['documentation'];host_path(docs['entryPoint']).read_text(encoding='utf-8')
    for name in ('narrative/reports.md','charts/charts.md','tables/tables.md','controls/controls.md','sources/sources.md'):
        (host_path(docs['referenceRoot'])/name).read_text(encoding='utf-8')
    prepared=read(project/'src/data.json');snapshot['id']=prepared['id']
    if 'legacyPresentationTitle' in prepared:snapshot['legacyPresentationTitle']=prepared['legacyPresentationTitle']
    write(project/'src/data.json',snapshot)
    targets={Path(__file__).with_suffix('.jsx'):project/'src/content/report/ReportContent.jsx',Path(__file__).with_suffix('.css'):project/'src/content/report/modsac-report.css'}
    for source,target in targets.items():shutil.copyfile(source,target)
    write(owner,{'authored_sha256':{p.relative_to(project).as_posix():sha(p) for p in targets.values()}})
    check=runtime.run('data-app.mjs','check','--project-dir',project,'--json',cwd=dest)
    build=runtime.run('data-app.mjs','build','--project-dir',project,'--separate-data',cwd=dest)
    export=runtime.run('data-app.mjs','export-html','--project-dir',project,'--output',project/'.data-app-offline/exports/modsac.html',cwd=dest)
    shutil.copyfile(project/'.data-app-offline/exports/modsac.html',dest/'report.html')
    receipt={'built':True,'published':False,'html_path':str(dest/'report.html'),'html_sha256':sha(dest/'report.html'),'check':check,'build':build,'export':export}
    write(dest/'report_build.json',receipt);return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--wsl-node',required=True)
    a=p.parse_args();print(json.dumps(build_report(a.root,a.wsl_node),ensure_ascii=False))
