"""Independent ModSAC study checks; never imports its learner, ledger or summarize.

Prices, fees, own balances, all13 inputs and adaptive gates are reconstructed
from recorded raw sources. Same-year seed statistics are descriptive, not30
independent market trials and not a fresh blind-market test.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from decimal import Decimal,ROUND_DOWN
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

SYMBOL='ETHFDUSD'
CAPITAL=200.
COSTS={'base':{'fee':.001,'slippage':.0002},'stress':{'fee':.002,'slippage':.0005}}
SPLITS={'train':['2024-02-21T00:00:00Z','2025-04-23T00:00:00Z'],
        'validation':['2025-04-23T00:00:00Z','2025-10-23T00:00:00Z'],
        'evaluation':['2025-10-23T00:00:00Z','2026-10-23T00:00:00Z']}
VAL_WINDOWS=[['2025-04-23T00:00:00Z','2025-06-23T00:00:00Z'],
             ['2025-06-23T00:00:00Z','2025-08-23T00:00:00Z'],
             ['2025-08-23T00:00:00Z','2025-10-23T00:00:00Z']]


def read(path):
    path=Path(path)
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8-sig') as stream:return json.load(stream)


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def near(left,right,atol=1e-8):
    if not np.isclose(float(left),float(right),atol=atol,rtol=1e-10):
        raise AssertionError(f'Independent economic mismatch: {left!r} != {right!r}')


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()).hexdigest()


def write_new(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')


@lru_cache(maxsize=2)
def market_and_features(path):
    path=Path(path)
    portable=read(path.parent/'portable_csv_receipt.json')
    assert sha(path)==portable['csv_gz_sha256']
    assert hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()==portable['uncompressed_csv_sha256']
    frame=pd.read_csv(path,index_col=0,float_precision='round_trip')
    frame.index=pd.to_datetime(frame.index,utc=True)
    validate_market(frame)
    return frame,features(frame)


def validate_market(frame):
    assert list(frame.columns)==['open','high','low','close','volume']
    assert isinstance(frame.index,pd.DatetimeIndex) and frame.index.tz is not None
    assert not frame.index.has_duplicates and frame.index.is_monotonic_increasing
    assert frame.index.equals(pd.date_range(frame.index[0],frame.index[-1],freq='h'))
    assert np.isfinite(frame.to_numpy()).all()
    assert (frame[['open','high','low','close']]>0).all().all() and (frame.volume>=0).all()
    assert (frame.high>=frame[['open','close','low']].max(axis=1)).all()
    assert (frame.low<=frame[['open','close','high']].min(axis=1)).all()


def features(frame):
    """Independent causal ten market features; daily23h close + full24h volume."""
    close=frame.loc[frame.index.hour==23,'close'].copy()
    close.index=close.index.normalize()
    volume=frame.volume.resample('D').sum(min_count=24)
    ret=close.pct_change(fill_method=None)
    values=pd.concat([ret/.1,(close/close.shift(7)-1)/.3,
        (close/close.shift(30)-1)/.5,close/close.shift(90)-1,
        (close/close.shift(180)-1)/2,(close/close.rolling(20).mean()-1)/.2,
        (close/close.rolling(60).mean()-1)/.35,(close/close.rolling(200).mean()-1)/.5,
        ret.rolling(30).std(ddof=1)/.1,(volume/volume.rolling(30).mean()-1)/2],axis=1)
    values.index=values.index+pd.Timedelta(days=1)
    return values.clip(-10,10)


def data_preflight(path):
    market,complete=market_and_features(str(Path(path).resolve()))
    comparisons=[]
    for phase,(start,end) in SPLITS.items():
        start,end=pd.Timestamp(start),pd.Timestamp(end)
        expected=pd.date_range(start,end,freq='h',inclusive='left')
        assert market.loc[(market.index>=start)&(market.index<end)].index.equals(expected)
        days=pd.date_range(start,end,freq='D',inclusive='left')
        assert np.isfinite(complete.loc[days].to_numpy()).all()
        cropped=features(market.loc[market.index<end])
        np.testing.assert_array_equal(complete.loc[days].to_numpy(),cropped.loc[days].to_numpy())
        comparisons.append({'phase':phase,'days':len(days),'hours':len(expected),
            'maximum_input_hour':str(market.loc[market.index<end].index[-1]),'feature_truncation_equal':True})
    # A market-only perturbation in the held-out year cannot alter train/val inputs.
    cutoff=pd.Timestamp(SPLITS['evaluation'][0]); modified=market.copy()
    modified.loc[modified.index>=cutoff,['open','high','low','close']]*=7
    modified.loc[modified.index>=cutoff,'volume']*=11
    changed=features(modified)
    before=complete.index<cutoff
    np.testing.assert_array_equal(complete.loc[before].to_numpy(),changed.loc[before].to_numpy())
    return {'at':datetime.now(timezone.utc).isoformat(),'passed':True,'symbol':SYMBOL,
        'hourly_rows':len(market),'market_csv_sha256':sha(path),'source_sha256':sha(__file__),
        'splits':comparisons,'heldout_market_perturbation_preserves_prior_features':True,
        'no_interpolation_or_cross_quote_data':True,'private_requests':0,'economic_requests':0}


def financial_replay(market,equity,fills,start,end,costs):
    """Rebuild every own cash/ETH state from source opens and hourly closes."""
    start,end=pd.Timestamp(start),pd.Timestamp(end)
    hours=pd.date_range(start,end,freq='h',inclusive='left')
    stamps=pd.DatetimeIndex(pd.to_datetime(equity.timestamp,utc=True))
    assert stamps.equals(hours),'Missing, duplicate or extra equity hour'
    assert np.isfinite(equity[['equity','cash','base_value']].to_numpy()).all()
    fills=fills.copy()
    if len(fills):
        fills.timestamp=pd.to_datetime(fills.timestamp,utc=True)
        assert fills.timestamp.is_monotonic_increasing
        assert ((fills.timestamp>=start)&(fills.timestamp<end)).all()
    cash,eth,fees,slippage,notional=CAPITAL,0.,0.,0.,0.
    rows=[]; trades=list(fills.to_dict('records')); index=0
    for stamp in hours:
        while index<len(trades) and trades[index]['timestamp']==stamp:
            fill=trades[index]; side=fill['side']; quantity=float(fill['qty'])
            assert fill['asset_key']==SYMBOL and side in ('BUY','SELL')
            assert fill['reason'] in ('target_increase','target_reduction')
            assert (side=='BUY' and stamp.hour==1) or (side=='SELL' and stamp.hour==0)
            assert np.isfinite(quantity) and quantity>0
            near(quantity/.0001,round(quantity/.0001),atol=1e-7)
            reference=float(market.at[stamp,'open'])
            price=reference*(1+costs['slippage'] if side=='BUY' else 1-costs['slippage'])
            value=quantity*price; fee=value*costs['fee']
            assert value>=5-1e-8,'A newly submitted order is below the declared minimum'
            for name,number in [('reference_price',reference),('price',price),('notional',value),('fee',fee)]:near(fill[name],number)
            if side=='BUY':cash-=value+fee;eth+=quantity
            else:
                assert quantity<=eth+1e-12,'A sell used inventory outside this account'
                cash+=value-fee;eth-=quantity
                if eth<=1e-14:eth=0.
            assert cash>=-1e-8 and eth>=0,'Borrowed cash or negative inventory'
            near(fill['cash_after'],cash);near(fill['quantity_after'],eth,atol=1e-10)
            fees+=fee;slippage+=quantity*abs(price-reference);notional+=value;index+=1
        base=eth*float(market.at[stamp,'close'])
        rows.append((cash+base,cash,eth,base))
    assert index==len(trades),'A fill was not aligned to an admitted market hour'
    own=np.asarray(rows,dtype=float);nav=own[:,0]
    error=float(np.max(np.abs(nav-equity.equity.to_numpy())))
    assert error<1e-8
    np.testing.assert_allclose(own[:,1],equity.cash.to_numpy(),atol=1e-8,rtol=1e-10)
    np.testing.assert_allclose(own[:,3],equity.base_value.to_numpy(),atol=1e-8,rtol=1e-10)
    peaks=np.maximum.accumulate(np.r_[CAPITAL,nav])[1:]
    dd=nav/peaks-1
    if 'drawdown' in equity:np.testing.assert_allclose(dd,equity.drawdown.to_numpy(),atol=1e-10,rtol=1e-10)
    daily=pd.Series(nav,index=hours).resample('D').last()
    dr=daily.pct_change();dr.iloc[0]=daily.iloc[0]/CAPITAL-1
    sd=float(dr.std(ddof=1));sharpe=float(dr.mean()/sd*np.sqrt(365)) if sd>1e-15 else None
    liquidation=own[-1,1]+own[-1,3]*(1-costs['slippage'])*(1-costs['fee'])
    return {'net_return':float(nav[-1]/CAPITAL-1),'max_drawdown':float(dd.min()),
        'final_equity':float(nav[-1]),'final_cash':float(own[-1,1]),'final_base_value':float(own[-1,3]),
        'fees':fees,'slippage_cost':slippage,'total_notional':notional,'turnover':notional/CAPITAL,
        'net_liquidation_equity':liquidation,'net_liquidation_return':liquidation/CAPITAL-1,
        'sharpe_daily':sharpe,'fills':len(fills),'observed_hours':len(hours),
        'maximum_equity_absolute_error':error},own,peaks


def observation_audit(market_features,actions,start,end,own,peaks):
    start,end=pd.Timestamp(start),pd.Timestamp(end)
    days=pd.date_range(start,end,freq='D',inclusive='left')
    assert [pd.Timestamp(a.get('date',a.get('timestamp'))) for a in actions]==list(days)
    max_error=0.
    for number,(day,row) in enumerate(zip(days,actions)):
        if number==0:wallet=np.array([0.,1.,0.])
        else:
            j=24*number-1;nav=own[j,0]
            wallet=np.array([own[j,3]/nav,own[j,1]/nav,max(0.,1-nav/peaks[j])])
        expected=np.clip(np.r_[market_features.loc[day].to_numpy(),wallet],-10,10).astype(np.float32)
        actual=np.asarray(row.get('observation',row.get('obs')),dtype=np.float32)
        assert actual.shape==(13,) and np.isfinite(actual).all()
        difference=float(np.max(np.abs(actual-expected)));max_error=max(max_error,difference)
        assert difference<2e-6,'Causal market or own-state observation differs'
        raw=np.asarray(row['action'],dtype=float)
        assert raw.shape==(1,) and np.isfinite(raw).all() and abs(raw[0])<=1+1e-6
        target=.95*max(float(np.clip(raw[0],-1,1)),0.)
        np.testing.assert_allclose(row['target_weights'],[target,1-target],atol=1e-12,rtol=0)
    return {'observations':len(actions),'maximum_observation_absolute_error':max_error}


def adaptive_trace_audit(rows,tau,window=512):
    """Independently reconstruct the exact error-EMA and native TTUR predicate."""
    previous=1.;actor_total=alpha_total=0;actor_window=0;rates=[];lambdas=[]
    for index,row in enumerate(rows):
        local=index%window
        if local==0:actor_window=0
        loss=float(row['critic_loss']);assert math.isfinite(loss) and loss>=0
        after=tau*previous+(1-tau)*loss
        reliability=math.exp(-after**2)
        threshold=1/(2-reliability)
        before_ratio=actor_window/(local+1)
        update=before_ratio<threshold
        assert row['update_t']==local and row['window_index']==index//window
        near(row['ema_before'],previous,1e-10);near(row['ema_after'],after,1e-10)
        near(row['tau'],tau,1e-15);near(row['reliable_lambda'],reliability,1e-10)
        near(row['threshold_ratio'],threshold,1e-10);near(row['actor_ratio_before'],before_ratio,1e-10)
        assert row['actor_count_window_before']==actor_window and bool(row['actor_updated'])==update
        if update:actor_window+=1;actor_total+=1
        alpha_total+=1
        assert row['actor_count_window_after']==actor_window
        assert row['critic_optimizer_steps_total']==index+1
        assert row['actor_optimizer_steps_total']==actor_total
        assert row['alpha_optimizer_steps_total']==alpha_total
        if 'global_critic_update_index' in row:assert row['global_critic_update_index']==index
        if 'env_step' in row:assert row['env_step']==513+index
        for tag in ('critic','entropy'):
            if tag+'_grad_finite' in row:
                assert row[tag+'_grad_finite'] is True
                assert math.isfinite(row[tag+'_grad_norm']) and row[tag+'_grad_norm']>=0
        if 'actor_grad_finite' in row:
            if update:assert row['actor_grad_finite'] is True and math.isfinite(row['actor_grad_norm']) and row['actor_grad_norm']>=0
            else:assert row['actor_grad_finite'] is None and row['actor_grad_norm'] is None
        previous=after;lambdas.append(reliability);rates.append(update)
    assert rows
    return {'passed':True,'critic_updates':len(rows),'actor_updates':actor_total,'alpha_updates':alpha_total,
        'actor_skips':len(rows)-actor_total,'final_ema':previous,
        'lambda_min':min(lambdas),'lambda_max':max(lambdas),'lambda_nonconstant':max(lambdas)>min(lambdas)}


def stability(rows):
    """Distribution metrics, not a winner-picked checkpoint or market probability."""
    values=np.array([r['net_return'] for r in rows],float)
    dd=np.array([abs(r['max_drawdown']) for r in rows],float)
    assert len(values) and np.isfinite(values).all() and np.isfinite(dd).all()
    q=np.quantile(values,[.1,.25,.5,.75,.9]);dq=np.quantile(dd,[.5,.9])
    return {'seeds':len(rows),'mean_return':float(values.mean()),'median_return':float(q[2]),
        'std_return':float(values.std(ddof=1)) if len(values)>1 else None,'iqr_return':float(q[3]-q[1]),
        'p10_return':float(q[0]),'p90_return':float(q[4]),'min_return':float(values.min()),'max_return':float(values.max()),
        'positive_seeds':int(np.sum(values>0)),'negative_seeds':int(np.sum(values<0)),
        'median_drawdown':float(dq[0]),'p90_drawdown':float(dq[1]),'worst_drawdown':float(dd.max()),
        'same_market_history_not_independent_market_trials':True}


def expected_matrix(phase,selected=None):
    assert phase in ('tuning','final')
    candidates={'tau099':.99,'tau0995':.995,'tau0999':.999}
    if phase=='tuning':
        definitions=[('modsac',c,s) for c in candidates for s in range(100,105)]
        windows={'validation':SPLITS['validation'],**{f'sub{i}':v for i,v in enumerate(VAL_WINDOWS)}}
    else:
        assert selected in candidates
        definitions=[(a,'baseline' if a=='sac' else selected,s) for a in ('sac','modsac') for s in range(30)]
        windows={key:SPLITS[key] for key in ('validation','evaluation')}
    return {f'{phase}__{scenario}__{a}__{c}__seed{s}__{wid}':{
        'phase':phase,'algorithm':a,'candidate':c,'seed':s,'scenario':scenario,'window_id':wid,
        'start':window[0],'end_exclusive':window[1]}
        for a,c,s in definitions for scenario in COSTS for wid,window in windows.items()}


def audit_case(task):
    directory,expected,hourly,model_directory,protocol_sha=task
    directory,model_directory=Path(directory),Path(model_directory)
    summary,meta,execution,repeat=(read(directory/name) for name in ('summary.json','metadata.json','execution.json','repeat_audit.json'))
    manifest=read(model_directory/'manifest.json')
    assert manifest['protocol_sha256']==protocol_sha
    assert manifest['model_sha256']==sha(model_directory/manifest['model_file'])==summary['model_sha256']
    assert sha(model_directory/'manifest.json')==summary['model_manifest_sha256']
    for key in ('phase','algorithm','candidate','seed','scenario','window_id'):
        assert summary[key]==expected[key]
    for key in ('start','end_exclusive'):assert pd.Timestamp(summary[key])==pd.Timestamp(expected[key])
    assert summary['symbol']==SYMBOL and summary['quote']=='FDUSD' and summary['initial_capital']==CAPITAL
    assert not summary['protective_stop'] and not summary['risk_locked'] and not summary['training_performed']
    assert not meta['protective_stop'] and not meta['risk_locked'] and meta['risk_events']==[]
    assert meta['cash_symbol']=='FDUSD' and meta['pair']==SYMBOL and meta['observation_dim']==13 and meta['action_dim']==1
    assert meta['filters_enabled'] and meta['filter_assumptions']=={'step_size':'0.0001','min_qty':'0.0001','min_notional':'5','tick_size':'0.01'}
    assert not meta['historical_filter_reconstruction']
    assert execution['model_sha256_before']==execution['model_sha256_after']==manifest['model_sha256']
    assert execution['parameter_sha256_before']==execution['parameter_sha256_after']==manifest['parameter_sha256']
    assert execution['device']=='cpu' and not execution['gpu_initialized'] and not execution['training_performed']
    assert execution['private_requests']==execution['real_orders']==0
    assert repeat['passed'] and repeat['fresh_executions']==2 and repeat['actions_equal']
    assert repeat['fingerprints']==read(directory/'fingerprints.json')
    market,ten=market_and_features(str(Path(hourly).resolve()))
    equity=pd.read_csv(directory/'equity_1h.csv.gz',float_precision='round_trip')
    fills=pd.read_csv(directory/'fills.csv',float_precision='round_trip')
    costs=COSTS[expected['scenario']]
    near(meta['fee_rate'],costs['fee']);near(meta['slippage'],costs['slippage'])
    result,own,peaks=financial_replay(market,equity,fills,expected['start'],expected['end_exclusive'],costs)
    for key in ('net_return','max_drawdown','final_equity','final_cash','final_base_value','fees','slippage_cost',
                'total_notional','turnover','net_liquidation_equity','net_liquidation_return'):
        near(summary[key],result[key])
    assert summary['fills']==result['fills'] and summary['observed_hours']==result['observed_hours']
    if result['sharpe_daily'] is None:assert summary['sharpe_daily'] is None
    else:near(summary['sharpe_daily'],result['sharpe_daily'])
    near(summary['average_exposure'],float(np.mean(own[:,3]/own[:,0])))
    actions=read(directory/'actions.json')
    observations=observation_audit(ten,actions,expected['start'],expected['end_exclusive'],own,peaks)
    for row in actions:
        if 'observation_sha256' in row:
            assert hashlib.sha256(np.asarray(row['observation'],dtype='<f4').tobytes()).hexdigest()==row['observation_sha256']
    monthly=pd.read_csv(directory/'monthly_returns.csv')
    near(np.prod(1+monthly['return'].to_numpy())-1,result['net_return'])
    return {'run_id':directory.name,'passed':True,**result,**observations,
        'model_sha256':manifest['model_sha256'],'zero_fills':len(fills)==0,
        'average_exposure':float(np.mean(own[:,3]/own[:,0])),
        'active_hours':int(np.sum(own[:,3]>1e-9)),
        'summary_sha256':sha(directory/'summary.json'),'execution_sha256':sha(directory/'execution.json')}


def recompute_selection(rows):
    expected=expected_matrix('tuning')
    assert len(rows)==len(expected)==120 and {r['run_id'] for r in rows}==set(expected)
    by={r['run_id']:r for r in rows}
    for identity,wanted in expected.items():
        row=by[identity]
        for key in ('phase','algorithm','candidate','seed','scenario','window_id'):assert row[key]==wanted[key]
        assert pd.Timestamp(row['start'])==pd.Timestamp(wanted['start']) and pd.Timestamp(row['end_exclusive'])==pd.Timestamp(wanted['end_exclusive'])
    metrics={}
    order=('tau0995','tau099','tau0999')
    for candidate in order:
        base=[by[f'tuning__base__modsac__{candidate}__seed{s}__validation'] for s in range(100,105)]
        stress=[by[f'tuning__stress__modsac__{candidate}__seed{s}__validation'] for s in range(100,105)]
        utility=np.array([r['net_return']-abs(r['max_drawdown']) for r in base],float)
        metrics[candidate]={'utilities':utility.tolist(),
            'robust_score':float(np.median(utility)-.25*(np.quantile(utility,.75)-np.quantile(utility,.25))),
            'positive_base_seeds':sum(r['net_return']>0 for r in base),
            'stress_median_return':float(np.median([r['net_return'] for r in stress])),
            'stress_p90_drawdown':float(np.quantile([abs(r['max_drawdown']) for r in stress],.9)),
            'subwindow_median_utilities':[float(np.median([by[f'tuning__base__modsac__{candidate}__seed{s}__sub{i}']['net_return']-
                abs(by[f'tuning__base__modsac__{candidate}__seed{s}__sub{i}']['max_drawdown']) for s in range(100,105)])) for i in range(3)]}
    default=metrics['tau0995'];gates={};eligible=[]
    for c,metric in metrics.items():
        gates[c]={'score_improvement':metric['robust_score']>=default['robust_score']+.01,
            'paired_better_seeds':sum(a>b for a,b in zip(metric['utilities'],default['utilities']))>=3,
            'positive_base_seeds':metric['positive_base_seeds']>=3,
            'stress_nonnegative':metric['stress_median_return']>=0,
            'stress_drawdown':metric['stress_p90_drawdown']<=default['stress_p90_drawdown']+.02,
            'nonworse_subwindows':sum(a>=b for a,b in zip(metric['subwindow_median_utilities'],default['subwindow_median_utilities']))>=2}
        if c!='tau0995' and all(gates[c].values()):eligible.append(c)
    selected=sorted(eligible,key=lambda c:(-metrics[c]['robust_score'],order.index(c)))[0] if eligible else 'tau0995'
    return {'candidate':selected,'critic_tau':{'tau099':.99,'tau0995':.995,'tau0999':.999}[selected],
        'fallback_to_default':not bool(eligible),'uses_evaluation':False,'seed_selection':False,
        'metrics':metrics,'gates':gates,'eligible_alternatives':eligible,'fallback_is_profitability_approval':False}


def audit_training(task):
    directory,expected,protocol_sha,dataset_sha,hourly=task
    directory=Path(directory)
    manifest,record,complete=(read(directory/name) for name in ('manifest.json','record.json','complete.json'))
    assert complete['passed'] and complete['manifest_sha256']==sha(directory/'manifest.json')
    assert complete['record_sha256']==sha(directory/'record.json')
    for name,digest in complete['files_sha256'].items():assert sha(directory/name)==digest
    for key in ('phase','algorithm','candidate','seed'):assert manifest[key]==expected[key]
    assert manifest['protocol_sha256']==protocol_sha and manifest['dataset_sha256']==dataset_sha
    assert manifest['symbol']==manifest['trained_symbol']==SYMBOL and manifest['feature_version']=='eth-fdusd-daily13-v1'
    assert manifest['capital']==200 and not manifest['protective_stop'] and not manifest['live_authorization']
    assert manifest['training_budget']==32768 and manifest['training_window']==SPLITS['train']
    assert manifest['training_costs']==COSTS['base'] and manifest['new_training'] is True
    assert sha(directory/manifest['model_file'])==manifest['model_sha256']==record['model_sha256']
    assert sha(directory/'manifest.json')==record['manifest_sha256']
    assert pd.Timestamp(record['maximum_input_hour'])==pd.Timestamp(SPLITS['train'][1])-pd.Timedelta(hours=1)
    counters=record['counters']
    assert counters['environment_steps']==32768 and counters['critic_updates']==32256
    assert counters['entropy_updates']==32256 and counters['replay_size']==32768 and counters['truncations']==1024
    assert 0<counters['actor_updates']<=32256
    episodes=record['training_episodes']
    completed=[e for e in episodes if e['completed_steps']==32]
    assert len(completed)==1024 and sum(e['completed_steps'] for e in episodes)==32768
    for e in episodes:
        start,end=pd.Timestamp(e['start']),pd.Timestamp(e['end_exclusive'])
        assert start==start.normalize() and end-start==pd.Timedelta(days=32)
        assert pd.Timestamp(SPLITS['train'][0])<=start<end<=pd.Timestamp(SPLITS['train'][1])
        assert not e['terminated']
        if e['completed_steps']==32:assert e['truncated'] and pd.Timestamp(e['completed_until'])==end
        else:assert e['completed_steps']==0 and not e['truncated']
    replay_receipt=training_replay_audit(directory,manifest,record,completed,hourly)
    with np.load(directory/'action_parity.npz',allow_pickle=False) as data:
        obs,gpu,cpu=(data[k] for k in ('observations','gpu_actions','cpu_actions'))
    assert obs.ndim==2 and obs.shape[1]==13 and len(obs)==65
    assert np.isfinite(obs).all() and np.isfinite(cpu).all() and np.isfinite(gpu).all()
    parity=float(np.max(np.abs(cpu-gpu)))
    assert parity<=2e-6;near(parity,manifest['cpu_gpu_max_action_error'],1e-12)
    trace_result=None
    if expected['algorithm']=='sac':
        assert expected['candidate']=='baseline' and counters['actor_updates']==32256
        for key in ('actor_optimizer_steps','critic_optimizer_steps','entropy_optimizer_steps'):assert counters[key]==[32256]
        recipe=manifest['recipe']
        assert recipe['learning_rate']==.0003 and recipe['gamma']==.995 and recipe['policy_kwargs']=={'net_arch':[128,128]}
        assert recipe['batch_size']==128 and recipe['buffer_size']==100000 and recipe['learning_starts']==512
        assert recipe['tau']==.005 and recipe['train_freq']==recipe['gradient_steps']==1 and recipe['ent_coef']=='auto'
    else:
        tau={'tau099':.99,'tau0995':.995,'tau0999':.999}[expected['candidate']]
        assert manifest['upstream_commit']=='24228304867bdc80165de435a598ef90b1893598'
        assert manifest['recipe']['critic_tau']==tau and manifest['recipe']['net_dims']==[128,128]
        with gzip.open(directory/'update_trace.jsonl.gz','rt',encoding='utf-8') as stream:trace=[json.loads(line) for line in stream]
        assert len(trace)==32256
        trace_result=adaptive_trace_audit(trace,tau,512)
        assert trace_result['actor_updates']==counters['actor_updates'] and trace_result['alpha_updates']==counters['entropy_updates']
        near(trace_result['final_ema'],counters['critic_value'],1e-10)
        assert trace_result['lambda_nonconstant'] and trace_result['actor_skips']>0
        for tag,count,optimizer in [('critic',32256,'critic_adam_steps'),('actor',counters['actor_updates'],'actor_adam_steps'),('entropy',32256,'entropy_adam_steps')]:
            assert counters[optimizer]==[count]
            observed=sum((r.get(tag+'_grad_norm') or 0)>0 for r in trace)
            assert counters['gradient_nonzero_steps'][tag]==observed and observed>0
        mod_record=read(directory/'mod_training_record.json')
        assert mod_record['trace_sha256']==sha(directory/'update_trace.jsonl.gz') and mod_record['counters']==counters
    return {'passed':True,'phase':expected['phase'],'algorithm':expected['algorithm'],'candidate':expected['candidate'],
        'seed':expected['seed'],'environment_steps':32768,'training_complete_episodes':1024,
        'episode_schedule_sha256':canonical([(e['start'],e['end_exclusive']) for e in completed]),
        'actor_updates':counters['actor_updates'],'critic_updates':32256,'cpu_gpu_action_max_error':parity,
        'model_sha256':manifest['model_sha256'],'manifest_sha256':sha(directory/'manifest.json'),
        'trace':trace_result,'replay':replay_receipt}


def training_replay_audit(directory,manifest,record,completed,hourly):
    """Check actual persisted training samples, including time-limit bootstrap."""
    import io
    import pickle
    import zipfile
    import torch
    directory=Path(directory);size=32768
    def adam_steps(optimizer):
        return sorted({int(value['step'].item()) for value in optimizer['state'].values() if 'step' in value})
    if manifest['algorithm']=='modsac':
        checkpoint=torch.load(directory/manifest['model_file'],map_location='cpu',weights_only=True)
        assert checkpoint['counters']==record['counters'] and checkpoint['seed']==manifest['seed']
        assert checkpoint['identity']['symbol']==SYMBOL and checkpoint['identity']['capital_quote']==200
        assert checkpoint['identity']['training_start']==str(pd.Timestamp(SPLITS['train'][0]))
        assert checkpoint['identity']['training_end']==str(pd.Timestamp(SPLITS['train'][1]))
        assert checkpoint['exact_resume_available'] and checkpoint['collector_state'] is not None
        replay=checkpoint['replay'];assert replay['cur_size']==replay['writes']==size
        assert replay['timeouts']==1024 and replay['terminals']==0 and replay['samples_drawn']==32256*128
        arrays=[value.numpy() for value in replay['arrays']]
        obs,action,rewards,undone,unmask,nxt=arrays
        assert np.array_equal(undone,np.ones((size,1),dtype=np.float32))
        assert np.array_equal(unmask,np.ones((size,1),dtype=np.float32))
        assert adam_steps(checkpoint['optimizers']['cri_optimizer'])==[32256]
        assert adam_steps(checkpoint['optimizers']['act_optimizer'])==[record['counters']['actor_updates']]
        assert adam_steps(checkpoint['optimizers']['alpha_optim'])==[32256]
        q_heads={key.split('.')[0] for key in checkpoint['modules']['cri'] if key.startswith('decoder_q')}
        assert len(q_heads)==8
        assert checkpoint['contract']['target_entropy']==0. and checkpoint['contract']['critic_heads']==8
    else:
        with (directory/'replay_buffer.pkl').open('rb') as stream:replay=pickle.load(stream)
        assert replay.pos==size and not replay.full and replay.buffer_size==100000
        obs=replay.observations[:size,0];nxt=replay.next_observations[:size,0]
        action=replay.actions[:size,0];rewards=replay.rewards[:size,0]
        timeout=replay.timeouts[:size,0];done=replay.dones[:size,0]
        expected_timeout=np.zeros(size,dtype=np.float32);expected_timeout[31::32]=1
        np.testing.assert_array_equal(timeout,expected_timeout);np.testing.assert_array_equal(done,expected_timeout)
        with zipfile.ZipFile(directory/manifest['model_file']) as archive:
            for file,count in [('actor.optimizer.pth',32256),('critic.optimizer.pth',32256),('ent_coef_optimizer.pth',32256)]:
                optimizer=torch.load(io.BytesIO(archive.read(file)),map_location='cpu',weights_only=True)
                assert adam_steps(optimizer)==[count]
    assert obs.shape==nxt.shape==(size,13) and action.shape==(size,1)
    assert np.isfinite(obs).all() and np.isfinite(nxt).all() and np.isfinite(rewards).all() and np.isfinite(action).all()
    assert (np.abs(action)<=1).all()
    _,ten=market_and_features(str(Path(hourly).resolve()))
    days=pd.DatetimeIndex([day for e in completed for day in pd.date_range(e['start'],e['end_exclusive'],freq='D',inclusive='left')])
    assert len(days)==size
    expected=ten.loc[days].to_numpy(dtype=np.float32)
    next_expected=ten.loc[days+pd.Timedelta(days=1)].to_numpy(dtype=np.float32)
    assert np.max(np.abs(obs[:,:10]-expected))<2e-6
    assert np.max(np.abs(nxt[:,:10]-next_expected))<2e-6,'Terminal next observation was replaced with reset/future state'
    initial=obs[::32,10:]
    np.testing.assert_allclose(initial,np.tile([0.,1.,0.],(1024,1)),atol=2e-6,rtol=0)
    np.testing.assert_allclose(obs[:,10]+obs[:,11],np.ones(size),atol=2e-6,rtol=0)
    np.testing.assert_allclose(nxt[:,10]+nxt[:,11],np.ones(size),atol=2e-6,rtol=0)
    assert (obs[:,10:]>=-2e-6).all() and (nxt[:,10:]>=-2e-6).all()
    return {'passed':True,'actual_samples_checked':size,'actual_timeouts':1024,'terminal_next_observations_checked':1024,
        'replay_market_inputs_match_causal_training_calendar':True,'time_limit_bootstrap_preserved':True,
        'no_validation_or_evaluation_samples':True,'checkpoint_optimizer_states_checked':True}


def verify_protocol(output):
    output=Path(output);protocol=read(output/'protocol.json');plan=protocol['plan']
    assert read(output/'protocol_receipt.json')['protocol_sha256']==sha(output/'protocol.json')
    assert protocol['plan_sha256']==sha(output/'study_plan.json') and read(output/'study_plan.json')==plan
    assert plan['symbol']==SYMBOL and plan['capital']==CAPITAL and plan['splits']==SPLITS and plan['costs']==COSTS
    assert plan['validation_subwindows']==VAL_WINDOWS
    assert plan['tuning_seeds']==list(range(100,105)) and plan['final_seeds']==list(range(30))
    assert plan['mod_candidates']=={'tau099':.99,'tau0995':.995,'tau0999':.999} and plan['default_mod_candidate']=='tau0995'
    assert plan['steps']==32768 and plan['episode_days']==32 and plan['training_costs']==COSTS['base']
    assert plan['cash_floor']==.05 and plan['max_asset_weight']==.95 and plan['rebalance_band']==.025 and plan['reward_drawdown_penalty']==.25
    assert plan['train_native_ethfdusd_for_both'] and plan['no_train_validation_merge']
    assert not plan['selection_uses_evaluation'] and not plan['seed_selection'] and not plan['protective_stop']
    assert plan['simulation_only'] and not plan['production_deployment_authorized'] and plan['real_orders']==plan['private_requests']==0
    assert plan['test_year_already_observed'] and not plan['fresh_holdout']
    assert plan['mod_difference']['actor_update_window']==512 and plan['mod_difference']['num_q_heads']==8 and plan['mod_difference']['target_entropy']==0
    assert plan['upstream_commit']==protocol['vendor']['commit']=='24228304867bdc80165de435a598ef90b1893598'
    for name,digest in protocol['source_sha256'].items():assert sha(output/'frozen_source'/name)==digest
    dataset=Path(protocol['dataset']['directory'])
    assert sha(dataset/'dataset.pkl.gz')==protocol['dataset']['dataset_sha256']
    assert sha(dataset/'manifest.json')==protocol['dataset']['manifest_sha256']
    vendor=Path(protocol['vendor']['directory'])
    for name,digest in (protocol['vendor']['files_sha256']|protocol['vendor']['license_sha256']).items():assert sha(vendor/name)==digest
    return protocol


def repair_smoke_audit(directory):
    """Read an actual short native training trace/checkpoint, not a fabricated loss."""
    import torch
    directory=Path(directory)
    manifest,record=read(directory/'manifest.json'),read(directory/'record.json')
    assert manifest['algorithm']=='modsac' and manifest['training_budget']>512
    assert manifest['model_sha256']==sha(directory/manifest['model_file'])==record['model_sha256']
    with gzip.open(directory/'update_trace.jsonl.gz','rt',encoding='utf-8') as stream:rows=[json.loads(line) for line in stream]
    assert len(rows)==manifest['training_budget']-512
    checked=adaptive_trace_audit(rows,manifest['recipe']['critic_tau'],512)
    assert checked['lambda_nonconstant'] and checked['actor_skips']>0
    checkpoint=torch.load(directory/manifest['model_file'],map_location='cpu',weights_only=True)
    assert checkpoint['counters']==record['counters']
    assert checked['actor_updates']==record['counters']['actor_updates']
    assert checked['critic_updates']==record['counters']['critic_updates']
    near(checked['final_ema'],record['counters']['critic_value'],1e-10)
    with np.load(directory/'action_parity.npz',allow_pickle=False) as data:
        error=float(np.max(np.abs(data['gpu_actions']-data['cpu_actions'])))
        assert error<=2e-6
    return {'at':datetime.now(timezone.utc).isoformat(),'passed':True,'role':'Actual short native training, not strategy return evidence',
        'algorithm':'modsac','seed':manifest['seed'],'environment_steps':manifest['training_budget'],
        'trace':checked,'trace_sha256':sha(directory/'update_trace.jsonl.gz'),
        'model_sha256':manifest['model_sha256'],'record_sha256':sha(directory/'record.json'),
        'cpu_gpu_action_max_error':error,'auditor_source_sha256':sha(__file__),
        'private_requests':0,'economic_requests':0,'full_year_performance_validated':False}


def audit_study(output,hourly,phase,workers=20):
    output=Path(output).resolve();protocol=verify_protocol(output);protocol_sha=sha(output/'protocol.json')
    selection=None
    if phase=='final':
        selection=read(output/'selection.json')
        assert read(output/'selection_receipt.json')['selection_sha256']==sha(output/'selection.json')
        assert read(output/'selection_receipt.json')['created_before_final_fit']
        assert selection['protocol_sha256']==protocol_sha and selection['validation_summary_sha256']==sha(output/'tuning_summary.json')
        independently_selected=recompute_selection(read(output/'tuning_summary.json'))
        for key,value in independently_selected.items():
            if key=='eligible_alternatives':assert set(selection[key])==set(value)
            else:assert selection[key]==value
        assert pd.Timestamp(selection['at'])<=pd.Timestamp(read(output/'final_fit_start.json')['at'])
    matrix=expected_matrix(phase,selection['candidate'] if selection else None)
    summaries=read(output/(phase+'_summary.json'))
    assert {r['run_id'] for r in summaries}==set(matrix) and len(summaries)==len(matrix)
    completion=read(output/(phase+'_evaluation_complete.json'))
    assert completion['passed'] and completion['accounts']==len(matrix)
    assert completion['summary_sha256']==sha(output/(phase+'_summary.json')) and completion['protocol_sha256']==protocol_sha
    definitions={(r['algorithm'],r['candidate'],r['seed']) for r in matrix.values()}
    models=[];cases=[]
    for algorithm,candidate,seed in sorted(definitions):
        folder=output/'models'/phase/algorithm/candidate/f'seed{seed}'
        models.append((str(folder),{'phase':phase,'algorithm':algorithm,'candidate':candidate,'seed':seed},protocol_sha,protocol['dataset']['dataset_sha256'],str(Path(hourly).resolve())))
    for identity,row in matrix.items():
        directory=output/'accounts'/identity
        assert read(directory/'summary.json')==next(r for r in summaries if r['run_id']==identity)
        folder=output/'models'/phase/row['algorithm']/row['candidate']/f'seed{row["seed"]}'
        cases.append((str(directory),row,str(Path(hourly).resolve()),str(folder),protocol_sha))
    with ProcessPoolExecutor(max_workers=min(workers,len(models))) as pool:model_results=list(pool.map(audit_training,models))
    with ProcessPoolExecutor(max_workers=min(workers,len(cases))) as pool:case_results=list(pool.map(audit_case,cases))
    paired=[]
    if phase=='final':
        lookup={(r['algorithm'],r['seed']):r for r in model_results}
        for seed in range(30):
            a,b=lookup[('sac',seed)],lookup[('modsac',seed)]
            paired.append({'seed':seed,'completed_episode_schedule_equal':a['episode_schedule_sha256']==b['episode_schedule_sha256']})
    distributions=[]
    for algorithm in ('sac','modsac') if phase=='final' else ('modsac',):
        for scenario in COSTS:
            selected=[r for r in summaries if r['algorithm']==algorithm and r['scenario']==scenario and r['window_id']=='evaluation']
            if selected:
                assert {r['seed'] for r in selected}==set(range(30))
                row=stability(selected)
                row.update(algorithm=algorithm,scenario=scenario,window_id='evaluation',zero_fill_models=sum(r['fills']==0 for r in selected),
                    median_average_exposure=float(np.median([r['average_exposure'] for r in selected])))
                distributions.append(row)
    receipt={'at':datetime.now(timezone.utc).isoformat(),'passed':True,'phase':phase,'accounts':len(cases),'models':len(models),
        'model_checks':model_results,'case_checks':case_results,'paired_training_episodes':paired,
        'all_final_paired_training_episodes_equal':all(p['completed_episode_schedule_equal'] for p in paired) if paired else None,
        'observed_hours':sum(r['observed_hours'] for r in case_results),'observations':sum(r['observations'] for r in case_results),
        'fills_checked':sum(r['fills'] for r in case_results),'stability':distributions,
        'maximum_equity_absolute_error':max(r['maximum_equity_absolute_error'] for r in case_results),
        'maximum_observation_absolute_error':max(r['maximum_observation_absolute_error'] for r in case_results),
        'protocol_sha256':protocol_sha,'summary_sha256':sha(output/(phase+'_summary.json')),
        'auditor_source_sha256':sha(__file__),'private_requests':0,'economic_requests':0,
        'claims':{'financial_summary_independently_rebuilt':True,'all13_observations_independently_rebuilt':True,
            'trace_ema_and_actual_actor_gate_rebuilt':True,'costs_and_lot_minimum_checked':True,
            'same_history_seeds_not_independent_market_trials':True,'fresh_holdout':False,'live_authorization':False}}
    if selection:receipt['selection_sha256']=sha(output/'selection.json')
    write_new(output/('independent_'+phase+'_audit.json'),receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hourly',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--phase',choices=('tuning','final'),default='final')
    parser.add_argument('--workers',type=int,default=20)
    parser.add_argument('--repair-smoke-model',type=Path)
    args=parser.parse_args()
    if args.repair_smoke_model:
        receipt=repair_smoke_audit(args.repair_smoke_model)
        write_new(args.output,receipt)
        print(json.dumps(receipt,ensure_ascii=False))
    elif args.preflight_only:
        receipt=data_preflight(args.hourly)
        write_new(args.output,receipt)
        print(json.dumps(receipt,ensure_ascii=False))
    else:
        receipt=audit_study(args.output,args.hourly,args.phase,args.workers)
        print(json.dumps({k:v for k,v in receipt.items() if k not in ('model_checks','case_checks')},ensure_ascii=False))


if __name__=='__main__':main()
