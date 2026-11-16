import copy
import math

import numpy as np
import pandas as pd
import pytest

from sac_runtime.modsac_audit import adaptive_trace_audit,expected_matrix,features,financial_replay,observation_audit,recompute_selection,stability,validate_market


def sample_market(days=240):
    index=pd.date_range('2024-01-01',periods=days*24,freq='h',tz='UTC')
    price=1000+np.sin(np.arange(len(index))/80)*30+np.arange(len(index))*.01
    return pd.DataFrame({'open':price,'high':price+5,'low':price-5,'close':price+1,'volume':100+np.arange(len(index))%19},index=index)


def flat_case():
    market=sample_market();start=market.index[220*24];end=start+pd.Timedelta(days=2)
    hours=pd.date_range(start,end,freq='h',inclusive='left')
    equity=pd.DataFrame({'timestamp':hours,'equity':200.,'cash':200.,'base_value':0.,'drawdown':0.})
    fills=pd.DataFrame(columns=['timestamp','side','qty'])
    values=features(market)
    actions=[{'date':str(day),'observation':np.r_[values.loc[day].to_numpy(),[0.,1.,0.]].astype(np.float32).tolist(),
              'action':[-1.],'target_weights':[0.,1.]} for day in pd.date_range(start,end,freq='D',inclusive='left')]
    return market,start,end,equity,fills,actions


def trace(losses,tau=.995,window=8):
    out=[];ema=1.;total=0;within=0
    for i,loss in enumerate(losses):
        local=i%window
        if not local:within=0
        after=tau*ema+(1-tau)*loss
        lam=math.exp(-after*after);threshold=1/(2-lam);ratio=within/(local+1);update=ratio<threshold
        old=within
        if update:within+=1;total+=1
        out.append({'update_t':local,'window_index':i//window,'critic_loss':loss,'ema_before':ema,'ema_after':after,'tau':tau,
            'reliable_lambda':lam,'threshold_ratio':threshold,'actor_ratio_before':ratio,'actor_count_window_before':old,
            'actor_count_window_after':within,'actor_updated':update,'critic_optimizer_steps_total':i+1,
            'actor_optimizer_steps_total':total,'alpha_optimizer_steps_total':i+1})
        ema=after
    return out


def test_market_validation_rejects_missing_hour_and_future_perturbation_is_causal():
    frame=sample_market();validate_market(frame)
    with pytest.raises(AssertionError):validate_market(frame.drop(frame.index[25]))
    cutoff=frame.index[220*24];left=features(frame)
    modified=frame.copy();modified.loc[modified.index>=cutoff]*=9
    right=features(modified)
    np.testing.assert_array_equal(left.loc[left.index<cutoff].to_numpy(),right.loc[right.index<cutoff].to_numpy())


def test_flat_ledger_and_all_thirteen_observations_are_independently_checked():
    market,start,end,equity,fills,actions=flat_case()
    metrics,own,peaks=financial_replay(market,equity,fills,start,end,{'fee':.001,'slippage':.0002})
    assert metrics['net_return']==metrics['max_drawdown']==0
    assert metrics['observed_hours']==48
    assert observation_audit(features(market),actions,start,end,own,peaks)['maximum_observation_absolute_error']==0
    actions[0]['observation'][10]=.2
    with pytest.raises(AssertionError,match='observation differs'):observation_audit(features(market),actions,start,end,own,peaks)


def test_missing_equity_hour_cannot_pass():
    market,start,end,equity,fills,_=flat_case()
    with pytest.raises(AssertionError,match='equity hour'):financial_replay(market,equity.iloc[:-1],fills,start,end,{'fee':.001,'slippage':.0002})


def test_manual_buy_fee_slippage_and_hourly_holdings():
    market,start,end,equity,_,_=flat_case();when=start+pd.Timedelta(hours=1)
    reference=float(market.at[when,'open']);price=reference*1.0002;quantity=.05
    fee=quantity*price*.001;cash=200-quantity*price-fee
    fill={'timestamp':when,'asset_key':'ETHFDUSD','side':'BUY','qty':quantity,'reference_price':reference,'price':price,
          'notional':quantity*price,'fee':fee,'reason':'target_increase','cash_after':cash,'quantity_after':quantity}
    held=equity.timestamp>=when
    equity.loc[held,'cash']=cash
    equity.loc[held,'base_value']=market.loc[equity.loc[held,'timestamp'],'close'].to_numpy()*quantity
    equity['equity']=equity.cash+equity.base_value
    equity['drawdown']=equity.equity/np.maximum.accumulate(np.r_[200.,equity.equity.to_numpy()])[1:]-1
    costs={'fee':.001,'slippage':.0002}
    result,_,_=financial_replay(market,equity,pd.DataFrame([fill]),start,end,costs)
    assert result['fees']==pytest.approx(fee)
    assert result['slippage_cost']==pytest.approx(quantity*reference*.0002)
    broken=dict(fill,fee=0.)
    with pytest.raises(AssertionError,match='economic mismatch'):financial_replay(market,equity,pd.DataFrame([broken]),start,end,costs)


def test_cannot_sell_unowned_inventory():
    market,start,end,equity,_,_=flat_case();ref=float(market.at[start,'open']);price=ref*.9998
    fill={'timestamp':start,'asset_key':'ETHFDUSD','side':'SELL','qty':.05,'reference_price':ref,'price':price,
          'notional':price*.05,'fee':price*.05*.001,'reason':'target_reduction','cash_after':200.,'quantity_after':0.}
    with pytest.raises(AssertionError,match='inventory outside'):financial_replay(market,equity,pd.DataFrame([fill]),start,end,{'fee':.001,'slippage':.0002})


def test_adaptive_gate_trace_detects_inactive_ema_and_window_counter_errors():
    rows=trace([.01]*8+[10.]*8)
    result=adaptive_trace_audit(rows,.995,8)
    assert result['lambda_nonconstant'] and result['actor_skips']>0 and result['actor_updates']>0
    wrong=copy.deepcopy(rows);wrong[6]['ema_after']=1.
    with pytest.raises(AssertionError):adaptive_trace_audit(wrong,.995,8)
    wrong=copy.deepcopy(rows);wrong[8]['actor_count_window_before']=4
    with pytest.raises(AssertionError):adaptive_trace_audit(wrong,.995,8)


def test_gate_actual_optimizer_steps_must_agree():
    rows=trace([1.]*16)
    rows[5]['alpha_optimizer_steps_total']-=1
    with pytest.raises(AssertionError):adaptive_trace_audit(rows,.995,8)


def test_stability_uses_every_seed_and_drawdown_magnitudes():
    stats=stability([{'net_return':-.1,'max_drawdown':-.3},{'net_return':.2,'max_drawdown':-.2},{'net_return':.5,'max_drawdown':-.1}])
    assert stats['median_return']==.2 and stats['negative_seeds']==1 and stats['positive_seeds']==2
    assert stats['median_drawdown']==.2 and stats['worst_drawdown']==.3
    assert stats['same_market_history_not_independent_market_trials']


def test_validation_selection_is_independent_and_rejects_missing_seed_or_test():
    rows=[dict(v,run_id=k,net_return=.10,max_drawdown=-.05) for k,v in expected_matrix('tuning').items()]
    base=recompute_selection(rows)
    assert base['candidate']=='tau0995' and base['fallback_to_default'] and not base['fallback_is_profitability_approval']
    better=copy.deepcopy(rows)
    for row in better:
        if row['candidate']=='tau0999':row['net_return']+=.10
    selected=recompute_selection(better)
    assert selected['candidate']=='tau0999' and not selected['fallback_to_default']
    bad=copy.deepcopy(rows);bad[0]['end_exclusive']='2026-10-23T00:00:00Z'
    with pytest.raises(AssertionError):recompute_selection(bad)
    with pytest.raises(AssertionError):recompute_selection(rows[:-1])
