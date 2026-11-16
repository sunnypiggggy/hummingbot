"""Independent v3 exact-unit journal/source audit. Never imports a simulator or learner.

Reuses only the frozen independent auditor's input readers and source hashing.
All asset, cash, order, parent and printed-liquidity amounts are integers here.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from sac_runtime.maker_independent_audit_v2 import (
    DAY,HOUR,MODEL_SHA,canonical,close,date_of,load_hourly,load_quotes,
    load_trades,micros,read,sha,source_row,
)
import numpy as np
import pandas as pd

CASH=1_000_000
PRICE=100
LOTS=10_000
ATOMS=100_000_000
CREDIT=100_000_000_000
PER_LOT=10_000_000
VERSION="integer-lot-cent-micro-fdusd-v3"


def integer(value):
    assert type(value) is int, f"Exact integer economic field required: {value!r}"
    return value


def units(value,scale):
    """Independent decimal parsing of a scalar display/source grid value."""
    decimal=Decimal(str(value))*scale
    assert decimal==decimal.to_integral_value(),f"Off-grid source {value!r} at scale {scale}"
    return int(decimal)


def array_units(values,scale):
    values=np.asarray(values,dtype=np.float64)
    assert np.isfinite(values).all() and (values>=0).all()
    result=np.rint(values*scale).astype(np.int64)
    assert np.array_equal(result/scale,values),'Source values cannot round-trip on declared integer grid'
    return result


def proxy_ticks(price_ticks,config):
    price_ticks=int(price_ticks)
    if config.get('proxy_offset_bps') is None:
        return price_ticks-config['proxy_offset_ticks'],price_ticks+config['proxy_offset_ticks']
    offset=Fraction(str(config['proxy_offset_bps']))/10000
    bid=price_ticks*(1-offset); ask=price_ticks*(1+offset)
    return bid.numerator//bid.denominator,-(-ask.numerator//ask.denominator)


def exact_fill(remaining_lots,credit_subatoms,side,cash_micro,base_lots,price_ticks):
    candidate=min(remaining_lots,credit_subatoms//PER_LOT)
    owned_capacity=cash_micro//price_ticks if side=='BUY' else base_lots
    assert side in ('BUY','SELL')
    return min(candidate,owned_capacity),candidate


def verify_quote(order,config,annual,tardis):
    at=integer(order['quote_timestamp_us'])
    if config['quote_mode']=='trade_proxy':
        tape=load_trades(annual,date_of(at),False)
        index=source_row(tape,order['quote_source_trade_id'])
        assert int(tape['local'][index])==at==order['quote_exchange_timestamp_us']
        bid,ask=proxy_ticks(units(tape['p'][index],PRICE),config)
        assert order['quote_source_id']==f"trade:{int(tape['a'][index])}"
    else:
        day,index=str(order['quote_source_id']).rsplit(':',1)
        assert day==date_of(at)
        index=int(index); quotes=load_quotes(tardis,day)
        assert int(quotes['local_timestamp'][index])==at
        assert int(quotes['timestamp'][index])==order['quote_exchange_timestamp_us']
        bid,ask=units(quotes['bid_price'][index],PRICE),units(quotes['ask_price'][index],PRICE)
    assert bid==order['quote_bid_ticks'] and ask==order['quote_ask_ticks'] and 0<bid<ask
    assert order['quote_bid']==bid/PRICE and order['quote_ask']==ask/PRICE
    assert order['price_ticks']==(bid if order['side']=='BUY' else ask)
    assert 0<=order['submitted_us']-at<=config['max_quote_age_seconds']*1e6
    assert 0<=order['submitted_us']-order['quote_exchange_timestamp_us']<=config['max_quote_age_seconds']*1e6


def audit_metadata(folder,result,task):
    if not task.get('case'):
        return
    declared=task['case']; config=result['config']; summary=result['summary']
    assert declared['id']==folder.name and declared['config']==config
    assert micros(declared['start'])==micros(summary['start']) and micros(declared['end_exclusive'])==micros(summary['end_exclusive'])
    row=read(folder/'summary.json')
    for key,value in summary.items():
        assert row[key]==value
    fingerprints=read(folder/'fingerprints.json')
    assert fingerprints['result']==canonical(result)
    for key in ('actions','intents','orders','fills','hourly','minute_marks','summary','config'):
        assert fingerprints[key]==canonical(result[key])
    repeat,execution,complete=read(folder/'repeat_audit.json'),read(folder/'execution.json'),read(folder/'case_complete.json')
    assert repeat['passed'] and repeat['fresh_execution'] and repeat['passes']==2
    assert repeat['canonical_full_result_equal'] and repeat['fingerprints']==repeat['repeat_fingerprints']==fingerprints
    assert complete['passed'] and complete['case_id']==folder.name
    for name,expected in complete['files_sha256'].items():
        path=(folder/name).resolve()
        assert path.is_relative_to(folder.resolve()) and sha(path)==expected
    assert execution['model_sha256']==MODEL_SHA and execution['device']=='cpu' and not execution['gpu_initialized']
    assert execution['training_performed'] is False
    assert execution['original_identity_before']==execution['original_identity_after']
    assert execution['original_identity_before']['symbol']=='ETHUSDT' and execution['original_identity_before']['seed']==3
    assert execution['learner_counters_before']==execution['learner_counters_after']==[32768,32256]
    assert execution['new_daily_decisions']==2*((micros(summary['end_exclusive'])-micros(summary['start']))//DAY)
    assert execution['parameter_sha256_after']==task['parameter_sha256']


def audit_full_tape(result,task,prefix_cash,prefix_base):
    summary,config=result['summary'],result['config']
    start,end=micros(summary['start']),micros(summary['end_exclusive'])
    real=config['quote_mode']=='real_book'
    assert config['fill_rule']=='strict_through'
    fills=result['fills']; identities=np.asarray([int(f['trade_id']) for f in fills],dtype=np.int64)
    assert not len(identities) or np.all(np.diff(identities)>0)
    directory=task['tardis'] if real else task['annual']
    minute_offset=0; peak=200*CASH; deepest=0.; observed=0
    records=result['minute_marks']
    for day in pd.date_range(pd.Timestamp(start,unit='us',tz='UTC'),pd.Timestamp(end,unit='us',tz='UTC'),freq='D',inclusive='left'):
        tape=load_trades(directory,day.strftime('%Y-%m-%d'),real)
        valid=(tape['local']>=start)&(tape['local']<end)
        times=tape['local'][valid]; ids=tape['a'][valid]; ticks=array_units(tape['p'][valid],PRICE)
        prefix=np.searchsorted(identities,ids,'right')
        nav=prefix_cash[prefix]+prefix_base[prefix]*ticks
        running=np.maximum.accumulate(np.r_[peak,nav])[1:]; dd=nav/running-1
        deepest=min(deepest,float(dd.min())); peak=int(running[-1]); observed+=len(nav)
        last=np.r_[np.flatnonzero(np.diff(times//60_000_000)>0),len(times)-1]
        rows=records[minute_offset:minute_offset+len(last)]
        assert len(rows)==len(last)
        assert np.array_equal([r['timestamp_us'] for r in rows],times[last])
        for field,expected in [('price_ticks',ticks[last]),('equity_micro',nav[last]),('cash_micro',prefix_cash[prefix[last]]),('base_lots',prefix_base[prefix[last]])]:
            assert np.array_equal([integer(r[field]) for r in rows],expected),f'Exact minute {field} mismatch'
        for field,expected in [('price',ticks[last]/PRICE),('equity',nav[last]/CASH),('cash',prefix_cash[prefix[last]]/CASH),('base_qty',prefix_base[prefix[last]]/LOTS),('drawdown',dd[last])]:
            assert np.array_equal([r[field] for r in rows],expected),f'Minute display {field} mismatch'
        minute_offset+=len(rows)
    assert observed==summary['trade_events'] and minute_offset==len(records)
    close(summary['event_max_drawdown'],deepest,1e-14)
    if real:
        assert end-start==DAY,'Separated BBO dates are independent day samples'
        quotes=load_quotes(task['tardis'],date_of(start))
        assert len(quotes['local_timestamp'])==summary['book_events']>0
        assert (quotes['bid_price']<quotes['ask_price']).all()
    orders_checked=eligible_prints=cap_reductions=0
    numerator=units(config['participation'],1000)
    for order in result['orders']:
        actual_fills=[f for f in fills if f['order_id']==order['order_id']]
        if order['accepted_at_us'] is None:
            assert order['eligible_print_atoms']==order['liquidity_credit_subatoms']==0
            continue
        if order['status']=='FILLED':
            terminal=actual_fills[-1]['timestamp_us']; final_id=int(actual_fills[-1]['trade_id']); inclusive=True
        else:
            terminal=order['cancel_ack_us'] if order['cancel_ack_us'] is not None else end
            final_id=None; inclusive=False
        prints=[]
        for day in pd.date_range(pd.Timestamp(order['active_at_us'],unit='us',tz='UTC').normalize(),pd.Timestamp(min(terminal,end-1),unit='us',tz='UTC').normalize(),freq='D'):
            tape=load_trades(directory,day.strftime('%Y-%m-%d'),real)
            left=int(np.searchsorted(tape['local'],order['active_at_us'],'right'))
            right=int(np.searchsorted(tape['local'],terminal,'right' if inclusive else 'left'))
            selected=np.arange(left,right)
            allowed=tape['exchange'][selected]>order['active_at_us']
            allowed &= tape['m'][selected] if order['side']=='BUY' else ~tape['m'][selected]
            ticks=array_units(tape['p'][selected],PRICE)
            allowed &= ticks<order['price_ticks'] if order['side']=='BUY' else ticks>order['price_ticks']
            if final_id is not None: allowed &= tape['a'][selected]<=final_id
            selected=selected[allowed]
            atoms=array_units(tape['q'][selected],ATOMS)
            prints.extend(zip(tape['a'][selected].tolist(),atoms.tolist()))
        credit=printed=filled=0
        actual_by_id={int(f['trade_id']):f for f in actual_fills}
        for identity,atoms in prints:
            printed+=atoms; credit+=atoms*numerator
            prefix=int(np.searchsorted(identities,identity,'left'))
            quantity,candidate=exact_fill(order['qty_lots']-filled,credit,order['side'],int(prefix_cash[prefix]),int(prefix_base[prefix]),order['price_ticks'])
            cap_reductions+=int(quantity<candidate)
            if not quantity:
                assert identity not in actual_by_id,'Unfunded/premature exact participation fill'
                continue
            actual=actual_by_id.pop(identity,None)
            assert actual is not None,'Causal exact-credit fill missing from journal'
            assert actual['qty_lots']==quantity and actual['credit_before_subatoms']==credit
            filled+=quantity; credit-=quantity*PER_LOT
        assert not actual_by_id,'Journal contains fills not funded by causal printed liquidity'
        assert order['eligible_print_atoms']==printed and order['liquidity_credit_subatoms']==credit
        assert order['filled_lots']==filled and order['remaining_lots']==order['qty_lots']-filled
        assert order['eligible_print_qty']==printed/ATOMS and order['liquidity_budget']==credit/CREDIT
        assert filled*PER_LOT<=printed*numerator
        orders_checked+=1; eligible_prints+=len(prints)
    assert summary['economic_balance_cap_reductions']==cap_reductions
    return {'event_drawdown_full_tape_audited':True,'participation_full_tape_audited':True,
        'observed_trade_events_checked':observed,'minute_marks_checked':len(records),'participation_orders_checked':orders_checked,
        'eligible_print_events_checked':eligible_prints,'maximum_event_equity_error':0.,'economic_balance_cap_reductions':cap_reductions}


def audit_case(task):
    folder=Path(task['folder']); result=read(folder/'result.json.gz')
    summary,config=result['summary'],result['config']; audit_metadata(folder,result,task)
    numeric=result['numeric_contract']
    assert numeric['version']==VERSION==summary['numeric_version']
    assert (numeric['cash_scale'],numeric['price_scale'],numeric['lot_scale'],numeric['source_quantity_atom_scale'],numeric['liquidity_credit_scale'],numeric['liquidity_credit_per_lot'])==(CASH,PRICE,LOTS,ATOMS,CREDIT,PER_LOT)
    assert numeric['no_epsilon_balance_or_quantity_repair']
    hourly,features=load_hourly(task['hourly'])
    start,end=micros(summary['start']),micros(summary['end_exclusive'])
    assert start%DAY==end%DAY==0 and start>=micros('2025-01-01T00:00:00Z') and end>start
    assert config['initial_cash']==200 and config['maker_fee']==0
    assert (config['cash_floor'],config['asset_cap'],config['rebalance_band'])==(.05,.95,.025)
    assert (config['quantity_step'],config['min_quantity'],config['min_notional'],config['tick_size'])==(.0001,.0001,5.,.01)
    assert not summary['protective_stop'] and not summary['risk_locked'] and not summary['training_performed']
    assert summary['symbol']=='ETHFDUSD' and summary['quote']=='FDUSD'
    assert summary['real_exchange_orders']==summary['private_requests']==summary['economic_requests']==0
    assert summary['fee_zero_is_assumption'] and not summary['queue_position_identified']
    assert not summary['maker_exchange_fill_rate_validated'] and not summary['maker_annual_return_validated']
    assert summary['historical_quote_proxy']==(config['quote_mode']=='trade_proxy')
    orders={r['order_id']:r for r in result['orders']}; intents={r['intent_id']:r for r in result['intents']}
    assert len(orders)==len(result['orders']) and len(intents)==len(result['intents'])
    fills=result['fills']; assert len({f['fill_id'] for f in fills})==len(fills)
    cash,base=200*CASH,0; prefix_cash,prefix_base=[cash],[base]; previous=start-1
    by_order={key:[] for key in orders}; by_intent={key:[] for key in intents}
    for fill in fills:
        at=integer(fill['timestamp_us']); assert start<=at<end and at>=previous; previous=at
        order=orders[fill['order_id']]; assert fill['intent_id']==order['intent_id'] and fill['intent_id'] in intents
        quantity=integer(fill['qty_lots']); ticks=integer(fill['price_ticks']); notional=integer(fill['notional_micro'])
        assert quantity>0 and ticks==order['price_ticks'] and notional==quantity*ticks
        assert fill['qty']==quantity/LOTS and fill['price']==ticks/PRICE and fill['fee']==0 and fill['maker'] is True
        assert order['accepted_at_us'] is not None and min(at,fill['exchange_timestamp_us'])>order['active_at_us']
        assert order['cancel_ack_us'] is None or at<order['cancel_ack_us']
        real=config['quote_mode']=='real_book'; tape=load_trades(task['tardis'] if real else task['annual'],date_of(at),real)
        index=source_row(tape,fill['trade_id'])
        assert at==int(tape['local'][index]) and fill['exchange_timestamp_us']==int(tape['exchange'][index])
        source_ticks=units(tape['p'][index],PRICE); atoms=units(tape['q'][index],ATOMS)
        assert fill['source_price_ticks']==source_ticks and fill['source_qty_atoms']==atoms
        assert fill['trade_price']==source_ticks/PRICE and fill['trade_qty']==atoms/ATOMS and fill['buyer_maker']==bool(tape['m'][index])
        assert (bool(tape['m'][index]) if order['side']=='BUY' else not bool(tape['m'][index]))
        assert source_ticks<ticks if order['side']=='BUY' else source_ticks>ticks
        if order['side']=='BUY': cash-=notional; base+=quantity
        else: cash+=notional; base-=quantity
        assert cash>=0 and base>=0,'Negative owned assets'
        assert integer(fill['cash_micro_after'])==cash and integer(fill['base_lots_after'])==base
        assert fill['cash_after']==cash/CASH and fill['base_after']==base/LOTS
        prefix_cash.append(cash); prefix_base.append(base); by_order[fill['order_id']].append(fill); by_intent[fill['intent_id']].append(fill)
    prefix_cash=np.asarray(prefix_cash,dtype=np.int64); prefix_base=np.asarray(prefix_base,dtype=np.int64)
    times=np.asarray([f['timestamp_us'] for f in fills],dtype=np.int64)
    marks=result['hourly']; assert len(marks)==(end-start)//HOUR and result['equity']==marks
    navs=[]; peak=200*CASH
    for offset,mark in enumerate(marks):
        at=start+(offset+1)*HOUR; assert mark['mark_time_us']==at and micros(mark['timestamp'])==at-HOUR
        prefix=int(np.searchsorted(times,at,'left')); c,b=int(prefix_cash[prefix]),int(prefix_base[prefix])
        ticks=units(hourly.loc[pd.Timestamp(at-HOUR,unit='us',tz='UTC'),'close'],PRICE)
        nav=c+b*ticks; peak=max(peak,nav); navs.append(nav)
        assert (integer(mark['price_ticks']),integer(mark['cash_micro']),integer(mark['base_lots']),integer(mark['equity_micro']))==(ticks,c,b,nav)
        for actual,expected in ((mark['price'],ticks/PRICE),(mark['cash'],c/CASH),(mark['base_qty'],b/LOTS),(mark['equity'],nav/CASH),(mark['base_value'],b*ticks/CASH),(mark['exposure'],b*ticks/nav),(mark['drawdown'],nav/peak-1)):
            assert actual==expected
    navs=np.asarray(navs,dtype=np.int64); peaks=np.maximum.accumulate(np.r_[200*CASH,navs])[1:]
    assert summary['final_equity_micro']==int(navs[-1]) and summary['cash_micro']==cash and summary['base_lots']==base
    close(summary['final_equity'],navs[-1]/CASH); close(summary['net_return'],navs[-1]/(200*CASH)-1)
    close(summary['net_pnl'],(int(navs[-1])-200*CASH)/CASH); close(summary['max_drawdown'],np.min(navs/peaks-1))
    assert summary['final_cash']==cash/CASH and summary['final_eth']==base/LOTS
    assert len(result['actions'])==(end-start)//DAY
    for offset,action in enumerate(result['actions']):
        day=start+offset*DAY; assert micros(action['day'])==day and day<=action['decision_us']<day+DAY
        prefix=int(np.searchsorted(times,action['decision_us'],'right')); c,b=int(prefix_cash[prefix]),int(prefix_base[prefix])
        ticks=units(hourly.loc[pd.Timestamp(day-HOUR,unit='us',tz='UTC'),'close'],PRICE); nav=c+b*ticks
        high=max(200*CASH,int(navs[:offset*24].max())) if offset else 200*CASH
        market=features.loc[pd.Timestamp(day,unit='us',tz='UTC')].to_numpy(dtype=float)
        expected=np.clip(np.r_[market,b*ticks/nav,c/nav,max(0.,1-(nav/CASH)/(high/CASH))],-10,10).astype(np.float32)
        actual=np.asarray(action['observation'],dtype=np.float32)
        assert actual.shape==(13,) and np.isfinite(expected).all() and np.array_equal(expected,actual),'Causal 13 observations differ'
        assert (action['cash_micro'],action['base_lots'],action['model_high_water_micro'])==(c,b,high)
        assert action['cash']==c/CASH and action['base_qty']==b/LOTS and action['model_high_water']==high/CASH
        target=.95*max(float(np.clip(action['action'],-1,1)),0.)
        assert action['target_weight']==target and action['target_weight_decimal']==str(Decimal(str(target)))
        skip=not(target<=1e-12 and b>0) and abs(target-b*ticks/nav)<config['rebalance_band']
        if skip:
            assert action.get('skip_reason')=='REBALANCE_BAND' and 'intent_id' not in action
        else:
            intent=intents[action['intent_id']]; reference=integer(intent['reference2_ticks'])
            assert intent['reference_price']==reference/(2*PRICE)
            if intent['reference_source']=='previous_completed_hour_close': assert reference==2*ticks and intent['reference_timestamp_us']==day
            else:
                assert intent['reference_source'] in ('known_book_mid','known_trade_proxy_mid')
                assert 0<=action['decision_us']-intent['reference_timestamp_us']<=config['max_quote_age_seconds']*1e6
                source_at=intent['reference_timestamp_us']
                if intent['reference_source']=='known_book_mid':
                    name,index=str(intent['reference_source_id']).rsplit(':',1)
                    assert name==date_of(source_at)
                    quotes=load_quotes(task['tardis'],name); index=int(index)
                    assert int(quotes['local_timestamp'][index])==source_at
                    exchange_at=int(quotes['timestamp'][index])
                    source_reference=units(quotes['bid_price'][index],PRICE)+units(quotes['ask_price'][index],PRICE)
                else:
                    identity=str(intent['reference_source_id']).removeprefix('trade:')
                    tape=load_trades(task['annual'],date_of(source_at),False); index=source_row(tape,identity)
                    assert int(tape['local'][index])==source_at
                    exchange_at=int(tape['exchange'][index])
                    source_reference=sum(proxy_ticks(units(tape['p'][index],PRICE),config))
                assert reference==source_reference
                assert 0<=action['decision_us']-exchange_at<=config['max_quote_age_seconds']*1e6
            fraction=Fraction(Decimal(str(target))); delta=fraction.numerator*(2*c+b*reference)-b*fraction.denominator*reference
            planned=abs(delta)//(fraction.denominator*reference)
            assert intent['planned_lots']==planned and intent['planned_qty']==planned/LOTS
            assert intent['target_weight_decimal']==action['target_weight_decimal']
            assert intent['side']==('BUY' if delta>0 else 'SELL')
            assert intent['not_before_us']==max(action['decision_us'],day+(HOUR if intent['side']=='BUY' else 0)) and intent['expires_us']==day+DAY
            assert intent['eligible']==(planned>=1 and planned*reference>=10*CASH)
    previous_terminal=start
    for order in result['orders']:
        assert order['submitted_us']>=previous_terminal and order['active_at_us']==order['submitted_us']+int(config['submit_latency_ms']*1000)
        qty=integer(order['qty_lots']); ticks=integer(order['price_ticks'])
        assert qty>0 and qty*ticks>=5*CASH and order['qty']==qty/LOTS and order['price']==ticks/PRICE
        verify_quote(order,config,task['annual'],task['tardis'])
        filled=sum(f['qty_lots'] for f in by_order[order['order_id']])
        assert integer(order['filled_lots'])==filled and integer(order['remaining_lots'])==qty-filled>=0 and order['filled_qty']==filled/LOTS
        prefix=int(np.searchsorted(times,order['submitted_us'],'right')); c,b=int(prefix_cash[prefix]),int(prefix_base[prefix])
        intent=intents[order['intent_id']]
        filled_parent=sum(f['qty_lots'] for f in by_intent[order['intent_id']] if f['timestamp_us']<=order['submitted_us'])
        remaining=intent['planned_lots']-filled_parent
        capacity=max(0,40*c-(2*c+b*(order['quote_bid_ticks']+order['quote_ask_ticks'])))//(40*ticks) if order['side']=='BUY' else b
        assert qty==min(remaining,capacity),'Order borrowed other assets or repeated parent target'
        if order['cancel_requested_us'] is not None:
            assert order['cancel_ack_us'] is None or order['cancel_ack_us']==order['cancel_requested_us']+int(config['cancel_latency_ms']*1000)
        if order['status']=='FILLED':
            assert filled==qty and by_order[order['order_id']]; terminal=by_order[order['order_id']][-1]['timestamp_us']
        elif order['status']=='CANCELED': assert order['cancel_ack_us'] is not None; terminal=order['cancel_ack_us']
        elif order['status'].startswith('REJECTED_'): assert not filled and order['accepted_at_us'] is None; terminal=order['active_at_us']
        else: assert order['status']=='END_CENSORED' and order['censored_at_us']==end; terminal=end
        previous_terminal=terminal
        assert intent['not_before_us']<=order['submitted_us']<intent['expires_us']
        children=[r for r in result['orders'] if r['intent_id']==order['intent_id'] and r['submitted_us']<order['submitted_us']]
        if children: assert order['submitted_us']-children[-1]['submitted_us']>=config['reprice_seconds']*1e6
    eligible=[r for r in result['intents'] if r['eligible']]
    for intent in result['intents']:
        actual=by_intent[intent['intent_id']]; filled=sum(f['qty_lots'] for f in actual); expiry=sum(f['qty_lots'] for f in actual if f['timestamp_us']<intent['expires_us'])
        assert integer(intent['filled_lots'])==filled<=intent['planned_lots']
        assert integer(intent['unfilled_lots'])==intent['planned_lots']-filled
        assert integer(intent['filled_at_expiry_lots'])==expiry and integer(intent['unfilled_at_expiry_lots'])==intent['planned_lots']-expiry
        assert intent['filled_qty']==filled/LOTS and intent['unfilled_qty']==(intent['planned_lots']-filled)/LOTS
        assert intent['filled_at_expiry_qty']==expiry/LOTS and intent['unfilled_at_expiry_qty']==(intent['planned_lots']-expiry)/LOTS
        assert intent['submitted_children']==sum(r['intent_id']==intent['intent_id'] for r in result['orders'])
        assert intent['first_fill_us']==(actual[0]['timestamp_us'] if actual else None) and intent['last_fill_us']==(actual[-1]['timestamp_us'] if actual else None)
    planned=sum(r['planned_lots'] for r in eligible); filled=sum(r['filled_lots'] for r in eligible)
    notional2=sum(r['planned_lots']*r['reference2_ticks'] for r in eligible); done2=sum(r['filled_lots']*r['reference2_ticks'] for r in eligible)
    missing2=sum(r['unfilled_at_expiry_lots']*r['reference2_ticks'] for r in eligible)
    metrics={'any_fill_intent_rate':sum(r['filled_lots']>0 for r in eligible)/len(eligible) if eligible else None,
        'complete_intent_rate':sum(r['unfilled_lots']==0 for r in eligible)/len(eligible) if eligible else None,
        'complete_intent_rate_at_24h':sum(r['unfilled_at_expiry_lots']==0 for r in eligible)/len(eligible) if eligible else None,
        'quantity_fill_rate':filled/planned if planned else None,'decision_notional_fill_rate':done2/notional2 if notional2 else None,
        'decision_notional_fill_rate_at_24h':1-missing2/notional2 if notional2 else None,
        'unfilled_decision_notional':(notional2-done2)/(2*CASH),'unfilled_decision_notional_at_24h':missing2/(2*CASH),
        'cancel_settlement_extra_fill_qty':sum(r['filled_lots']-r['filled_at_expiry_lots'] for r in eligible)/LOTS}
    for key,expected in metrics.items():
        if expected is None: assert summary[key] is None
        else: close(summary[key],expected,1e-12)
    assert summary['intent_count']==len(eligible) and summary['fills']==len(fills) and summary['orders']==len(orders) and summary['fees']==0
    waits=[(r['first_fill_us']-r['not_before_us'])/1e6 for r in eligible if r['first_fill_us'] is not None]
    if waits: close(summary['median_first_fill_wait_seconds'],np.median(waits))
    else: assert summary['median_first_fill_wait_seconds'] is None
    assert summary['first_fill_wait_censored_intents']==sum(r['first_fill_us'] is None for r in eligible)
    childrate=sum(r['filled_lots']>0 for r in result['orders'])/len(orders) if orders else None
    if childrate is None: assert summary['child_order_any_fill_rate'] is None
    else: close(summary['child_order_any_fill_rate'],childrate)
    full_tape=audit_full_tape(result,task,prefix_cash,prefix_base)
    return {'case':folder.name,'passed':True,'hourly_marks':len(marks),'observations':len(result['actions']),'fills':len(fills),
        'orders':len(orders),'intents':len(eligible),'maximum_equity_error':0.,'maximum_observation_error':0.,'maximum_cash_error':0.,
        'maximum_base_error':0.,'result_canonical_sha256':canonical(result),**full_tape}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True); parser.add_argument('--hourly',type=Path,required=True)
    parser.add_argument('--annual-trades',type=Path,required=True); parser.add_argument('--tardis',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args(); output=args.output.resolve(); protocol=read(output/'protocol.json')
    assert read(output/'protocol_receipt.json')['protocol_sha256']==sha(output/'protocol.json')
    assert read(output/'execution_complete.json')['passed']
    assert protocol['model_sha256']==MODEL_SHA and protocol['seed']==3
    assert protocol['trained_symbol']=='ETHUSDT' and protocol['evaluation_symbol']=='ETHFDUSD' and protocol['initial_capital']==200
    assert not protocol['protective_stop'] and not protocol['training_performed'] and not protocol['live_authorization']
    assert protocol['maker_fee_assumed_zero'] and not protocol['maker_queue_identified'] and not protocol['actual_account_commission_verified'] and not protocol['maker_annual_return_validated']
    source=protocol['inputs']['source_usdt']['models']['3']
    assert source['model_sha256']==MODEL_SHA and sha(Path(source['directory'])/'model.zip')==MODEL_SHA
    assert micros(source['maximum_training_input_hour'])<micros('2025-01-01T00:00:00Z')
    for name,expected in protocol['source_sha256'].items(): assert sha(ROOT/name)==expected
    assert sha(args.hourly)==read(args.hourly.parent/'portable_csv_receipt.json')['csv_gz_sha256']
    folders=sorted((output/'cases').glob('*/result.json.gz')); cases={r['id']:r for r in protocol['cases']}
    assert len(cases)==protocol['expected_cases']==len(folders)>0 and {f.parent.name for f in folders}==set(cases)
    summaries=read(output/'summary.json'); assert len(summaries)==len(cases)
    source_files={}
    for case in cases.values():
        if case['scope']=='annual_proxy':
            assert len(case['trade_days'])==365
            for day in case['trade_days']:
                if day['path'] in source_files: assert source_files[day['path']]==day['sha256']
                source_files[day['path']]=day['sha256']
        else:
            assert case['scope']=='real_book_samples'
            for name in ('quotes','trades'):
                item=case['source_day'][name]; source_files[item['path']]=item['sha256']
    for path,expected in source_files.items(): assert sha(path)==expected
    tasks=[{'folder':str(f.parent),'case':cases[f.parent.name],'parameter_sha256':source['parameter_sha256'],
        'hourly':str(args.hourly.resolve()),'annual':str(args.annual_trades.resolve()),'tardis':str(args.tardis.resolve())} for f in folders]
    with ProcessPoolExecutor(max_workers=min(args.workers,len(tasks))) as pool: rows=list(pool.map(audit_case,tasks))
    receipt={'checked_at':datetime.now(timezone.utc).isoformat(),'passed':True,'audit_revision':'v3-independent-integer-lots-microcash-subatom-source-credit',
        'scope':'Exact owned assets/parent/child orders and all observed raw tape, causal13obs and complete hourly/event NAV; no engine or learner imports',
        'cases':rows,'accounts':len(rows),'hourly_marks':sum(r['hourly_marks'] for r in rows),'observations':sum(r['observations'] for r in rows),
        'fills':sum(r['fills'] for r in rows),'orders':sum(r['orders'] for r in rows),'maximum_equity_error':0.,'maximum_observation_error':0.,
        'source_sha256':sha(__file__),'helper_source_sha256':sha(Path(__file__).with_name('maker_independent_audit_v2.py')),
        'protocol_sha256':sha(output/'protocol.json'),'summary_sha256':sha(output/'summary.json'),'engine_source_sha256':sha(ROOT/'sac_runtime/maker_research_decimal.py'),
        'event_drawdown_full_tape_audited':True,'participation_full_tape_audited':True,'observed_trade_events_checked':sum(r['observed_trade_events_checked'] for r in rows),
        'minute_marks_checked':sum(r['minute_marks_checked'] for r in rows),'economic_balance_cap_reductions':sum(r['economic_balance_cap_reductions'] for r in rows),
        'real_exchange_orders':0,'training_performed':False,'queue_position_known':False,'negative_cash_or_inventory':False,
        'claims':{'financial_journal_and_hourly_nav_reconstructed':True,'all13_observations_causal_and_reconstructed':True,
        'fills_matched_to_original_source_ids_and_prices':True,'participation_budget_and_event_drawdown_full_tape_reconstructed':True,
        'exact_lot_microcash_and_source_subatom_credit_reconstructed':True,'queue_priority_identified':False,
        'real_exchange_maker_fill_probability_validated':False,'continuous_real_bbo_maker_annual_performance_validated':False}}
    with (output/'independent_maker_audit.json').open('x',encoding='utf-8') as stream:
        json.dump(receipt,stream,ensure_ascii=False,indent=2,allow_nan=False); stream.write('\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='cases'},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
