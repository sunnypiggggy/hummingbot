"""Independent audit revision2: include own-balance secondary lot floor; no engine imports."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN, ROUND_UP
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

HOUR = 3_600_000_000
DAY = 24*HOUR
MODEL_SHA = "d442fe44211b90f4fa08291da01efac4180358d77e7be25ce26c25189fb70569"


def read(path):
    path=Path(path)
    if path.suffix==".gz":
        with gzip.open(path,"rt",encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    value=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            value.update(block)
    return value.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()).hexdigest()


def micros(value):
    value=pd.Timestamp(value)
    assert value.tzinfo is not None
    return int(value.tz_convert("UTC").value//1000)


def date_of(timestamp):
    return pd.Timestamp(int(timestamp),unit="us",tz="UTC").strftime("%Y-%m-%d")


def close(left,right,tolerance=1e-8):
    if not np.isclose(float(left),float(right),atol=tolerance,rtol=1e-11):
        raise AssertionError(f"Economic mismatch {left!r} != {right!r}")


def floor(value,step):
    return float((Decimal(str(max(0.,float(value))))/Decimal(str(step))).to_integral_value(rounding=ROUND_DOWN)*Decimal(str(step)))


def quote_price(value,side,tick):
    return float((Decimal(str(value))/Decimal(str(tick))).to_integral_value(rounding=ROUND_DOWN if side=="BUY" else ROUND_UP)*Decimal(str(tick)))


@lru_cache(maxsize=2)
def load_hourly(path):
    path=Path(path)
    receipt=read(path.parent/"portable_csv_receipt.json")
    assert sha(path)==receipt['csv_gz_sha256']
    frame=pd.read_csv(path,index_col=0,float_precision="round_trip")
    assert list(frame.columns)==['open','high','low','close','volume']
    frame.index=pd.to_datetime(frame.index,utc=True)
    assert not frame.index.has_duplicates and frame.index.is_monotonic_increasing
    days=frame.resample('D').size().index
    closes=frame.loc[frame.index.hour==23,'close'].copy()
    closes.index=closes.index.normalize()
    closes=closes.reindex(days)
    good=np.isfinite(frame.volume)&frame.volume.ge(0)
    volume=frame.volume.where(good).resample('D').sum(min_count=24).where(good.resample('D').sum().eq(24))
    ret=closes.pct_change(fill_method=None)
    features=pd.concat([ret/.1,(closes/closes.shift(7)-1)/.3,(closes/closes.shift(30)-1)/.5,
        closes/closes.shift(90)-1,(closes/closes.shift(180)-1)/2,
        (closes/closes.rolling(20,min_periods=20).mean()-1)/.2,
        (closes/closes.rolling(60,min_periods=60).mean()-1)/.35,
        (closes/closes.rolling(200,min_periods=200).mean()-1)/.5,
        ret.rolling(30,min_periods=30).std(ddof=1)/.1,
        (volume/volume.rolling(30,min_periods=30).mean()-1)/2],axis=1)
    features.index=features.index+pd.Timedelta(days=1)
    return frame,features.clip(-10,10).astype(np.float32)


@lru_cache(maxsize=8)
def load_trades(directory,day,real):
    directory=Path(directory)
    if not real:
        path=directory/f"{day}.npz"
        with np.load(path,allow_pickle=False) as data:
            result={k:data[k].copy() for k in ('T_us','a','p','q','m')}
        result['local']=result['T_us']
        result['exchange']=result['T_us']
    else:
        path=directory/f"{day}_trades_ETHFDUSD.csv.gz"
        receipt=read(path.with_suffix(path.suffix+'.json'))
        assert sha(path)==receipt['sha256'] and receipt['checksum_passed']
        frame=pd.read_csv(path,float_precision='round_trip',dtype={'id':str})
        assert set(frame.exchange)=={'binance'} and set(frame.symbol)=={'ETHFDUSD'}
        assert frame.side.isin(['buy','sell']).all()
        result={'local':frame.local_timestamp.to_numpy(dtype=np.int64),'exchange':frame.timestamp.to_numpy(dtype=np.int64),
                'a':frame.id.to_numpy(dtype=np.int64),'p':frame.price.to_numpy(),'q':frame.amount.to_numpy(),
                'm':frame.side.eq('sell').to_numpy()}
    assert np.all(np.diff(result['local'])>=0) and np.all(np.diff(result['a'])>0)
    assert np.all(result['local']>=result['exchange'])
    return result


@lru_cache(maxsize=4)
def load_quotes(directory,day):
    path=Path(directory)/f"{day}_quotes_ETHFDUSD.csv.gz"
    receipt=read(path.with_suffix(path.suffix+'.json'))
    assert sha(path)==receipt['sha256'] and receipt['checksum_passed']
    data=pd.read_csv(path,float_precision='round_trip')
    assert set(data.exchange)=={'binance'} and set(data.symbol)=={'ETHFDUSD'}
    assert np.all(np.diff(data.local_timestamp)>=0)
    assert (data.local_timestamp>=data.timestamp).all()
    return {name:data[name].to_numpy() for name in ('timestamp','local_timestamp','ask_price','bid_price','ask_amount','bid_amount')}


def source_row(trades,identity):
    index=int(np.searchsorted(trades['a'],int(identity)))
    assert index<len(trades['a']) and int(trades['a'][index])==int(identity),'Fill source ID absent from actual tape'
    return index


def verify_quote(order,config,annual,tardis):
    timestamp=int(order['quote_timestamp_us'])
    if config['quote_mode']=='trade_proxy':
        trades=load_trades(annual,date_of(timestamp),False)
        identity=order.get('quote_source_trade_id',order.get('quote_source_id'))
        assert identity is not None,'A proxy quote must identify its historical source print'
        index=source_row(trades,identity)
        assert int(trades['local'][index])==timestamp
        price=float(trades['p'][index])
        offset=price*config['proxy_offset_bps']/10000 if config.get('proxy_offset_bps') is not None else config['proxy_offset_ticks']*config['tick_size']
        bid=quote_price(price-offset,'BUY',config['tick_size'])
        ask=quote_price(price+offset,'SELL',config['tick_size'])
    else:
        quotes=load_quotes(tardis,date_of(timestamp))
        left=int(np.searchsorted(quotes['local_timestamp'],timestamp,'left'))
        right=int(np.searchsorted(quotes['local_timestamp'],timestamp,'right'))
        candidates=[i for i in range(left,right) if quotes['bid_price'][i]==order['quote_bid'] and quotes['ask_price'][i]==order['quote_ask']]
        assert candidates,'Posted BBO is absent from observed quotes'
        index=candidates[-1]
        if order.get('quote_source_id') is not None:
            source_day,source_index=str(order['quote_source_id']).rsplit(':',1)
            assert source_day==date_of(timestamp) and int(source_index)==index
        assert int(quotes['timestamp'][index])==int(order['quote_exchange_timestamp_us'])
        bid=float(quotes['bid_price'][index]); ask=float(quotes['ask_price'][index])
    close(bid,order['quote_bid']); close(ask,order['quote_ask'])
    assert bid<ask
    assert 0<=order['submitted_us']-timestamp<=config['max_quote_age_seconds']*1e6
    assert 0<=order['submitted_us']-order['quote_exchange_timestamp_us']<=config['max_quote_age_seconds']*1e6
    close(order['price'],quote_price(bid if order['side']=='BUY' else ask,order['side'],config['tick_size']))


def physically_capped_fill(order_remaining,budget,step,side,cash,eth,price):
    """Both lot floors are economic rules, including independently rebuilt own assets."""
    first=floor(min(order_remaining,budget),step)
    assert side in ('BUY','SELL')
    available=cash/price if side=='BUY' else eth
    return first,floor(min(first,available),step),available


def audit_full_tape(result,task,prefix_cash,prefix_base):
    """Rebuild all observed-event NAVs and each resting order's printed-volume budget."""
    summary,config=result['summary'],result['config']
    start,end=micros(summary['start']),micros(summary['end_exclusive'])
    real=config['quote_mode']=='real_book'
    assert config['fill_rule']=='strict_through','This frozen matrix only admits explicit strict price-through'
    fills=result['fills']
    identities=np.asarray([int(fill['trade_id']) for fill in fills],dtype=np.int64)
    assert not len(identities) or np.all(np.diff(identities)>0)
    source_directory=task['tardis'] if real else task['annual']
    minute_records=result['minute_marks']
    minute_offset=0
    peak=200.; deepest=0.
    observed=0
    maximum_event_error=0.
    for day in pd.date_range(pd.Timestamp(start,unit='us',tz='UTC'),pd.Timestamp(end,unit='us',tz='UTC'),freq='D',inclusive='left'):
        tape=load_trades(source_directory,day.strftime('%Y-%m-%d'),real)
        valid=(tape['local']>=start)&(tape['local']<end)
        times=tape['local'][valid]; source_ids=tape['a'][valid]; prices=tape['p'][valid]
        prefix=np.searchsorted(identities,source_ids,'right')
        nav=prefix_cash[prefix]+prefix_base[prefix]*prices
        running=np.maximum.accumulate(np.r_[peak,nav])[1:]
        drawdown=nav/running-1
        deepest=min(deepest,float(drawdown.min()))
        peak=float(running[-1])
        observed+=len(nav)
        final_in_minute=np.r_[np.flatnonzero(np.diff(times//60_000_000)>0),len(times)-1]
        rows=minute_records[minute_offset:minute_offset+len(final_in_minute)]
        assert len(rows)==len(final_in_minute)
        assert np.array_equal(np.asarray([r['timestamp_us'] for r in rows],dtype=np.int64),times[final_in_minute])
        for field,expected in [('price',prices[final_in_minute]),('equity',nav[final_in_minute]),
            ('cash',prefix_cash[prefix[final_in_minute]]),('base_qty',prefix_base[prefix[final_in_minute]]),('drawdown',drawdown[final_in_minute])]:
            actual=np.asarray([r[field] for r in rows])
            assert np.allclose(actual,expected,atol=1e-8,rtol=1e-11),'Minute source mark or economic state differs'
            if field=='equity': maximum_event_error=max(maximum_event_error,float(np.max(np.abs(actual-expected))))
        minute_offset+=len(rows)
    assert observed==summary['trade_events'] and minute_offset==len(minute_records)
    if real:
        assert (end-start)==DAY,'Do not join separated sample days into a continuous year'
        quotes=load_quotes(task['tardis'],date_of(start))
        assert len(quotes['local_timestamp'])==summary['book_events']>0
        assert np.isfinite(np.column_stack(list(quotes.values()))).all()
        assert np.all(quotes['bid_price']<quotes['ask_price']) and np.all(quotes['bid_price']>0)
    close(summary['event_max_drawdown'],deepest)
    order_checks=eligible_prints=0
    cap_reductions=[]
    cap_reduction_count=0
    for order in result['orders']:
        order_fills=[f for f in fills if f['order_id']==order['order_id']]
        if order['accepted_at_us'] is None:
            close(order['eligible_print_qty'],0.)
            close(order['liquidity_budget'],0.)
            continue
        if order['status']=='FILLED':
            terminal=order_fills[-1]['timestamp_us']
            last_source_id=int(order_fills[-1]['trade_id'])
            inclusive=True
        else:
            terminal=order['cancel_ack_us'] if order['cancel_ack_us'] is not None else end
            last_source_id=None
            inclusive=False
        first_day=pd.Timestamp(order['active_at_us'],unit='us',tz='UTC').normalize()
        final_day=pd.Timestamp(min(terminal,end-1),unit='us',tz='UTC').normalize()
        prints=[]
        for day in pd.date_range(first_day,final_day,freq='D'):
            tape=load_trades(source_directory,day.strftime('%Y-%m-%d'),real)
            left=int(np.searchsorted(tape['local'],order['active_at_us'],'right'))
            right=int(np.searchsorted(tape['local'],terminal,'right' if inclusive else 'left'))
            selection=np.arange(left,right)
            if not len(selection):
                continue
            allowed=tape['exchange'][selection]>order['active_at_us']
            allowed &= tape['m'][selection] if order['side']=='BUY' else ~tape['m'][selection]
            allowed &= tape['p'][selection]<order['price'] if order['side']=='BUY' else tape['p'][selection]>order['price']
            if last_source_id is not None:
                allowed &= tape['a'][selection]<=last_source_id
            selected=selection[allowed]
            prints.extend(zip(tape['a'][selected].tolist(),tape['q'][selected].tolist()))
        total_printed=0.; budget=0.; total_filled=0.
        actual_by_id={int(f['trade_id']):f for f in order_fills}
        for identity,quantity in prints:
            total_printed+=quantity
            budget+=quantity*config['participation']
            own_prefix=int(np.searchsorted(identities,identity,'left'))
            first_quantity,quantity_to_fill,available=physically_capped_fill(order['qty']-total_filled,budget,
                config['quantity_step'],order['side'],prefix_cash[own_prefix],prefix_base[own_prefix],order['price'])
            if quantity_to_fill<first_quantity:
                cap_reduction_count+=1
                if len(cap_reductions)<12:
                    cap_reductions.append({'order_id':order['order_id'],'trade_id':str(identity),'side':order['side'],
                        'printed_budget_lot_quantity':first_quantity,'physical_balance_lot_quantity':quantity_to_fill,
                        'available_own_quantity_repr':repr(float(available)),'available_own_quantity_hex':float(available).hex(),
                        'cash_before_repr':repr(float(prefix_cash[own_prefix])),'eth_before_repr':repr(float(prefix_base[own_prefix])),
                        'limit_price':order['price']})
            if quantity_to_fill<config['quantity_step']:
                assert identity not in actual_by_id,'Unfunded participation or premature lot fill'
                continue
            actual=actual_by_id.pop(identity,None)
            assert actual is not None,'Eligible printed-budget fill missing from journal'
            close(actual['qty'],quantity_to_fill,1e-12)
            total_filled+=quantity_to_fill
            budget-=quantity_to_fill
        assert not actual_by_id,'Journal contains fills not funded by causal printed volume'
        close(order['eligible_print_qty'],total_printed)
        close(order['liquidity_budget'],budget)
        close(order['filled_qty'],total_filled,1e-10)
        assert total_filled<=total_printed*config['participation']+1e-10
        order_checks+=1
        eligible_prints+=len(prints)
    return {'event_drawdown_full_tape_audited':True,'participation_full_tape_audited':True,
        'observed_trade_events_checked':observed,'minute_marks_checked':len(minute_records),
        'participation_orders_checked':order_checks,'eligible_print_events_checked':eligible_prints,
        'maximum_event_equity_error':maximum_event_error,'secondary_own_balance_floor_reductions':cap_reduction_count,
        'secondary_own_balance_floor_examples':cap_reductions}


def audit_case(task):
    folder=Path(task['folder'])
    result=read(folder/'result.json.gz')
    summary,config=result['summary'],result['config']
    if task.get('case'):
        declared=task['case']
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
        assert repeat['canonical_full_result_equal']
        assert repeat['fingerprints']==repeat['repeat_fingerprints']==fingerprints
        assert complete['passed'] and complete['case_id']==folder.name
        for name,expected in complete['files_sha256'].items():
            path=(folder/name).resolve()
            assert path.is_relative_to(folder.resolve()) and sha(path)==expected
        assert execution['model_sha256']==MODEL_SHA and execution['device']=='cpu' and not execution['gpu_initialized']
        assert execution['original_identity_before']==execution['original_identity_after']
        assert execution['original_identity_before']['symbol']=='ETHUSDT' and execution['original_identity_before']['seed']==3
        assert execution['learner_counters_before']==execution['learner_counters_after']==[32768,32256]
        assert execution['new_daily_decisions']==2*((micros(summary['end_exclusive'])-micros(summary['start']))//DAY)
        assert execution['parameter_sha256_after']==task['parameter_sha256']
    hourly,features=load_hourly(task['hourly'])
    start,end=micros(summary['start']),micros(summary['end_exclusive'])
    assert start>=micros('2025-01-01T00:00:00Z') and start%DAY==end%DAY==0 and end>start
    assert config['initial_cash']==200 and config['maker_fee']==0
    assert (config['cash_floor'],config['asset_cap'],config['rebalance_band'])==(.05,.95,.025)
    assert not summary['protective_stop'] and not summary['risk_locked'] and not summary['training_performed']
    assert summary['symbol']=='ETHFDUSD' and summary['quote']=='FDUSD'
    assert summary['real_exchange_orders']==summary['private_requests']==summary['economic_requests']==0
    assert summary['fee_zero_is_assumption'] and not summary['queue_position_identified']
    assert not summary['maker_exchange_fill_rate_validated'] and not summary['maker_annual_return_validated']
    assert summary['historical_quote_proxy']==(config['quote_mode']=='trade_proxy')
    orders={r['order_id']:r for r in result['orders']}
    intents={r['intent_id']:r for r in result['intents']}
    assert len(orders)==len(result['orders']) and len(intents)==len(result['intents'])
    fills=result['fills']
    assert len({f['fill_id'] for f in fills})==len(fills)
    cash,base=200.,0.
    prefix_cash,prefix_base=[cash],[base]
    previous_time=start-1
    fill_by_order={key:[] for key in orders}
    fill_by_intent={key:[] for key in intents}
    maximum_cash_error=maximum_base_error=0.
    for fill in fills:
        at=int(fill['timestamp_us'])
        assert start<=at<end and at>=previous_time
        previous_time=at
        order=orders[fill['order_id']]
        assert fill['intent_id']==order['intent_id'] and fill['intent_id'] in intents
        assert fill['maker'] is True and fill['fee']==0 and fill['qty']>0
        close(fill['price'],order['price'])
        close(fill['qty'],floor(fill['qty'],config['quantity_step']),1e-12)
        assert order['accepted_at_us'] is not None
        assert min(at,fill['exchange_timestamp_us'])>order['active_at_us']
        assert order['cancel_ack_us'] is None or at<order['cancel_ack_us']
        tape=load_trades(task['tardis'] if config['quote_mode']=='real_book' else task['annual'],date_of(at),config['quote_mode']=='real_book')
        index=source_row(tape,fill['trade_id'])
        assert at==int(tape['local'][index]) and fill['exchange_timestamp_us']==int(tape['exchange'][index])
        close(fill['trade_price'],tape['p'][index]); close(fill['trade_qty'],tape['q'][index])
        assert fill['buyer_maker']==bool(tape['m'][index])
        assert (bool(tape['m'][index]) if order['side']=='BUY' else not bool(tape['m'][index]))
        strict=tape['p'][index]<order['price'] if order['side']=='BUY' else tape['p'][index]>order['price']
        assert strict or config['fill_rule']=='queue_touch' and tape['p'][index]==order['price']
        notional=fill['qty']*fill['price']
        if order['side']=='BUY':
            cash-=notional; base+=fill['qty']
        else:
            assert fill['qty']<=base+1e-12
            cash+=notional; base-=fill['qty']
        if abs(base)<1e-12: base=0.
        assert cash>=-1e-8 and base>=-1e-12
        maximum_cash_error=max(maximum_cash_error,abs(cash-fill['cash_after']))
        maximum_base_error=max(maximum_base_error,abs(base-fill['base_after']))
        close(cash,fill['cash_after']); close(base,fill['base_after'],1e-10)
        prefix_cash.append(cash); prefix_base.append(base)
        fill_by_order[fill['order_id']].append(fill)
        fill_by_intent[fill['intent_id']].append(fill)
    fill_times=np.asarray([f['timestamp_us'] for f in fills],dtype=np.int64)
    prefix_cash=np.asarray(prefix_cash); prefix_base=np.asarray(prefix_base)
    marks=result['hourly']
    assert len(marks)==(end-start)//HOUR and result['equity']==marks
    navs=[]; peak=200.; maximum_equity_error=0.
    for offset,mark in enumerate(marks):
        mark_time=start+(offset+1)*HOUR
        assert mark['mark_time_us']==mark_time and micros(mark['timestamp'])==mark_time-HOUR
        # Timer marks run before a source trade at exactly the same timestamp.
        prefix=int(np.searchsorted(fill_times,mark_time,'left'))
        c,b=prefix_cash[prefix],prefix_base[prefix]
        price=float(hourly.loc[pd.Timestamp(mark_time-HOUR,unit='us',tz='UTC'),'close'])
        nav=c+b*price
        peak=max(peak,nav)
        maximum_equity_error=max(maximum_equity_error,abs(nav-mark['equity']))
        for actual,expected in ((mark['price'],price),(mark['cash'],c),(mark['base_qty'],b),(mark['equity'],nav),(mark['exposure'],b*price/nav),(mark['drawdown'],nav/peak-1)):
            close(actual,expected)
        navs.append(nav)
    navs=np.asarray(navs)
    peaks=np.maximum.accumulate(np.r_[200.,navs])[1:]
    close(summary['final_equity'],navs[-1]); close(summary['net_return'],navs[-1]/200-1)
    close(summary['net_pnl'],navs[-1]-200); close(summary['max_drawdown'],np.min(navs/peaks-1))
    close(summary['final_cash'],cash); close(summary['final_eth'],base)
    assert len(result['actions'])==(end-start)//DAY
    maximum_observation_error=0.
    for offset,action in enumerate(result['actions']):
        day=start+offset*DAY
        assert micros(action['day'])==day and day<=action['decision_us']<day+DAY
        prefix=int(np.searchsorted(fill_times,action['decision_us'],'right'))
        c,b=prefix_cash[prefix],prefix_base[prefix]
        price=float(hourly.loc[pd.Timestamp(day-HOUR,unit='us',tz='UTC'),'close'])
        nav=c+b*price
        highwater=max(200.,float(navs[:offset*24].max())) if offset else 200.
        original_features=features.loc[pd.Timestamp(day,unit='us',tz='UTC')].to_numpy(dtype=float)
        expected=np.clip(np.r_[original_features,b*price/nav,c/nav,max(0.,1-nav/highwater)],-10,10).astype(np.float32)
        actual=np.asarray(action['observation'],dtype=np.float32)
        assert actual.shape==(13,) and np.isfinite(expected).all()
        maximum_observation_error=max(maximum_observation_error,float(np.max(np.abs(expected-actual))))
        assert np.array_equal(expected,actual),'Causal market or own-account observations changed'
        close(action['cash'],c); close(action['base_qty'],b); close(action['model_high_water'],highwater)
        target=.95*max(float(np.clip(action['action'],-1,1)),0.)
        close(action['target_weight'],target)
        actual_weight=b*price/nav
        force_exit=target<=1e-12 and b>0
        skip=not force_exit and abs(target-actual_weight)<config['rebalance_band']
        if skip:
            assert action.get('skip_reason')=='REBALANCE_BAND' and 'intent_id' not in action
        else:
            intent=intents[action['intent_id']]
            ref=intent['reference_price']
            delta=target*(c+b*ref)/ref-b
            close(intent['planned_qty'],floor(abs(delta),config['quantity_step']),1e-10)
            assert intent['side']==('BUY' if delta>0 else 'SELL')
            assert intent['not_before_us']==max(action['decision_us'],day+(HOUR if intent['side']=='BUY' else 0))
            assert intent['expires_us']==day+DAY
            assert intent['eligible']==(intent['planned_qty']>=config['min_quantity'] and intent['planned_qty']*ref>=config['min_notional'])
    previous_terminal=start
    for order in result['orders']:
        assert order['submitted_us']>=previous_terminal
        assert order['active_at_us']==order['submitted_us']+int(config['submit_latency_ms']*1000)
        assert order['qty']>0 and order['qty']*order['price']>=config['min_notional']
        close(order['qty'],floor(order['qty'],config['quantity_step']),1e-12)
        verify_quote(order,config,task['annual'],task['tardis'])
        order_fills=fill_by_order[order['order_id']]
        total=sum(f['qty'] for f in order_fills)
        close(total,order['filled_qty'],1e-10)
        assert total<=order['qty']+1e-10
        if order['cancel_requested_us'] is not None:
            assert order['cancel_ack_us'] is None or order['cancel_ack_us']==order['cancel_requested_us']+int(config['cancel_latency_ms']*1000)
        if order['status']=='FILLED':
            assert order_fills and order['qty']-total<config['quantity_step']/2
            terminal=order_fills[-1]['timestamp_us']
        elif order['status']=='CANCELED':
            assert order['cancel_ack_us'] is not None
            terminal=order['cancel_ack_us']
        elif order['status'].startswith('REJECTED_'):
            assert not order_fills and order['accepted_at_us'] is None
            terminal=order['active_at_us']
        else:
            assert order['status']=='END_CENSORED' and order['censored_at_us']==end
            terminal=end
        previous_terminal=terminal
        intent=intents[order['intent_id']]
        assert intent['not_before_us']<=order['submitted_us']<intent['expires_us']
        children=[r for r in result['orders'] if r['intent_id']==order['intent_id'] and r['submitted_us']<order['submitted_us']]
        if children:
            assert order['submitted_us']-children[-1]['submitted_us']>=config['reprice_seconds']*1e6
    eligible=[r for r in result['intents'] if r['eligible']]
    for intent in result['intents']:
        actual_fills=fill_by_intent[intent['intent_id']]
        filled=sum(f['qty'] for f in actual_fills)
        at_expiry=sum(f['qty'] for f in actual_fills if f['timestamp_us']<intent['expires_us'])
        close(intent['filled_qty'],filled,1e-10)
        close(intent['filled_at_expiry_qty'],at_expiry,1e-10)
        close(intent['unfilled_at_expiry_qty'],max(0.,intent['planned_qty']-at_expiry),1e-10)
        assert filled<=intent['planned_qty']+1e-10
        if actual_fills:
            assert intent['first_fill_us']==actual_fills[0]['timestamp_us'] and intent['last_fill_us']==actual_fills[-1]['timestamp_us']
        else:
            assert intent['first_fill_us'] is None and intent['last_fill_us'] is None
    planned=sum(r['planned_qty'] for r in eligible)
    filled=sum(r['filled_qty'] for r in eligible)
    notional=sum(r['planned_qty']*r['reference_price'] for r in eligible)
    done=sum(r['filled_qty']*r['reference_price'] for r in eligible)
    missing24=sum(r['unfilled_at_expiry_qty']*r['reference_price'] for r in eligible)
    calculated={'any_fill_intent_rate':sum(r['filled_qty']>0 for r in eligible)/len(eligible) if eligible else None,
        'complete_intent_rate':sum(r['planned_qty']-r['filled_qty']<config['quantity_step']/2 for r in eligible)/len(eligible) if eligible else None,
        'quantity_fill_rate':filled/planned if planned else None,'decision_notional_fill_rate':done/notional if notional else None,
        'decision_notional_fill_rate_at_24h':1-missing24/notional if notional else None,
        'complete_intent_rate_at_24h':sum(r['unfilled_at_expiry_qty']<config['quantity_step']/2 for r in eligible)/len(eligible) if eligible else None,
        'unfilled_decision_notional_at_24h':missing24,'unfilled_decision_notional':notional-done}
    for key,value in calculated.items():
        if value is None: assert summary[key] is None
        else: close(summary[key],value)
    assert summary['intent_count']==len(eligible) and summary['fills']==len(fills) and summary['orders']==len(orders)
    assert summary['fees']==0
    waits=[(r['first_fill_us']-r['not_before_us'])/1e6 for r in eligible if r['first_fill_us'] is not None]
    if waits: close(summary['median_first_fill_wait_seconds'],np.median(waits))
    else: assert summary['median_first_fill_wait_seconds'] is None
    assert summary['first_fill_wait_censored_intents']==sum(r['first_fill_us'] is None for r in eligible)
    children_rate=sum(r['filled_qty']>0 for r in result['orders'])/len(orders) if orders else None
    if children_rate is None: assert summary['child_order_any_fill_rate'] is None
    else: close(summary['child_order_any_fill_rate'],children_rate)
    full_tape=audit_full_tape(result,task,prefix_cash,prefix_base)
    return {'case':folder.name,'passed':True,'hourly_marks':len(marks),'observations':len(result['actions']),
        'fills':len(fills),'orders':len(orders),'intents':len(eligible),'maximum_equity_error':maximum_equity_error,
        'maximum_observation_error':maximum_observation_error,'maximum_cash_error':maximum_cash_error,
        'maximum_base_error':maximum_base_error,'result_canonical_sha256':canonical(result),
        **full_tape}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--hourly',type=Path,required=True)
    parser.add_argument('--annual-trades',type=Path,required=True)
    parser.add_argument('--tardis',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--receipt-name',default='independent_maker_audit.json')
    args=parser.parse_args()
    output=args.output.resolve()
    protocol=read(output/'protocol.json')
    assert read(output/'protocol_receipt.json')['protocol_sha256']==sha(output/'protocol.json')
    assert protocol['model_sha256']==MODEL_SHA and protocol['seed']==3
    assert protocol['trained_symbol']=='ETHUSDT' and protocol['evaluation_symbol']=='ETHFDUSD'
    assert protocol['initial_capital']==200 and not protocol['protective_stop']
    assert not protocol['training_performed'] and not protocol['live_authorization']
    assert protocol['maker_fee_assumed_zero'] and not protocol['maker_queue_identified']
    assert not protocol['actual_account_commission_verified'] and not protocol['maker_annual_return_validated']
    source=protocol['inputs']['source_usdt']['models']['3']
    assert source['model_sha256']==MODEL_SHA and micros(source['maximum_training_input_hour'])<micros('2025-01-01T00:00:00Z')
    assert sha(Path(source['directory'])/'model.zip')==MODEL_SHA
    for name,expected in protocol['source_sha256'].items():
        assert sha(Path(__file__).resolve().parents[1]/name)==expected
    assert sha(args.hourly)==read(Path(args.hourly).parent/'portable_csv_receipt.json')['csv_gz_sha256']
    folders=sorted((output/'cases').glob('*/result.json.gz'))
    assert folders,'No actual maker-simulation results available'
    cases={case['id']:case for case in protocol['cases']}
    assert len(cases)==protocol['expected_cases']==len(folders)
    assert {f.parent.name for f in folders}==set(cases)
    summaries=read(output/'summary.json')
    assert len(summaries)==len(cases)
    source_files={}
    for case in cases.values():
        if case['scope']=='annual_proxy':
            assert len(case['trade_days'])==365
            for day in case['trade_days']:
                if day['path'] in source_files: assert source_files[day['path']]==day['sha256']
                source_files[day['path']]=day['sha256']
        else:
            assert case['scope']=='real_book_samples'
            for key in ('quotes','trades'):
                item=case['source_day'][key]
                source_files[item['path']]=item['sha256']
    for path,expected in source_files.items():
        assert sha(path)==expected
    tasks=[{'folder':str(f.parent),'case':cases[f.parent.name],'parameter_sha256':source['parameter_sha256'],
        'hourly':str(args.hourly.resolve()),'annual':str(args.annual_trades.resolve()),'tardis':str(args.tardis.resolve())} for f in folders]
    with ProcessPoolExecutor(max_workers=min(args.workers,len(tasks))) as pool:
        rows=list(pool.map(audit_case,tasks))
    result={'checked_at':datetime.now(timezone.utc).isoformat(),'passed':True,'scope':'Independent raw-source fill evidence, owned cash/ETH journal, complete hourly NAV and causal13-observation reconstruction; no engine, learner or broker imports',
        'cases':rows,'accounts':len(rows),'hourly_marks':sum(r['hourly_marks'] for r in rows),'observations':sum(r['observations'] for r in rows),
        'fills':sum(r['fills'] for r in rows),'orders':sum(r['orders'] for r in rows),
        'maximum_equity_error':max(r['maximum_equity_error'] for r in rows),'maximum_observation_error':max(r['maximum_observation_error'] for r in rows),
        'source_sha256':sha(__file__),'protocol_sha256':sha(output/'protocol.json'),
        'summary_sha256':sha(output/'summary.json'),'engine_source_sha256':sha(Path(__file__).with_name('maker_research.py')),
        'event_drawdown_full_tape_audited':all(r['event_drawdown_full_tape_audited'] for r in rows),
        'participation_full_tape_audited':all(r['participation_full_tape_audited'] for r in rows),
        'observed_trade_events_checked':sum(r['observed_trade_events_checked'] for r in rows),
        'minute_marks_checked':sum(r['minute_marks_checked'] for r in rows),
        'secondary_own_balance_floor_reductions':sum(r['secondary_own_balance_floor_reductions'] for r in rows),
        'audit_revision':'v2-includes-independent-pretrade-own-balance-second-floor',
        'real_exchange_orders':0,'training_performed':False,'queue_position_known':False,
        'negative_cash_or_inventory':False,
        'claims':{'financial_journal_and_hourly_nav_reconstructed':True,'all13_observations_causal_and_reconstructed':True,
                  'fills_matched_to_original_source_ids_and_prices':True,'participation_budget_and_event_drawdown_full_tape_reconstructed':True,
                  'queue_priority_identified':False,'real_exchange_maker_fill_probability_validated':False,
                  'continuous_real_bbo_maker_annual_performance_validated':False}}
    assert Path(args.receipt_name).name==args.receipt_name
    path=output/args.receipt_name
    with path.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
