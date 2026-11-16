"""Supplemental v3 exact-cent observed-source post-only activation audit."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from sac_runtime.maker_independent_audit_decimal import read,sha,canonical,micros,date_of,load_trades,load_quotes,proxy_ticks,units,PRICE


def latest_quote(case,active,annual,tardis):
    real=case['config']['quote_mode']=='real_book'
    first_day=pd.Timestamp(case['start']).normalize()
    # Controls are still processed at the exclusive end; never open next day's
    # unavailable sample file just because an activation is exactly midnight.
    day=pd.Timestamp(min(active,micros(case['end_exclusive'])-1),unit='us',tz='UTC').normalize()
    while day>=first_day:
        name=day.strftime('%Y-%m-%d')
        if real:
            quotes=load_quotes(tardis,name)
            index=int(np.searchsorted(quotes['local_timestamp'],active,'left'))-1
            if index>=0:
                return {'local_us':int(quotes['local_timestamp'][index]),'exchange_us':int(quotes['timestamp'][index]),
                        'bid_ticks':units(quotes['bid_price'][index],PRICE),'ask_ticks':units(quotes['ask_price'][index],PRICE),'source_id':name+':'+str(index)}
        else:
            tape=load_trades(annual,name,False)
            index=int(np.searchsorted(tape['local'],active,'left'))-1
            if index>=0:
                bid,ask=proxy_ticks(units(tape['p'][index],PRICE),case['config'])
                return {'local_us':int(tape['local'][index]),'exchange_us':int(tape['exchange'][index]),
                        'bid_ticks':bid,'ask_ticks':ask,
                        'source_id':str(int(tape['a'][index]))}
        day-=pd.Timedelta(days=1)
    return None


def one(task):
    case,folder,annual,tardis,*expected_identity=task
    result=read(Path(folder)/'result.json.gz')
    if expected_identity:
        assert canonical(result)==expected_identity[0],'Activation audit must identify the exact independently audited journal'
    assert result['config']==case['config']
    assert case['config']['submit_latency_ms']>0,'Zero-latency same-event submission requires explicit intra-event sequencing proof'
    end=micros(case['end_exclusive'])
    checks=[]
    for order in result['orders']:
        at=order['active_at_us']
        row={'order_id':order['order_id'],'activation_us':at,'recorded_status':order['status'],'accepted_at_us':order['accepted_at_us']}
        if at>end:
            assert order['accepted_at_us'] is None and order['status']=='END_CENSORED'
            row['classification']='activation_after_observed_window_censored'
            checks.append(row)
            continue
        if order['cancel_ack_us'] is not None and order['cancel_ack_us']<at:
            assert order['accepted_at_us'] is None and order['status']=='CANCELED'
            row['classification']='canceled_before_activation'
            checks.append(row)
            continue
        quote=latest_quote(case,at,annual,tardis)
        fresh=(quote is not None and 0<=at-quote['local_us']<=case['config']['max_quote_age_seconds']*1e6
               and 0<=at-quote['exchange_us']<=case['config']['max_quote_age_seconds']*1e6)
        cross=(quote is not None and (order['price_ticks']>=quote['ask_ticks'] if order['side']=='BUY' else order['price_ticks']<=quote['bid_ticks']))
        row.update(latest_source_before_activation=quote,fresh=bool(fresh),crosses=bool(cross))
        expected='REJECTED_STALE_QUOTE' if not fresh else ('REJECTED_POST_ONLY' if cross else 'ACCEPTED_PASSIVE')
        row['classification']=expected
        if expected=='ACCEPTED_PASSIVE':
            assert order['accepted_at_us']==at and order['status'] in ('NEW','PARTIALLY_FILLED','CANCEL_PENDING','FILLED','CANCELED','END_CENSORED')
        else:
            assert order['accepted_at_us'] is None
            obscured=(order['status']=='CANCELED' and order['cancel_requested_us'] is not None and
                      order['cancel_requested_us']<=at and order['cancel_ack_us'] is not None and order['cancel_ack_us']>=at)
            assert order['status']==expected or obscured,'Post-only/stale rejection classification differs from actual available source'
            row['rejection_classification_overwritten_by_later_cancel_ack']=bool(obscured)
        checks.append(row)
    return {'case_id':case['id'],'passed':True,'orders':len(checks),'checks':checks,'result_file_sha256':sha(Path(folder)/'result.json.gz'),
            'accepted_passive':sum(r['classification']=='ACCEPTED_PASSIVE' for r in checks),
            'post_only_rejections':sum(r['classification']=='REJECTED_POST_ONLY' for r in checks),
            'stale_rejections':sum(r['classification']=='REJECTED_STALE_QUOTE' for r in checks),
            'canceled_before_activation':sum(r['classification']=='canceled_before_activation' for r in checks),
            'activation_censored':sum(r['classification']=='activation_after_observed_window_censored' for r in checks),
            'rejection_status_overwritten_cancel_races':sum(r.get('rejection_classification_overwritten_by_later_cancel_ack',False) for r in checks)}


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--annual-trades',type=Path,required=True)
    parser.add_argument('--tardis',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    output=args.output.resolve(); protocol=read(output/'protocol.json')
    independent=read(output/'independent_maker_audit.json')
    assert independent['passed'] and independent['protocol_sha256']==sha(output/'protocol.json')
    assert independent['summary_sha256']==sha(output/'summary.json')
    identities={row['case']:row['result_canonical_sha256'] for row in independent['cases']}
    assert set(identities)=={case['id'] for case in protocol['cases']}
    tasks=[(case,str(output/'cases'/case['id']),str(args.annual_trades.resolve()),str(args.tardis.resolve()),identities[case['id']]) for case in protocol['cases']]
    with ProcessPoolExecutor(max_workers=min(args.workers,len(tasks))) as pool:
        rows=list(pool.map(one,tasks))
    receipt={'checked_at':datetime.now(timezone.utc).isoformat(),'passed':True,'accounts':len(rows),'cases':rows,
        'orders_checked':sum(r['orders'] for r in rows),'accepted_passive':sum(r['accepted_passive'] for r in rows),
        'post_only_rejections':sum(r['post_only_rejections'] for r in rows),'stale_rejections':sum(r['stale_rejections'] for r in rows),
        'canceled_before_activation':sum(r['canceled_before_activation'] for r in rows),'activation_censored':sum(r['activation_censored'] for r in rows),
        'rejection_status_overwritten_cancel_races':sum(r['rejection_status_overwritten_cancel_races'] for r in rows),
        'basis':'Latest actually observed BBO or explicitly generated past-trade proxy with local receipt time strictly earlier than activation; controls precede market rows at ties. Check freshness on both receipt/exchange clocks and LIMIT_MAKER noncrossing at arrival, not only submission.',
        'limits':'Simulation post-only contract verified against supplied market history; actual exchange acceptance/queue/market impact remain unobserved.',
        'protocol_sha256':sha(output/'protocol.json'),'summary_sha256':sha(output/'summary.json'),'source_sha256':sha(__file__),
        'independent_audit_sha256':sha(output/'independent_maker_audit.json'),'engine_source_sha256':independent['engine_source_sha256'],
        'helper_source_sha256':sha(Path(__file__).with_name('maker_independent_audit_decimal.py')),
        'real_orders':0,'model_or_original_result_changed':False}
    with (output/'independent_maker_activation_audit.json').open('x',encoding='utf-8') as stream:
        json.dump(receipt,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='cases'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
