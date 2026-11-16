"""Synthetic hand cases ensure the independent maker audit rejects false economics."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sac_runtime.maker_research import MakerConfig, MakerResearchEngine, micros
from sac_runtime.maker_independent_audit import audit_case, sha


def dump(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'wt',encoding='utf-8') as stream:
        json.dump(value,stream)


def fixture(tmp_path):
    start=pd.Timestamp('2025-10-23T00:00:00Z')
    end=start+pd.Timedelta(days=1)
    s=micros(start)
    index=pd.date_range(start-pd.Timedelta(days=210),end,freq='h',inclusive='left')
    hourly=pd.DataFrame({'open':100.,'high':110.,'low':90.,'close':100.,'volume':100.},index=index)
    hourly_path=tmp_path/'market/hourly_ethfdusd.csv.gz'
    hourly_path.parent.mkdir()
    hourly.to_csv(hourly_path,index_label='timestamp',compression='gzip')
    (hourly_path.parent/'portable_csv_receipt.json').write_text(json.dumps({'csv_gz_sha256':sha(hourly_path),'synthetic_test_only':True}))
    config=MakerConfig(quote_mode='real_book',participation=.01)
    engine=MakerResearchEngine(hourly=hourly,features={start:np.zeros(10)},policy=lambda obs:.8,start=start,end=end,config=config)
    events=[{'kind':'book','timestamp_us':s,'exchange_timestamp_us':s,'bid':99.,'ask':101.,'bid_qty':2.,'ask_qty':2.,'source_id':'2025-10-23:0'},
            {'kind':'book','timestamp_us':s+3_600_000_000,'exchange_timestamp_us':s+3_600_000_000,'bid':99.,'ask':101.,'bid_qty':2.,'ask_qty':2.,'source_id':'2025-10-23:1'},
            {'kind':'trade','timestamp_us':s+3_601_000_000,'exchange_timestamp_us':s+3_601_000_000,'p':98.,'q':100.,'m':True,'event_id':1},
            {'kind':'trade','timestamp_us':s+3_601_100_000,'exchange_timestamp_us':s+3_601_100_000,'p':98.,'q':100.,'m':True,'event_id':2},
            {'kind':'trade','timestamp_us':s+3_602_000_000,'exchange_timestamp_us':s+3_602_000_000,'p':100.,'q':100.,'m':False,'event_id':3}]
    result=engine.run(events)
    quotes=[]; trades=[]
    for item in events:
        base={'exchange':'binance','symbol':'ETHFDUSD','timestamp':item['exchange_timestamp_us'],'local_timestamp':item['timestamp_us']}
        if item['kind']=='book':
            quotes.append(dict(base,ask_amount=item['ask_qty'],ask_price=item['ask'],bid_price=item['bid'],bid_amount=item['bid_qty']))
        else:
            trades.append(dict(base,id=str(item['event_id']),side='sell' if item['m'] else 'buy',price=item['p'],amount=item['q']))
    tardis=tmp_path/'tardis'; tardis.mkdir()
    for kind,rows in [('quotes',quotes),('trades',trades)]:
        path=tardis/f'2025-10-23_{kind}_ETHFDUSD.csv.gz'
        pd.DataFrame(rows).to_csv(path,index=False,compression='gzip')
        path.with_suffix(path.suffix+'.json').write_text(json.dumps({'sha256':sha(path),'checksum_passed':True,'synthetic_test_only':True}))
    folder=tmp_path/'cases/example'
    dump(folder/'result.json.gz',result)
    task={'folder':str(folder),'hourly':str(hourly_path),'annual':str(tmp_path/'unused'),'tardis':str(tardis)}
    return task,result


def test_source_and_journal_reconstruct_hourly_and_event_risk(tmp_path):
    task,result=fixture(tmp_path)
    row=audit_case(task)
    assert row['passed'] and row['fills']==2 and row['observations']==1
    assert row['event_drawdown_full_tape_audited'] and row['participation_full_tape_audited']
    assert result['summary']['net_return']==pytest.approx(.0076)


@pytest.mark.parametrize('tamper',['quantity','source_price','participation_credit','false_completion','future_observation'])
def test_false_economic_or_causal_claims_are_rejected(tmp_path,tamper):
    task,result=fixture(tmp_path)
    if tamper=='quantity': result['fills'][0]['qty']+=.01
    elif tamper=='source_price': result['fills'][0]['trade_price']+=.01
    elif tamper=='participation_credit': result['orders'][0]['liquidity_budget']+=.01
    elif tamper=='false_completion': result['summary']['quantity_fill_rate']=.5
    else: result['actions'][0]['observation'][0]=.5
    dump(Path(task['folder'])/'result.json.gz',result)
    with pytest.raises(AssertionError):
        audit_case(task)
