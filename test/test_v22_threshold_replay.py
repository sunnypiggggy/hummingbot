import math
import json
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from backtest_v22_365d import STRUCTURE
from v22_threshold_replay import episodes, gate_inputs, gate_rows, load_predictions, run


@pytest.mark.parametrize('threshold', [0., .1, .5, 1.])
def test_threshold_rule_changes_only_exact_equality(threshold):
    for p in {threshold, max(0., math.nextafter(threshold, 0)), min(1., math.nextafter(threshold, 1))}:
        for rule in ['ge', 'gt']:
            score, boundary = gate_inputs(p, threshold, rule)
            assert (score >= boundary) == (p >= threshold if rule == 'ge' else p > threshold)
            assert 0 <= score <= 1 and 0 <= boundary <= 1


def frame(pair, scores, structure):
    timestamps = np.arange(len(scores), dtype='int64') * 3600
    return pd.DataFrame([dict(pair=pair, fold=0, week_start=0,
                              signal_ts=t, probability=p, threshold=.5,
                              provenance='offline', last_complete_4h_ts=t//14400*14400,
                              **dict(zip(STRUCTURE, structure[i])))
                         for i, (t, p) in enumerate(zip(timestamps, scores))])


def test_mixed_arms_and_scope_around_tie():
    weak, strong = (-1., -1., -1., -1., .8), (1., 1., 1., 1., .2)
    source = frame('ETH-FDUSD', [.6,.6,.4,.5,.5], [strong]*4+[weak])
    ge = pd.DataFrame(gate_rows(source, 'ge'))
    gt = pd.DataFrame(gate_rows(source, 'gt'))
    assert ge.candidate_refreshed.tolist() == [False,True,False,False,True]
    assert ge.enter_source.iloc[-1] == 'mixed'
    assert gt.enter_source.iloc[-1] == 'strict'
    assert ge.risk_off.iloc[-1] and gt.risk_off.iloc[-1]
    source.loc[0, 'probability'] = .4
    assert list(gate_rows(source, 'ge'))[-1]['enter_source'] == 'tie_assisted'
    assert not list(gate_rows(source, 'gt'))[-1]['risk_off']


def test_week_boundary_expires_candidate_and_duplicate_inputs_are_rejected(tmp_path):
    structure = [(1., 1., 1., 1., .2)] * (24*7+2)
    all_rows = []
    for pair in ['BTC-FDUSD', 'ETH-FDUSD']:
        source = frame(pair, [.1]*(24*7 - 1) + [.8,.5,.1], structure)
        source.loc[source.signal_ts >= 7*86400, ['week_start','fold']] = [7*86400, 1]
        source.loc[source.signal_ts >= 7*86400, STRUCTURE] = [-1.,-1.,-1.,-1.,.8]
        signal = list(gate_rows(source, 'ge'))
        assert not signal[-2]['entry_eligible']
        assert not signal[-1]['risk_off']
        all_rows.append(source)
    path = tmp_path/'scores.csv'
    pd.concat(all_rows).to_csv(path,index=False)
    loaded = load_predictions([path],7*86400,7*86400+2*3600)
    assert len(loaded) == len(structure)*2
    with pytest.raises(ValueError,match='missing, duplicate'):
        load_predictions([path,path],7*86400,7*86400+2*3600)
    all_rows[0].loc[3,'last_complete_4h_ts'] = 14400
    pd.concat(all_rows).to_csv(path,index=False)
    with pytest.raises(ValueError,match='completed 4h'):
        load_predictions([path],7*86400,7*86400+2*3600)


def test_episode_uses_usable_open_actual_sells_quote_market_and_censoring():
    signals = pd.DataFrame([dict(rule='ge',pair='BTC-FDUSD',signal_ts=t,transition=transition,
                                 enter_source='strict' if transition=='enter' else '')
                            for t,transition in [(-3600,'enter'),(0,'recover'),(3600,'enter'),
                                                 (7200,'recover'),(10800,'enter')]])
    candles = {}
    for pair, slope in [('BTC-FDUSD', 1),('BTC-USDT', 2)]:
        ts = np.arange(0,14400,300)
        price = 100+np.arange(len(ts))*slope
        candles[pair] = pd.DataFrame(dict(timestamp=ts,open=price,low=price-1,high=price+1))
    fills = pd.DataFrame([dict(strategy='Grid',rule='ge',pair='BTC-FDUSD',ts=3900,
                               reason='V22_RISK_OFF',side='SELL',notional=99.,fee=.1,slippage_cost=.02)])
    result = episodes(signals,candles,fills,0,14400)
    closed = result[(~result.left_censored)&(~result.right_censored)].set_index('strategy')
    assert closed.loc['Grid','v22_sell_fills'] == 1
    assert closed.loc['DCA','v22_sell_fills'] == 0
    assert abs(closed.loc['Grid','episode_price_return_pct'] - (125/113-1)*100) < 1e-12
    assert abs(closed.loc['DCA','episode_price_return_pct'] - (150/126-1)*100) < 1e-12
    assert result.loc[result.left_censored | result.right_censored,'episode_price_return_pct'].isna().all()
    candles['BTC-USDT'].loc[:, ['open','high','low']] = 100
    flat = episodes(signals,candles,fills,0,14400)
    assert flat[(flat.strategy=='DCA') & (flat.enter_ts==3600)].iloc[0].episode_price_direction == 'flat'


def test_empty_execution_artifacts_are_readable_and_repeatable(tmp_path):
    start, end = 7 * 86400, 7 * 86400 + 3600
    times = np.arange(0, end, 3600)
    all_rows = []
    filters = {}
    for pair in ('BTC-FDUSD','ETH-FDUSD','BTC-USDT','ETH-USDT'):
        name = f'binance_{pair}_5m.csv' if pair.endswith('FDUSD') else pair.replace('-','')+'_5m.csv'
        bars = pd.DataFrame({'timestamp':np.arange(start,end,300),'open':100.,'high':100.,
                             'low':100.,'close':100.,'volume':1.})
        bars.to_csv(tmp_path/name,index=False)
        filters[pair] = {'step_size':.00001,'tick_size':.01,'minimum_notional':5,'market_step_size':.00001}
        if pair.endswith('FDUSD'):
            part = frame(pair, [.1]*len(times), [(1.,1.,1.,1.,.2)]*len(times))
            part.loc[part.signal_ts >= start, ['week_start','fold']] = [start,1]
            all_rows.append(part)
    scores, market, output = tmp_path/'pred.csv',tmp_path/'market.json',tmp_path/'results'
    pd.concat(all_rows,ignore_index=True).to_csv(scores,index=False)
    market.write_text(json.dumps({'filters':filters}))
    def snapshot():
        run([scores],tmp_path,market,output,start,end)
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()}
    assert snapshot() == snapshot()
    for filename, columns in [('fills.csv.gz', ['strategy','rule','ts','side','fee']),
                              ('events.csv.gz', ['rule','ts','kind','reason']),
                              ('episodes.csv', ['rule','enter_ts','episode_price_direction'])]:
        result = pd.read_csv(output/filename)
        assert result.empty and set(columns).issubset(result.columns)
    stats = pd.read_csv(output/'summary.csv')
    assert len(stats)==12 and (stats.v22_exit_sell_fills==0).all() and (stats.net_pnl_quote==0).all()
    (tmp_path/'market_data_manifest.json').write_text(json.dumps(
        {'evidence':[{'pair':'BTC-FDUSD','sha256':'mismatched'}]}))
    before = (output/'manifest.json').read_bytes()
    with pytest.raises(ValueError, match='candle hash'):
        run([scores],tmp_path,market,output,start,end)
    assert (output/'manifest.json').read_bytes() == before
