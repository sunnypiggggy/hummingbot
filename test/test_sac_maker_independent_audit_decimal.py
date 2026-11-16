"""Independent exact audit rejects altered journals and avoids old one-lot artifacts."""
import gzip
import json
from pathlib import Path

import pytest

from sac_runtime.maker_independent_audit_decimal import audit_case,exact_fill,proxy_ticks,units,PER_LOT
from sac_runtime.maker_research_decimal import MakerResearchEngine
from sac_runtime.maker_activation_audit_decimal import latest_quote,one as activation_case
from sac_runtime.maker_independent_audit_decimal import DAY,HOUR,micros
import test.test_sac_maker_independent_audit as original_fixture


def fixture(tmp_path,monkeypatch):
    monkeypatch.setattr(original_fixture,'MakerResearchEngine',MakerResearchEngine)
    return original_fixture.fixture(tmp_path)


def test_exact_source_journal_causal_observations_and_event_marks(tmp_path,monkeypatch):
    task,result=fixture(tmp_path,monkeypatch)
    actual=audit_case(task)
    assert actual['passed'] and actual['fills']==2 and actual['maximum_equity_error']==0
    assert result['numeric_contract']['no_epsilon_balance_or_quantity_repair']


def test_full_sell_and_split_fill_do_not_leave_binary_float_lot():
    base=units(.0022,10_000)
    quantity,_=exact_fill(22,22*PER_LOT,'SELL',0,base,280826)
    assert quantity==22 and base-quantity==0
    base=22
    for requested in (5,3,7,7):
        quantity,_=exact_fill(base,requested*PER_LOT,'SELL',0,base,280826)
        assert quantity==requested
        base-=quantity
    assert base==0


def test_integer_proxy_tick_and_fractional_bps_rounding():
    assert proxy_ticks(units(100.10,100),{'proxy_offset_ticks':1})==(10009,10011)
    assert proxy_ticks(10010,{'proxy_offset_bps':1})==(10008,10012)


def test_sub_lot_source_prints_accumulate_without_premature_floor():
    # 1% participation in 100 separate .0001ETH prints buys exactly one lot.
    credit=0
    for _ in range(99):
        credit+=units(.0001,100_000_000)*10
        assert exact_fill(1,credit,'BUY',100_000_000,0,10000)[0]==0
    credit+=units(.0001,100_000_000)*10
    assert exact_fill(1,credit,'BUY',100_000_000,0,10000)[0]==1
    # A source print need not itself be on our larger .0001 own-order lot.
    assert units(.00000001,100_000_000)==1


def test_activation_reads_strictly_prior_book_and_end_boundary(tmp_path,monkeypatch):
    task,result=fixture(tmp_path,monkeypatch)
    case={'id':'example','start':result['summary']['start'],'end_exclusive':result['summary']['end_exclusive'],'config':result['config']}
    start=micros(case['start'])
    prior=latest_quote(case,start+HOUR,task['annual'],task['tardis'])
    assert prior['local_us']==start # The same-time market row follows controls.
    final=latest_quote(case,start+DAY,task['annual'],task['tardis'])
    assert final['local_us']==start+HOUR # No nonexistent next-day file is opened.
    checked=activation_case((case,task['folder'],task['annual'],task['tardis']))
    assert checked['passed'] and checked['accepted_passive']==1


@pytest.mark.parametrize('tamper',['qty_lots','cash_micro_after','credit_before_subatoms','proxy_tick','false_completion','future_observation'])
def test_false_exact_or_causal_claims_rejected(tmp_path,monkeypatch,tamper):
    task,result=fixture(tmp_path,monkeypatch)
    if tamper in ('qty_lots','cash_micro_after','credit_before_subatoms'): result['fills'][0][tamper]+=1
    elif tamper=='proxy_tick': result['orders'][0]['quote_bid_ticks']-=1
    elif tamper=='false_completion': result['summary']['quantity_fill_rate']=.5
    else: result['actions'][0]['observation'][0]=.5
    with gzip.open(Path(task['folder'])/'result.json.gz','wt',encoding='utf-8') as stream: json.dump(result,stream)
    with pytest.raises(AssertionError): audit_case(task)
