"""Exact lot/cent/cash regression cases; frozen v2 is never changed."""
import numpy as np
import pandas as pd
import pytest

from sac_runtime.maker_research_decimal import (
    CASH_SCALE, CREDIT_PER_LOT, DAY_US, HOUR_US, MakerConfig, MakerResearchEngine, grid_integer, micros,
)

START=pd.Timestamp("2025-10-23T00:00:00Z")
S=micros(START)


def engine(*,days=1,policy=None,config=None,close=2500.):
    index=pd.date_range(START-pd.Timedelta(hours=1),START+pd.Timedelta(days=days),freq="h",inclusive="left")
    hourly=pd.DataFrame({"open":close,"high":close+.01,"low":close-.01,"close":close,"volume":100.},index=index)
    features={START+pd.Timedelta(days=d):np.zeros(10) for d in range(days)}
    return MakerResearchEngine(hourly=hourly,features=features,policy=policy or (lambda obs:.03),start=START,
        end=START+pd.Timedelta(days=days),config=config or MakerConfig(quote_mode="real_book"))


def book(e,seconds,bid=2500.,ask=2500.02):
    e.on_book(S+int(seconds*1e6),bid,ask,bid_qty=1.,ask_qty=1.,source_id=f"book:{seconds}")


def trade(e,seconds,*,price=2499.99,qty=.01,m=True,tid):
    e.on_trade(S+int(seconds*1e6),price,qty,m,tid)


def test_proxy_one_tick_does_not_become_two_ticks_from_float_subtraction():
    e=engine(config=MakerConfig(quote_mode="trade_proxy"),policy=lambda obs:0.)
    trade(e,1.,price=100.10,qty=1.,tid=1)
    assert e.quote["bid_ticks"]==10009 and e.quote["ask_ticks"]==10011
    trade(e,2.,price=2500.12,qty=1.,tid=2)
    assert e.quote["bid_ticks"]==250011 and e.quote["ask_ticks"]==250013
    arrays={"T_us":np.array([S+3_000_000,S+4_000_000],dtype=np.int64),"a":np.array([3,4],dtype=np.int64),
        "p":np.array([100.10,2500.12]),"q":np.ones(2),"m":np.ones(2,dtype=bool)}
    e.feed_arrays(**arrays)
    assert e.quote["bid_ticks"]==250011 and e.quote["ask_ticks"]==250013


def test_twenty_two_split_buy_lots_then_all_sell_has_no_fictitious_dust():
    actions=iter([.03,0.])
    e=engine(days=2,policy=lambda obs:next(actions))
    book(e,0.)
    book(e,3600.)
    assert e.orders[0]["qty_lots"]==22
    for n in range(22):
        trade(e,3601+n,tid=n+1)
    assert e.base_lots==22 and e.cash_micro==194_500_000
    book(e,86400.,2499.98,2500.)
    assert e.orders[1]["qty_lots"]==22
    for n in range(21):
        trade(e,86401+n,price=2500.01,m=False,tid=23+n)
    assert e.base_lots==1 and e.orders[1]["remaining_lots"]==1
    trade(e,86422.,price=2500.01,m=False,tid=44)
    assert e.base_lots==0 and e.cash_micro==200_000_000
    assert e.orders[1]["filled_lots"]==22 and e.orders[1]["remaining_lots"]==0
    assert e.fills[-1]["notional_micro"]==250_000  # partial fill below5 is legal
    result=e.finish()
    assert result["summary"]["complete_intent_rate"]==1 and result["summary"]["economic_balance_cap_reductions"]==0
    assert all(row["planned_lots"]==row["filled_lots"] and row["unfilled_lots"]==0 for row in result["intents"])


def test_printed_atoms_smaller_than_own_lot_accumulate_without_early_floor():
    e=engine()
    book(e,0.)
    book(e,3600.)
    for n in range(199):
        trade(e,3600.5+n*.001,qty=.00005,tid=n+1)
    assert not e.fills
    trade(e,3600.7,qty=.00005,tid=200)
    assert len(e.fills)==1 and e.fills[0]["qty_lots"]==1
    assert e.orders[0]["liquidity_credit_subatoms"]==0
    assert e.fills[0]["credit_before_subatoms"]==CREDIT_PER_LOT


def test_buy_capacity_uses_exact_cash_reserve_and_never_borrows():
    e=engine(policy=lambda obs:1.,close=1000.)
    book(e,0.,1000.,1000.02)
    book(e,3600.,10000.,10000.02)
    assert e.intents[0]["planned_lots"]==1900
    assert e.orders[0]["qty_lots"]==190  # quote moved tenfold before01UTC
    trade(e,3601.,price=9999.99,qty=1000.,tid=1)
    assert e.cash_micro==10_000_000 and e.base_lots==190
    assert e.cash_micro>=0 and e.economic_cap_reductions==0


def manual_intent(e,lots):
    e.advance_to(S)
    intent={"intent_id":"manual-unit-probe","eligible":True,"planned_lots":lots,"filled_lots":0,"submitted_children":0,
        "side":"BUY","not_before_us":S,"expires_us":S+DAY_US,"planned_qty":lots/10000,"filled_qty":0.}
    e.intent=intent
    e.intents.append(intent)


def test_new_order_minimum_exactly_five_is_allowed_and_below_five_is_skipped():
    e=engine(policy=lambda obs:0.)
    manual_intent(e,20)
    book(e,.001)
    assert len(e.orders)==1 and e.orders[0]["qty_lots"]==20
    e=engine(policy=lambda obs:0.)
    manual_intent(e,19)
    book(e,.001)
    assert not e.orders and e.intent["last_skip_reason"]=="MINIMUM_ORDER_OR_AVAILABLE_FUNDS"


def test_partial_cancel_fill_and_exact_remaining_preserve_one_owned_order():
    e=engine()
    book(e,0.)
    book(e,3600.)
    trade(e,3601.,tid=1)
    book(e,3631.,2500.01,2500.03)
    trade(e,3631.1,price=2499.99,tid=2)
    assert e.orders[0]["filled_lots"]==2 and e.orders[0]["status"]=="CANCEL_PENDING"
    trade(e,3631.3,price=2499.99,tid=3)
    assert e.orders[1]["qty_lots"]==20 and e.orders[0]["cancel_ack_us"]==e.orders[1]["submitted_us"]
    assert e.orders[1]["filled_lots"]==0
    trade(e,3631.6,price=2499.99,tid=4)
    assert e.orders[1]["filled_lots"]==1 and e.intents[0]["filled_lots"]==3


@pytest.mark.parametrize("bad_config",[{"quantity_step":.00001},{"tick_size":.001},{"min_quantity":.001},{"min_notional":4.}])
def test_other_monetary_grids_are_rejected_instead_of_using_wrong_scales(bad_config):
    with pytest.raises(ValueError,match="grid"):
        engine(config=MakerConfig(**bad_config))


def test_source_grid_validation_uses_exact_roundtrip_no_epsilon():
    assert grid_integer(2500.12,100,"price")==250012
    assert grid_integer(.00000001,100000000,"amount")==1
    with pytest.raises(ValueError,match="reconstructible"):
        grid_integer(2500.1200000000003,100,"price")


def test_completed_intent_never_becomes_a_minimum_skip_after_thirty_seconds():
    from sac_runtime.maker_evaluation_decimal import fingerprints
    cfg=MakerConfig(quote_mode="trade_proxy")
    a,b=engine(config=cfg),engine(config=cfg)
    arrays={"T_us":S+np.array([3600_000_000,3601_000_000,3631_000_000,3700_000_000],dtype=np.int64),
        "a":np.arange(1,5,dtype=np.int64),"p":np.array([2500.,2499.98,2500.,2500.12]),"q":np.ones(4),"m":np.ones(4,dtype=bool)}
    a.feed_arrays(**arrays,use_fast_path=True)
    b.feed_arrays(**arrays,use_fast_path=False)
    fast,reference=a.finish(),b.finish()
    assert fast["intents"][0]["planned_lots"]==fast["intents"][0]["filled_lots"]
    assert "last_skip_reason" not in fast["intents"][0]
    assert fingerprints(fast)==fingerprints(reference)


@pytest.mark.parametrize("policy_actions",[(0.,0.),(.8,.8),(.8,0.)])
def test_exact_units_fast_and_reference_match_every_result_field(policy_actions):
    def policy():
        iterator=iter(policy_actions)
        return lambda obs:next(iterator)
    cfg=MakerConfig(quote_mode="trade_proxy",participation=1.)
    a,b=engine(days=2,config=cfg,policy=policy(),close=100.),engine(days=2,config=cfg,policy=policy(),close=100.)
    n=8000
    ticks=np.rint((100+3*np.sin(np.arange(n)*.13))*100).astype(np.int64)
    arrays={"T_us":S+np.arange(n,dtype=np.int64)*(2*DAY_US//n),"a":np.arange(n,dtype=np.int64),"p":ticks/100.,
        "q":np.full(n,100.),"m":np.arange(n)%3!=0}
    a.feed_arrays(**arrays,use_fast_path=True)
    b.feed_arrays(**arrays,use_fast_path=False)
    from sac_runtime.maker_evaluation_decimal import fingerprints
    fast,reference=a.finish(),b.finish()
    assert fast==reference and fingerprints(fast)==fingerprints(reference)
