"""Hand-computed passive execution and account-boundary checks."""
import numpy as np
import pandas as pd
import pytest

from sac_runtime.maker_research import HOUR_US, DAY_US, MakerConfig, MakerResearchEngine, micros


START = pd.Timestamp("2025-10-23T00:00:00Z")
S = micros(START)


def engine(*, config=None, policy=None, days=1):
    index = pd.date_range(START-pd.Timedelta(hours=1),START+pd.Timedelta(days=days),freq="h",inclusive="left")
    hourly = pd.DataFrame({"open":100.,"high":101.,"low":99.,"close":100.,"volume":100.},index=index)
    features = {START+pd.Timedelta(days=d):np.zeros(10) for d in range(days)}
    return MakerResearchEngine(hourly=hourly,features=features,policy=policy or (lambda obs:.8),start=START,
        end=START+pd.Timedelta(days=days),config=config or MakerConfig(quote_mode="real_book"))


def book(e,seconds,bid=99.,ask=101.):
    e.on_book(S+int(seconds*1e6),bid,ask,bid_qty=2.,ask_qty=2.)


def trade(e,seconds,price=98.,qty=1.,maker=True,tid=1,**kwargs):
    e.on_trade(S+int(seconds*1e6),price,qty,maker,tid,**kwargs)


def test_real_book_mode_refuses_no_book_and_minimum_or_band_is_not_fill_success():
    e=engine(policy=lambda obs:0.)
    trade(e,1.)
    with pytest.raises(ValueError,match="no actual book"):
        e.finish()
    e=engine(policy=lambda obs:.01)
    book(e,1.)
    trade(e,2.)
    r=e.finish()
    assert r["summary"]["intent_count"]==0 and r["summary"]["any_fill_intent_rate"] is None
    assert r["summary"]["band_skipped_days"]==1 and r["summary"]["fills"]==0


def test_no_same_event_latency_touch_or_wrong_aggressor_fill_and_duplicate_is_idempotent():
    e=engine()
    book(e,0.)
    book(e,3600.)
    trade(e,3600.1,98.,1.,True,1)
    trade(e,3600.25,98.,1.,True,2)
    trade(e,3600.5,99.,1.,True,3)
    trade(e,3600.6,98.,1.,False,4)
    assert not e.fills
    trade(e,3601.,98.,1.,True,5)
    trade(e,3601.,98.,1.,True,5)
    assert len(e.fills)==1 and e.fills[0]["qty"]==.01
    assert e.cash==pytest.approx(200.-.01*99.) and e.eth==.01
    assert e.orders[0]["price"]==99. and e.orders[0]["filled_qty"]==.01
    with pytest.raises(ValueError,match="conflicting"):
        trade(e,3601.,97.,1.,True,5)


def test_cancel_pending_can_fill_and_replacement_waits_for_ack_and_only_remaining_qty():
    e=engine()
    book(e,0.)
    book(e,3600.)
    trade(e,3601.,98.,1.,True,1)
    book(e,3631.,98.,100.)
    assert e.orders[0]["status"]=="CANCEL_PENDING" and len(e.orders)==1
    trade(e,3631.1,97.,1.,True,2)
    assert len(e.fills)==2 and all(f["price"]==99. for f in e.fills)
    trade(e,3631.3,97.,1.,True,3)
    assert e.orders[0]["cancel_ack_us"]==S+3_631_250_000
    assert len(e.orders)==2 and e.orders[1]["submitted_us"]==e.orders[0]["cancel_ack_us"]
    assert e.orders[1]["qty"]==pytest.approx(e.intents[0]["planned_qty"]-.02)
    assert len(e.fills)==2  # new child is still in submission latency
    trade(e,3631.6,97.,1.,True,4)
    assert len(e.fills)==3 and e.fills[-1]["price"]==98.


def test_participation_credit_accumulates_before_lot_floor_and_never_creates_fractional_lot():
    e=engine(config=MakerConfig(quote_mode="real_book",participation=.001))
    book(e,0.)
    book(e,3600.)
    for index in range(1,5):
        trade(e,3600.5+index*.1,98.,.025,True,index)
    assert len(e.fills)==1 and e.fills[0]["qty"]==.0001
    assert e.orders[0]["eligible_print_qty"]==pytest.approx(.1)
    assert sum(f["qty"] for f in e.fills)<=e.orders[0]["eligible_print_qty"]*.001+1e-12


def test_proxy_quote_is_explicit_and_new_order_cannot_eat_quote_creating_trade():
    e=engine(config=MakerConfig(quote_mode="trade_proxy",participation=1.))
    trade(e,3600.,100.,100.,True,1)
    assert not e.fills and e.orders[0]["price"]==99.99
    assert e.orders[0]["quote_source_trade_id"]==1 and e.orders[0]["quote_source_id"]=="trade:1"
    trade(e,3600.25,99.,100.,True,2)
    assert not e.fills
    trade(e,3600.3,99.,100.,True,3)
    r=e.finish()
    assert r["summary"]["historical_quote_proxy"]
    assert r["summary"]["maker_exchange_fill_rate_validated"] is False
    assert all(f["maker"] and f["fee"]==0 for f in r["fills"])
    assert r["summary"]["real_exchange_orders"]==0


def test_submit_activation_rechecks_post_only_against_current_book():
    e=engine()
    book(e,0.)
    book(e,3600.)
    book(e,3600.1,97.,98.)
    trade(e,3600.3,97.,100.,True,1)
    assert not e.fills and e.orders[0]["status"]=="REJECTED_POST_ONLY"
    assert e.cash==200 and e.eth==0


def test_hourly_model_highwater_is_separate_from_event_price_peak_and_next_day_is_own_account():
    observations=[]
    def policy(obs):
        observations.append(obs.copy())
        return .8
    e=engine(config=MakerConfig(quote_mode="trade_proxy",participation=1.),policy=policy,days=2)
    trade(e,3600.,100.,100.,True,1)
    trade(e,3601.,99.,100.,True,2)
    trade(e,3602.,200.,100.,False,3)
    trade(e,3603.,100.,100.,True,4)
    trade(e,86401.,100.,100.,True,5)
    assert len(observations)==2
    assert observations[1][12]==pytest.approx(0.)  # no200 price spike in hourly close marks
    assert observations[1][10]>0 and observations[1][11]<1
    r=e.finish()
    assert r["summary"]["event_max_drawdown"]<-.3 and r["summary"]["max_drawdown"]==0.


def test_prior_day_order_must_finish_cancel_before_next_daily_policy_and_fill_race_is_owned():
    e=engine(days=2)
    book(e,0.)
    book(e,3600.)
    trade(e,3601.,98.,1.,True,1)
    book(e,86399.9,99.,101.)
    trade(e,86400.1,98.,1.,True,2)
    assert len(e.actions)==1 and e.orders[0]["status"]=="CANCEL_PENDING"
    trade(e,86400.3,98.,1.,True,3)
    assert len(e.actions)==2 and e.actions[1]["decision_us"]==S+DAY_US+250000
    assert e.actions[1]["base_qty"]==.02
    assert e.orders[0]["cancel_ack_us"]==e.actions[1]["decision_us"]
    assert e.intents[0]["filled_at_expiry_qty"]==.01 and e.intents[0]["filled_qty"]==.02


def test_backfilled_trade_exchange_time_cannot_fill_a_later_order():
    e=engine()
    book(e,0.)
    book(e,3600.)
    trade(e,3601.,98.,100.,True,1,exchange_timestamp_us=S+3599_000_000)
    assert not e.fills
    with pytest.raises(ValueError,match="before execution"):
        trade(e,3602.,98.,1.,True,2,exchange_timestamp_us=S+3603_000_000)


def test_day_end_censors_resting_order_and_minimum_residual_is_not_success():
    e=engine()
    book(e,0.)
    book(e,3600.)
    trade(e,3601.,98.,1.,True,1)
    r=e.finish()
    assert len(r["hourly"])==24 and len(r["actions"])==1
    assert r["orders"][0]["status"]=="END_CENSORED" and r["orders"][0]["cancel_ack_us"] is None
    assert r["summary"]["complete_intent_rate"]==0 and r["summary"]["any_fill_intent_rate"]==1
    assert 0<r["summary"]["quantity_fill_rate"]<1
    with pytest.raises(RuntimeError,match="twice"):
        e.finish()


def test_real_book_source_row_is_preserved_for_exact_quote_provenance():
    e=engine()
    e.on_book(S,99.,101.,bid_qty=2.,ask_qty=2.,source_id="quotes.csv.gz:0")
    e.on_book(S+HOUR_US,99.,101.,bid_qty=2.,ask_qty=2.,source_id="quotes.csv.gz:17")
    assert e.orders[0]["quote_source_id"]=="quotes.csv.gz:17"
    assert e.orders[0]["quote_source_trade_id"] is None


@pytest.mark.parametrize("policy_actions",[(0.,0.),(.8,.8),(.8,0.)])
def test_inactive_array_fast_path_is_exactly_equal_to_every_event_reference(policy_actions):
    def policy():
        cursor=iter(policy_actions)
        return lambda obs:next(cursor)
    config=MakerConfig(quote_mode="trade_proxy",participation=1.)
    fast,reference=engine(config=config,policy=policy(),days=2),engine(config=config,policy=policy(),days=2)
    count=8000
    times=S+np.arange(count,dtype=np.int64)*(2*DAY_US//count)
    prices=100.+3.*np.sin(np.arange(count)*.13)+np.arange(count)*.000001
    arrays=dict(T_us=times,a=np.arange(count,dtype=np.int64),p=prices,q=np.full(count,100.),m=(np.arange(count)%3!=0))
    fast.feed_arrays(**arrays,use_fast_path=True)
    reference.feed_arrays(**arrays,use_fast_path=False)
    a,b=fast.finish(),reference.finish()
    # Full result equality includes peak/trough timestamps, every minute mark,
    # both model observations, orders, cancellation races, fills and all metrics.
    assert a==b
