"""Exact monetary-grid revision of the frozen v2 maker simulation.

v2 remains immutable diagnostic history. This module retains its scheduling and
policy contract, replacing all economic amounts and proxy tick arithmetic with
integer units. Source prints retain1e-8ETH atoms, finer than our own .0001 lot.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_DOWN
from fractions import Fraction
import heapq
import math

import numpy as np
import pandas as pd

from sac_runtime.maker_research import DAY_US, HOUR_US, MakerConfig, MakerResearchEngine as V2Engine, iso, micros

CASH_SCALE=1_000_000
PRICE_SCALE=100
LOT_SCALE=10_000
ATOM_SCALE=100_000_000
CREDIT_SCALE=100_000_000_000
CREDIT_PER_LOT=CREDIT_SCALE//LOT_SCALE
NUMERIC_VERSION="integer-lot-cent-micro-fdusd-v3"


def grid_integer(value,scale,label):
    value=float(value)
    if not math.isfinite(value) or value<0:
        raise ValueError("Finite nonnegative "+label+" required")
    integer=int(round(value*scale))
    if integer/scale!=value:
        raise ValueError(label+" is not exactly reconstructible on its declared source grid")
    return integer


def grid_array(values,scale,label):
    values=np.asarray(values,dtype=np.float64)
    if not np.isfinite(values).all() or (values<0).any() or (values*scale>np.iinfo(np.int64).max).any():
        raise ValueError("Finite bounded nonnegative source "+label+" required")
    integers=np.rint(values*scale).astype(np.int64)
    if not np.array_equal(integers/scale,values):
        raise ValueError(label+" cannot be losslessly reconstructed on its declared grid")
    return integers


class MakerResearchEngine(V2Engine):
    @property
    def cash(self):
        return self.cash_micro/CASH_SCALE

    @cash.setter
    def cash(self,value):
        self.cash_micro=grid_integer(value,CASH_SCALE,"wallet FDUSD")

    @property
    def eth(self):
        return self.base_lots/LOT_SCALE

    @eth.setter
    def eth(self,value):
        self.base_lots=grid_integer(value,LOT_SCALE,"owned ETH")

    def __init__(self,**kwargs):
        config=kwargs.get("config") or MakerConfig()
        if (config.quantity_step,config.min_quantity,config.tick_size,config.min_notional,config.maker_fee)!=(.0001,.0001,.01,5.,0.):
            raise ValueError("Exact v3 ledger supports only the declared lot=.0001, tick=.01, zero-fee grid")
        if config.fill_rule!="strict_through":
            raise ValueError("This prespecified v3 suite uses strict-through only; no invented queue model")
        participation=Decimal(str(config.participation))*1000
        if participation!=participation.to_integral_value() or not 1<=participation<=1000:
            raise ValueError("Participation must be an exact multiple of .001 for integer subatom credit")
        self.participation_numerator=int(participation)
        self.bps=Fraction(str(config.proxy_offset_bps)) if config.proxy_offset_bps is not None else None
        self.cash_micro=self.base_lots=0
        super().__init__(**kwargs)
        self.close_ticks_by_end={timestamp:grid_integer(price,PRICE_SCALE,"original hourly close") for timestamp,price in self.close_by_end.items()}
        self.hourly_peak_micro=self.event_peak_micro=200*CASH_SCALE
        self.economic_cap_reductions=0

    def _proxy_ticks(self,price_ticks):
        if self.bps is None:
            return price_ticks-self.config.proxy_offset_ticks,price_ticks+self.config.proxy_offset_ticks
        bid=Fraction(price_ticks)*(1-self.bps/10000)
        ask=Fraction(price_ticks)*(1+self.bps/10000)
        return bid.numerator//bid.denominator,-(-ask.numerator//ask.denominator)

    def _set_proxy(self,timestamp,exchange_timestamp,trade_id,price_ticks):
        bid,ask=self._proxy_ticks(int(price_ticks))
        if bid<=0 or bid>=ask:
            raise ValueError("Invalid exact-cent proxy quote")
        self.quote={"timestamp_us":int(timestamp),"exchange_timestamp_us":int(exchange_timestamp),
            "bid_ticks":bid,"ask_ticks":ask,"bid":bid/PRICE_SCALE,"ask":ask/PRICE_SCALE,
            "bid_qty":None,"ask_qty":None,"source_trade_id":int(trade_id),"source_id":f"trade:{trade_id}"}

    def _record_expiry(self):
        if self.intent is not None:
            intent=self.intent
            intent["filled_at_expiry_lots"]=intent["filled_lots"]
            intent["unfilled_at_expiry_lots"]=intent["planned_lots"]-intent["filled_lots"]
            intent["filled_at_expiry_qty"]=intent["filled_at_expiry_lots"]/LOT_SCALE
            intent["unfilled_at_expiry_qty"]=intent["unfilled_at_expiry_lots"]/LOT_SCALE

    def _finish_intent(self,timestamp):
        if self.intent is None:
            return
        intent=self.intent
        intent["closed_us"]=timestamp
        intent["unfilled_lots"]=intent["planned_lots"]-intent["filled_lots"]
        intent["unfilled_qty"]=intent["unfilled_lots"]/LOT_SCALE
        if intent["status"] not in ("SKIPPED_BAND","SKIPPED_MINIMUM"):
            intent["status"]="FILLED" if intent["unfilled_lots"]==0 else ("PARTIAL" if intent["filled_lots"] else "UNFILLED")
        self.intent=None

    def advance_to(self,timestamp):
        timestamp=int(timestamp)
        if timestamp<self.last_clock_us:
            raise ValueError("Input receipt/event time must not go backwards")
        while True:
            options=[]
            if self.controls and self.controls[0][0]<=timestamp:
                options.append((self.controls[0],"control"))
            if self.timers and self.timers[0][0]<=timestamp:
                options.append((self.timers[0],"timer"))
            if not options:
                break
            event,origin=min(options,key=lambda item:item[0][:2])
            heapq.heappop(self.controls if origin=="control" else self.timers)
            at,_,kind,value=event
            self.last_clock_us=at
            if kind=="mark":
                self._mark_hour(at)
            elif kind=="decision":
                self._record_expiry()
                if self.active is not None:
                    self.pending_day=value
                    self._request_cancel(at,"next_daily_decision")
                else:
                    self._finish_intent(at)
                    self._decide(value,at)
            elif kind=="cancel_ack":
                self._on_cancel_ack(at,value)
            elif kind=="activate":
                self._on_activate(at,value)
            else:
                self._try_post(at)
        self.last_clock_us=timestamp

    def _decide(self,day_us,timestamp):
        if day_us>=self.end_us:
            return
        if self.active is not None:
            raise AssertionError("Prior order must have a known terminal state")
        mark_ticks=self.close_ticks_by_end[day_us]
        nav_micro=self.cash_micro+self.base_lots*mark_ticks
        nav=nav_micro/CASH_SCALE
        market=np.asarray(self.features[pd.Timestamp(day_us,unit="us",tz="UTC")],dtype=float)
        obs=np.clip(np.r_[market,self.base_lots*mark_ticks/nav_micro,self.cash_micro/nav_micro,
            max(0.,1-nav/self.hourly_peak)],-10,10).astype(np.float32)
        action=float(np.asarray(self.policy.predict(obs,deterministic=True)[0] if hasattr(self.policy,"predict") else self.policy(obs)).reshape(-1)[0])
        if not math.isfinite(action) or abs(action)>1+1e-6:
            raise ValueError("Invalid deterministic action")
        target=.95*max(float(np.clip(action,-1,1)),0.)
        target_decimal=Decimal(str(target))
        actual=self.base_lots*mark_ticks/nav_micro
        row={"day":iso(day_us),"decision_us":timestamp,"observation":obs.tolist(),"action":action,"target_weight":target,
            "target_weight_decimal":str(target_decimal),"cash":self.cash,"base_qty":self.eth,"cash_micro":self.cash_micro,
            "base_lots":self.base_lots,"model_high_water":self.hourly_peak,"model_high_water_micro":self.hourly_peak_micro,
            "reference_close":mark_ticks/PRICE_SCALE}
        self.actions.append(row)
        if not (target<=1e-12 and self.base_lots>0) and abs(target-actual)<self.config.rebalance_band:
            row["skip_reason"]="REBALANCE_BAND"
            return
        use_quote=self._quote_fresh(timestamp)
        reference2ticks=self.quote["bid_ticks"]+self.quote["ask_ticks"] if use_quote else 2*mark_ticks
        nav2micro=2*self.cash_micro+self.base_lots*reference2ticks
        target_fraction=Fraction(target_decimal)
        delta_numerator=target_fraction.numerator*nav2micro-self.base_lots*target_fraction.denominator*reference2ticks
        planned=abs(delta_numerator)//(target_fraction.denominator*reference2ticks)
        side="BUY" if delta_numerator>0 else "SELL"
        eligible=planned>=1 and planned*reference2ticks>=2*int(Decimal(str(self.config.min_notional))*CASH_SCALE)
        intent={"intent_id":f"intent-{len(self.intents)+1}","day":iso(day_us),"decision_us":timestamp,"side":side,
            "reference_price":reference2ticks/(2*PRICE_SCALE),"reference2_ticks":reference2ticks,
            "reference_timestamp_us":self.quote["timestamp_us"] if use_quote else day_us,
            "reference_source":"known_book_mid" if use_quote and self.config.quote_mode=="real_book" else ("known_trade_proxy_mid" if use_quote else "previous_completed_hour_close"),
            "reference_source_id":self.quote.get("source_id") if use_quote else None,"target_weight":target,"target_weight_decimal":str(target_decimal),
            "planned_lots":planned,"filled_lots":0,"unfilled_lots":planned,"planned_qty":planned/LOT_SCALE,"filled_qty":0.,
            "eligible":bool(eligible),"not_before_us":max(timestamp,day_us+(HOUR_US if side=="BUY" else 0)),"expires_us":day_us+DAY_US,
            "status":"PENDING" if eligible else "SKIPPED_MINIMUM","first_fill_us":None,"last_fill_us":None,"submitted_children":0,
            "notional_at_decision":planned*reference2ticks/(2*CASH_SCALE),"unfilled_qty":planned/LOT_SCALE,"closed_us":None}
        self.intents.append(intent)
        self.intent=intent
        row["intent_id"]=intent["intent_id"]
        self._try_post(timestamp)

    def _try_post(self,timestamp):
        if self.active is not None or self.intent is None or not self.intent["eligible"] or self.pending_day is not None:
            return
        intent=self.intent
        if intent["planned_lots"]==intent["filled_lots"]:
            return
        if not intent["not_before_us"]<=timestamp<intent["expires_us"] or not self._quote_fresh(timestamp):
            return
        if intent["submitted_children"] and timestamp-intent["last_submit_us"]<self.config.reprice_seconds*1e6:
            return
        remaining=intent["planned_lots"]-intent["filled_lots"]
        ticks=self.quote["bid_ticks"] if intent["side"]=="BUY" else self.quote["ask_ticks"]
        if intent["side"]=="BUY":
            nav2micro=2*self.cash_micro+self.base_lots*(self.quote["bid_ticks"]+self.quote["ask_ticks"])
            affordable=max(0,40*self.cash_micro-nav2micro)//(40*ticks)
            quantity=min(remaining,affordable)
        else:
            quantity=min(remaining,self.base_lots)
        if quantity<1 or quantity*ticks<int(Decimal(str(self.config.min_notional))*CASH_SCALE):
            intent["last_skip_reason"]="MINIMUM_ORDER_OR_AVAILABLE_FUNDS"
            return
        order_id=f"order-{len(self.orders)+1}"
        order={"order_id":order_id,"intent_id":intent["intent_id"],"side":intent["side"],"price_ticks":ticks,"price":ticks/PRICE_SCALE,
            "qty_lots":quantity,"filled_lots":0,"remaining_lots":quantity,"qty":quantity/LOT_SCALE,"filled_qty":0.,
            "submitted_us":timestamp,"active_at_us":timestamp+int(self.config.submit_latency_ms*1000),"accepted_at_us":None,
            "cancel_requested_us":None,"cancel_ack_us":None,"status":"SUBMITTING","queue_ahead_initial":0.,"queue_ahead_remaining":0.,
            "eligible_print_atoms":0,"eligible_print_qty":0.,"liquidity_credit_subatoms":0,"liquidity_budget":0.,
            "quote_timestamp_us":self.quote["timestamp_us"],"quote_exchange_timestamp_us":self.quote["exchange_timestamp_us"],
            "quote_bid":self.quote["bid"],"quote_ask":self.quote["ask"],"quote_bid_ticks":self.quote["bid_ticks"],"quote_ask_ticks":self.quote["ask_ticks"],
            "quote_source_trade_id":self.quote.get("source_trade_id"),"quote_source_id":self.quote.get("source_id"),"quote_mode":self.config.quote_mode}
        self.orders.append(order)
        self.order_by_id[order_id]=self.active=order
        intent["submitted_children"]+=1
        intent["last_submit_us"]=timestamp
        heapq.heappush(self.timers,(order["active_at_us"],1,"activate",order_id))

    def _maybe_reprice(self,timestamp):
        order=self.active
        if order is None:
            self._try_post(timestamp)
            return
        if order["status"] in ("SUBMITTING","CANCEL_PENDING") or not self._quote_fresh(timestamp):
            return
        ticks=self.quote["bid_ticks"] if order["side"]=="BUY" else self.quote["ask_ticks"]
        if ticks!=order["price_ticks"] and timestamp-order["submitted_us"]>=self.config.reprice_seconds*1e6:
            self._request_cancel(timestamp,"quote_changed")

    def on_book(self,timestamp_us,bid,ask,*,bid_qty=None,ask_qty=None,exchange_timestamp_us=None,source_id=None):
        bid_ticks,ask_ticks=grid_integer(bid,PRICE_SCALE,"source bid"),grid_integer(ask,PRICE_SCALE,"source ask")
        if bid_ticks<=0 or bid_ticks>=ask_ticks:
            raise ValueError("Uncrossed exact-cent actual book required")
        timestamp_us=int(timestamp_us)
        exchange_timestamp_us=int(exchange_timestamp_us if exchange_timestamp_us is not None else timestamp_us)
        if exchange_timestamp_us>timestamp_us:
            raise ValueError("Quote cannot be observed before exchange time")
        self.advance_to(timestamp_us)
        for quantity in (bid_qty,ask_qty):
            if quantity is not None:
                grid_integer(quantity,ATOM_SCALE,"source top quantity")
        self.quote={"timestamp_us":timestamp_us,"exchange_timestamp_us":exchange_timestamp_us,"bid_ticks":bid_ticks,"ask_ticks":ask_ticks,
            "bid":bid_ticks/PRICE_SCALE,"ask":ask_ticks/PRICE_SCALE,"bid_qty":bid_qty,"ask_qty":ask_qty,
            "source_trade_id":None,"source_id":None if source_id is None else str(source_id)}
        self.book_count+=1
        if self.start_us<=timestamp_us<self.end_us:
            self._maybe_reprice(timestamp_us)

    def _consume_exact(self,timestamp,exchange_timestamp,trade_id,ticks,atoms,buyer_maker):
        order=self.active
        if order is None or order["accepted_at_us"] is None or order["status"] not in ("NEW","PARTIALLY_FILLED","CANCEL_PENDING"):
            return
        if min(timestamp,exchange_timestamp)<=order["active_at_us"]:
            self.pre_activation_prints+=1
            return
        if not (buyer_maker if order["side"]=="BUY" else not buyer_maker):
            return
        if not (ticks<order["price_ticks"] if order["side"]=="BUY" else ticks>order["price_ticks"]):
            return
        order["eligible_print_atoms"]+=atoms
        order["eligible_print_qty"]=order["eligible_print_atoms"]/ATOM_SCALE
        order["liquidity_credit_subatoms"]+=atoms*self.participation_numerator
        credit_before=order["liquidity_credit_subatoms"]
        candidate=min(order["remaining_lots"],credit_before//CREDIT_PER_LOT)
        capacity=self.cash_micro//order["price_ticks"] if order["side"]=="BUY" else self.base_lots
        fill_lots=min(candidate,capacity)
        if fill_lots<candidate:
            self.economic_cap_reductions+=1
        if fill_lots==0:
            order["liquidity_budget"]=credit_before/CREDIT_SCALE
            return
        notional=fill_lots*order["price_ticks"]
        if order["side"]=="BUY":
            self.cash_micro-=notional
            self.base_lots+=fill_lots
        else:
            self.cash_micro+=notional
            self.base_lots-=fill_lots
        if self.cash_micro<0 or self.base_lots<0:
            raise AssertionError("Exact owned wallet became negative")
        order["filled_lots"]+=fill_lots
        order["remaining_lots"]-=fill_lots
        order["filled_qty"]=order["filled_lots"]/LOT_SCALE
        order["liquidity_credit_subatoms"]-=fill_lots*CREDIT_PER_LOT
        order["liquidity_budget"]=order["liquidity_credit_subatoms"]/CREDIT_SCALE
        intent=self.intent
        if intent is None or intent["intent_id"]!=order["intent_id"]:
            raise AssertionError("Fill lost its owned intent")
        intent["filled_lots"]+=fill_lots
        intent["filled_qty"]=intent["filled_lots"]/LOT_SCALE
        intent["unfilled_lots"]=intent["planned_lots"]-intent["filled_lots"]
        intent["unfilled_qty"]=intent["unfilled_lots"]/LOT_SCALE
        if intent["first_fill_us"] is None:
            intent["first_fill_us"]=timestamp
        intent["last_fill_us"]=timestamp
        self.fills.append({"fill_id":f"fill-{len(self.fills)+1}","order_id":order["order_id"],"intent_id":order["intent_id"],
            "trade_id":str(trade_id),"timestamp_us":timestamp,"exchange_timestamp_us":exchange_timestamp,"trade_price":ticks/PRICE_SCALE,
            "trade_qty":atoms/ATOM_SCALE,"source_price_ticks":ticks,"source_qty_atoms":atoms,"buyer_maker":bool(buyer_maker),
            "qty":fill_lots/LOT_SCALE,"qty_lots":fill_lots,"price":order["price_ticks"]/PRICE_SCALE,"price_ticks":order["price_ticks"],
            "notional_micro":notional,"credit_before_subatoms":credit_before,"fee":0.,"maker":True,
            "cash_after":self.cash,"base_after":self.eth,"cash_micro_after":self.cash_micro,"base_lots_after":self.base_lots})
        if order["remaining_lots"]==0:
            order["status"]="FILLED"
            self.active=None
            if self.pending_day is not None:
                day,self.pending_day=self.pending_day,None
                self._finish_intent(timestamp)
                self._decide(day,timestamp)
        elif order["status"]!="CANCEL_PENDING":
            order["status"]="PARTIALLY_FILLED"

    def on_trade(self,timestamp_us,price,quantity,buyer_maker,trade_id,*,exchange_timestamp_us=None):
        timestamp_us=int(timestamp_us)
        exchange_timestamp_us=int(exchange_timestamp_us if exchange_timestamp_us is not None else timestamp_us)
        if exchange_timestamp_us>timestamp_us or type(buyer_maker) not in (bool,np.bool_):
            raise ValueError("Actual received trade chronology and aggressor required")
        ticks,atoms=grid_integer(price,PRICE_SCALE,"source trade price"),grid_integer(quantity,ATOM_SCALE,"source trade quantity")
        if min(ticks,atoms)<=0:
            raise ValueError("Positive actual trade required")
        identity=int(trade_id)
        evidence=(exchange_timestamp_us,float(price),float(quantity),bool(buyer_maker))
        if self.previous_trade_id is not None:
            if identity==self.previous_trade_id and evidence==self.previous_trade_evidence:
                return
            if identity<=self.previous_trade_id:
                raise ValueError("Duplicate-conflicting or out-of-order source trade ID")
        self.previous_trade_id,self.previous_trade_evidence=identity,evidence
        self.advance_to(min(timestamp_us,self.end_us))
        if timestamp_us>=self.end_us:
            return
        self.trade_count+=1
        if timestamp_us>=self.start_us:
            self._consume_exact(timestamp_us,exchange_timestamp_us,trade_id,ticks,atoms,bool(buyer_maker))
            self._mark_event_exact(timestamp_us,ticks)
        if self.config.quote_mode=="trade_proxy":
            self._set_proxy(timestamp_us,exchange_timestamp_us,trade_id,ticks)
        if timestamp_us>=self.start_us:
            self._maybe_reprice(timestamp_us)

    def _mark_hour(self,timestamp):
        ticks=self.close_ticks_by_end[timestamp]
        nav=self.cash_micro+self.base_lots*ticks
        self.hourly_peak_micro=max(self.hourly_peak_micro,nav)
        self.hourly_peak=self.hourly_peak_micro/CASH_SCALE
        drawdown=nav/self.hourly_peak_micro-1
        self.hourly_mdd=min(self.hourly_mdd,drawdown)
        self.last_close=ticks/PRICE_SCALE
        self.hourly_rows.append({"timestamp":iso(timestamp-HOUR_US),"mark_time_us":timestamp,"price":self.last_close,"price_ticks":ticks,
            "equity":nav/CASH_SCALE,"equity_micro":nav,"cash":self.cash,"cash_micro":self.cash_micro,"base_qty":self.eth,"base_lots":self.base_lots,
            "base_value":self.base_lots*ticks/CASH_SCALE,"exposure":self.base_lots*ticks/nav,"drawdown":drawdown})

    def _mark_event_exact(self,timestamp,ticks):
        nav=self.cash_micro+self.base_lots*ticks
        if nav>self.event_peak_micro:
            self.event_peak_micro,self._event_peak_time=nav,timestamp
        self.event_peak=self.event_peak_micro/CASH_SCALE
        drawdown=nav/self.event_peak_micro-1
        if drawdown<self.event_mdd:
            self.event_mdd=drawdown
            self.event_dd_peak_us,self.event_dd_trough_us=self._event_peak_time,timestamp
        row={"timestamp_us":timestamp,"price":ticks/PRICE_SCALE,"price_ticks":ticks,"equity":nav/CASH_SCALE,"equity_micro":nav,
            "cash":self.cash,"cash_micro":self.cash_micro,"base_qty":self.eth,"base_lots":self.base_lots,"drawdown":drawdown}
        if self.minute_marks and self.minute_marks[-1]["timestamp_us"]//60_000_000==timestamp//60_000_000:
            self.minute_marks[-1]=row
        else:
            self.minute_marks.append(row)

    def _bulk_exact(self,times,ids,ticks,atoms,sides):
        self.trade_count+=len(times)
        selected=np.flatnonzero(times>=self.start_us)
        if len(selected):
            maximum_nav=self.cash_micro+self.base_lots*int(ticks[selected].max())
            if max(maximum_nav,self.event_peak_micro)>np.iinfo(np.int64).max:
                raise OverflowError("Exact vector NAV exceeds its declared int64 storage; no wraparound allowed")
            nav=self.cash_micro+self.base_lots*ticks[selected]
            old_peak,old_time=self.event_peak_micro,self._event_peak_time
            peaks=np.maximum.accumulate(np.r_[old_peak,nav])[1:]
            drawdowns=nav/peaks-1
            low=int(np.argmin(drawdowns))
            if drawdowns[low]<self.event_mdd:
                self.event_mdd=float(drawdowns[low])
                self.event_dd_trough_us=int(times[selected[low]])
                self.event_dd_peak_us=int(times[selected[int(np.argmax(nav==peaks[low]))]]) if peaks[low]>old_peak else old_time
            if peaks[-1]>old_peak:
                self.event_peak_micro=int(peaks[-1])
                self._event_peak_time=int(times[selected[int(np.argmax(nav==self.event_peak_micro))]])
            self.event_peak=self.event_peak_micro/CASH_SCALE
            minutes=times[selected]//60_000_000
            lasts=np.r_[np.flatnonzero(minutes[1:]!=minutes[:-1]),len(selected)-1]
            for position in lasts:
                index=selected[position]
                row={"timestamp_us":int(times[index]),"price":int(ticks[index])/PRICE_SCALE,"price_ticks":int(ticks[index]),
                    "equity":int(nav[position])/CASH_SCALE,"equity_micro":int(nav[position]),"cash":self.cash,"cash_micro":self.cash_micro,
                    "base_qty":self.eth,"base_lots":self.base_lots,"drawdown":float(drawdowns[position])}
                if self.minute_marks and self.minute_marks[-1]["timestamp_us"]//60_000_000==row["timestamp_us"]//60_000_000:
                    self.minute_marks[-1]=row
                else:
                    self.minute_marks.append(row)
        self.previous_trade_id=int(ids[-1])
        self.previous_trade_evidence=(int(times[-1]),int(ticks[-1])/PRICE_SCALE,int(atoms[-1])/ATOM_SCALE,bool(sides[-1]))
        self.last_clock_us=int(times[-1])
        self._set_proxy(int(times[-1]),int(times[-1]),int(ids[-1]),int(ticks[-1]))

    def feed_arrays(self,*,T_us,a,p,q,m,use_fast_path=True):
        if not len(T_us)==len(a)==len(p)==len(q)==len(m):
            raise ValueError("Aligned source arrays required")
        times,ids,sides=map(np.asarray,(T_us,a,m))
        if sides.dtype!=np.dtype(bool) or not np.issubdtype(times.dtype,np.integer) or not np.issubdtype(ids.dtype,np.integer):
            raise ValueError("Actual integer clocks/IDs and boolean aggressors required")
        ticks,atoms=grid_array(p,PRICE_SCALE,"source prices"),grid_array(q,ATOM_SCALE,"source print quantities")
        if (ticks<=0).any() or (atoms<=0).any():
            raise ValueError("Positive genuine source data required")
        valid=not len(times) or ((np.diff(times)>=0).all() and (np.diff(ids)>0).all() and (self.previous_trade_id is None or ids[0]>self.previous_trade_id))
        fast=bool(use_fast_path and valid and self.config.quote_mode=="trade_proxy")
        index=0
        upper_cache={}
        while index<len(times):
            timestamp=int(times[index])
            self.advance_to(min(timestamp,self.end_us))
            if timestamp>=self.end_us:
                break
            inactive=(self.intent is None or not self.intent["eligible"] or self.intent["planned_lots"]==self.intent["filled_lots"] or timestamp<self.intent["not_before_us"])
            if fast and self.active is None and self.pending_day is None:
                stop=min(self.end_us,self.controls[0][0] if self.controls else self.end_us,self.timers[0][0] if self.timers else self.end_us)
                if self.intent is not None and timestamp<self.intent["not_before_us"]:
                    stop=min(stop,self.intent["not_before_us"])
                following=int(np.searchsorted(times,stop,side="left"))
                if following>index:
                    small=False
                    if not inactive:
                        if following not in upper_cache:
                            upper_cache[following]=self._proxy_ticks(int(ticks[index:following].max()))[1]
                        remaining=self.intent["planned_lots"]-self.intent["filled_lots"]
                        small=remaining*upper_cache[following]<int(Decimal(str(self.config.min_notional))*CASH_SCALE)
                    if inactive or small:
                        if small and (not self.intent["submitted_children"] or int(times[following-1])-self.intent["last_submit_us"]>=self.config.reprice_seconds*1e6):
                            self.intent["last_skip_reason"]="MINIMUM_ORDER_OR_AVAILABLE_FUNDS"
                        self._bulk_exact(times[index:following],ids[index:following],ticks[index:following],atoms[index:following],sides[index:following])
                        index=following
                        continue
            self.on_trade(timestamp,int(ticks[index])/PRICE_SCALE,int(atoms[index])/ATOM_SCALE,bool(sides[index]),int(ids[index]))
            index+=1

    def finish(self):
        # Let the unchanged lifecycle perform end marks and censoring, then
        # replace only derived amount metrics with exact integer accounting.
        self.advance_to(self.end_us)
        self._record_expiry()
        result=super().finish()
        for row in self.intents:
            row["filled_at_expiry_qty"]=row["filled_at_expiry_lots"]/LOT_SCALE
            row["unfilled_at_expiry_qty"]=row["unfilled_at_expiry_lots"]/LOT_SCALE
        eligible=[row for row in self.intents if row["eligible"]]
        planned=sum(row["planned_lots"] for row in eligible)
        filled=sum(row["filled_lots"] for row in eligible)
        notional2=sum(row["planned_lots"]*row["reference2_ticks"] for row in eligible)
        filled2=sum(row["filled_lots"]*row["reference2_ticks"] for row in eligible)
        residual2=sum(row["unfilled_at_expiry_lots"]*row["reference2_ticks"] for row in eligible)
        final_micro=self.cash_micro+self.base_lots*grid_integer(self.last_close,PRICE_SCALE,"final close")
        summary=result["summary"]
        summary.update(numeric_version=NUMERIC_VERSION,cash_micro=self.cash_micro,base_lots=self.base_lots,final_equity_micro=final_micro,
            final_equity=final_micro/CASH_SCALE,net_pnl=(final_micro-200*CASH_SCALE)/CASH_SCALE,net_return=final_micro/(200*CASH_SCALE)-1,
            complete_intent_rate=sum(row["unfilled_lots"]==0 for row in eligible)/len(eligible) if eligible else None,
            complete_intent_rate_at_24h=sum(row["unfilled_at_expiry_lots"]==0 for row in eligible)/len(eligible) if eligible else None,
            quantity_fill_rate=filled/planned if planned else None,decision_notional_fill_rate=filled2/notional2 if notional2 else None,
            decision_notional_fill_rate_at_24h=1-residual2/notional2 if notional2 else None,
            unfilled_decision_notional=(notional2-filled2)/(2*CASH_SCALE),unfilled_decision_notional_at_24h=residual2/(2*CASH_SCALE),
            cancel_settlement_extra_fill_qty=sum(row["filled_lots"]-row["filled_at_expiry_lots"] for row in eligible)/LOT_SCALE,
            economic_balance_cap_reductions=self.economic_cap_reductions)
        result["numeric_contract"]={"version":NUMERIC_VERSION,"cash_scale":CASH_SCALE,"price_scale":PRICE_SCALE,"lot_scale":LOT_SCALE,
            "source_quantity_atom_scale":ATOM_SCALE,"liquidity_credit_scale":CREDIT_SCALE,"liquidity_credit_per_lot":CREDIT_PER_LOT,
            "target_precision":"Decimal(str(original float target=.95*max(clip(action),0)))","no_epsilon_balance_or_quantity_repair":True}
        return result
