"""Isolated, causal maker replay. No broker, credentials, risk lock or live API.

Trade-derived quotes and unidentified queue priority are explicit assumptions.
Neither historical OHLC touches nor a zero commission imply an exchange fill.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_DOWN, ROUND_UP
import heapq
import math
from typing import Iterable

import numpy as np
import pandas as pd

HOUR_US = 3_600_000_000
DAY_US = 24 * HOUR_US


def micros(value):
    value = pd.Timestamp(value)
    if value.tzinfo is None:
        raise ValueError("Explicit timezone required")
    return int(value.tz_convert("UTC").value // 1000)


def iso(value):
    return pd.Timestamp(int(value), unit="us", tz="UTC").isoformat()


def floor_quantity(value, step=.0001):
    if not math.isfinite(float(value)) or value < 0:
        raise ValueError("Nonnegative finite own quantity required")
    return float((Decimal(str(value))/Decimal(str(step))).to_integral_value(rounding=ROUND_DOWN)*Decimal(str(step)))


def rounded_price(value, side, tick=.01):
    rounding = ROUND_DOWN if side == "BUY" else ROUND_UP
    return float((Decimal(str(value))/Decimal(str(tick))).to_integral_value(rounding=rounding)*Decimal(str(tick)))


@dataclass(frozen=True)
class MakerConfig:
    quote_mode: str = "trade_proxy"
    participation: float = .01
    proxy_offset_ticks: int = 1
    proxy_offset_bps: float | None = None
    submit_latency_ms: float = 250.
    cancel_latency_ms: float = 250.
    reprice_seconds: float = 30.
    max_quote_age_seconds: float = 5.
    fill_rule: str = "strict_through"
    queue_ahead_qty: float = 0.
    queue_multiplier: float = 1.
    quantity_step: float = .0001
    min_quantity: float = .0001
    min_notional: float = 5.
    tick_size: float = .01
    maker_fee: float = 0.
    initial_cash: float = 200.
    cash_floor: float = .05
    asset_cap: float = .95
    rebalance_band: float = .025

    def __post_init__(self):
        if self.quote_mode not in ("trade_proxy", "real_book") or self.fill_rule not in ("strict_through", "queue_touch"):
            raise ValueError("Explicit quote and execution scenario required")
        values = asdict(self)
        if any(not math.isfinite(v) for v in values.values() if isinstance(v, (int, float))):
            raise ValueError("Finite scenario parameters required")
        if not 0 < self.participation <= 1 or self.proxy_offset_ticks < 1 or (self.proxy_offset_bps is not None and self.proxy_offset_bps <= 0):
            raise ValueError("Positive bounded participation and proxy offset required")
        if min(self.submit_latency_ms,self.cancel_latency_ms) < 0 or self.reprice_seconds < 30 or self.max_quote_age_seconds <= 0:
            raise ValueError("Nonnegative latency and minimum30s reprice interval required")
        if min(self.queue_ahead_qty,self.queue_multiplier) < 0 or min(self.quantity_step,self.min_quantity,self.min_notional,self.tick_size) <= 0:
            raise ValueError("Nonnegative queue and positive exchange filters required")
        if self.maker_fee != 0 or self.initial_cash != 200 or (self.cash_floor,self.asset_cap,self.rebalance_band) != (.05,.95,.025):
            raise ValueError("This research fixes200FDUSD, zero assumed maker fee and original position rules")


class MakerResearchEngine:
    """Daily policy plus one independently owned passive order at a time.

    ``features`` is the original causal ``FdusdSACEnv._features`` mapping.
    ``hourly`` contains actual ETHFDUSD OHLCV, indexed by hour open, including
    warmup. Hourly model-DD and finer event-DD deliberately use different peaks.
    Stream time is local receipt time when available. Exchange trade time must
    also be strictly after order activation, so backfilled prints cannot fill.
    """
    def __init__(self, *, hourly, features, policy, start, end, config=None):
        self.config = config or MakerConfig()
        self.start_us, self.end_us = micros(start), micros(end)
        if self.start_us % DAY_US or self.end_us % DAY_US or self.start_us >= self.end_us:
            raise ValueError("Nonempty UTC whole-day interval required")
        if self.start_us < micros("2025-01-01T00:00:00Z"):
            raise ValueError("Frozen source training era cannot be a new evaluation")
        if not isinstance(hourly.index,pd.DatetimeIndex) or hourly.index.tz is None or hourly.index.has_duplicates or not hourly.index.is_monotonic_increasing:
            raise ValueError("Ordered genuine timezone-aware hourly data required")
        self.hourly = hourly.copy()
        self.hourly.index = self.hourly.index.tz_convert("UTC")
        self.features, self.policy = features, policy
        hours = pd.date_range(pd.Timestamp(self.start_us,unit="us",tz="UTC"),pd.Timestamp(self.end_us,unit="us",tz="UTC"),freq="h",inclusive="left")
        needed = pd.DatetimeIndex([hours[0]-pd.Timedelta(hours=1),*hours])
        actual = self.hourly.reindex(needed)
        if not {"open","high","low","close","volume"} <= set(actual) or not np.isfinite(actual[["open","high","low","close","volume"]].to_numpy()).all():
            raise ValueError("Complete actual mark prices required; no filling")
        if (actual[["open","high","low","close"]] <= 0).any().any() or (actual.volume < 0).any():
            raise ValueError("Invalid actual market prices")
        self.close_by_end = {micros(t)+HOUR_US:float(v) for t,v in actual.close.items()}
        for day_us in range(self.start_us,self.end_us,DAY_US):
            day = pd.Timestamp(day_us,unit="us",tz="UTC")
            values = np.asarray(features.get(day,[]),dtype=float)
            if values.shape != (10,) or not np.isfinite(values).all():
                raise ValueError("Every decision requires original10 causal market features")
        self.cash, self.eth = 200., 0.
        self.hourly_peak = self.event_peak = 200.
        self.hourly_mdd = self.event_mdd = 0.
        self.last_close = self.close_by_end[self.start_us]
        self.last_clock_us = self.start_us-1
        self.quote = None
        self.active = self.intent = None
        self.pending_day = None
        self.controls = []
        for day_us in range(self.start_us,self.end_us,DAY_US):
            heapq.heappush(self.controls,(day_us,2,"decision",day_us))
            heapq.heappush(self.controls,(day_us+HOUR_US,3,"wake",None))
        for hour_us in range(self.start_us+HOUR_US,self.end_us+1,HOUR_US):
            heapq.heappush(self.controls,(hour_us,0,"mark",None))
        self.timers = []
        self.actions, self.intents, self.orders, self.fills = [], [], [], []
        self.hourly_rows, self.minute_marks = [], []
        self.order_by_id = {}
        self.trade_count = self.book_count = self.pre_activation_prints = 0
        self.previous_trade_id = None
        self.previous_trade_evidence = None
        self.current_trade_us = self.current_trade_exchange_us = None
        self._finished = False
        self.event_dd_peak_us = self.start_us
        self.event_dd_trough_us = self.start_us
        self._event_peak_time = self.start_us

    def _quantity(self, value):
        return floor_quantity(max(float(value),0.),self.config.quantity_step)

    def _quote_fresh(self, timestamp):
        return (self.quote is not None and 0 <= timestamp-self.quote["timestamp_us"] <= self.config.max_quote_age_seconds*1e6
                and 0 <= timestamp-self.quote["exchange_timestamp_us"] <= self.config.max_quote_age_seconds*1e6)

    def _finish_intent(self, timestamp):
        if self.intent is None:
            return
        intent = self.intent
        intent["closed_us"] = timestamp
        intent["unfilled_qty"] = max(0.,intent["planned_qty"]-intent["filled_qty"])
        if intent["status"] not in ("SKIPPED_BAND", "SKIPPED_MINIMUM"):
            intent["status"] = "FILLED" if intent["unfilled_qty"] < self.config.quantity_step/2 else ("PARTIAL" if intent["filled_qty"]>0 else "UNFILLED")
        self.intent = None

    def _request_cancel(self, timestamp, reason):
        order = self.active
        if order is None or order["status"] == "CANCEL_PENDING":
            return
        order.update(status="CANCEL_PENDING",cancel_requested_us=timestamp,cancel_reason=reason)
        due = timestamp+int(self.config.cancel_latency_ms*1000)
        order["cancel_due_us"] = due
        heapq.heappush(self.timers,(due,1,"cancel_ack",order["order_id"]))

    def _on_cancel_ack(self, timestamp, order_id):
        order = self.order_by_id[order_id]
        order["cancel_ack_us"] = timestamp
        if order["status"] != "FILLED":
            order["status"] = "CANCELED"
        if self.active is order:
            self.active = None
        if self.pending_day is not None and self.active is None:
            day = self.pending_day
            self.pending_day = None
            self._finish_intent(timestamp)
            self._decide(day,timestamp)
        self._try_post(timestamp)

    def _on_activate(self, timestamp, order_id):
        order = self.order_by_id[order_id]
        if order["status"] in ("FILLED","CANCELED","END_CENSORED"):
            return
        if self.active is not order:
            raise AssertionError("A submit acknowledgement lost its owned order")
        if not self._quote_fresh(timestamp):
            order["status"] = "REJECTED_STALE_QUOTE"
            self.active = None
            return
        crosses = order["price"] >= self.quote["ask"] if order["side"]=="BUY" else order["price"] <= self.quote["bid"]
        if crosses:
            order["status"] = "REJECTED_POST_ONLY"
            self.active = None
            return
        if order["status"] != "CANCEL_PENDING":
            order["status"] = "NEW"
        order["accepted_at_us"] = timestamp
        if self.config.fill_rule == "queue_touch":
            quantity = self.quote["bid_qty"] if order["side"]=="BUY" else self.quote["ask_qty"]
            if quantity is None and self.config.queue_multiplier:
                raise ValueError("Queue-touch requires observed top quantity or explicitly zero multiplier")
            order["queue_ahead_initial"] = self.config.queue_ahead_qty+self.config.queue_multiplier*(quantity or 0.)
            order["queue_ahead_remaining"] = order["queue_ahead_initial"]

    def advance_to(self, timestamp):
        timestamp = int(timestamp)
        if timestamp < self.last_clock_us:
            raise ValueError("Input receipt/event time must not go backwards")
        while True:
            options = []
            if self.controls and self.controls[0][0] <= timestamp:
                options.append((self.controls[0],"control"))
            if self.timers and self.timers[0][0] <= timestamp:
                options.append((self.timers[0],"timer"))
            if not options:
                break
            event, origin = min(options,key=lambda x:x[0][:2])
            heapq.heappop(self.controls if origin=="control" else self.timers)
            at,_,kind,value = event
            self.last_clock_us = at
            if kind == "mark":
                self._mark_hour(at)
            elif kind == "decision":
                if self.intent is not None:
                    self.intent["filled_at_expiry_qty"] = self.intent["filled_qty"]
                    self.intent["unfilled_at_expiry_qty"] = max(0.,self.intent["planned_qty"]-self.intent["filled_qty"])
                if self.active is not None:
                    self.pending_day = value
                    self._request_cancel(at,"next_daily_decision")
                else:
                    self._finish_intent(at)
                    self._decide(value,at)
            elif kind == "cancel_ack":
                self._on_cancel_ack(at,value)
            elif kind == "activate":
                self._on_activate(at,value)
            else:
                self._try_post(at)
        self.last_clock_us = timestamp

    def _decide(self, day_us, timestamp):
        if day_us >= self.end_us:
            return
        if self.active is not None:
            raise AssertionError("Old owned order must reach a known terminal state before deciding")
        mark_price = self.close_by_end[day_us]
        nav = self.cash+self.eth*mark_price
        market = np.asarray(self.features[pd.Timestamp(day_us,unit="us",tz="UTC")],dtype=float)
        observation = np.clip(np.r_[market,self.eth*mark_price/nav,self.cash/nav,max(0.,1-nav/self.hourly_peak)],-10,10).astype(np.float32)
        if hasattr(self.policy,"predict"):
            action = float(np.asarray(self.policy.predict(observation,deterministic=True)[0]).reshape(-1)[0])
        else:
            action = float(np.asarray(self.policy(observation)).reshape(-1)[0])
        if not math.isfinite(action) or abs(action)>1+1e-6:
            raise ValueError("Frozen policy produced an invalid deterministic action")
        target = .95*max(float(np.clip(action,-1,1)),0.)
        actual = self.eth*mark_price/nav
        row = {"day":iso(day_us),"decision_us":timestamp,"observation":observation.tolist(),"action":action,"target_weight":target,
               "cash":self.cash,"base_qty":self.eth,"model_high_water":self.hourly_peak,"reference_close":mark_price}
        self.actions.append(row)
        forced_exit = target <= 1e-12 and self.eth > 0
        if not forced_exit and abs(target-actual) < self.config.rebalance_band:
            row["skip_reason"] = "REBALANCE_BAND"
            return
        use_quote = self._quote_fresh(timestamp)
        reference = (self.quote["bid"]+self.quote["ask"])/2 if use_quote else mark_price
        target_nav = self.cash+self.eth*reference
        delta = target*target_nav/reference-self.eth
        quantity = self._quantity(abs(delta))
        side = "BUY" if delta>0 else "SELL"
        eligible = quantity >= self.config.min_quantity and quantity*reference >= self.config.min_notional
        intent = {"intent_id":f"intent-{len(self.intents)+1}","day":iso(day_us),"decision_us":timestamp,
            "side":side,"reference_price":reference,
            "reference_timestamp_us":self.quote["timestamp_us"] if use_quote else day_us,
            "reference_source":"known_book_mid" if use_quote and self.config.quote_mode=="real_book" else ("known_trade_proxy_mid" if use_quote else "previous_completed_hour_close"),
            "reference_source_id":self.quote.get("source_id") if use_quote else None,
            "planned_qty":quantity,"filled_qty":0.,"eligible":bool(eligible),
            "not_before_us":max(timestamp,day_us+(HOUR_US if side=="BUY" else 0)),"expires_us":day_us+DAY_US,
            "status":"PENDING" if eligible else "SKIPPED_MINIMUM","first_fill_us":None,"last_fill_us":None,
            "submitted_children":0,"notional_at_decision":quantity*reference,"target_weight":target,
            "unfilled_qty":quantity,"closed_us":None}
        self.intents.append(intent)
        self.intent = intent
        row["intent_id"] = intent["intent_id"]
        self._try_post(timestamp)

    def _try_post(self, timestamp):
        if self.active is not None or self.intent is None or not self.intent["eligible"] or self.pending_day is not None:
            return
        intent = self.intent
        if not intent["not_before_us"] <= timestamp < intent["expires_us"] or not self._quote_fresh(timestamp):
            return
        if intent["submitted_children"] and timestamp-intent["last_submit_us"] < self.config.reprice_seconds*1e6:
            return
        remaining = max(0.,intent["planned_qty"]-intent["filled_qty"])
        price = rounded_price(self.quote["bid"] if intent["side"]=="BUY" else self.quote["ask"],intent["side"],self.config.tick_size)
        if intent["side"] == "BUY":
            nav = self.cash+self.eth*((self.quote["bid"]+self.quote["ask"])/2)
            remaining = min(remaining,max(0.,self.cash-self.config.cash_floor*nav)/price)
        else:
            remaining = min(remaining,self.eth)
        quantity = self._quantity(remaining)
        if quantity < self.config.min_quantity or quantity*price < self.config.min_notional:
            intent["last_skip_reason"] = "MINIMUM_ORDER_OR_AVAILABLE_FUNDS"
            return
        order_id = f"order-{len(self.orders)+1}"
        order = {"order_id":order_id,"intent_id":intent["intent_id"],"side":intent["side"],"price":price,"qty":quantity,"filled_qty":0.,
            "submitted_us":timestamp,"active_at_us":timestamp+int(self.config.submit_latency_ms*1000),"accepted_at_us":None,
            "cancel_requested_us":None,"cancel_ack_us":None,"status":"SUBMITTING","queue_ahead_initial":0.,"queue_ahead_remaining":0.,
            "eligible_print_qty":0.,"liquidity_budget":0.,"quote_timestamp_us":self.quote["timestamp_us"],
            "quote_exchange_timestamp_us":self.quote["exchange_timestamp_us"],"quote_bid":self.quote["bid"],"quote_ask":self.quote["ask"],
            "quote_source_trade_id":self.quote.get("source_trade_id"),"quote_source_id":self.quote.get("source_id"),
            "quote_mode":self.config.quote_mode}
        self.orders.append(order)
        self.order_by_id[order_id] = self.active = order
        intent["submitted_children"] += 1
        intent["last_submit_us"] = timestamp
        heapq.heappush(self.timers,(order["active_at_us"],1,"activate",order_id))

    def _maybe_reprice(self, timestamp):
        order = self.active
        if order is None:
            self._try_post(timestamp)
            return
        if order["status"] in ("SUBMITTING","CANCEL_PENDING") or not self._quote_fresh(timestamp):
            return
        price = rounded_price(self.quote["bid"] if order["side"]=="BUY" else self.quote["ask"],order["side"],self.config.tick_size)
        if price != order["price"] and timestamp-order["submitted_us"] >= self.config.reprice_seconds*1e6:
            self._request_cancel(timestamp,"quote_changed")

    def on_book(self, timestamp_us, bid, ask, *, bid_qty=None, ask_qty=None, exchange_timestamp_us=None, source_id=None):
        timestamp_us = int(timestamp_us)
        self.advance_to(timestamp_us)
        values = [float(bid),float(ask)]
        if not all(math.isfinite(v) and v>0 for v in values) or values[0] >= values[1]:
            raise ValueError("Uncrossed positive real book required")
        if any(v is not None and (not math.isfinite(float(v)) or float(v)<0) for v in (bid_qty,ask_qty)):
            raise ValueError("Nonnegative book quantities required")
        exchange_timestamp_us = int(exchange_timestamp_us if exchange_timestamp_us is not None else timestamp_us)
        if exchange_timestamp_us > timestamp_us:
            raise ValueError("Book cannot be observed before its exchange event")
        self.quote = {"timestamp_us":timestamp_us,"exchange_timestamp_us":exchange_timestamp_us,"bid":values[0],"ask":values[1],
                      "bid_qty":None if bid_qty is None else float(bid_qty),"ask_qty":None if ask_qty is None else float(ask_qty),
                      "source_trade_id":None,"source_id":None if source_id is None else str(source_id)}
        self.book_count += 1
        if self.start_us <= timestamp_us < self.end_us:
            self._maybe_reprice(timestamp_us)

    def _consume(self, timestamp, exchange_timestamp, trade_id, price, quantity, buyer_maker):
        order = self.active
        if order is None or order["accepted_at_us"] is None or order["status"] not in ("NEW","PARTIALLY_FILLED","CANCEL_PENDING"):
            return
        if min(timestamp,exchange_timestamp) <= order["active_at_us"]:
            self.pre_activation_prints += 1
            return
        correct_aggressor = buyer_maker if order["side"]=="BUY" else not buyer_maker
        through = price < order["price"] if order["side"]=="BUY" else price > order["price"]
        touch = price == order["price"]
        if not correct_aggressor or not (through or self.config.fill_rule=="queue_touch" and touch):
            return
        order["eligible_print_qty"] += quantity
        available_print = quantity
        if self.config.fill_rule == "queue_touch" and touch:
            consumed = min(order["queue_ahead_remaining"],available_print)
            order["queue_ahead_remaining"] -= consumed
            available_print -= consumed
        order["liquidity_budget"] += available_print*self.config.participation
        fill_quantity = self._quantity(min(order["qty"]-order["filled_qty"],order["liquidity_budget"]))
        if fill_quantity < self.config.quantity_step:
            return
        if order["side"]=="BUY":
            fill_quantity = self._quantity(min(fill_quantity,self.cash/order["price"]))
        else:
            fill_quantity = self._quantity(min(fill_quantity,self.eth))
        if fill_quantity < self.config.quantity_step:
            return
        notional = fill_quantity*order["price"]
        if order["side"]=="BUY":
            self.cash -= notional
            self.eth += fill_quantity
        else:
            self.cash += notional
            self.eth -= fill_quantity
        if abs(self.eth)<1e-12:
            self.eth = 0.
        if self.cash < -1e-8 or self.eth < -1e-12:
            raise AssertionError("A passive fill borrowed cash or foreign ETH")
        order["filled_qty"] += fill_quantity
        order["liquidity_budget"] -= fill_quantity
        intent = self.intent
        if intent is None or intent["intent_id"] != order["intent_id"]:
            raise AssertionError("Fill lost its daily owned intent")
        intent["filled_qty"] += fill_quantity
        if intent["first_fill_us"] is None:
            intent["first_fill_us"] = timestamp
        intent["last_fill_us"] = timestamp
        self.fills.append({"fill_id":f"fill-{len(self.fills)+1}","order_id":order["order_id"],"intent_id":order["intent_id"],
            "trade_id":str(trade_id),"timestamp_us":timestamp,"exchange_timestamp_us":exchange_timestamp,
            "trade_price":price,"trade_qty":quantity,"buyer_maker":bool(buyer_maker),"qty":fill_quantity,"price":order["price"],
            "fee":0.,"maker":True,"cash_after":self.cash,"base_after":self.eth})
        if order["qty"]-order["filled_qty"] < self.config.quantity_step/2:
            order["status"] = "FILLED"
            self.active = None
            if self.pending_day is not None:
                day,self.pending_day = self.pending_day,None
                self._finish_intent(timestamp)
                self._decide(day,timestamp)
        elif order["status"] != "CANCEL_PENDING":
            order["status"] = "PARTIALLY_FILLED"

    def on_trade(self, timestamp_us, price, quantity, buyer_maker, trade_id, *, exchange_timestamp_us=None):
        timestamp_us = int(timestamp_us)
        exchange_timestamp_us = int(exchange_timestamp_us if exchange_timestamp_us is not None else timestamp_us)
        if exchange_timestamp_us > timestamp_us:
            raise ValueError("Trade cannot be observed before execution")
        if type(buyer_maker) not in (bool,np.bool_):
            raise ValueError("Actual aggressor-side boolean required")
        price,quantity = float(price),float(quantity)
        if not math.isfinite(price) or not math.isfinite(quantity) or min(price,quantity)<=0:
            raise ValueError("Positive actual trade price and quantity required")
        evidence = (exchange_timestamp_us,price,quantity,bool(buyer_maker))
        numeric_id = int(trade_id)
        if self.previous_trade_id is not None:
            if numeric_id == self.previous_trade_id and evidence == self.previous_trade_evidence:
                return
            if numeric_id <= self.previous_trade_id:
                raise ValueError("Duplicate-conflicting or out-of-order source trade ID")
        self.previous_trade_id,self.previous_trade_evidence = numeric_id,evidence
        self.advance_to(min(timestamp_us,self.end_us))
        if timestamp_us >= self.end_us:
            return
        self.trade_count += 1
        if timestamp_us >= self.start_us:
            self._consume(timestamp_us,exchange_timestamp_us,trade_id,price,quantity,bool(buyer_maker))
            self._mark_event(timestamp_us,price)
        # Only after matching the pre-existing order may this print inform a new quote.
        if self.config.quote_mode == "trade_proxy":
            offset = (price*self.config.proxy_offset_bps/10000 if self.config.proxy_offset_bps is not None else
                      self.config.proxy_offset_ticks*self.config.tick_size)
            bid,ask = rounded_price(price-offset,"BUY",self.config.tick_size),rounded_price(price+offset,"SELL",self.config.tick_size)
            if bid <= 0 or bid >= ask:
                raise ValueError("Invalid explicitly assumed proxy quote")
            self.quote = {"timestamp_us":timestamp_us,"exchange_timestamp_us":exchange_timestamp_us,"bid":bid,"ask":ask,"bid_qty":None,"ask_qty":None,
                          "source_trade_id":int(trade_id),"source_id":f"trade:{trade_id}"}
        if timestamp_us >= self.start_us:
            self._maybe_reprice(timestamp_us)

    def _mark_hour(self, timestamp):
        price = self.close_by_end[timestamp]
        nav = self.cash+self.eth*price
        self.hourly_peak = max(self.hourly_peak,nav)
        drawdown = nav/self.hourly_peak-1
        self.hourly_mdd = min(self.hourly_mdd,drawdown)
        self.last_close = price
        self.hourly_rows.append({"timestamp":iso(timestamp-HOUR_US),"mark_time_us":timestamp,"price":price,"equity":nav,
            "cash":self.cash,"base_qty":self.eth,"base_value":self.eth*price,"exposure":self.eth*price/nav,"drawdown":drawdown})

    def _mark_event(self, timestamp, price):
        nav = self.cash+self.eth*price
        if nav > self.event_peak:
            self.event_peak,self._event_peak_time = nav,timestamp
        drawdown = nav/self.event_peak-1
        if drawdown < self.event_mdd:
            self.event_mdd = drawdown
            self.event_dd_peak_us,self.event_dd_trough_us = self._event_peak_time,timestamp
        row = {"timestamp_us":timestamp,"price":price,"equity":nav,"cash":self.cash,"base_qty":self.eth,"drawdown":drawdown}
        if self.minute_marks and self.minute_marks[-1]["timestamp_us"]//60_000_000 == timestamp//60_000_000:
            self.minute_marks[-1] = row
        else:
            self.minute_marks.append(row)

    def _bulk_inactive(self, times, identities, prices, quantities, maker_sides):
        """Exact inactive-account fast path; never skip an order/control boundary."""
        if not len(times):
            return
        self.trade_count += len(times)
        selected = np.flatnonzero(times >= self.start_us)
        if len(selected):
            nav = self.cash+self.eth*prices[selected]
            old_peak, old_peak_time = self.event_peak,self._event_peak_time
            peaks = np.maximum.accumulate(np.r_[old_peak,nav])[1:]
            drawdowns = nav/peaks-1
            low = int(np.argmin(drawdowns))
            if drawdowns[low] < self.event_mdd:
                self.event_mdd = float(drawdowns[low])
                self.event_dd_trough_us = int(times[selected[low]])
                self.event_dd_peak_us = (int(times[selected[int(np.argmax(nav==peaks[low]))]])
                                        if peaks[low]>old_peak else old_peak_time)
            if peaks[-1] > old_peak:
                self.event_peak = float(peaks[-1])
                self._event_peak_time = int(times[selected[int(np.argmax(nav==self.event_peak))]])
            minute_keys = times[selected]//60_000_000
            last = np.r_[np.flatnonzero(minute_keys[1:] != minute_keys[:-1]),len(selected)-1]
            for position in last:
                index = selected[position]
                row = {"timestamp_us":int(times[index]),"price":float(prices[index]),"equity":float(nav[position]),
                       "cash":self.cash,"base_qty":self.eth,"drawdown":float(drawdowns[position])}
                if self.minute_marks and self.minute_marks[-1]["timestamp_us"]//60_000_000 == row["timestamp_us"]//60_000_000:
                    self.minute_marks[-1] = row
                else:
                    self.minute_marks.append(row)
        last = len(times)-1
        self.previous_trade_id = int(identities[last])
        self.previous_trade_evidence = (int(times[last]),float(prices[last]),float(quantities[last]),bool(maker_sides[last]))
        self.last_clock_us = int(times[last])
        if self.config.quote_mode=="trade_proxy":
            price = float(prices[last])
            offset = price*self.config.proxy_offset_bps/10000 if self.config.proxy_offset_bps is not None else self.config.proxy_offset_ticks*self.config.tick_size
            bid,ask = rounded_price(price-offset,"BUY",self.config.tick_size),rounded_price(price+offset,"SELL",self.config.tick_size)
            if bid <= 0 or bid >= ask:
                raise ValueError("Invalid explicitly assumed proxy quote")
            self.quote = {"timestamp_us":int(times[last]),"exchange_timestamp_us":int(times[last]),"bid":bid,"ask":ask,"bid_qty":None,"ask_qty":None,
                          "source_trade_id":int(identities[last]),"source_id":f"trade:{identities[last]}"}

    def feed_arrays(self, *, T_us, a, p, q, m, use_fast_path=True):
        if not len(T_us)==len(a)==len(p)==len(q)==len(m):
            raise ValueError("Aligned source trade arrays required")
        times,identities,prices,quantities,sides = map(np.asarray,(T_us,a,p,q,m))
        if sides.dtype != np.dtype(bool) or not np.issubdtype(times.dtype,np.integer) or not np.issubdtype(identities.dtype,np.integer):
            raise ValueError("Source time/ID integer arrays and genuine aggressor booleans required")
        if not np.isfinite(prices).all() or not np.isfinite(quantities).all() or (prices<=0).any() or (quantities<=0).any():
            raise ValueError("Positive actual source trade arrays required")
        if len(prices) and self.config.quote_mode=="trade_proxy":
            minimum=float(prices.min())
            offset=minimum*self.config.proxy_offset_bps/10000 if self.config.proxy_offset_bps is not None else self.config.proxy_offset_ticks*self.config.tick_size
            if rounded_price(minimum-offset,"BUY",self.config.tick_size)<=0:
                raise ValueError("Invalid explicitly assumed proxy quote within source array")
        valid_fast_ids = (not len(times) or ((np.diff(times)>=0).all() and (np.diff(identities)>0).all()
                          and (self.previous_trade_id is None or identities[0]>self.previous_trade_id)))
        use_fast_path = bool(use_fast_path and valid_fast_ids and self.config.quote_mode=="trade_proxy")
        index = 0
        upper_ask_cache = {}
        while index < len(times):
            timestamp = int(times[index])
            self.advance_to(min(timestamp,self.end_us))
            if timestamp >= self.end_us:
                break
            no_executable_intent = (self.intent is None or not self.intent["eligible"] or
                self.intent["planned_qty"]-self.intent["filled_qty"] < self.config.quantity_step/2 or
                timestamp < self.intent["not_before_us"])
            if use_fast_path and self.active is None and self.pending_day is None:
                stop = self.end_us
                if self.controls:
                    stop = min(stop,self.controls[0][0])
                if self.timers:
                    stop = min(stop,self.timers[0][0])
                if self.intent is not None and timestamp < self.intent["not_before_us"]:
                    stop = min(stop,self.intent["not_before_us"])
                following = int(np.searchsorted(times,stop,side="left"))
                if following > index:
                    minimum_residual=False
                    if not no_executable_intent:
                        # This is an upper-bound proof that EVERY quote in the
                        # skipped interval would reject the unchanged remainder.
                        # Future prices never enter policy, sizing or an order.
                        remaining=max(0.,self.intent["planned_qty"]-self.intent["filled_qty"])
                        if following not in upper_ask_cache:
                            maximum=float(prices[index:following].max())
                            offset=maximum*self.config.proxy_offset_bps/10000 if self.config.proxy_offset_bps is not None else self.config.proxy_offset_ticks*self.config.tick_size
                            upper_ask_cache[following]=rounded_price(maximum+offset,"SELL",self.config.tick_size)
                        upper_ask=upper_ask_cache[following]
                        minimum_residual=remaining<self.config.min_quantity or remaining*upper_ask<self.config.min_notional
                    if no_executable_intent or minimum_residual:
                        if minimum_residual and (not self.intent["submitted_children"] or
                                int(times[following-1])-self.intent["last_submit_us"]>=self.config.reprice_seconds*1e6):
                            self.intent["last_skip_reason"]="MINIMUM_ORDER_OR_AVAILABLE_FUNDS"
                        self._bulk_inactive(times[index:following],identities[index:following],prices[index:following],quantities[index:following],sides[index:following])
                        index = following
                        continue
            self.on_trade(timestamp,float(prices[index]),float(quantities[index]),bool(sides[index]),int(identities[index]))
            index += 1

    def run_batches(self, batches):
        for arrays in batches:
            self.feed_arrays(**{name:arrays[name] for name in ("T_us","a","p","q","m")})
        return self.finish()

    def run(self, events: Iterable[dict]):
        for event in events:
            if event["kind"] == "book":
                self.on_book(event["timestamp_us"],event["bid"],event["ask"],bid_qty=event.get("bid_qty"),ask_qty=event.get("ask_qty"),exchange_timestamp_us=event.get("exchange_timestamp_us"),source_id=event.get("source_id",event.get("event_id")))
            elif event["kind"] == "trade":
                self.on_trade(event["timestamp_us"],event["p"],event["q"],event["m"],event["event_id"],exchange_timestamp_us=event.get("exchange_timestamp_us"))
            else:
                raise ValueError("Only actual quoted-book and aggregate-trade events are accepted")
        return self.finish()

    def finish(self):
        if self._finished:
            raise RuntimeError("A completed replay cannot be finalized twice")
        self.advance_to(self.end_us)
        if self.config.quote_mode == "real_book" and self.book_count == 0:
            raise ValueError("Strict real-book mode refuses a history with no actual book observations")
        if self.trade_count == 0:
            raise ValueError("No actual trade evidence supplied")
        if self.active is not None:
            self.active.update(status="END_CENSORED",censored_at_us=self.end_us)
            self.active = None
        if self.intent is not None:
            self.intent["filled_at_expiry_qty"] = self.intent["filled_qty"]
            self.intent["unfilled_at_expiry_qty"] = max(0.,self.intent["planned_qty"]-self.intent["filled_qty"])
        self._finish_intent(self.end_us)
        self._finished = True
        expected = (self.end_us-self.start_us)//HOUR_US
        if len(self.hourly_rows) != expected or len(self.actions) != expected//24:
            raise AssertionError("A complete daily-inference/hourly-equity window is required")
        eligible = [r for r in self.intents if r["eligible"]]
        planned = sum(r["planned_qty"] for r in eligible)
        filled = sum(r["filled_qty"] for r in eligible)
        decision_notional = sum(r["planned_qty"]*r["reference_price"] for r in eligible)
        filled_notional = sum(r["filled_qty"]*r["reference_price"] for r in eligible)
        residual_24h = sum(r["unfilled_at_expiry_qty"]*r["reference_price"] for r in eligible)
        waits = [(r["first_fill_us"]-r["not_before_us"])/1e6 for r in eligible if r["first_fill_us"] is not None]
        final_nav = self.cash+self.eth*self.last_close
        summary = {"symbol":"ETHFDUSD","quote":"FDUSD","start":iso(self.start_us),"end_exclusive":iso(self.end_us),
            "initial_capital":200.,"final_equity":final_nav,"net_pnl":final_nav-200.,"net_return":final_nav/200.-1,
            "max_drawdown":self.hourly_mdd,"drawdown_grain":"1h_close","event_max_drawdown":self.event_mdd,
            "event_drawdown_grain":"observed_trade_event_price","event_drawdown_peak_us":self.event_dd_peak_us,
            "event_drawdown_trough_us":self.event_dd_trough_us,"final_cash":self.cash,"final_eth":self.eth,
            "fills":len(self.fills),"fees":0.,"orders":len(self.orders),"trade_events":self.trade_count,"book_events":self.book_count,
            "daily_decisions":len(self.actions),"intent_count":len(eligible),"skipped_minimum_intents":len(self.intents)-len(eligible),
            "band_skipped_days":sum("skip_reason" in a for a in self.actions),
            "any_fill_intent_rate":sum(r["filled_qty"]>0 for r in eligible)/len(eligible) if eligible else None,
            "complete_intent_rate":sum(r["planned_qty"]-r["filled_qty"]<self.config.quantity_step/2 for r in eligible)/len(eligible) if eligible else None,
            "quantity_fill_rate":filled/planned if planned else None,
            "decision_notional_fill_rate":filled_notional/decision_notional if decision_notional else None,
            "unfilled_decision_notional":decision_notional-filled_notional,
            "unfilled_decision_notional_at_24h":residual_24h,
            "decision_notional_fill_rate_at_24h":1-residual_24h/decision_notional if decision_notional else None,
            "complete_intent_rate_at_24h":sum(r["unfilled_at_expiry_qty"]<self.config.quantity_step/2 for r in eligible)/len(eligible) if eligible else None,
            "cancel_settlement_extra_fill_qty":sum(r["filled_qty"]-r["filled_at_expiry_qty"] for r in eligible),
            "median_first_fill_wait_seconds":float(np.median(waits)) if waits else None,
            "first_fill_wait_basis":"Conditional on at least one fill; no-fill intents are separately right-censored, not zero-wait successes",
            "first_fill_wait_censored_intents":sum(r["first_fill_us"] is None for r in eligible),
            "child_order_any_fill_rate":sum(r["filled_qty"]>0 for r in self.orders)/len(self.orders) if self.orders else None,
            "post_only_rejections":sum(r["status"]=="REJECTED_POST_ONLY" for r in self.orders),
            "queue_position_identified":False,"maker_exchange_fill_rate_validated":False,"maker_annual_return_validated":False,
            "historical_quote_proxy":self.config.quote_mode=="trade_proxy","real_exchange_orders":0,"private_requests":0,"economic_requests":0,
            "protective_stop":False,"risk_locked":False,"training_performed":False,"fee_zero_is_assumption":True,
            "active_orders_at_period_end_censored":sum(r["status"]=="END_CENSORED" for r in self.orders)}
        return {"config":asdict(self.config),"summary":summary,"actions":self.actions,"intents":self.intents,
                "orders":self.orders,"fills":self.fills,"hourly":self.hourly_rows,"equity":self.hourly_rows,"minute_marks":self.minute_marks}
