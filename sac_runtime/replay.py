"""Public-event maker execution scenarios; queue position is never invented."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from .contracts import dec


@dataclass
class MakerScenario:
    side: str
    price: Decimal
    quantity: Decimal
    submitted_at_ms: int
    expires_at_ms: int
    filled: Decimal = Decimal(0)
    participation: Decimal = Decimal("0.01")

    def __post_init__(self):
        self.price, self.quantity = dec(self.price), dec(self.quantity)
        self.participation = dec(self.participation)
        if (self.side not in {"BUY", "SELL"} or min(self.price, self.quantity) <= 0
                or not 0 < self.participation <= 1 or self.expires_at_ms <= self.submitted_at_ms):
            raise ValueError("Invalid bounded maker scenario")

    def consume(self, trade):
        """Strict trade-through proxy, 1% participation; not an exchange fill."""
        time_ms, price, quantity = int(trade["T"]), dec(trade["p"]), dec(trade["q"])
        if type(trade.get("m")) is not bool or price <= 0 or quantity <= 0:
            raise ValueError("Complete positive aggregate-trade evidence required")
        if not self.submitted_at_ms < time_ms < self.expires_at_ms:
            return dec(0)
        # At-touch prints cannot prove our queue priority. Earlier prints and
        # the wrong aggressor side cannot fill a subsequently posted order.
        eligible = ((self.side == "BUY" and trade["m"] and price < self.price)
                    or (self.side == "SELL" and not trade["m"] and price > self.price))
        if not eligible:
            return dec(0)
        amount = min(self.quantity - self.filled, quantity * self.participation)
        self.filled += amount
        return amount


def replay_scenario(events, *, side, quantity="0.01"):
    """Replay a single posted quote; input must preserve capture order."""
    scenario, seen, prior_id, proxy_fills = None, {}, None, []
    for event in events:
        if event["kind"] == "book" and scenario is None:
            book = event["data"]
            bid, ask = dec(book["bidPrice"]), dec(book["askPrice"])
            if bid <= 0 or ask < bid:
                raise ValueError("Crossed/invalid book")
            stamp = int(event["observed_at_ms"])
            scenario = MakerScenario(side, bid if side == "BUY" else ask, dec(quantity), stamp,
                                     stamp + 86400000)
        elif event["kind"] == "trade":
            trade = event["data"]
            trade_id = int(trade["a"])
            evidence = (str(trade["p"]), str(trade["q"]), int(trade["T"]), trade["m"])
            if trade_id in seen:
                if seen[trade_id] != evidence:
                    raise ValueError("Conflicting aggregate-trade ID")
                continue
            if prior_id is not None and trade_id <= prior_id:
                raise ValueError("Out-of-order aggregate trades")
            prior_id, seen[trade_id] = trade_id, evidence
            if scenario:
                amount = scenario.consume(trade)
                if amount:
                    proxy_fills.append({"trade_id": trade_id, "quantity": str(amount),
                                        "scenario_price": str(scenario.price)})
    if scenario is None:
        raise ValueError("An observed public book is required before posting")
    return {"side": side, "posted_price": str(scenario.price), "requested_quantity": str(scenario.quantity),
            "simulated_proxy_filled_quantity": str(scenario.filled),
            "unfilled_quantity": str(scenario.quantity - scenario.filled), "proxy_fills": proxy_fills,
            "assumption": "strict trade-through, correct aggressor, maximum 1% printed quantity; fixed quote",
            "queue_position_known": False, "real_exchange_fills": 0, "maker_annual_return": None}
