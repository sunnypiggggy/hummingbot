"""Isolated FDUSD research adapter; frozen BTC/ETH-USDT research is untouched."""
from __future__ import annotations

from decimal import Decimal, ROUND_DOWN
import numpy as np
import pandas as pd

from scripts.single_pair_rl_env import SinglePairEnv
from scripts.crypto_rl_portfolio_env import PortfolioLedger

SYMBOL = "ETHFDUSD"
FEATURE_VERSION = "eth-fdusd-daily13-v1"
FILTERS = {"step_size": "0.0001", "min_qty": "0.0001", "min_notional": "5", "tick_size": "0.01"}


class FilteredLedger(PortfolioLedger):
    """Conservative taker fills with explicit, contemporary filter assumptions."""
    def __init__(self, *args, filters=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.filters = dict(FILTERS if filters is None else filters)
        self.skipped = []

    def _fill(self, key, quantity, reference, timestamp, side, reason):
        if key != SYMBOL:
            raise ValueError("An FDUSD ledger cannot trade or offset another market")
        requested = float(quantity)
        if not np.isfinite(requested) or requested < 0:
            raise ValueError("Nonnegative finite order size required")
        step = Decimal(self.filters["step_size"])
        qty = float((Decimal(str(requested)) / step).to_integral_value(rounding=ROUND_DOWN) * step)
        executed_price = reference * (1 + (1 if side == "BUY" else -1) * self.slippage)
        if qty < float(self.filters["min_qty"]) or qty * executed_price < float(self.filters["min_notional"]):
            self.skipped.append({"timestamp": str(timestamp), "side": side, "requested_qty": requested,
                                 "rounded_qty": qty, "reason": "minimum_quantity_or_notional"})
            return None
        return super()._fill(key, qty, reference, timestamp, side, reason)


class FdusdSACEnv(SinglePairEnv):
    SUPPORTED_SYMBOLS = (SYMBOL,)

    def __init__(self, dataset, start, end, costs=None, capital=200., training=False,
                 record_history=True, filters_enabled=True, protective_stop=False, **kwargs):
        if capital != 200.:
            raise ValueError("This frozen FDUSD study allocates exactly 200 FDUSD per independent account")
        self.filters_enabled = bool(filters_enabled)
        self.protective_stop = bool(protective_stop)
        self.risk_locked = False
        self.risk_events = []
        super().__init__(dataset, SYMBOL, start, end, costs=costs, capital=capital,
                         training=training, episode_days=32, record_history=record_history, **kwargs)
        self.assets = {SYMBOL: {"symbol": "ETH", "quote": "FDUSD", "binance_symbol": SYMBOL}}

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        if self.filters_enabled:
            self.ledger = FilteredLedger(self.capital, **self.costs, assets=self.assets)
        self.risk_locked = False
        self.risk_events = []
        self._risk_peak = self.capital
        self._pending_exit = None
        return observation, info

    def step_target(self, weights):
        if self.risk_locked:
            weights = np.array([0., 1.])
        return super().step_target(weights)

    def _mark(self, timestamp):
        prices = self._prices(timestamp)
        if self._pending_exit is not None and timestamp >= self._pending_exit:
            qty = self.ledger.positions.get(SYMBOL, 0.)
            if qty > 0:
                self.ledger.sell(SYMBOL, qty, self._prices(timestamp, "open")[SYMBOL], timestamp,
                                 reason="protective_drawdown_10pct_next_hour")
            self._pending_exit = None
        price = prices[SYMBOL]
        qty = self.ledger.positions.get(SYMBOL, 0.)
        liquidation = self.ledger.cash + qty * price * (1 - self.ledger.slippage) * (1 - self.ledger.fee)
        self._risk_peak = max(self._risk_peak, liquidation)
        if self.protective_stop and not self.risk_locked and liquidation <= self._risk_peak * .9:
            # Hour-close trigger -> next hourly open. Never fill retroactively at the trigger's close.
            following = timestamp + pd.Timedelta(hours=1)
            self.risk_locked = True
            self.risk_events.append({"trigger": str(timestamp), "execution": str(following),
                                     "liquidation_equity": liquidation, "high_water": self._risk_peak,
                                     "threshold": .1, "resolution": "1h"})
            self._pending_exit = following
        return super()._mark(timestamp)

    def _rebalance(self, weights):
        # Preserve native daily 00/01 execution, but never buy after a protection trigger.
        from scripts.crypto_rl_portfolio_env import CryptoPortfolioEnv
        p0 = self._prices(self.current_date, "open")[SYMBOL]
        initial = self.ledger.value({SYMBOL: p0})
        held = self.ledger.positions.get(SYMBOL, 0.) * p0
        sell_cost = 1 - (1 - self.ledger.slippage) * (1 - self.ledger.fee)
        nav = CryptoPortfolioEnv._solve_nav(initial, sell_cost, lambda n: max(held - weights[0] * n, 0.))
        reduction = max(held - weights[0] * nav, 0.)
        if reduction > 1e-9:
            self.ledger.sell(SYMBOL, min(reduction / p0, self.ledger.positions.get(SYMBOL, 0.)),
                             p0, self.current_date)
        self._mark(self.current_date)
        if self.risk_locked:
            return
        buy_time = self.current_date + pd.Timedelta(hours=1)
        p1 = self._prices(buy_time, "open")[SYMBOL]
        initial = self.ledger.value({SYMBOL: p1})
        held = self.ledger.positions.get(SYMBOL, 0.) * p1
        buy_cost = (1 + self.ledger.slippage) * (1 + self.ledger.fee) - 1
        nav = CryptoPortfolioEnv._solve_nav(initial, buy_cost, lambda n: max(weights[0] * n - held, 0.))
        desired = max(weights[0] * nav - held, 0.)
        reserve = max(self.cash_floor, weights[1])
        affordable = max(0., (self.ledger.cash - reserve * initial) / (1 + buy_cost - reserve * buy_cost))
        amount = min(desired, affordable)
        if amount > 1e-9:
            self.ledger.buy(SYMBOL, amount / p1, p1, buy_time)

    def get_result(self):
        result = super().get_result()
        result["metadata"].update(cash_symbol="FDUSD", fee_asset="FDUSD", pair=SYMBOL,
            feature_version=FEATURE_VERSION, native_usdt_checkpoint_reused=False,
            action_mapping="ETH=min(.95,.95*max(clip(action[0],-1,1),0)); residual own FDUSD",
            filters_enabled=self.filters_enabled, filter_assumptions=FILTERS if self.filters_enabled else None,
            historical_filter_reconstruction=False, protective_stop=self.protective_stop,
            protection_resolution="hourly close triggers, next hourly open execution; no guaranteed 10% cap",
            risk_locked=self.risk_locked, risk_events=self.risk_events,
            quantity_model="contemporary ETHFDUSD filters as explicit historical research assumption" if self.filters_enabled else
                           "fractional legacy comparison; no exchange filter reconstruction",
            skipped_orders=getattr(self.ledger, "skipped", []),
            maker_annual_return=None,
            maker_annual_return_missing_reason="No historical queue evidence; taker research is not maker execution")
        for holding in result["metadata"]["final_holdings"]:
            holding["symbol"] = "ETH"
        if not result["weights"].empty:
            result["weights"].loc[:, "symbol"] = "ETH"
        return result
