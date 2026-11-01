"""Validated, decimal-valued contracts used at the trading boundary."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, ROUND_UP
import hashlib
import json
import math

SYMBOL = "ETHFDUSD"
PAIR = "ETH-FDUSD"
OWNER = "sac:eth-fdusd-200"
FEATURE_VERSION = "eth-fdusd-daily13-v1"
RECIPE = {
    "learning_rate": .0003, "gamma": .995, "policy": "MlpPolicy",
    "buffer_size": 100000, "learning_starts": 512, "batch_size": 128,
    "tau": .005, "train_freq": 1, "gradient_steps": 1,
    "ent_coef": "auto", "policy_kwargs": {"net_arch": [128, 128]},
}


def dec(value) -> Decimal:
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError("Finite decimal required")
    return number


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class RuntimeConfig:
    mode: str = "STOPPED"
    owner: str = OWNER
    symbol: str = SYMBOL
    pair: str = PAIR
    initial_capital: str = "200"
    max_weight: str = "0.95"
    cash_floor: str = "0.05"
    rebalance_band: str = "0.025"
    drawdown_limit: str = "0.10"
    reprice_seconds: int = 30
    market_max_age: int = 5
    fee_max_age: int = 300
    acknowledgement_max_age: int = 60
    model_manifest: str | None = None
    account_fingerprint: str | None = None
    shared_inventory_dir: str | None = None
    secret_file: str | None = None
    allow_live: bool = False
    expected_grid_generation: str | None = None
    expected_grid_hook_sha256: str | None = None
    public_api_base: str = "https://api.binance.com"

    @classmethod
    def from_mapping(cls, value):
        config = cls(**value)
        if config.mode not in {"STOPPED", "SHADOW", "PAPER", "LIVE"}:
            raise ValueError("Unknown runtime mode")
        if type(config.allow_live) is not bool:
            raise ValueError("allow_live must be an explicit JSON boolean")
        if (config.symbol, config.pair, config.owner) != (SYMBOL, PAIR, OWNER):
            raise ValueError("This service is exclusively ETH-FDUSD / its declared owner")
        fixed = {"initial_capital": "200", "max_weight": ".95", "cash_floor": ".05",
                 "rebalance_band": ".025", "drawdown_limit": ".10"}
        if any(dec(getattr(config, key)) != dec(expected) for key, expected in fixed.items()):
            raise ValueError("Approved capital, exposure and protection contract changed")
        if config.reprice_seconds < 30 or min(config.market_max_age, config.fee_max_age,
                                              config.acknowledgement_max_age) <= 0:
            raise ValueError("Invalid freshness or reprice limits")
        if config.public_api_base != "https://api.binance.com":
            raise ValueError("Production endpoint cannot be redirected through config")
        return config


@dataclass(frozen=True)
class Market:
    bid: Decimal
    ask: Decimal
    observed_at: float

    def __post_init__(self):
        object.__setattr__(self, "bid", dec(self.bid))
        object.__setattr__(self, "ask", dec(self.ask))
        if self.bid <= 0 or self.ask < self.bid or not math.isfinite(self.observed_at):
            raise ValueError("Invalid market")

    @property
    def mid(self):
        return (self.bid + self.ask) / 2


@dataclass(frozen=True)
class ExchangeRules:
    tick: Decimal
    step: Decimal
    min_qty: Decimal
    max_qty: Decimal
    min_notional: Decimal
    max_notional: Decimal
    stp_modes: tuple[str, ...]

    @classmethod
    def from_exchange_info(cls, value):
        if value.get("symbol") != SYMBOL or value.get("status") != "TRADING":
            raise ValueError("ETH-FDUSD is not trading")
        if value.get("isSpotTradingAllowed") is not True or "LIMIT_MAKER" not in value.get("orderTypes", []):
            raise ValueError("Spot maker trading unavailable")
        filters = {f["filterType"]: f for f in value["filters"]}
        price, quantity = filters["PRICE_FILTER"], filters["LOT_SIZE"]
        notional = filters.get("NOTIONAL", filters.get("MIN_NOTIONAL"))
        if not notional:
            raise ValueError("Missing notional filter")
        rules = cls(dec(price["tickSize"]), dec(quantity["stepSize"]), dec(quantity["minQty"]),
                    dec(quantity["maxQty"]), dec(notional["minNotional"]),
                    dec(notional.get("maxNotional", "1e30")),
                    tuple(value.get("allowedSelfTradePreventionModes", [])))
        if min(rules.tick, rules.step, rules.min_qty, rules.min_notional) <= 0:
            raise ValueError("Invalid exchange filters")
        if "EXPIRE_TAKER" not in rules.stp_modes:
            raise ValueError("Required self-trade prevention unavailable")
        return rules

    def quantity(self, quantity):
        return (max(dec(quantity), dec(0)) / self.step).to_integral_value(rounding=ROUND_DOWN) * self.step

    def price(self, value, side):
        rounding = ROUND_DOWN if side == "BUY" else ROUND_UP
        return (dec(value) / self.tick).to_integral_value(rounding=rounding) * self.tick

    def tradable(self, quantity, price):
        return (self.min_qty <= quantity <= self.max_qty
                and self.min_notional <= quantity * price <= self.max_notional)


@dataclass(frozen=True)
class Fees:
    maker_buy: Decimal
    maker_sell: Decimal
    taker_buy: Decimal
    taker_sell: Decimal
    observed_at: float
    bnb_burn: bool

    def __post_init__(self):
        for name in ("maker_buy", "maker_sell", "taker_buy", "taker_sell"):
            value = dec(getattr(self, name))
            if not 0 <= value < 1:
                raise ValueError("Invalid commission rate")
            object.__setattr__(self, name, value)
        if type(self.bnb_burn) is not bool or not math.isfinite(self.observed_at):
            raise ValueError("Malformed verified fee status")

    @classmethod
    def from_account_commission(cls, response, *, bnb_burn, observed_at):
        if response.get("symbol") != SYMBOL or type(bnb_burn) is not bool:
            raise ValueError("Verified symbol commission and BNB status required")
        effective = {}
        for liquidity in ("maker", "taker"):
            for side, commission_side in (("buy", "buyer"), ("sell", "seller")):
                amount = dec(0)
                for kind in ("standardCommission", "taxCommission", "specialCommission"):
                    item = response[kind]
                    amount += dec(item[liquidity]) + dec(item[commission_side])
                if amount < 0:
                    raise ValueError("Unsupported negative commission schedule")
                effective[f"{liquidity}_{side}"] = amount
        return cls(**effective, observed_at=float(observed_at), bnb_burn=bnb_burn)

    def normal_allowed(self, now, max_age=300):
        return (0 <= now - self.observed_at <= max_age and not self.bnb_burn
                and self.maker_buy == 0 and self.maker_sell == 0)
