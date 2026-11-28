from __future__ import annotations

import re
import time
from decimal import Decimal
from typing import Any, Dict, Optional

from hummingbot.connector.exchange.binance_stocks.binance_stocks_constants import QUOTE_STALE_SECONDS
from stocks_runtime.ledger import LedgerLimitExceeded, LedgerUnavailable, PostgresManagedLedger
from stocks_runtime.executor_config import equity_fee_reserve, order_type_name, principal_for, session_round_owner, trade_side_name


SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
SAFE_TICKER = re.compile(r"^[A-Z][A-Z0-9.]{0,14}$")


class PolicyViolation(LedgerLimitExceeded):
    def __init__(self, code: str, message: str, **context: Any):
        super().__init__(message)
        self.code = code
        self.message = message
        self.context = context

    def payload(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message, **self.context}


class StocksExecutorPolicy:
    def __init__(self, ledger: PostgresManagedLedger, mode: str, live_authorized: bool):
        self.ledger = ledger
        self.mode = mode
        self.live_authorized = live_authorized
        self.symbols: set[str] = set()
        self._prices: Dict[str, Decimal] = {}
        self._price_times: Dict[str, float] = {}
        self.trading_date: Optional[str] = None
        self.live_account = None
        self.history = None

    def new_risk_ready(self) -> bool:
        return bool(
            self.live_account and self.live_account.current and self.history
            and self.history.ready and not self.history.external_latched
        )

    @property
    def prices(self) -> Dict[str, Decimal]:
        now = time.time()
        return {symbol: price for symbol, price in self._prices.items()
                if 0 <= now - self._price_times[symbol] <= QUOTE_STALE_SECONDS}

    def update_market(
        self, symbols: set[str], prices: Dict[str, Decimal], trading_date: Optional[str] = None,
        *, price_times: Optional[Dict[str, float]] = None,
    ) -> None:
        self.symbols = symbols
        self._prices = dict(prices)
        self._price_times = dict(price_times) if price_times is not None else dict.fromkeys(prices, time.time())
        self.trading_date = trading_date

    def update_price(self, symbol: str, price: Decimal, observed_at: float) -> None:
        if observed_at >= self._price_times.get(symbol, 0):
            self._prices[symbol] = price
            self._price_times[symbol] = observed_at

    @staticmethod
    def _enum(value: Any) -> str:
        return str(getattr(value, "value", value)).upper()

    async def validate_and_reserve(
        self, executor_config: Dict[str, Any], account_name: Optional[str], controller_id: Optional[str],
        *, schedule: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return await self._validate(
            executor_config, account_name, controller_id, reserve=True, schedule=schedule
        )

    async def preview(
        self, executor_config: Dict[str, Any], account_name: Optional[str], controller_id: Optional[str]
    ) -> Dict[str, Any]:
        """Run the authoritative policy without reserving funds or inventory."""
        return await self._validate(executor_config, account_name, controller_id, reserve=False)

    async def revalidate_reserved(
        self, executor_config: Dict[str, Any], account_name: Optional[str], controller_id: Optional[str]
    ) -> Dict[str, Any]:
        """Repeat all dynamic checks without counting or replacing this request's reservation."""
        return await self._validate(
            executor_config,
            account_name,
            controller_id,
            reserve=False,
            exclude_executor_id=str(executor_config.get("id", "")),
        )

    async def _validate(
        self,
        executor_config: Dict[str, Any],
        account_name: Optional[str],
        controller_id: Optional[str],
        *,
        reserve: bool,
        schedule: Optional[Dict[str, Any]] = None,
        exclude_executor_id: Optional[str] = None,
        session_request: Optional[Dict[str, Any]] = None,
        session_principal: Optional[Decimal] = None,
        session_order: Optional[Dict[str, Any]] = None,
        prepare_reservation: bool = False,
        additional_buy_budgets: tuple[Decimal, ...] = (),
    ) -> Dict[str, Any]:
        config = dict(executor_config)
        executor_id = str(config.get("id", ""))
        if not SAFE_ID.fullmatch(executor_id):
            raise ValueError("executor_config.id must be a stable 8-64 character identifier")
        executor_type = str(config.get("type", ""))
        if executor_type not in {"order_executor", "position_executor"}:
            raise ValueError("only order_executor and position_executor are allowed")
        if account_name not in {None, "stocks_managed"}:
            raise ValueError("the Stocks runtime only accepts account stocks_managed")
        if str(config.get("connector_name", "")) != "binance_stocks":
            raise ValueError("the Stocks runtime only accepts connector binance_stocks")
        pair = str(config.get("trading_pair", "")).upper()
        parts = pair.rsplit("-", 1)
        if len(parts) != 2 or parts[1] != "USDC" or not SAFE_TICKER.fullmatch(parts[0]):
            raise ValueError("trading_pair must be a direct TICKER-USDC equity pair")
        symbol = parts[0]
        if symbol not in self.symbols:
            raise ValueError(f"{symbol} is not present in the current direct-equity exchangeInfo")
        side = trade_side_name(config.get("side"))
        wallet_sell = (session_request if session_request is not None else config).get("wallet_sell") is True
        if wallet_sell:
            if (side != "SELL" or executor_type != "order_executor"
                    or config.get("managed_source_owner") not in (None, "unassigned")
                    or session_request and session_request.get("round_id")):
                raise ValueError("普通钱包卖出不能使用指定归属批次")
            if self.mode != "LIVE" or not self.live_authorized or not self.new_risk_ready():
                raise PermissionError("等待核实实盘权限、资金钱包及成交对账")
        if self.live_account is not None:
            if self.live_account.current is None:
                raise PermissionError("币安资金钱包持仓快照不可用")
            if side == "BUY" and not self.new_risk_ready():
                raise PermissionError("币安成交历史尚未完成对账")
        whitelist = await self.ledger.whitelist_entry(symbol)
        if side == "BUY" and (not whitelist or not bool(whitelist.get("enabled"))):
            raise LedgerLimitExceeded(f"{symbol} is not enabled in the operator whitelist")
        amount = Decimal(str(config.get("amount", "0")))
        if amount <= 0 and session_request is None:
            raise ValueError("amount must be positive base shares")
        prices = self.prices
        price = Decimal(str(config.get("price") or config.get("entry_price") or prices.get(symbol, 0)))
        market_budget = None
        if config.get("market_total_budget") is not None:
            market_budget = Decimal(str(config["market_total_budget"]))
            if (side != "BUY" or executor_type != "order_executor"
                    or order_type_name(config.get("execution_strategy")) != "MARKET"
                    or not market_budget.is_finite() or market_budget <= Decimal(".35")
                    or market_budget != market_budget.quantize(Decimal(".01"))):
                raise ValueError("无效的含费市价买入预算")
        if price <= 0 and session_request is None:
            if market_budget is None:
                raise ValueError(f"no fresh executable price is available for {symbol}")
        if executor_type == "order_executor":
            strategy = order_type_name(config.get("execution_strategy"))
            if strategy not in {"LIMIT", "MARKET"}:
                raise ValueError("OrderExecutor supports LIMIT or MARKET only")
            if strategy == "LIMIT" and config.get("price") is None and session_request is None:
                raise ValueError("LIMIT requires price")
        else:
            if side != "BUY":
                raise ValueError("PositionExecutor is long-only")
            barriers = config.get("triple_barrier_config") or {}
            if Decimal(str(barriers.get("stop_loss") or 0)) <= 0:
                raise ValueError("PositionExecutor requires a positive stop_loss")
            if int(barriers.get("time_limit") or 0) <= 0:
                raise ValueError("PositionExecutor requires a positive time_limit")
            for field in ("open_order_type", "take_profit_order_type"):
                value = order_type_name(barriers.get(field, "LIMIT"))
                if value not in {"LIMIT", "MARKET"}:
                    raise ValueError(f"{field} supports LIMIT or MARKET only")
        limits = await self.ledger.active_limits()
        if side == "BUY":
            current_pnl = await self.ledger.managed_pnl(prices)
            if self.trading_date and (reserve or prepare_reservation or session_request is None):
                await self.ledger.set_trading_date(self.trading_date, current_pnl)
            daily_pnl = await self.ledger.daily_pnl(current_pnl)
            if daily_pnl <= -limits.daily_loss_limit:
                raise PolicyViolation(
                    "日亏损限额已触发", "当前交易日净亏损已达到运行限额，暂不允许新增BUY",
                    requested="BUY", current=str(-daily_pnl), available="0",
                    limit=str(limits.daily_loss_limit),
                )
        estimated_notional = session_principal if session_principal is not None else amount * price
        if market_budget is not None:
            estimated_notional = principal_for(market_budget)
        if estimated_notional > limits.max_order_notional:
            raise PolicyViolation(
                "超过单笔本金限额", "请求本金超过当前单笔运行限额",
                requested=str(estimated_notional), current="0",
                available=str(limits.max_order_notional), limit=str(limits.max_order_notional),
            )
        fee_reserve = Decimal("0.35") if estimated_notional <= 350 else estimated_notional * Decimal("0.001")
        if session_request is not None:
            fee_reserve = equity_fee_reserve(estimated_notional)
            if config.get("price") is None and side == "BUY":
                fee_reserve = Decimal(session_request["quote_budget"]) - estimated_notional
        if market_budget is not None:
            fee_reserve = market_budget - estimated_notional
        usage = await self.ledger.capital_usage(
            prices, exclude_executor_id=exclude_executor_id, value_positions=side == "BUY",
        )
        extra_principal = sum(map(principal_for, additional_buy_budgets), Decimal(0))
        buy_principal = estimated_notional + extra_principal
        buy_fees = fee_reserve + sum(additional_buy_budgets, Decimal(0)) - extra_principal
        trusted_equity = usage["quote_total"]
        if side == "BUY":
            if trusted_equity is None:
                raise LedgerUnavailable("等待核实账户权益")
            available = Decimal(usage["quote_available"]) - usage["pending_buy_principal"] - usage["fee_reserve"]
            if available < buy_principal + buy_fees:
                raise PolicyViolation("资金不足", "可用现金不足以覆盖本金与费用",
                                      requested=str(buy_principal + buy_fees), available=str(max(0, available)))
        exposure = usage["principal_and_mtm"] if side == "BUY" else None
        if side == "BUY" and exposure + buy_principal > limits.max_managed_exposure:
            raise PolicyViolation(
                "超过总本金限额", "持仓MTM与未成交BUY本金合计将超过总运行限额",
                requested=str(buy_principal), current=str(exposure),
                available=str(max(Decimal("0"), limits.max_managed_exposure - exposure)),
                limit=str(limits.max_managed_exposure),
            )
        symbol_limit = min(
            limits.max_symbol_exposure,
            Decimal(str(whitelist.get("max_position_notional"))) if whitelist else limits.max_symbol_exposure,
        )
        symbol_exposure = Decimal(usage["by_symbol"].get(symbol, 0)) if side == "BUY" else None
        if side == "BUY" and symbol_exposure + buy_principal > symbol_limit:
            raise PolicyViolation(
                "超过单股票本金限额", f"{symbol}持仓MTM与未成交BUY本金将超过单股票限额",
                requested=str(buy_principal), current=str(symbol_exposure),
                available=str(max(Decimal("0"), symbol_limit - symbol_exposure)), limit=str(symbol_limit),
            )
        if side == "BUY" and exposure + buy_principal + Decimal(usage["fee_reserve"]) + buy_fees > trusted_equity:
            raise PolicyViolation(
                "资金不足", "总风险本金与费用预留超过已核实账户权益",
                requested=str(buy_principal + buy_fees),
                current=str(exposure + Decimal(usage["fee_reserve"])),
                available=str(max(Decimal("0"), trusted_equity - exposure - Decimal(usage["fee_reserve"]))),
                limit=str(trusted_equity),
            )
        source_owner = (
            str(config.get("managed_source_owner") or "unassigned")
            if executor_type == "order_executor" and side == "SELL" else None
        )
        if wallet_sell:
            available = await self.ledger.wallet_sell_capacity(symbol, executor_id=exclude_executor_id)
            if available is None:
                raise PermissionError("币安可卖股数待核实")
            if available < amount:
                raise LedgerLimitExceeded("实际可卖股数不足，策略持仓与挂单预留不可用于本次卖出")
        elif side == "SELL" and source_owner:
            available = await self.ledger.managed_available(source_owner, symbol)
            if session_request is not None and exclude_executor_id:
                reserved = await self.ledger.executor_record(exclude_executor_id)
                if reserved and reserved["source_owner"] == source_owner and reserved["symbol"] == symbol:
                    available += reserved["requested_base"]
            if self.live_account is not None:
                snapshot = self.live_account.current
                if snapshot is None:
                    raise PermissionError("币安资金钱包持仓快照不可用")
                actual = next((row["available"] for row in snapshot["items"] if row["symbol"] == symbol), 0)
                available = min(available, actual)
            if available < amount:
                raise LedgerLimitExceeded(f"managed {symbol} inventory is insufficient for SELL")
        common = {
            "runtime_mode": self.mode,
            "live_authorized": self.live_authorized,
            "would_submit": self.mode == "LIVE" and self.live_authorized,
            "controller_id": controller_id or "stocks-runtime",
            "estimated_notional": str(estimated_notional),
            "fee_reserve": str(fee_reserve),
            "symbol_limit": str(symbol_limit),
            "total_limit": str(limits.max_managed_exposure),
            "current_total_principal": str(exposure) if exposure is not None else None,
            "current_symbol_principal": str(symbol_exposure) if symbol_exposure is not None else None,
            "current_fee_reserve": str(usage["fee_reserve"]),
            "available_cash": str(usage["quote_available"]),
            "trusted_equity": str(trusted_equity) if trusted_equity is not None else None,
            "preflight_only": not reserve,
        }
        if not reserve and not prepare_reservation:
            return {"allowed": True, "executor_id": executor_id, **common}
        reserve_args = dict(
            executor_id=executor_id,
            executor_type="session_limit" if session_request is not None else executor_type,
            symbol=symbol,
            side=side,
            requested_base=amount,
            estimated_notional=estimated_notional,
            fee_reserve=fee_reserve,
            config=session_request if session_request is not None else config,
            source_owner=source_owner,
            positions_mtm=Decimal(usage["positions_mtm"]) if side == "BUY" else Decimal(0),
            symbol_position_mtm=Decimal(usage["positions_by_symbol"].get(symbol, 0)),
            max_symbol_limit=symbol_limit,
        )
        if schedule is not None:
            reserve_args["schedule"] = schedule
        if session_order is not None:
            reserve_args["session_order"] = session_order
        if prepare_reservation:
            return reserve_args
        result = await self.ledger.reserve_intent(**reserve_args)
        result.update({"allowed": True, **common})
        return result

    async def check_session_order(self, request, principal, quantity, price=None, *,
                                  reservation=None, has_reservation=False, prepare_reservation=False,
                                  additional_buy_budgets=()):
        """Value a confirmed budget before a share count exists; use the same account limits at send."""
        owner = request.get("source_owner")
        if request["side"] == "SELL" and request.get("round_id"):
            owner = session_round_owner(request["round_id"])
        config = dict(id=request["id"], type="order_executor", connector_name="binance_stocks",
                      trading_pair=request["symbol"] + "-USDC", side=request["side"], execution_strategy="LIMIT",
                      amount=quantity, price=price, managed_source_owner=owner)
        return await self._validate(
            config, "stocks_managed", "session-limit", reserve=reservation is not None and not prepare_reservation,
            exclude_executor_id=request["id"] if has_reservation else None,
            session_request=request, session_principal=principal, session_order=reservation,
            prepare_reservation=prepare_reservation, additional_buy_budgets=additional_buy_budgets,
        )
