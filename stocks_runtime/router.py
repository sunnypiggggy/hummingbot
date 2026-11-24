from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from datetime import datetime
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, model_validator

from stocks_runtime.auth import auth_user
from stocks_runtime.async_orders import activation_target, session_eligible
from stocks_runtime.executor_config import (
    build_order_executor_config, build_position_executor_config, normalize_executor_config,
)
from stocks_runtime.ledger import LedgerConflict, LedgerLimitExceeded, LedgerUnavailable
from stocks_runtime.policy import PolicyViolation
from stocks_runtime.database_capacity import latest as latest_database_capacity
from stocks_runtime.session_orders import principal_for
from stocks_runtime.trade_desk import portfolio, ticket


router = APIRouter(prefix="/stocks", tags=["Binance Stocks Runtime"], dependencies=[Depends(auth_user)])


class SessionOrderRequest(BaseModel):
    model_config = {"extra": "forbid"}
    id: str = Field(min_length=8, max_length=64)
    symbol: str = Field(min_length=1, max_length=15)
    side: Literal["BUY", "SELL"]
    session: Literal["RTH", "24H"]
    offset_pct: Literal[-5, -3, -2, -1, 0, 1, 2, 3, 5] = 0
    quote_budget: Optional[Decimal] = Field(default=None, gt=0)
    shares: Optional[Decimal] = Field(default=None, gt=0)
    source_owner: Optional[str] = Field(default=None, min_length=8, max_length=64)
    wallet_sell: bool = False


async def _session_result(awaitable):
    try:
        return await awaitable
    except KeyError as exc:
        raise HTTPException(404, "未找到订单") from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except LedgerConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except (ValueError, InvalidOperation, LedgerLimitExceeded) as exc:
        raise HTTPException(422, str(exc)) from exc
    except (LedgerUnavailable, OSError, TimeoutError) as exc:
        raise HTTPException(503, "交易条件暂不可用") from exc


@router.post("/session-orders/preview")
async def preview_session_order(payload: SessionOrderRequest, request: Request):
    service = request.app.state.stocks_session_orders
    return await _session_result(service.preview(payload.model_dump(exclude_none=True, exclude_defaults=True)))


@router.post("/session-orders")
async def confirm_session_order(payload: SessionOrderRequest, request: Request):
    service = request.app.state.stocks_session_orders
    return await _session_result(service.confirm(payload.model_dump(exclude_none=True, exclude_defaults=True)))


@router.get("/session-orders")
async def list_session_orders(request: Request, limit: int = Query(100, ge=1, le=500)):
    return {"items": await request.app.state.stocks_session_orders.list(limit)}


@router.get("/session-orders/{key}")
async def get_session_order(key: str, request: Request):
    row = await request.app.state.stocks_session_orders.get(key)
    if row is None:
        raise HTTPException(404, "未找到订单")
    return row


@router.post("/session-orders/{key}/cancel")
async def cancel_session_order(key: str, request: Request):
    return await _session_result(request.app.state.stocks_session_orders.cancel(key))


class WhitelistUpdate(BaseModel):
    symbol: str = Field(min_length=1, max_length=15)
    enabled: bool = True
    max_position_notional: Decimal = Field(default=Decimal("1000"), gt=0)


class LimitsUpdate(BaseModel):
    max_order_notional: Decimal = Field(gt=0)
    max_symbol_exposure: Decimal = Field(gt=0)
    max_managed_exposure: Decimal = Field(gt=0)
    daily_loss_limit: Optional[Decimal] = Field(default=None, gt=0)


class ExecutorRequest(BaseModel):
    executor_config: Dict[str, Any]
    controller_id: str = Field(default="telegram-management-bot", min_length=3, max_length=64)


class OrderExecutorRequest(BaseModel):
    id: str = Field(min_length=8, max_length=64)
    symbol: str = Field(min_length=1, max_length=15)
    side: Literal["BUY", "SELL"]
    amount: Decimal = Field(gt=0)
    order_type: Literal["LIMIT", "MARKET"]
    price: Optional[Decimal] = Field(default=None, gt=0)
    source_owner: Optional[str] = Field(default=None, min_length=8, max_length=64)
    controller_id: str = Field(default="stocks-paper-api", min_length=3, max_length=64)
    activation_policy: Literal["IMMEDIATE", "QUEUE_IF_CLOSED"] = "IMMEDIATE"
    quote_budget: Optional[Decimal] = Field(default=None, gt=0)
    market_total_budget: Optional[Decimal] = Field(default=None, gt=Decimal(".35"))
    wallet_sell: bool = False

    @model_validator(mode="after")
    def validate_order(self):
        if self.wallet_sell and (self.side != "SELL" or self.source_owner is not None):
            raise ValueError("普通钱包卖出不能使用指定归属批次")
        if self.order_type == "LIMIT" and self.price is None:
            raise ValueError("LIMIT requires price")
        if self.order_type == "MARKET" and self.price is not None:
            raise ValueError("MARKET must not include price")
        if self.quote_budget is not None and not (self.order_type == "MARKET" and self.side == "BUY"):
            raise ValueError("quote_budget is supported only for BUY MARKET")
        if self.market_total_budget is not None and (
            self.quote_budget is None or self.market_total_budget != self.market_total_budget.quantize(Decimal(".01"))
            or self.quote_budget != principal_for(self.market_total_budget)
        ):
            raise ValueError("市价本金与含费预算不符")
        return self


class PositionExecutorRequest(BaseModel):
    id: str = Field(min_length=8, max_length=64)
    symbol: str = Field(min_length=1, max_length=15)
    amount: Decimal = Field(gt=0)
    entry_order_type: Literal["LIMIT", "MARKET"] = "LIMIT"
    entry_price: Optional[Decimal] = Field(default=None, gt=0)
    stop_loss: Decimal = Field(gt=0, lt=1)
    time_limit: int = Field(gt=0, le=31_536_000)
    take_profit: Optional[Decimal] = Field(default=None, gt=0, lt=1)
    trailing_activation: Optional[Decimal] = Field(default=None, gt=0, lt=1)
    trailing_delta: Optional[Decimal] = Field(default=None, gt=0, lt=1)
    controller_id: str = Field(default="stocks-paper-api", min_length=3, max_length=64)
    activation_policy: Literal["IMMEDIATE", "QUEUE_IF_CLOSED"] = "IMMEDIATE"
    quote_budget: Optional[Decimal] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_position(self):
        if self.entry_order_type == "LIMIT" and self.entry_price is None:
            raise ValueError("LIMIT position entry requires entry_price")
        if self.entry_order_type == "MARKET" and self.entry_price is not None:
            raise ValueError("MARKET position entry must not include entry_price")
        if self.quote_budget is not None and self.entry_order_type != "MARKET":
            raise ValueError("quote_budget is supported only for MARKET position entry")
        if (self.trailing_activation is None) != (self.trailing_delta is None):
            raise ValueError("trailing_activation and trailing_delta must be supplied together")
        return self


class ReduceRequest(BaseModel):
    amount: Decimal = Field(gt=0)
    request_id: str = Field(min_length=8, max_length=64)


class AdoptionRequest(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")
    symbol: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,14}$")
    amount: Decimal = Field(gt=0)
    cost_basis: Decimal = Field(gt=0)
    stop_loss: Decimal = Field(gt=0, lt=1)
    time_limit: int = Field(gt=0, le=31_536_000)
    take_profit: Optional[Decimal] = Field(default=None, gt=0, lt=1)
    trailing_activation: Optional[Decimal] = Field(default=None, gt=0, lt=1)
    trailing_delta: Optional[Decimal] = Field(default=None, gt=0, lt=1)

    @model_validator(mode="after")
    def validate_trailing(self):
        if (self.trailing_activation is None) != (self.trailing_delta is None):
            raise ValueError("trailing_activation and trailing_delta must be supplied together")
        return self


class PaperResetRequest(BaseModel):
    confirmation: str


class ScenarioMarketStateRequest(BaseModel):
    symbol: str = Field(default="AAPL", min_length=1, max_length=15)
    phase: Literal["PRE_MARKET", "MARKET_OPEN", "POST_MARKET", "OVERNIGHT", "MARKET_CLOSED"]
    trading_status: str = "TRADING"
    tradability: Literal["BUY", "SELL", "BOTH", "NONE"] = "BOTH"
    trading_date: str


class ScenarioQuoteRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=15)
    bid: Decimal = Field(gt=0)
    ask: Decimal = Field(gt=0)
    bid_size: Decimal = Field(gt=0)
    ask_size: Decimal = Field(gt=0)
    event_time_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_spread(self):
        if self.bid > self.ask:
            raise ValueError("bid must not exceed ask")
        return self


@router.get("/health")
async def health(request: Request) -> Dict[str, Any]:
    ledger = request.app.state.stocks_ledger
    connector = getattr(request.app.state, "stocks_connector", None)
    settings = request.app.state.stocks_settings
    reconcile_only = bool(getattr(request.app.state, "stocks_reconcile_only", False))
    live_authorized = settings.mode == "LIVE" and settings.live_authorized
    ledger_fresh = await ledger.is_fresh()
    connector_ready = bool(connector and connector.ready)
    market_phase = connector.market_phase if connector else "UNKNOWN"
    market_metadata = connector.market_state_metadata if connector else {}
    payload = {
        "status": "healthy" if ledger_fresh and connector_ready and market_phase != "UNKNOWN" else "degraded",
        "runtime_mode": settings.mode,
        "live_authorized": live_authorized,
        "reconcile_only": reconcile_only,
        "disclaimer_confirmed": settings.disclaimer_confirmed,
        "connector_ready": connector_ready,
        "connector_status": dict(connector.status_dict) if connector else {},
        "market_phase": market_phase,
        "market_phase_source": market_metadata.get("source", "UNKNOWN"),
        "market_state_conflict": bool(market_metadata.get("conflict")),
        "market_trading_date": market_metadata.get("trading_date"),
        "position_source": "paper_ledger" if settings.mode == "PAPER" else "managed_ledger_non_authoritative",
        "external_positions_unknown": settings.mode != "PAPER",
        "economic_requests_enabled": False,
        "scenario_mode": settings.scenario_mode,
        "database_capacity": latest_database_capacity(getattr(request.app.state, "stocks_database_capacity", None)),
    }
    if settings.mode == "PAPER":
        broker = request.app.state.stocks_paper_broker
        account = await broker.account()
        payload.update({
            "paper_run_id": broker.run_id,
            "paper_equity": account["equity"],
            "paper_available_usdc": account["available_cash"],
            "paper_recovery_required": account["recovery_required"],
            "economic_http_request_count": getattr(connector, "economic_http_request_count", 0),
            "economic_requests_enabled": False,
        })
        if account["recovery_required"] or not connector or market_metadata.get("conflict"):
            payload["status"] = "degraded"
    else:
        account = getattr(request.app.state, "stocks_live_account", None)
        history = getattr(request.app.state, "stocks_history", None)
        eligible = live_authorized and not reconcile_only and bool(
            getattr(request.app.state, "stocks_economic_authorized", False)
        )
        positions_fresh = bool(account and account.current)
        reconciled = bool(history and history.ready)
        ledger_state = await ledger.summary()
        external_activity = bool(
            ledger_state.get("external_activity_latched") or getattr(history, "external_latched", False)
        )
        reason = None
        if reconcile_only:
            reason = "reconcile_only"
        elif not eligible:
            reason = "live_permission_disabled"
        elif external_activity:
            reason = "external_activity"
        elif not reconciled:
            reason = "order_reconciliation"
        elif not positions_fresh:
            reason = "wallet_unavailable"
        permissions = {action: {"allowed": reason is None, "reason": reason}
                       for action in ("new_buy", "ordinary_sell")}
        payload.update(
            account_positions_status="fresh" if positions_fresh else "unavailable",
            history_reconciliation=history.status if history else "UNKNOWN",
            history_completed_at_ms=history.last_complete_ms if history else None,
            account_history_ready=reconciled,
            economic_requests_enabled=eligible,
            new_risk_enabled=permissions["new_buy"]["allowed"],
            trade_permissions=permissions,
            external_activity_latched=external_activity,
        )
        if not (positions_fresh and reconciled):
            payload["status"] = "degraded"
    return payload


@router.get("/markets")
async def markets(request: Request) -> Any:
    return request.app.state.stocks_market_info


@router.get("/whitelist")
async def whitelist(request: Request) -> Dict[str, Any]:
    return {"items": await request.app.state.stocks_ledger.whitelist_rows()}


@router.put("/whitelist/{symbol}")
async def put_whitelist(symbol: str, payload: WhitelistUpdate, request: Request) -> Dict[str, Any]:
    symbol = symbol.upper().strip()
    if payload.symbol.upper().strip() != symbol:
        raise HTTPException(status_code=422, detail="path and payload symbols must match")
    if symbol not in request.app.state.stocks_policy.symbols:
        raise HTTPException(status_code=409, detail=f"{symbol} is not a current direct-equity market")
    try:
        row = await request.app.state.stocks_ledger.upsert_whitelist(
            symbol, payload.enabled, payload.max_position_notional
        )
    except LedgerUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LedgerLimitExceeded as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"updated": True, "item": row}


@router.delete("/whitelist/{symbol}")
async def delete_whitelist(symbol: str, request: Request) -> Dict[str, Any]:
    deleted = await request.app.state.stocks_ledger.delete_whitelist(symbol.upper().strip())
    return {
        "deleted": deleted,
        "existing_positions_unchanged": True,
        "new_buy_blocked": True,
    }


@router.get("/limits")
async def limits(request: Request) -> Dict[str, Any]:
    ledger = request.app.state.stocks_ledger
    active = await ledger.active_limits()
    usage = await ledger.capital_usage(request.app.state.stocks_policy.prices)
    try:
        maximum = await ledger.maximum_settable_capital()
    except LedgerUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "active": {
            "max_order_notional": str(active.max_order_notional),
            "max_symbol_exposure": str(active.max_symbol_exposure),
            "max_managed_exposure": str(active.max_managed_exposure),
            "daily_loss_limit": str(active.daily_loss_limit),
        },
        "usage": {
            "positions_mtm": str(usage["positions_mtm"]),
            "pending_buy_principal": str(usage["pending_buy_principal"]),
            "principal_and_mtm": str(usage["principal_and_mtm"]),
            "fee_reserve": str(usage["fee_reserve"]),
            "by_symbol": {key: str(value) for key, value in usage["by_symbol"].items()},
            "available_cash": str(usage["quote_available"]),
            "paper_equity": str(usage["quote_total"]),
        },
        "maximum_settable": {"capital": str(maximum)},
    }


@router.put("/limits")
async def put_limits(payload: LimitsUpdate, request: Request) -> Dict[str, Any]:
    try:
        active = await request.app.state.stocks_ledger.update_limits(
            payload.max_order_notional,
            payload.max_symbol_exposure,
            payload.max_managed_exposure,
            payload.daily_loss_limit,
        )
    except LedgerUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LedgerLimitExceeded as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "updated": True,
        "active": {
            "max_order_notional": str(active.max_order_notional),
            "max_symbol_exposure": str(active.max_symbol_exposure),
            "max_managed_exposure": str(active.max_managed_exposure),
            "daily_loss_limit": str(active.daily_loss_limit),
        },
    }


@router.get("/quotes/{symbol}")
async def quote(symbol: str, request: Request) -> Any:
    if not request.app.state.stocks_read_client.api_key:
        raise HTTPException(status_code=503, detail="credential-free Paper mode has no live Binance quote")
    return await request.app.state.stocks_read_client.quote(symbol)


@router.get("/market-status/{symbol}")
async def market_status(symbol: str, request: Request) -> Dict[str, Any]:
    symbol = symbol.upper()
    connector = getattr(request.app.state, "stocks_connector", None)
    return {
        "symbol": symbol,
        "market_phase": connector.market_phase if connector else "PUBLIC_DATA_ONLY",
        "trading_status": getattr(connector, "_trading_status", {}).get(symbol, "UNKNOWN"),
        "tradability": getattr(connector, "_tradability", {}).get(symbol, "UNKNOWN"),
        "quote_fresh": bool(connector and connector.latest_quote(symbol)),
    }


@router.get("/account-summary")
async def account_summary(request: Request) -> Dict[str, Any]:
    if request.app.state.stocks_settings.mode == "PAPER":
        return await request.app.state.stocks_paper_broker.account()
    summary = await request.app.state.stocks_ledger.summary()
    summary.update({
        "runtime_mode": request.app.state.stocks_settings.mode,
        "account_scope": "this runtime only",
        "account_total_equity_positions_available": bool(
            getattr(request.app.state, "stocks_live_account", None)
            and request.app.state.stocks_live_account.current
        ),
    })
    return summary


@router.get("/account-positions")
async def account_positions(request: Request) -> Dict[str, Any]:
    account = getattr(request.app.state, "stocks_live_account", None)
    if account is None:
        return {"source": "binance_funding_wallet", "status": "unavailable", "observed_at_ms": None, "items": None}
    return account.position_response()


@router.get("/account-performance")
async def account_performance(
    request: Request, window: Literal["4h", "24h", "7d"] = "24h"
) -> Dict[str, Any]:
    account = getattr(request.app.state, "stocks_live_account", None)
    if account is None:
        raise HTTPException(status_code=409, detail="当前交易模式没有实盘账户估值")
    return await account.performance({"4h": 14_400, "24h": 86_400, "7d": 604_800}[window], include_history=True)


@router.get("/desk/portfolio")
async def desk_portfolio(request: Request, window: Literal["4h", "24h", "7d"] = "24h"):
    value = await portfolio(request.app.state, {"4h": 14_400, "24h": 86_400, "7d": 604_800}[window])
    return jsonable_encoder(value, custom_encoder={Decimal: str})


@router.get("/desk/ticket")
async def desk_ticket(
    request: Request, symbol: str, session: Literal["RTH", "24H"] = "RTH",
    kind: Literal["MARKET", "LIMIT"] = "LIMIT", side: Literal["BUY", "SELL"] = "BUY", offset: int = 0,
):
    value = await _session_result(ticket(request.app.state, symbol.upper(), session, kind, side, offset))
    return jsonable_encoder(value, custom_encoder={Decimal: str})


async def _adoption(request: Request, payload: AdoptionRequest, *, confirm: bool) -> Dict[str, Any]:
    state = request.app.state
    if state.stocks_settings.mode == "PAPER":
        raise HTTPException(status_code=409, detail="纳管仅适用于币安实盘持仓")
    if confirm and not getattr(state, "stocks_economic_authorized", False):
        raise HTTPException(status_code=409, detail="实盘交易权限未通过验证")
    adoptions = state.stocks_adoptions
    symbol = payload.symbol.upper()
    protection = payload.model_dump(
        mode="json", include={"stop_loss", "time_limit", "take_profit", "trailing_activation", "trailing_delta"},
        exclude_none=True,
    )
    recorded = await adoptions.get(payload.id)
    if confirm and recorded is not None:
        try:
            return await adoptions.confirm(
                payload.id, symbol, payload.amount, payload.cost_basis, protection, evidence={}
            )
        except (ValueError, LedgerConflict, LedgerLimitExceeded, LedgerUnavailable) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    if symbol not in state.stocks_policy.symbols:
        raise HTTPException(status_code=409, detail="币安当前股票名录中没有此标的")
    if not state.stocks_history.ready or (await state.stocks_ledger.summary()).get("external_activity_latched"):
        raise HTTPException(status_code=409, detail="实盘成交对账未完成，或外部成交仍待核对")
    try:
        open_orders = await state.stocks_read_client.open_orders(symbol)
        if not isinstance(open_orders, list):
            raise ValueError("invalid open-order response")
        if any(str(row.get("side", "")).upper() == "SELL" for row in open_orders):
            raise HTTPException(status_code=409, detail="此标的有未完成卖单，请先核对订单")
        snapshot = await state.stocks_live_account.refresh()
        quote = await state.stocks_read_client.quote(symbol)
        bid = Decimal(str(quote.get("bidPrice", quote.get("bid", "0"))))
        if not bid.is_finite() or bid <= 0:
            raise ValueError("missing bid")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail="持股、委托或实时买一价无法核实") from exc
    holding = next((row for row in snapshot["items"] if row["symbol"] == symbol), None)
    if not holding or state.stocks_live_account.current is None:
        raise HTTPException(status_code=409, detail="资金钱包未返回该标的的可用股数")
    evidence = {**holding, "source": snapshot["source"], "observed_at_ms": snapshot["observed_at_ms"], "mark_bid": bid}
    try:
        operation = adoptions.confirm if confirm else adoptions.preview
        result = await operation(payload.id, symbol, payload.amount, payload.cost_basis, protection, evidence=evidence)
    except (ValueError, LedgerConflict, LedgerLimitExceeded, LedgerUnavailable) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        **result, "runtime_mode": state.stocks_settings.mode,
        "protection_can_submit_sell": True,
        "market_phase": getattr(state.stocks_connector, "market_phase", "UNKNOWN"),
    }


@router.post("/adoptions/preview")
async def preview_adoption(payload: AdoptionRequest, request: Request) -> Dict[str, Any]:
    return await _adoption(request, payload, confirm=False)


@router.post("/adoptions")
async def create_adoption(payload: AdoptionRequest, request: Request) -> Dict[str, Any]:
    return await _adoption(request, payload, confirm=True)


@router.get("/adoptions/{executor_id}")
async def adoption_result(executor_id: str, request: Request) -> Dict[str, Any]:
    adoptions = getattr(request.app.state, "stocks_adoptions", None)
    record = await adoptions.get(executor_id) if adoptions is not None else None
    if record is None:
        raise HTTPException(status_code=404, detail="找不到纳管记录")
    return record


@router.get("/managed-positions")
async def managed_positions(request: Request) -> Dict[str, Any]:
    if request.app.state.stocks_settings.mode == "PAPER":
        account = await request.app.state.stocks_paper_broker.account()
        return {
            "position_source": "paper_ledger",
            "external_positions_unknown": False,
            "account_scope": "paper",
            "items": account["positions"],
            "lots": await request.app.state.stocks_ledger.managed_position_rows(),
        }
    return {
        "position_source": "managed_ledger_non_authoritative",
        "external_positions_unknown": True,
        "items": await request.app.state.stocks_ledger.managed_position_rows(),
    }


@router.get("/open-orders")
async def open_orders(request: Request, symbol: Optional[str] = None) -> Any:
    if request.app.state.stocks_settings.mode == "PAPER":
        return await request.app.state.stocks_paper_broker.orders(symbol=symbol, open_only=True)
    records = await request.app.state.stocks_read_client.open_orders(symbol)
    return await request.app.state.stocks_history.tag_orders(records)


@router.get("/order-history")
async def order_history(
    request: Request, symbol: Optional[str] = None, limit: int = Query(100, ge=1, le=500)
) -> Any:
    if request.app.state.stocks_settings.mode == "PAPER":
        return await request.app.state.stocks_paper_broker.orders(symbol=symbol, limit=limit)
    records = await request.app.state.stocks_read_client.order_history(symbol, limit)
    return await request.app.state.stocks_history.tag_orders(records)


@router.get("/trade-history")
async def trade_history(
    request: Request, symbol: Optional[str] = None, limit: int = Query(100, ge=1, le=500)
) -> Any:
    if request.app.state.stocks_settings.mode == "PAPER":
        return await request.app.state.stocks_paper_broker.trades(symbol=symbol, limit=limit)
    records = await request.app.state.stocks_read_client.trade_history(symbol, limit)
    return await request.app.state.stocks_history.tag_orders(records)


@router.post("/executors/preview")
async def preview_executor(payload: ExecutorRequest, request: Request) -> Dict[str, Any]:
    return await _preview_managed_executor(payload.executor_config, payload.controller_id, request)


async def _preview_managed_executor(
    executor_config: Dict[str, Any], controller_id: str, request: Request
) -> Dict[str, Any]:
    scope = request.app.state.stocks_settings.mode.lower()
    try:
        result = await request.app.state.stocks_policy.preview(
            executor_config, "stocks_managed", controller_id
        )
    except PolicyViolation as exc:
        return {
            "allowed": False,
            "violation": exc.payload(),
            "execution_scope": scope,
            "binance_economic_request": None if scope == "live" else False,
        }
    except LedgerLimitExceeded as exc:
        return {
            "allowed": False,
            "violation": {"code": "业务风控不通过", "message": str(exc)},
            "execution_scope": scope,
            "binance_economic_request": None if scope == "live" else False,
        }
    except (ValueError, InvalidOperation) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LedgerConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    result.update({
        "execution_scope": scope,
        "binance_economic_request": None if scope == "live" else False,
    })
    return result


@router.get("/executors")
async def list_managed_executors(request: Request, active_only: bool = True) -> Dict[str, Any]:
    return {"items": await request.app.state.stocks_ledger.executor_rows(active_only=active_only)}


@router.post("/executors")
async def create_executor(payload: ExecutorRequest, request: Request) -> Dict[str, Any]:
    return await _create_managed_executor(payload.executor_config, payload.controller_id, request)


async def _create_managed_executor(
    executor_config: Dict[str, Any], controller_id: str, request: Request
) -> Dict[str, Any]:
    executor_id = str(executor_config.get("id", ""))
    existing = await request.app.state.stocks_ledger.executor_record(executor_id)
    if existing is not None:
        stored_config = existing.get("config", {})
        if isinstance(stored_config, str):
            stored_config = json.loads(stored_config)
        if stored_config != normalize_executor_config(executor_config):
            raise HTTPException(
                status_code=409, detail=f"executor id {executor_id} already exists with different config"
            )
        scheduled = await request.app.state.stocks_ledger.scheduled_by_executor(executor_id)
        if scheduled is not None:
            return {
                "idempotent_replay": True, "disposition": "QUEUED",
                "schedule_id": scheduled["schedule_id"], "schedule": scheduled,
            }
        return {"idempotent_replay": True, "disposition": "CREATED", "executor": existing}
    try:
        created = await request.app.state.executor_service.create_executor(
            executor_config, "stocks_managed", controller_id
        )
    except (ValueError, InvalidOperation, LedgerLimitExceeded) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LedgerConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"idempotent_replay": False, "disposition": "CREATED", "executor": created}


async def _create_or_queue(
    *, executor_config: Dict[str, Any], payload: BaseModel, controller_id: str,
    activation_policy: str, quote_budget: Optional[Decimal], request: Request,
) -> Dict[str, Any]:
    target = activation_target(executor_config)
    connector = getattr(request.app.state, "stocks_connector", None)
    phase = str(getattr(connector, "market_phase", "UNKNOWN") or "UNKNOWN").upper()
    mode = str(request.app.state.stocks_settings.mode).upper()
    if (
        activation_policy == "QUEUE_IF_CLOSED" and mode in {"PAPER", "LIVE"}
        and not session_eligible(target, phase)
    ):
        return await request.app.state.stocks_async_scheduler.enqueue(
            executor_config=executor_config,
            request_payload=payload.model_dump(mode="json"),
            controller_id=controller_id,
            quote_budget=quote_budget,
        )
    if quote_budget is not None and target == "MARKET_OPEN":
        symbol = str(executor_config["trading_pair"]).rsplit("-", 1)[0]
        quote = connector.latest_quote(symbol) if connector is not None else None
        if quote is None:
            try:
                raw_quote = await request.app.state.stocks_read_client.quote(symbol)
                if connector is not None:
                    connector.process_quote_event(raw_quote)
                    quote = connector.latest_quote(symbol)
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"fresh {symbol} quote is unavailable: {exc}") from exc
        if quote is None:
            raise HTTPException(status_code=503, detail=f"fresh {symbol} quote is unavailable")
        ask = Decimal(str(quote[1]))
        pair = str(executor_config["trading_pair"])
        amount = connector.quantize_order_amount(pair, Decimal(quote_budget) / ask)
        if amount <= 0 or amount * ask > Decimal(quote_budget):
            raise HTTPException(status_code=422, detail="fixed quote budget cannot produce a valid quantity")
        executor_config = dict(executor_config)
        executor_config["amount"] = str(amount)
    return await _create_managed_executor(executor_config, controller_id, request)


def _order_config(payload: OrderExecutorRequest) -> Dict[str, Any]:
    config = build_order_executor_config(
        executor_id=payload.id,
        symbol=payload.symbol,
        side=payload.side,
        amount=payload.amount,
        order_type=payload.order_type,
        price=payload.price,
        source_owner=payload.source_owner,
    )
    if payload.market_total_budget is not None:
        config["market_total_budget"] = str(payload.market_total_budget)
    if payload.wallet_sell:
        config["wallet_sell"] = True
    return config


def _position_config(payload: PositionExecutorRequest) -> Dict[str, Any]:
    return build_position_executor_config(
        executor_id=payload.id,
        symbol=payload.symbol,
        amount=payload.amount,
        entry_order_type=payload.entry_order_type,
        entry_price=payload.entry_price,
        stop_loss=payload.stop_loss,
        time_limit=payload.time_limit,
        take_profit=payload.take_profit,
        trailing_activation=payload.trailing_activation,
        trailing_delta=payload.trailing_delta,
    )


async def _create_typed_executor(
    config: Dict[str, Any], payload: OrderExecutorRequest | PositionExecutorRequest, request: Request
) -> Dict[str, Any]:
    try:
        result = await _create_or_queue(
            executor_config=config, payload=payload, controller_id=payload.controller_id,
            activation_policy=payload.activation_policy, quote_budget=payload.quote_budget, request=request,
        )
    except LedgerConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (LedgerLimitExceeded, ValueError, InvalidOperation) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    scope = request.app.state.stocks_settings.mode.lower()
    result["execution_scope"] = scope
    result["binance_economic_request"] = None if scope == "live" else False
    return result


@router.post("/order-executors")
async def create_order_executor(payload: OrderExecutorRequest, request: Request) -> Dict[str, Any]:
    """Create a real OrderExecutor lifecycle backed by the local Paper venue."""
    config = _order_config(payload)
    return await _create_typed_executor(config, payload, request)


@router.post("/order-executors/preview")
async def preview_order_executor(payload: OrderExecutorRequest, request: Request) -> Dict[str, Any]:
    config = _order_config(payload)
    return await _preview_managed_executor(config, payload.controller_id, request)


@router.post("/position-executors")
async def create_position_executor(payload: PositionExecutorRequest, request: Request) -> Dict[str, Any]:
    """Create a long PositionExecutor with real barrier and time-exit processing."""
    config = _position_config(payload)
    return await _create_typed_executor(config, payload, request)


@router.post("/position-executors/preview")
async def preview_position_executor(payload: PositionExecutorRequest, request: Request) -> Dict[str, Any]:
    config = _position_config(payload)
    return await _preview_managed_executor(config, payload.controller_id, request)


@router.get("/scheduled-executors")
async def scheduled_executors(
    request: Request,
    active_only: bool = True,
    updated_after: Optional[datetime] = None,
    limit: int = Query(100, ge=1, le=500),
) -> Dict[str, Any]:
    return {"items": await request.app.state.stocks_ledger.scheduled_rows(
        active_only=active_only, updated_after=updated_after, limit=limit
    )}


@router.get("/scheduled-executors/{schedule_id}")
async def scheduled_executor(schedule_id: str, request: Request) -> Dict[str, Any]:
    row = await request.app.state.stocks_ledger.scheduled_record(schedule_id)
    if row is None:
        raise HTTPException(status_code=404, detail="scheduled executor not found")
    return row


@router.post("/scheduled-executors/{schedule_id}/refresh")
async def refresh_scheduled_executor(schedule_id: str, request: Request) -> Dict[str, Any]:
    row = await request.app.state.stocks_ledger.scheduled_record(schedule_id)
    if row is None:
        raise HTTPException(status_code=404, detail="scheduled executor not found")
    return row


@router.post("/scheduled-executors/{schedule_id}/cancel")
async def cancel_scheduled_executor(schedule_id: str, request: Request) -> Dict[str, Any]:
    try:
        result = await request.app.state.stocks_async_scheduler.cancel(schedule_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if result.get("executor_active"):
        raise HTTPException(
            status_code=409,
            detail="scheduled request is already active; use the Executor cancel/close endpoint",
        )
    return result


@router.get("/executors/{executor_id}")
async def executor_result(executor_id: str, request: Request) -> Dict[str, Any]:
    record = await request.app.state.stocks_ledger.executor_record(executor_id)
    runtime = await request.app.state.executor_service.get_executor(executor_id)
    if record is None and not runtime:
        raise HTTPException(status_code=404, detail="managed Stocks executor not found")
    return {"ledger": record, "runtime": runtime}


@router.post("/executors/{executor_id}/reduce")
async def reduce_executor(executor_id: str, payload: ReduceRequest, request: Request) -> Dict[str, Any]:
    record = await request.app.state.stocks_ledger.executor_record(executor_id)
    if not record or record.get("executor_type") != "position_executor":
        raise HTTPException(status_code=404, detail="managed PositionExecutor not found")
    symbol = str(record["symbol"])
    reduce_config = {
        "id": f"reduce-{payload.request_id}"[:64],
        "type": "order_executor",
        "connector_name": "binance_stocks",
        "trading_pair": f"{symbol}-USDC",
        "side": "SELL",
        "amount": str(payload.amount),
        "execution_strategy": "MARKET",
        "position_action": "CLOSE",
        "managed_source_owner": executor_id,
    }
    existing = await request.app.state.stocks_ledger.executor_record(reduce_config["id"])
    if existing is not None:
        return {"idempotent_replay": True, "executor": existing}
    try:
        created = await request.app.state.executor_service.create_executor(
            reduce_config, "stocks_managed", "telegram-management-bot"
        )
    except (ValueError, PermissionError, PolicyViolation, LedgerConflict, LedgerLimitExceeded) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="减仓提交状态待核对，请使用原请求编号查询") from exc
    return {"idempotent_replay": False, "executor": created}


async def _managed_executor_or_404(request: Request, executor_id: str) -> Dict[str, Any]:
    service = request.app.state.executor_service
    executor = await service.get_executor(executor_id)
    if not executor or executor.get("account_name") != "stocks_managed" or executor.get("connector_name") != "binance_stocks":
        raise HTTPException(status_code=404, detail="managed Stocks executor not found")
    return executor


@router.post("/executors/{executor_id}/cancel")
async def cancel_executor(executor_id: str, request: Request) -> Dict[str, Any]:
    await _managed_executor_or_404(request, executor_id)
    if request.app.state.stocks_settings.mode == "SHADOW":
        raise HTTPException(status_code=409, detail="SHADOW mode has no executable order")
    if request.app.state.stocks_settings.mode == "LIVE":
        executor = request.app.state.executor_service._active_executors.get(executor_id)
        freeze_entry = getattr(executor, "freeze_entry_due_external_activity", None)
        if freeze_entry is not None:
            freeze_entry()
            return {"executor_id": executor_id, "status": "ENTRY_CANCEL_REQUESTED"}
    return await request.app.state.executor_service.stop_executor(executor_id, keep_position=True)


@router.post("/executors/{executor_id}/close")
async def close_executor(executor_id: str, request: Request) -> Dict[str, Any]:
    await _managed_executor_or_404(request, executor_id)
    if request.app.state.stocks_settings.mode == "SHADOW":
        raise HTTPException(status_code=409, detail="SHADOW mode has no executable position")
    runtime = request.app.state.executor_service._active_executors.get(executor_id)
    if runtime is not None and hasattr(runtime, "synchronize_managed_remaining"):
        record = await request.app.state.stocks_ledger.executor_record(executor_id)
        symbol = str(record["symbol"])
        remaining = await request.app.state.stocks_ledger.managed_total(executor_id, symbol)
        runtime.synchronize_managed_remaining(remaining)
    return await request.app.state.executor_service.stop_executor(executor_id, keep_position=False)


@router.get("/paper/account")
async def paper_account(request: Request) -> Dict[str, Any]:
    _paper_only(request)
    return await request.app.state.stocks_paper_broker.account()


@router.get("/paper/summary")
async def paper_summary(request: Request) -> Dict[str, Any]:
    _paper_only(request)
    connector = getattr(request.app.state, "stocks_connector", None)
    service = request.app.state.executor_service
    return await request.app.state.stocks_paper_broker.summary(
        market_phase=connector.market_phase if connector else "PUBLIC_DATA_ONLY",
        connector_ready=bool(connector and connector.ready),
        active_executor_count=len(service._active_executors),
    )


@router.get("/paper/positions")
async def paper_positions(request: Request) -> Dict[str, Any]:
    _paper_only(request)
    account = await request.app.state.stocks_paper_broker.account()
    return {"account_scope": "paper", "paper_run_id": account["paper_run_id"], "items": account["positions"]}


@router.get("/paper/orders")
async def paper_orders(
    request: Request,
    symbol: Optional[str] = None,
    open_only: bool = False,
    limit: int = Query(500, ge=1, le=2000),
) -> Dict[str, Any]:
    _paper_only(request)
    return {"account_scope": "paper", "items": await request.app.state.stocks_paper_broker.orders(
        symbol=symbol, open_only=open_only, limit=limit
    )}


@router.get("/paper/trades")
async def paper_trades(
    request: Request, symbol: Optional[str] = None, limit: int = Query(500, ge=1, le=2000)
) -> Dict[str, Any]:
    _paper_only(request)
    return {"account_scope": "paper", "items": await request.app.state.stocks_paper_broker.trades(
        symbol=symbol, limit=limit
    )}


@router.get("/paper/performance")
async def paper_performance(
    request: Request, window: str = Query("all", pattern="^(4h|24h|7d|all)$")
) -> Dict[str, Any]:
    _paper_only(request)
    seconds = {"4h": 4 * 3600, "24h": 24 * 3600, "7d": 7 * 86400, "all": None}[window]
    result = await request.app.state.stocks_paper_broker.performance(seconds)
    result["window"] = window
    return result


@router.get("/paper/equity")
async def paper_equity(
    request: Request,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    limit: int = Query(5000, ge=1, le=10000),
) -> Dict[str, Any]:
    _paper_only(request)
    return {"account_scope": "paper", "items": await request.app.state.stocks_paper_broker.equity(
        start=start, end=end, limit=limit
    )}


@router.post("/paper/reset")
async def reset_paper(payload: PaperResetRequest, request: Request) -> Dict[str, Any]:
    _paper_only(request)
    try:
        return await request.app.state.stocks_paper_broker.reset(
            payload.confirmation, len(request.app.state.executor_service._active_executors)
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _paper_only(request: Request) -> None:
    if request.app.state.stocks_settings.mode != "PAPER":
        raise HTTPException(status_code=409, detail="endpoint is available only in PAPER mode")


def _scenario_only(request: Request) -> None:
    _paper_only(request)
    if not request.app.state.stocks_settings.scenario_mode:
        raise HTTPException(status_code=404, detail="scenario endpoint is disabled")


@router.post("/scenario/market-state", include_in_schema=False)
async def scenario_market_state(payload: ScenarioMarketStateRequest, request: Request) -> Dict[str, Any]:
    _scenario_only(request)
    connector = request.app.state.stocks_connector
    if connector is None:
        raise HTTPException(status_code=503, detail="paper connector is not ready")
    symbol = payload.symbol.upper()
    connector.process_market_state_event({"e": "calendar", "phase": payload.phase, "tradingDate": payload.trading_date})
    connector.process_market_state_event({"e": "tradingStatus", "s": symbol, "status": payload.trading_status})
    connector.process_market_state_event({"e": "tradability", "s": symbol, "tradability": payload.tradability})
    request.app.state.stocks_paper_broker.update_market_state(
        payload.phase,
        {symbol: payload.trading_status.upper()},
        {symbol: payload.tradability.upper()},
        payload.trading_date,
    )
    return {"accepted": True, "phase": payload.phase, "symbol": symbol}


@router.post("/scenario/quote", include_in_schema=False)
async def scenario_quote(payload: ScenarioQuoteRequest, request: Request) -> Dict[str, Any]:
    _scenario_only(request)
    connector = request.app.state.stocks_connector
    if connector is None:
        raise HTTPException(status_code=503, detail="paper connector is not ready")
    event = {
        "e": "quote", "s": payload.symbol.upper(), "bp": str(payload.bid), "ap": str(payload.ask),
        "bs": str(payload.bid_size), "as": str(payload.ask_size), "T": payload.event_time_ms,
    }
    connector.process_quote_event(event)
    return {"accepted": True, "event_time_ms": payload.event_time_ms}
