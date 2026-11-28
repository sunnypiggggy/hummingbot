"""Durable DAY limit orders. A registered client ID is never submitted twice."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import time
from datetime import date
from decimal import Decimal, ROUND_DOWN, ROUND_UP, InvalidOperation

from stocks_runtime.executor_config import equity_fee_reserve, principal_for, session_round_owner
from hummingbot.connector.exchange.binance_stocks.binance_stocks_order_context import SessionPreDispatchBlocked
from stocks_runtime.ledger import LedgerConflict, LedgerLimitExceeded, LedgerUnavailable
from stocks_runtime.policy import SAFE_ID, SAFE_TICKER


log = logging.getLogger(__name__)
TERMINAL = {"FILLED", "CANCELED", "EXPIRED", "REJECTED"}
OFFSETS = {-5, -3, -2, -1, 0, 1, 2, 3, 5}
BUY_PRECISION = Decimal("0.00000001")
MAINTENANCE_REASON = "维护核对中，暂不提交或撤销委托"


class WaitingForFractionalSession(ValueError):
    pass


def positive(value, field):
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"{field} 需要正数") from exc
    if not result.is_finite() or result <= 0:
        raise ValueError(f"{field} 需要正数")
    return result


def amount_text(value):
    return format(value.normalize(), "f")


def common_increment(exchange_step, minimum_precision):
    scale = 10 ** max(0, -exchange_step.as_tuple().exponent, -minimum_precision.as_tuple().exponent)
    return Decimal(math.lcm(int(exchange_step * scale), int(minimum_precision * scale))) / scale


def normalized(data, round_id=None, limit_price=None):
    allowed = {"id", "symbol", "session", "side", "quote_budget", "shares", "source_owner", "offset_pct", "wallet_sell"}
    if round_id:
        allowed.add("target_trading_date")
    if set(data) - allowed:
        raise ValueError("未知参数，普通单仅支持相对盘口百分比")
    key, symbol = str(data.get("id", "")), str(data.get("symbol", "")).upper()
    side = data.get("side")
    if not SAFE_ID.fullmatch(key) or not SAFE_TICKER.fullmatch(symbol):
        raise ValueError("订单标识或股票代码无效")
    session = data.get("session")
    if session not in {"RTH", "24H"} or side not in {"BUY", "SELL"}:
        raise ValueError("须指定 RTH 或 24H 和 BUY/SELL")
    wallet_sell = data.get("wallet_sell") is True
    if wallet_sell and (side != "SELL" or round_id or data.get("source_owner") not in (None, "unassigned")):
        raise ValueError("普通钱包卖出不能使用指定归属批次")
    result = dict(id=key, symbol=symbol, session=session, side=side)
    offset = Decimal(str(data.get("offset_pct", 0)))
    if not offset.is_finite() or offset not in OFFSETS:
        raise ValueError("限价偏移不在可选百分比范围内")
    result["offset_pct"] = int(offset)
    if side == "BUY":
        if data.get("shares") is not None or data.get("source_owner") is not None:
            raise ValueError("BUY 须提供含费预算")
        budget = positive(data.get("quote_budget"), "quote_budget")
        if budget <= Decimal("0.35") or budget != budget.quantize(Decimal(".01")):
            raise ValueError("含费预算须大于最低费用并精确到分")
        result["quote_budget"] = amount_text(budget)
    else:
        if data.get("quote_budget") is not None:
            raise ValueError("SELL 须提供准确股数")
        result["shares"] = amount_text(positive(data.get("shares"), "shares"))
        owner = str(data.get("source_owner") or "unassigned")
        if round_id:
            if data.get("source_owner") and owner != round_id:
                raise ValueError("子单只能卖出原轮库存")
            owner = round_id
        if not SAFE_ID.fullmatch(owner):
            raise ValueError("库存归属无效")
        result["source_owner"] = owner
        if wallet_sell:
            result["wallet_sell"] = True
    if round_id:
        if not SAFE_ID.fullmatch(round_id) or limit_price is None:
            raise ValueError("策略子单需要稳定轮次和确定的限价")
        result.update(round_id=round_id, strategy_price=amount_text(positive(limit_price, "limit_price")),
                      target_trading_date=date.fromisoformat(str(data["target_trading_date"])).isoformat())
    return result


def order_price(request, market):
    buy = request["side"] == "BUY"
    anchor = positive(market["ask" if buy else "bid"], "盘口")
    tick = common_increment(positive(market["tick_size"], "tick_size"), Decimal(".01"))
    raw = (Decimal(request["strategy_price"]) if "strategy_price" in request else
           anchor * (1 + Decimal(request["offset_pct"]) / 100))
    price = (raw / tick).to_integral_value(rounding=ROUND_DOWN if buy else ROUND_UP) * tick
    return anchor, price


def order_quantity(request, market, price):
    if price <= 0:
        raise ValueError("限价低于最小报价单位")
    step = positive(market["step_size"], "step_size")
    whole_session = (market.get("fractional") and market.get("phase") != "MARKET_OPEN"
                     and not market.get("fractional_extended"))
    if not market.get("fractional") or whole_session:
        step = common_increment(step, Decimal(1))
    if request["side"] == "BUY":
        step = common_increment(step, BUY_PRECISION)
        quantity = (principal_for(Decimal(request["quote_budget"])) / price / step
                    ).to_integral_value(rounding=ROUND_DOWN) * step
    else:
        quantity = Decimal(request["shares"])
    if whole_session and (quantity == 0 or quantity != quantity.to_integral_value()):
        raise WaitingForFractionalSession("本时段只支持整股，等待允许碎股的时段")
    gross = price * quantity
    if quantity <= 0 or quantity % step or quantity < Decimal(str(market["min_qty"])):
        raise ValueError("股数不符合交易步长或最低股数")
    if not market.get("fractional") and quantity != quantity.to_integral_value():
        raise ValueError("标的不支持碎股")
    if market.get("max_qty") is not None and quantity > Decimal(str(market["max_qty"])):
        raise ValueError("超过最高股数")
    if gross < Decimal(str(market["min_notional"])):
        raise ValueError("低于最小订单金额")
    if market.get("max_notional") is not None and gross > Decimal(str(market["max_notional"])):
        raise ValueError("超过最高订单金额")
    return quantity


class SessionOrders:
    def __init__(self, app):
        self.state = app.state
        self.ledger = app.state.stocks_ledger
        self.table = self.ledger.SCHEMA + ".session_orders"
        self.lock = asyncio.Lock()

    async def initialize(self):
        async with self.ledger._pool.acquire() as db:
            await db.execute(f"""CREATE TABLE IF NOT EXISTS {self.table} (
                id TEXT PRIMARY KEY REFERENCES {self.ledger.SCHEMA}.executor_intents(executor_id),
                request JSONB NOT NULL, state TEXT NOT NULL DEFAULT 'WAITING_QUOTE', reason TEXT,
                client_order_id TEXT UNIQUE NOT NULL, target_date TEXT NOT NULL, confirmed_at_ms BIGINT NOT NULL,
                day_close_ms BIGINT NOT NULL,
                anchor NUMERIC, locked_price NUMERIC, quantity NUMERIC, quote_at_ms BIGINT, quote_source TEXT,
                cancel_requested BOOLEAN NOT NULL DEFAULT FALSE, cancel_sent BOOLEAN NOT NULL DEFAULT FALSE,
                cancel_retry_at TIMESTAMPTZ,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
            await db.execute(f"ALTER TABLE {self.table} ADD COLUMN IF NOT EXISTS cancel_retry_at TIMESTAMPTZ")

    def _authorized(self):
        if getattr(self.state, "stocks_reconcile_only", False):
            raise PermissionError(MAINTENANCE_REASON)
        if self.state.stocks_settings.mode != "LIVE" or not self.state.stocks_economic_authorized:
            raise PermissionError("24H 订单需要通过验证的实盘账户")

    async def snapshot(self, symbol, session="24H"):
        connector = getattr(self.state, "stocks_connector", None)
        if connector is None:
            raise LedgerUnavailable("缺少可核对的股票行情连接")
        return await connector.session_market(symbol, session)

    async def preview_snapshot(self, symbol, session):
        connector = getattr(self.state, "stocks_connector", None)
        if connector is None:
            raise LedgerUnavailable("缺少可核对的股票行情连接")
        return await connector.preview_session_market(symbol, session)

    async def market(self, symbol, session):
        m = await self.snapshot(symbol, session)
        if not m or not m.get("eligible"):
            return None
        return dict(m, observed_at_ms=m["quote_at_ms"])

    async def preview(self, data):
        request = normalized(data)
        m = await self.snapshot(request["symbol"], request["session"])
        if request["session"] == "24H" and m.get("overnight_supported") is False:
            raise ValueError("标的不支持 24H 限价")
        await self._check(request)
        estimate = None
        if m.get("eligible") and m.get("tradability") in {request["side"], "BUY_SELL", "BOTH", "ALL"}:
            _, price = order_price(request, m)
            try:
                quantity = order_quantity(request, m, price)
            except WaitingForFractionalSession:
                quantity = None
            if quantity is not None:
                principal = quantity * price
                fee = equity_fee_reserve(principal)
                total = principal + fee if request["side"] == "BUY" else principal - fee
                estimate = {k: amount_text(v) for k, v in dict(
                    price=price, quantity=quantity, principal=principal, fee=fee, total=total).items()}
        return dict(allowed=True, request=request, state="PREVIEW", target_trading_date=m.get("trading_date"),
                    reason=m.get("reason"), eligible=bool(m.get("eligible")), locked_price=None,
                    estimate=estimate, indicative_bid=m.get("bid") if m.get("eligible") else None,
                    indicative_ask=m.get("ask") if m.get("eligible") else None, quote_at_ms=m.get("quote_at_ms"),
                    binance_economic_request=False)

    async def _check(self, request, price=None, quantity=None, reservation=None, *,
                     prepare_reservation=False, additional_buy_budgets=()):
        account = self.state.stocks_policy.live_account
        if account is None or account.current is None:
            raise LedgerUnavailable("缺少有效资金钱包余额")
        if request["side"] == "BUY" and account.current.get("usdc_available") is None:
            raise LedgerUnavailable("缺少可确认的 USDC 余额")
        if quantity is None:
            quantity = Decimal(request.get("shares", 0))
        if price is not None:
            gross = price * quantity
        elif request["side"] == "BUY":
            gross = principal_for(Decimal(request["quote_budget"]))
        else:
            gross = Decimal(0)
        return await self.state.stocks_policy.check_session_order(
            request, gross, quantity, price, reservation=reservation, has_reservation=price is not None,
            prepare_reservation=prepare_reservation, additional_buy_budgets=additional_buy_budgets)

    async def preview_round_buy_budgets(self, terms):
        """Compare every fee-inclusive buy budget together against the account limits."""
        budgets = [Decimal(terms["first_amount"])] + [Decimal(terms["add_amount"])] * terms["adds"]
        largest = max(budgets)
        budgets.remove(largest)
        request = normalized(dict(id=terms["id"], symbol=terms["symbol"], session=terms["session"],
                                  side="BUY", quote_budget=largest))
        return await self._check(request, additional_buy_budgets=tuple(budgets))

    async def confirm(self, data):
        return await self._confirm(normalized(data))

    async def child(self, data, *, round_id, limit_price):
        return await self._confirm(normalized(data, round_id, limit_price))

    def _reservation(self, request, market, started):
        day = market.get("trading_date")
        if not day or not market.get("day_close_ms"):
            raise LedgerUnavailable("无法确定目标交易日")
        if request["session"] == "24H" and market.get("overnight_supported") is False:
            raise ValueError("标的不支持 24H 限价")
        if request.get("target_trading_date", day) != day:
            raise LedgerConflict("子单的目标交易日已经结束")
        day = date.fromisoformat(day).isoformat()
        digest = hashlib.sha256(("session-limit/" + request["id"]).encode()).hexdigest()
        prefix = self.ledger.order_prefix
        return dict(client_order_id=prefix + digest[:36-len(prefix)], target_date=day,
                    confirmed_at_ms=started, day_close_ms=market["day_close_ms"])

    async def stage_round_buys(self, children, *, terms, market, persist, confirmed_at_ms):
        """Commit the batch and stable round child IDs before attempting each eligible buy."""
        self._authorized()
        if (not children or len({child["level"] for child in children}) != len(children)
                or len({child["id"] for child in children}) != len(children)):
            raise LedgerConflict("批量买单必须每档使用一个独立子单")
        if not market.get("eligible") or market.get("tradability") not in {"BUY", "BOTH", "ALL", "BUY_SELL"}:
            raise LedgerUnavailable("等待合资格买入盘口")
        observed = market.get("quote_at_ms")
        if (type(confirmed_at_ms) is not int or confirmed_at_ms <= 0 or type(observed) is not int
                or observed < max(confirmed_at_ms, market.get("session_open_ms") or 0)):
            raise LedgerUnavailable("等待策略确认后、合资格时段内的有效盘口")
        async with self.lock:
            requests, reservations = [], []
            for child in children:
                if child["side"] != "BUY":
                    raise LedgerConflict("批量预留仅用于单轮策略买入子单")
                request = normalized(dict(id=child["id"], symbol=terms["symbol"], session=terms["session"],
                    side="BUY", quote_budget=child["size"], target_trading_date=child["day"]),
                    terms["id"], child["price"])
                reservation = self._reservation(request, market, confirmed_at_ms)
                requests.append(request)
                old = await self.get(request["id"])
                if old is not None:
                    if old["request"] != request:
                        raise LedgerConflict("同一订单标识已绑定其他参数")
                    continue
                reservations.append(await self._check(request, reservation=reservation,
                                                      prepare_reservation=True))
            await self.ledger.reserve_round_buy_orders(reservations, persist)
            for request in requests:
                try:
                    await self._process(await self.get(request["id"]))
                except Exception as exc:
                    log.warning("Session order %s awaits recovery (%s)", request["id"], type(exc).__name__)

    async def _confirm(self, request):
        self._authorized()
        async with self.lock:
            old = await self.get(request["id"])
            if old:
                if old["request"] != request:
                    raise LedgerConflict("同一订单标识已绑定其他参数")
                return old
            started = int(time.time() * 1000)
            m = await self.snapshot(request["symbol"], request["session"])
            await self._check(request, reservation=self._reservation(request, m, started))
            row = await self.get(request["id"])
            if row is None:
                raise LedgerConflict("订单标识已被其他执行器占用")
            # This observation was requested during confirmation. Reuse it if
            # its oldest possible timestamp proves it belongs to this intent.
            await self._process(row, m)
            return await self.get(request["id"])

    async def get(self, key):
        async with self.ledger._pool.acquire() as db:
            row = await db.fetchrow(f"""SELECT s.*,o.client_order_id AS registered_id,o.exchange_order_id,
                o.status AS venue_status,o.cumulative_base,o.cumulative_quote,o.cumulative_fee,
                o.verified_terminal_base,o.dispatch_started
                FROM {self.table} s LEFT JOIN {self.ledger.SCHEMA}.managed_orders o
                ON s.client_order_id=o.client_order_id WHERE s.id=$1""", key)
        if not row:
            return None
        result = dict(row)
        if isinstance(result["request"], str):
            result["request"] = json.loads(result["request"])
        locally_unsent = ((not result["registered_id"] and result["state"] in TERMINAL)
                          or (result["state"] == result["venue_status"] == "REJECTED"
                              and result["dispatch_started"] is False and not result["exchange_order_id"]))
        verified = bool(result["exchange_order_id"] and
                        result["venue_status"] in TERMINAL | {"NEW", "ACCEPTED", "PARTIALLY_FILLED"})
        if verified and result["venue_status"] == "FILLED":
            requested = result["quantity"]
            accepted = result["verified_terminal_base"]
            if accepted is None:
                accepted = requested
            verified = (requested is not None and 0 < accepted <= requested
                        and result["cumulative_base"] == accepted)
        result["accounting_verified"] = verified or locally_unsent
        if not verified:
            for field in ("cumulative_base", "cumulative_quote", "cumulative_fee"):
                result[field] = Decimal(0) if locally_unsent else None
        result.update(symbol=result["request"]["symbol"], side=result["request"]["side"],
                      target_trading_date=result["target_date"])
        return result

    async def list(self, limit=100):
        async with self.ledger._pool.acquire() as db:
            keys = await db.fetch(f"SELECT id FROM {self.table} ORDER BY confirmed_at_ms DESC,id LIMIT $1", limit)
        return [await self.get(row["id"]) for row in keys]

    async def _status(self, key, state, reason=None):
        async with self.ledger._pool.acquire() as db:
            await db.execute(f"""UPDATE {self.table} SET state=$2,reason=$3,updated_at=now()
                WHERE id=$1 AND state<>ALL($4::text[])
                  AND (state,reason) IS DISTINCT FROM ($2::text,$3::text)""", key, state, reason, sorted(TERMINAL))

    async def _finish(self, row, status, reason=None):
        await self.ledger.finish_session_order(row["id"], status, reason)

    async def request_round_cancellations(self, key, db, *, buy_only=False):
        """Called under the session worker lock and the round close transaction."""
        await db.execute(f"""UPDATE {self.table} SET cancel_requested=TRUE,updated_at=now()
            WHERE request->>'round_id'=$1 AND state<>ALL($2::text[]) AND NOT cancel_requested
              AND (NOT $3::boolean OR request->>'side'='BUY')""", key, sorted(TERMINAL), buy_only)

    async def cancel(self, key):
        self._authorized()
        async with self.lock:
            row = await self.get(key)
            if row is None:
                raise KeyError(key)
            if row["state"] not in TERMINAL:
                async with self.ledger._pool.acquire() as db:
                    await db.execute(f"UPDATE {self.table} SET cancel_requested=TRUE WHERE id=$1", key)
                await self._process(await self.get(key))
            return await self.get(key)

    async def _registered(self, row):
        status = row["venue_status"]
        if status in TERMINAL and not row["accounting_verified"]:
            await self._status(row["id"], "UNKNOWN", "交易所终态与累计数量不一致，等待核对")
        elif status in TERMINAL and row["exchange_order_id"]:
            await self._finish(row, status)
        elif getattr(self.state, "stocks_reconcile_only", False):
            return
        elif (row["cancel_requested"] or time.time()*1000 >= row["day_close_ms"]) and row["exchange_order_id"]:
            await self._status(row["id"], "CANCEL_PENDING", "正在核对撤单与最终成交")
            if not row["cancel_sent"]:
                async with self.ledger._pool.acquire() as db:
                    claimed = await db.fetchval(f"""UPDATE {self.table} SET cancel_retry_at=now()+interval '15 seconds'
                        WHERE id=$1 AND NOT cancel_sent AND (cancel_retry_at IS NULL OR cancel_retry_at<=now())
                        RETURNING id""", row["id"])
                if not claimed:
                    return
                accepted = await self.state.stocks_connector.cancel_session_limit(
                    client_order_id=row["client_order_id"], exchange_order_id=row["exchange_order_id"],
                    symbol=row["symbol"], session=row["request"]["session"])
                if accepted:
                    async with self.ledger._pool.acquire() as db:
                        await db.execute(f"UPDATE {self.table} SET cancel_sent=TRUE WHERE id=$1", row["id"])
        elif status in {"NEW", "ACCEPTED", "PARTIALLY_FILLED"} and row["exchange_order_id"]:
            await self._status(row["id"], "PARTIALLY_FILLED" if status == "PARTIALLY_FILLED" else "OPEN")
        else:
            await self._status(row["id"], "UNKNOWN", "等待按原订单号核对币安状态")

    async def _freeze_price(self, row, m):
        anchor, price = order_price(row["request"], m)
        async with self.ledger._pool.acquire() as db:
            await db.execute(f"""UPDATE {self.table} SET anchor=$2,locked_price=$3,
                quote_at_ms=$4,quote_source=$5,state='LOCKED',reason=NULL,updated_at=now()
                WHERE id=$1 AND locked_price IS NULL""", row["id"], anchor, price,
                m["quote_at_ms"], m["quote_source"])
        return await self.get(row["id"])

    async def _freeze_quantity(self, row, m):
        quantity = order_quantity(row["request"], m, row["locked_price"])
        async with self.ledger._pool.acquire() as db, db.transaction():
            await db.execute(f"UPDATE {self.table} SET quantity=$2 WHERE id=$1 AND quantity IS NULL",
                             row["id"], quantity)
            await db.execute(f"""UPDATE {self.ledger.SCHEMA}.executor_intents SET requested_base=$2
                WHERE executor_id=$1""", row["id"], quantity)
        return await self.get(row["id"])

    async def _awaiting_round_buy_ack(self, row):
        round_id = row["request"].get("round_id")
        if row["side"] != "BUY" or not round_id:
            return False
        async with self.ledger._pool.acquire() as db:
            return await db.fetchval(f"""SELECT EXISTS (
                SELECT 1 FROM {self.table} s
                JOIN {self.ledger.SCHEMA}.managed_orders o USING (client_order_id)
                WHERE s.id<>$1 AND s.request->>'round_id'=$2 AND s.request->>'side'='BUY'
                  AND s.state IN ('SUBMITTING','UNKNOWN')
                  AND o.exchange_order_id IS NULL)""", row["id"], round_id)

    async def _process(self, row, m=None):
        key = row["id"]
        if row["state"] in TERMINAL:
            return
        if row["registered_id"]:
            await self._registered(row)
            return
        if getattr(self.state, "stocks_reconcile_only", False):
            return
        if row["cancel_requested"]:
            await self._finish(row, "CANCELED", "已撤销未送出的委托")
            return
        if time.time() * 1000 >= row["day_close_ms"]:
            await self._finish(row, "EXPIRED", "目标交易日已结束")
            return
        if await self._awaiting_round_buy_ack(row):
            await self._status(key, "LOCKED" if row["locked_price"] is not None else "WAITING_QUOTE",
                               "等待同轮原委托回执")
            return
        if m is None:
            m = await self.snapshot(row["symbol"], row["request"]["session"])
        day = m.get("trading_date")
        if (day and day > row["target_date"]) or (
                day == row["target_date"] and m.get("day_close_ms") and time.time() * 1000 >= m["day_close_ms"]):
            await self._finish(row, "EXPIRED", "目标交易日已结束")
            return
        if day != row["target_date"] or not m.get("eligible"):
            await self._status(key, "LOCKED" if row["locked_price"] is not None else "WAITING_QUOTE",
                               m.get("reason") or "等待目标交易日的有效盘口")
            return
        if m.get("tradability") not in {row["side"], "BOTH", "ALL", "BUY_SELL"}:
            await self._status(key, "LOCKED" if row["locked_price"] is not None else "WAITING_QUOTE",
                               "等待允许本笔买卖方向的盘口")
            return
        if row["locked_price"] is None:
            observed = m.get("quote_at_ms")
            if not observed or observed < max(row["confirmed_at_ms"], m.get("session_open_ms") or 0):
                await self._status(key, "WAITING_QUOTE", "等待确认后、合格时段内的第一笔有效盘口")
                return
            row = await self._freeze_price(row, m)
        if row["quantity"] is None:
            try:
                row = await self._freeze_quantity(row, m)
            except WaitingForFractionalSession as exc:
                await self._status(key, "LOCKED", str(exc))
                return
            except ValueError as exc:
                await self._finish(row, "REJECTED", str(exc))
                return
        price, quantity = row["locked_price"], row["quantity"]
        if (m.get("min_price") is None or m.get("max_price") is None
                or not Decimal(str(m["min_price"])) <= price <= Decimal(str(m["max_price"]))):
            await self._status(key, "LOCKED", "原限价目前超出实时允许价格区间或缺少价带")
            return
        try:
            await self._check(row["request"], price, quantity)
            await self._status(key, "SUBMITTING")
            await self.state.stocks_connector.place_session_limit(
                executor_id=key, client_order_id=row["client_order_id"], symbol=row["symbol"],
                side=row["side"], quantity=quantity, price=price, session=row["request"]["session"])
        except Exception as exc:
            refreshed = await self.get(key)
            if refreshed["registered_id"]:
                if isinstance(exc, SessionPreDispatchBlocked) and await self.ledger.restore_unsent_session_order(
                    key, row["client_order_id"], exc
                ):
                    return
                await self._status(key, "UNKNOWN", "发单状态待按原编号核对")
            else:
                await self._status(key, "LOCKED", str(exc) if isinstance(exc, (PermissionError, ValueError,
                                   LedgerConflict, LedgerLimitExceeded)) else "发单前检查暂不可用")
            return
        refreshed = await self.get(key)
        if refreshed["registered_id"]:
            await self._registered(refreshed)
        else:
            raise LedgerConflict("连接器未登记订单标识")

    async def final_guard(self, *, executor_id, client_order_id, symbol, side, quantity, price, session):
        self._authorized()
        row = await self.get(executor_id)
        if (row is None or row["state"] != "SUBMITTING" or row["registered_id"] or row["cancel_requested"]
                or row["client_order_id"] != client_order_id or row["locked_price"] != price
                or row["quantity"] != quantity or row["symbol"] != symbol or row["side"] != side
                or session != row["request"]["session"] or session not in {"24H", "RTH"}
                or time.time() * 1000 >= row["day_close_ms"]):
            raise PermissionError("订单、委托日期或预留参数已失效")
        intent = await self.ledger.executor_record(executor_id)
        if (not intent or intent["executor_type"] != "session_limit" or intent["status"] != "RESERVED"
                or intent["requested_base"] != quantity):
            raise PermissionError("委托预留缺失或已释放")
        if side == "BUY":
            reserved = intent["estimated_notional"] + intent["fee_reserve"]
            if reserved != Decimal(row["request"]["quote_budget"]):
                raise PermissionError("原始含费预算未完整冻结")
        elif intent["source_owner"] != (session_round_owner(row["request"]["round_id"])
                if row["request"].get("round_id") else row["request"]["source_owner"]):
            raise PermissionError("卖出股票的所有者已改变")
        await self._check(row["request"], price, quantity)
        return dict(trading_date=row["target_date"], confirmed_at_ms=row["confirmed_at_ms"],
                    quote_at_ms=row["quote_at_ms"])

    async def tick(self):
        if not getattr(self.state, "stocks_reconcile_only", False):
            self._authorized()
        async with self.lock:
            async with self.ledger._pool.acquire() as db:
                rows = await db.fetch(f"""SELECT id FROM {self.table} WHERE state<>ALL($1::text[])
                    ORDER BY confirmed_at_ms,id""", sorted(TERMINAL))
            for key in rows:
                try:
                    await self._process(await self.get(key["id"]))
                except Exception as exc:
                    log.warning("Session order %s awaits recovery (%s)", key["id"], type(exc).__name__)

    async def run(self, stop):
        while not stop.is_set():
            try:
                await self.tick()
            except Exception as exc:
                log.warning("Session orders unavailable (%s)", type(exc).__name__)
            try:
                await asyncio.wait_for(stop.wait(), timeout=1)
            except asyncio.TimeoutError:
                pass
