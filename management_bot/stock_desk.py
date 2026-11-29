"""Order confirmations shared by Telegram private messages and the Stock Mini App."""

import hashlib
import json
import re
import secrets
import sqlite3
import time
from contextlib import closing, nullcontext
from decimal import Decimal, InvalidOperation, ROUND_DOWN

from management_bot.clients import ServiceError


TAKE_PROFIT_ENABLE = "session_round_early_take_profit"
TAKE_PROFIT_CANCEL = "session_round_cancel_take_profit"
ACTIONS = {
    "session_order": "首报价限价单",
    "session_round": "单轮策略",
    "round_stop": "停止本轮新增买入",
    "round_resume": "恢复本轮观察",
    "round_close": "强制平仓",
    TAKE_PROFIT_ENABLE: "启用或恢复止盈挂单",
    TAKE_PROFIT_CANCEL: "撤销止盈余量",
    "session_cancel": "撤销 24 小时委托余量",
    "order": "单笔委托",
    "position": "创建策略仓位",
    "adopt": "纳管已有股票",
    "cancel_schedule": "撤销排队计划",
    "pause": "撤单并保留持仓",
    "reduce": "减仓",
    "close": "平仓",
}
STATES = {
    "PREVIEW_ONLY": "只读预检",
    "READY": "待确认",
    "QUEUED": "已排队",
    "ACCEPTED": "已受理",
    "PARTIAL": "部分成交",
    "FILLED": "已完成",
    "UNKNOWN": "待核对",
    "REJECTED": "已拒绝",
    "CANCELED": "已撤销",
    "EXPIRED": "已过期",
}
SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9.\-]{0,14}\Z")
IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
RULES = {"session_order", "session_round"}
ROUND_BUY_DISPATCH = {"ON_TRIGGER": "逐档触发", "PARALLEL_LIMITS": "全档限价预挂"}
ROUND_TAKE_PROFIT_TIMING = {"ON_TOUCH": "达到目标后挂单", "AFTER_BUYS": "买入结束后提前挂单"}
RULE_OPERATIONS = {
    "round_stop": ("session_round", "stop"), "round_resume": ("session_round", "resume"),
    "round_close": ("session_round", "close"),
    TAKE_PROFIT_ENABLE: ("session_round", "early-take-profit"),
    TAKE_PROFIT_CANCEL: ("session_round", "early-take-profit/cancel"),
    "session_cancel": ("session_order", "cancel"),
}
TRADE_PERMISSION_ERRORS = {
    "reconcile_only": "当前正在进行只读对账，实盘提交暂缓",
    "live_permission_disabled": "Runtime 实盘授权未开启或未通过核实",
    "external_activity": "有账户成交归属待核实，新增买入和普通卖出暂缓",
    "order_reconciliation": "成交待核对，暂缓新增买入和普通卖出",
    "wallet_unavailable": "资金钱包待核实，新增买入和普通卖出暂缓",
}


def number(value, name):
    try:
        n = Decimal(str(value))
    except (ValueError, InvalidOperation):
        raise ValueError(f"{name}必须是正数") from None
    if not n.is_finite() or n <= 0 or n.adjusted() > 20 or n.as_tuple().exponent < -18:
        raise ValueError(f"{name}必须是有效正数")
    return n


def rows(value):
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ("items", "rows", "orders", "trades", "data"):
            if isinstance(value.get(key), (list, dict)):
                return rows(value[key])
    return []


def trading_permission(settings, health, action, payload):
    if health.get("runtime_mode") != "LIVE":
        raise PermissionError("Runtime 模式不可交易")
    if health.get("reconcile_only"):
        raise PermissionError(TRADE_PERMISSION_ERRORS["reconcile_only"])
    if not settings.stocks_live_trading_enabled:
        raise PermissionError("Telegram 实盘提交权限关闭")
    if not (health.get("economic_requests_enabled") and health.get("live_authorized")):
        raise PermissionError(TRADE_PERMISSION_ERRORS["live_permission_disabled"])
    permission = None
    if action in {"position", "session_round", "round_resume", "adopt"}:
        permission = "new_buy"
    elif action in {"order", "session_order"}:
        if payload.get("side") == "BUY":
            permission = "new_buy"
        elif payload.get("wallet_sell") is True:
            permission = "ordinary_sell"
    if permission:
        gate = (health.get("trade_permissions") or {}).get(permission)
        if gate is None and health.get("new_risk_enabled") is not True:
            raise PermissionError("实盘成交对账或资金钱包状态待核实")
        if gate is not None and gate.get("allowed") is not True:
            raise PermissionError(TRADE_PERMISSION_ERRORS.get(gate.get("reason"), "实盘交易状态待核实"))


def receipt_state(action, value, fallback="ACCEPTED"):
    if not isinstance(value, dict) or not value:
        return "UNKNOWN"
    if action in RULES or action in RULE_OPERATIONS:
        status = str(value.get("state") or "").upper()
        if status in {"WAITING_ANCHOR", "WAITING_SESSION", "WAITING_QUOTE", "WAITING_BAND", "WAITING", "QUEUED", "LOCKED"}:
            return "QUEUED"
        if status in {"COMPLETED", "FILLED"}:
            return "FILLED"
        if status in {"PARTIAL", "PARTIALLY_FILLED"}:
            return "PARTIAL"
        if status in {"EXPIRED","REJECTED","CANCELED"}:
            return status
        return "ACCEPTED" if status in {"OPEN","ACCEPTED","BUYING","EXITING","PAUSED","CANCEL_PENDING"} else "UNKNOWN"
    context = value.get("schedule") or value.get("ledger") or value.get("executor") or value
    if not isinstance(context, dict):
        return fallback
    state = str(context.get("status", "")).upper()
    if action == "adopt" and state == "ACTIVE":
        return "FILLED"
    if state == "RECONCILING":
        return "UNKNOWN"
    if state in {"REJECTED", "FAILED"}:
        return "REJECTED"
    if state in {"CANCELED", "CANCELLED", "EXPIRED"}:
        return "EXPIRED" if state == "EXPIRED" else "CANCELED"
    if state in {"PARTIALLY_FILLED", "PARTIAL"}:
        return "PARTIAL"
    if action == "cancel_schedule":
        if state == "ACTIVE" or value.get("executor_active"):
            return "REJECTED"
        return "UNKNOWN"
    if (
        state in {"QUEUED", "WAITING_SESSION", "ACTIVATING", "WAITING_PREFLIGHT"}
        or value.get("disposition") == "QUEUED"
    ):
        return "QUEUED"
    orders = context.get("orders", [])
    statuses = {str(x.get("status", "")).upper() for x in orders if isinstance(x, dict)}
    if "PARTIALLY_FILLED" in statuses:
        return "PARTIAL"
    if (
        action == "position"
        and state
        in {
            "TAKE_PROFIT",
            "STOP_LOSS",
            "TIME_LIMIT",
            "TRAILING_STOP",
            "EARLY_STOP",
            "POSITION_HOLD",
            "COMPLETED",
        }
        and not statuses.intersection({"NEW", "OPEN", "PARTIALLY_FILLED"})
    ):
        return "FILLED"
    if state in {"FILLED", "ADOPTED"} or (action in {"order", "reduce"} and statuses == {"FILLED"}):
        return "FILLED"
    return fallback


def management_terms(preview):
    record = preview.get("ledger") or preview
    config = record.get("config") or preview.get("request_payload") or {}
    if isinstance(config, str):
        config = json.loads(config)
    barriers = config.get("triple_barrier_config") or {}
    trailing = barriers.get("trailing_stop") or {}
    return {
        "symbol": record.get("symbol") or config.get("symbol"),
        "side": record.get("side")
        or config.get("side")
        or ("BUY" if preview.get("request_type") == "position_executor" else None),
        "order_type": config.get("order_type")
        or config.get("entry_order_type")
        or config.get("execution_strategy")
        or barriers.get("open_order_type"),
        "amount": preview.get("requested_shares") or record.get("requested_base") or config.get("amount"),
        "price": preview.get("frozen_price") or config.get("price") or config.get("entry_price"),
        "stop_loss": config.get("stop_loss") or barriers.get("stop_loss"),
        "take_profit": config.get("take_profit") or barriers.get("take_profit"),
        "time_limit": config.get("time_limit") or barriers.get("time_limit"),
        "trailing_activation": config.get("trailing_activation") or trailing.get("activation_price"),
        "trailing_delta": config.get("trailing_delta") or trailing.get("trailing_delta"),
    }


def receipt_fills(result):
    record = result.get("ledger") or result.get("executor") or {}
    if not isinstance(record, dict):
        return []
    return [
        {
            "side": order.get("side"),
            "quantity": order.get("cumulative_base"),
            "notional": order.get("cumulative_quote"),
            "fees": order.get("cumulative_fee"),
            "status": order.get("status"),
            "order_id": order.get("exchange_order_id") or order.get("client_order_id"),
        }
        for order in record.get("orders") or []
        if isinstance(order, dict) and order.get("cumulative_base") is not None
    ]


def management_outcome(intent, result):
    """Only attribute a change to a request when the target supplies matching evidence."""
    old = intent["state"]
    previous = intent["preview"].get("ledger") or {}
    current = result.get("ledger") or {}
    if current.get("executor_id") != intent["payload"]["target"]:
        return old
    if intent["action"] == "close":
        if current.get("status") == "EARLY_STOP" and previous.get("status") != "EARLY_STOP":
            return "FILLED"
        if current.get("status") == "CLOSING" and current.get("release_requested") == "EARLY_STOP":
            return "ACCEPTED"
        return old
    if current.get("status") == "POSITION_HOLD" and previous.get("status") != "POSITION_HOLD":
        return "CANCELED"
    initial = {
        o.get("client_order_id")
        for o in previous.get("orders") or []
        if o.get("side") == "BUY"
        and o.get("status") in {"NEW", "OPEN", "ACCEPTED", "PARTIALLY_FILLED"}
        and o.get("client_order_id")
    }
    canceled = {
        o.get("client_order_id")
        for o in current.get("orders") or []
        if o.get("status") in {"CANCELED", "CANCELLED"}
    }
    return "CANCELED" if initial and initial <= canceled else old


class StockDesk:
    def __init__(self, path, *, notify_private_chat=False):
        self.path = path
        self.notify_private_chat = notify_private_chat
        with closing(self.connect()) as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS stock_intents (
                    id TEXT PRIMARY KEY, owner INTEGER NOT NULL, mode TEXT NOT NULL,
                    action TEXT NOT NULL, payload TEXT NOT NULL, preview TEXT NOT NULL,
                    state TEXT NOT NULL, result TEXT NOT NULL DEFAULT '{}',
                    expires REAL NOT NULL, created REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS stock_intent_owner ON stock_intents(owner, created);
            """
            )

    def connect(self):
        db = sqlite3.connect(self.path, isolation_level=None, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def get(self, owner, key):
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM stock_intents WHERE id=? AND owner=?", (key, owner)).fetchone()
        if not row:
            raise ValueError("交易意向不存在或已过期")
        return self._intent_view(row)

    @staticmethod
    def _intent_view(row):
        data = dict(row)
        for field in ("payload", "preview", "result"):
            data[field] = json.loads(data[field])
        data["fills"] = receipt_fills(data["result"])
        if data["state"] == "READY" and time.time() >= data["expires"]:
            data["state"] = "EXPIRED"
        data["can_confirm"] = data["state"] == "READY" and data["mode"] == "LIVE"
        return data

    def order_feed_receipts(self, owner, *, view):
        states = ["READY", "UNKNOWN", "QUEUED", "ACCEPTED", "PARTIAL"]
        if view == "all":
            states.extend(("CANCELED", "EXPIRED", "REJECTED"))
        placeholders = ",".join("?" for _ in states)
        with closing(self.connect()) as db:
            results = db.execute(
                f"""SELECT * FROM stock_intents WHERE owner=? AND mode='LIVE'
                    AND state IN ({placeholders}) AND (state<>'READY' OR expires>?)
                    ORDER BY created DESC,id DESC LIMIT 50""",
                (owner, *states, time.time()),
            ).fetchall()
        return [self._intent_view(row) for row in results]

    def recent(self, owner):
        with closing(self.connect()) as db:
            ids = db.execute(
                "SELECT id FROM stock_intents WHERE owner=? AND mode IN ('LIVE','SHADOW') ORDER BY created DESC LIMIT 50",
                (owner,),
            ).fetchall()
        return [self.get(owner, row["id"]) for row in ids]

    def discard(self, owner, key):
        with closing(self.connect()) as db:
            db.execute(
                "UPDATE stock_intents SET state='CANCELED' WHERE owner=? AND id=? AND state='READY' AND mode='LIVE'",
                (owner, key),
            )
        return self.get(owner, key)

    def prepare(self, client, owner, action, payload, *, key=None, mode=None, preview=None, presentation=None):
        if action not in ACTIONS:
            raise ValueError("不支持此操作")
        runtime_mode = client.health().get("runtime_mode")
        if runtime_mode not in {"LIVE", "SHADOW"} or mode is not None and mode != runtime_mode:
            raise ValueError("Runtime 模式变化，请重新预检")
        if runtime_mode == "SHADOW" and action not in {"order", "position", "adopt"} | RULES:
            raise ValueError("SHADOW 只允许新委托或纳管预检")
        key = key or secrets.token_urlsafe(12)
        payload = dict(payload)
        if action in RULES:
            payload["id"] = key
            preview = client.session_rule(action, "preview", payload)
            if preview.get("allowed") is not True or preview.get("runtime_mode",runtime_mode) != runtime_mode:
                raise ValueError(str(preview.get("reason") or "24 小时预检未通过"))
        elif action in RULE_OPERATIONS:
            target = str(payload.get("target",""))
            if not IDENTIFIER.fullmatch(target):
                raise ValueError("意向编号无效")
            base, _ = RULE_OPERATIONS[action]
            original = self.get(owner, target)
            if original["action"] != base or original["mode"] != runtime_mode:
                raise ValueError("原意向或交易模式不匹配")
            if action in {TAKE_PROFIT_ENABLE, TAKE_PROFIT_CANCEL} and runtime_mode != "LIVE":
                raise ValueError("止盈挂单管理仅适用于 LIVE")
            if action == TAKE_PROFIT_ENABLE:
                preview = client.session_rule(base, "early-take-profit/preview", target)
                if preview.get("allowed") is not True:
                    raise ValueError(preview.get("reason") or "止盈挂单预检未通过")
                evidence = preview.get("evidence")
                if (not isinstance(evidence, str) or not evidence or preview.get("id", target) != target
                        or preview.get("runtime_mode", runtime_mode) != runtime_mode):
                    raise ValueError("该轮止盈授权证据待核对")
                payload["evidence"] = evidence
            else:
                preview = client.session_rule(base, "get", target)
                if preview.get("id") != target:
                    raise ValueError("原意向待核对")
            if action == TAKE_PROFIT_CANCEL:
                projection = preview.get("projection") or {}
                order = projection.get("take_profit_order") or {}
                child_id = order.get("id")
                if (preview.get("force_close") or projection.get("take_profit_paused")
                        or order.get("state") not in {"OPEN", "PARTIALLY_FILLED"}
                        or not isinstance(child_id, str) or not IDENTIFIER.fullmatch(child_id)):
                    raise ValueError("尚无可撤销的止盈委托，请先核对原单")
                payload["child_id"] = child_id
            if action == "round_close" and (preview.get("force_close") or preview.get("state") == "COMPLETED"):
                raise ValueError("本轮已在平仓或已结束，请查询原编号")
        elif action in {"order", "position", "adopt"}:
            payload.setdefault("id", "stock-" + key)
            if preview is None:
                method = {"order": "preview_order", "position": "preview_position", "adopt": "preview_adopt"}[
                    action
                ]
                preview = getattr(client, method)(payload)
            if (
                str(preview.get("execution_scope") or preview.get("runtime_mode") or runtime_mode).upper()
                != runtime_mode
            ):
                raise ValueError("预检模式与当前模式不同")
            accepted = (
                preview.get("status") == "PREVIEW" if action == "adopt" else preview.get("allowed") is True
            )
            if not accepted:
                violation = preview.get("violation") or {}
                raise ValueError(
                    str(violation.get("message") or preview.get("reason") or "Runtime 预检未通过")
                )
        else:
            target = str(payload.get("target", ""))
            if not IDENTIFIER.fullmatch(target):
                raise ValueError("订单或仓位编号无效")
            if action == "cancel_schedule":
                preview = client.scheduled_detail(target)
                if str(preview.get("status")) not in {
                    "QUEUED",
                    "WAITING_SESSION",
                    "WAITING_PREFLIGHT",
                    "ACTIVATING",
                }:
                    raise ValueError("计划已不在可撤销状态")
            else:
                preview = client.executor(target)
                record = preview.get("ledger") or {}
                if action in {"reduce", "close"}:
                    if record.get("executor_type") != "position_executor":
                        raise ValueError("减仓或平仓需要本系统管理的仓位")
                    lots = client.positions().get("items")
                    if not isinstance(lots, list):
                        raise ValueError("未取得该批次可卖股数，请刷新后重试")
                    batch = [lot for lot in lots if lot.get("owner_id") == target]
                    available = sum(Decimal(str(lot["available_base"])) for lot in batch)
                    preview = dict(
                        preview,
                        managed_available=str(available),
                        managed_total=str(sum(Decimal(str(lot["total_base"])) for lot in batch)),
                    )
                    if action == "reduce" and number(payload.get("amount"), "股数") > available:
                        raise ValueError(f"减仓股数超过该批次可用的 {available} 股")
            if not preview:
                raise ValueError("Runtime 无此订单或仓位")
            if action == "reduce":
                payload["amount"] = str(number(payload.get("amount"), "减仓股数"))
        preview = dict(preview)
        if presentation is not None:
            preview["desk"] = presentation
        if action not in {"order", "position", "adopt"} | RULES | RULE_OPERATIONS.keys():
            preview["target_terms"] = management_terms(preview)
        symbol = payload.get("symbol") or preview.get("target_terms", {}).get("symbol")
        if symbol and action not in RULES and action not in RULE_OPERATIONS:
            for field, method in (("quote", "quote"), ("market", "market_status")):
                try:
                    snapshot = getattr(client, method)(symbol)
                except ServiceError:
                    snapshot = None
                preview[field] = snapshot if isinstance(snapshot, dict) else {}
        now = time.time()
        with closing(self.connect()) as db:
            inserted = db.execute(
                "INSERT INTO stock_intents(id,owner,mode,action,payload,preview,state,expires,created)"
                " VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING",
                (
                    key,
                    owner,
                    runtime_mode,
                    action,
                    json.dumps(payload),
                    json.dumps(preview),
                    "PREVIEW_ONLY" if runtime_mode == "SHADOW" else "READY",
                    now + 300,
                    now,
                ),
            ).rowcount
        intent = self.get(owner, key)
        if not inserted and (intent["mode"],intent["action"],intent["payload"]) != (runtime_mode,action,payload):
            raise ValueError("该编号已绑定其他参数，请重新预检")
        return intent

    def confirm(self, client, settings, owner, key):
        intent = self.get(owner, key)
        if intent["mode"] == "SHADOW":
            raise PermissionError("SHADOW 只读预检不可确认；实盘需重新预检")
        if intent["mode"] != "LIVE":
            raise PermissionError("该历史交易模式不可确认")
        if intent["state"] == "EXPIRED":
            raise ValueError("预检已过期，请重新预检")
        if intent["state"] != "READY":
            return self.reconcile(client, owner, key)
        health = client.health()
        if health.get("runtime_mode") != intent["mode"]:
            raise PermissionError("交易模式已变化，请重新预检")
        action, p = intent["action"], intent["payload"]
        trading_permission(settings, health, action, p)
        with closing(self.connect()) as db:
            claimed = db.execute(
                "UPDATE stock_intents SET state='UNKNOWN' WHERE id=? AND owner=? AND state='READY' AND expires>?",
                (key, owner, time.time()),
            ).rowcount
        if not claimed:
            return self.get(owner, key)
        target = p.get("target")
        try:
            scope = getattr(client, "expect_mode", None)
            with scope(intent["mode"]) if scope else nullcontext():
                if action in RULES:
                    result = client.session_rule(action, "confirm", p)
                elif action in RULE_OPERATIONS:
                    base, command = RULE_OPERATIONS[action]
                    control = ({"evidence": p["evidence"]} if action == TAKE_PROFIT_ENABLE else
                               {"child_id": p["child_id"]} if action == TAKE_PROFIT_CANCEL else {})
                    result = client.session_rule(base, command, target, operation_id=key, **control)
                elif action in {"order", "position", "adopt"}:
                    method = {"order": "create_order", "position": "create_position", "adopt": "adopt"}[
                        action
                    ]
                    result = getattr(client, method)(p)
                elif action == "reduce":
                    result = client.reduce(target, p["amount"], key)
                else:
                    result = getattr(
                        client,
                        {"pause": "pause", "close": "close", "cancel_schedule": "cancel_scheduled"}[action],
                    )(target)
            state = receipt_state(action, result)
            if action in RULES | RULE_OPERATIONS.keys() and (
                    not isinstance(result,dict) or result.get("id") != (target or key)):
                state, result = "UNKNOWN", {"reason":"等待核实原编号回执"}
            elif action in RULE_OPERATIONS:
                state = rule_operation_status(action, result, key, p)
            if not isinstance(result, dict):
                result = {"reason": "Runtime 回执格式待核对"}
        except Exception as exc:
            # A lost response may follow a committed transaction. Keep its original id.
            state = (
                "REJECTED"
                if isinstance(exc, ServiceError) and exc.status_code in {400, 401, 403, 404, 422}
                else "UNKNOWN"
            )
            result = (
                {"reason": str(exc)[:350]}
                if isinstance(exc, (ServiceError, ValueError, PermissionError))
                else {"reason": "提交回执未确认"}
            )
            if action == "cancel_schedule":
                try:
                    schedule = client.scheduled_detail(target)
                    result = {"schedule": schedule, **result}
                    state = receipt_state(action, result, "UNKNOWN")
                except ServiceError:
                    pass
        self._save(owner, key, state, result)
        return self.get(owner, key)

    def _save(self, owner, key, state, result):
        with closing(self.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT action,result FROM stock_intents WHERE owner=? AND id=?", (owner,key)).fetchone()
            if prior and prior["action"] in RULES | RULE_OPERATIONS.keys():
                old = json.loads(prior["result"])
                version_field = "revision" if "revision" in old else "updated_at"
                old_version, new_version = old.get(version_field), result.get(version_field)
                if old_version is not None and (new_version is None or new_version < old_version):
                    return
            changed = db.execute(
                "UPDATE stock_intents SET state=?, result=? WHERE owner=? AND id=? "
                "AND state NOT IN ('FILLED','CANCELED','EXPIRED','REJECTED') "
                "AND (action IN ('session_order','session_round','round_stop','round_resume','round_close','session_cancel',"
                "'session_round_early_take_profit','session_round_cancel_take_profit') OR "
                "(NOT (state='PARTIAL' AND ? IN ('UNKNOWN','QUEUED','ACCEPTED')) "
                "AND NOT (state='ACCEPTED' AND ? IN ('UNKNOWN','QUEUED'))))",
                (state, json.dumps(result), owner, key, state, state),
            ).rowcount
            schedule = result.get("schedule") or {}
            schedule_id = result.get("schedule_id") or schedule.get("schedule_id")
            if changed and self.notify_private_chat and state == "QUEUED" and schedule_id:
                now = time.time()
                db.execute(
                    "INSERT INTO stock_schedule_subscriptions(schedule_id,user_id,chat_id,last_status,"
                    "last_version,created_at,updated_at) VALUES(?,?,?,?,?,?,?) ON CONFLICT(schedule_id) DO NOTHING",
                    (
                        schedule_id,
                        owner,
                        owner,
                        schedule.get("status") or "QUEUED",
                        schedule.get("version") or 1,
                        now,
                        now,
                    ),
                )
            db.commit()

    def reconcile(self, client, owner, key):
        intent = self.get(owner, key)
        action, p, old = intent["action"], intent["payload"], intent["state"]
        if intent["mode"] != "LIVE" or old in {"PREVIEW_ONLY", "READY", "EXPIRED", "REJECTED", "FILLED", "CANCELED"}:
            return intent
        if client.health().get("runtime_mode") != intent["mode"]:
            return intent
        try:
            if action in RULES or action in RULE_OPERATIONS:
                base, identifier = (action, p["id"]) if action in RULES else (RULE_OPERATIONS[action][0], p["target"])
                result = client.session_rule(base, "get", identifier)
                if result.get("id") != identifier:
                    return intent
            elif action == "adopt":
                result = client.adoption(p["id"])
                if result.get("executor_id") not in (None, p["id"]):
                    return intent
            elif action == "cancel_schedule":
                result = client.scheduled_detail(p["target"])
                if result.get("schedule_id") not in (None, p["target"]):
                    return intent
            elif action in {"pause", "close"}:
                result = client.executor(p["target"])
                self._save(owner, key, management_outcome(intent, result), result)
                return self.get(owner, key)
            else:
                executor_id = "reduce-" + key if action == "reduce" else p["id"]
                scheduled = intent["result"].get("schedule_id")
                if not scheduled and p.get("activation_policy") == "QUEUE_IF_CLOSED":
                    scheduled = "sch-" + hashlib.sha256(executor_id.encode()).hexdigest()[:24]
                result = None
                if scheduled:
                    try:
                        schedule = client.scheduled_detail(scheduled)
                        if schedule.get("schedule_id") not in (None, scheduled) or schedule.get(
                            "executor_id"
                        ) not in (None, executor_id):
                            return intent
                        if schedule.get("status") != "ACTIVE":
                            result = {"schedule": schedule, "schedule_id": scheduled}
                    except ServiceError as exc:
                        if exc.status_code != 404:
                            raise
                if result is None:
                    result = client.executor(executor_id)
                    record = result.get("ledger") or result.get("runtime") or {}
                    if (record.get("executor_id") or record.get("id") or executor_id) != executor_id:
                        return intent
                if not any(result.get(k) for k in ("schedule", "executor", "ledger", "runtime")):
                    return intent
            state = receipt_state(
                action, result, old if action in {"pause", "close", "cancel_schedule"} else "ACCEPTED"
            )
            if action in RULE_OPERATIONS:
                state = rule_operation_status(action, result, key, p)
        except (ServiceError, ValueError):
            return intent
        self._save(owner, key, state, result)
        return self.get(owner, key)


def rule_operation_status(action, result, key, payload):
    if action == "session_cancel":
        if result.get("state") in {"EXPIRED","FILLED"}:
            return "REJECTED"
        if result.get("state") == "CANCELED":
            return "CANCELED"
        return "ACCEPTED" if result.get("cancel_requested") else "UNKNOWN"
    if action == "round_close":
        if result.get("operations", {}).get(key) != "close":
            return "UNKNOWN"
        state = receipt_state(action, result)
        if state == "ACCEPTED":
            forced = [c for c in result.get("children", []) if c.get("force_close")]
            if forced and forced[-1].get("state") == "PARTIALLY_FILLED":
                return "PARTIAL"
        return state
    if action == TAKE_PROFIT_CANCEL:
        if result.get("operations", {}).get(key) != RULE_OPERATIONS[action][1]:
            return "UNKNOWN"
        child = next((c for c in result.get("children", []) if c.get("id") == payload["child_id"]), None)
        state = child.get("state") if child else None
        if state in {"CANCELED", "FILLED", "EXPIRED"}:
            return state
        return "UNKNOWN" if result.get("state") == "RECONCILING" else "ACCEPTED"
    return "FILLED" if result.get("operations",{}).get(key) == RULE_OPERATIONS[action][1] else "UNKNOWN"


def order_input(client, action, form):
    """Build the exact Runtime request from a Mini App or chat order form."""
    if action in RULES:
        symbol = str(form.get("symbol","")).strip().upper()
        if not SYMBOL.fullmatch(symbol):
            raise ValueError("股票代码无效")
        session = form.get("session", "24H")
        if session not in {"RTH", "24H"}:
            raise ValueError("交易时段无效")
        p = {"symbol": symbol, "session": session}
        if action == "session_round":
            for field in ("first_drop","first_amount","spacing","adds","add_amount","take_value"):
                p[field] = int(str(form[field]))
            p["take_mode"] = form["take_mode"]
            timing = form.get("take_profit_timing", "AFTER_BUYS")
            if not isinstance(timing, str) or timing not in ROUND_TAKE_PROFIT_TIMING:
                raise ValueError("止盈挂单时机无效")
            p["take_profit_timing"] = timing
            if "buy_dispatch" in form:
                dispatch = form["buy_dispatch"]
                if not isinstance(dispatch, str) or dispatch not in ROUND_BUY_DISPATCH:
                    raise ValueError("单轮策略买入方式无效")
                p["buy_dispatch"] = dispatch
        else:
            side = form.get("side")
            offset = int(str(form["offset_pct"]))
            if side not in {"BUY","SELL"} or offset not in {-5,-3,-2,-1,0,1,2,3,5}:
                raise ValueError("无效的方向或偏移档位")
            p.update(side=side, offset_pct=offset)
            p["quote_budget" if side=="BUY" else "shares"] = str(number(form.get("amount"),"含费预算或股数"))
        return p
    if action not in {"order", "adopt", "position"}:
        return {k: form[k] for k in ("target", "amount") if k in form}
    symbol = str(form.get("symbol", "")).upper().strip()
    if not SYMBOL.fullmatch(symbol):
        raise ValueError("股票代码无效")
    p = {"symbol": symbol}
    order_type = form.get("order_type", "LIMIT")
    if action != "adopt":
        if order_type not in {"LIMIT", "MARKET"}:
            raise ValueError("订单类型无效")
        p["activation_policy"] = "QUEUE_IF_CLOSED"
        if action == "order":
            if form.get("side") not in {"BUY", "SELL"}:
                raise ValueError("买卖方向无效")
            p.update(side=form["side"], order_type=order_type)
        else:
            p["entry_order_type"] = order_type
        if order_type == "LIMIT":
            p["price" if action == "order" else "entry_price"] = str(number(form.get("price"), "限价"))
    value = number(form.get("amount"), "金额或股数")
    if form.get("basis") == "USDC" and action != "adopt":
        if order_type == "LIMIT":
            price = number(form.get("price"), "限价")
        else:
            quote = client.quote(symbol)
            ask = p.get("side", "BUY") == "BUY"
            price = number(quote.get("askPrice" if ask else "bidPrice"), "当前报价")
            if ask:
                p["quote_budget"] = str(value)
        value = (value / price).quantize(Decimal("0.000001"), rounding=ROUND_DOWN)
    elif action != "adopt" and order_type == "MARKET" and p.get("side", "BUY") == "BUY":
        quote = client.quote(symbol)
        p["quote_budget"] = str(value * number(quote.get("askPrice", quote.get("ask")), "当前卖一"))
    p["amount"] = str(number(value, "股数"))
    if action == "adopt":
        p["cost_basis"] = str(number(form.get("cost_basis"), "每股成本"))
    if action in {"position", "adopt"}:
        for field in ("stop_loss", "take_profit", "trailing_activation", "trailing_delta"):
            if form.get(field) not in (None, ""):
                n = number(form[field], "退出百分比")
                if n >= 100:
                    raise ValueError("退出百分比应小于 100")
                p[field] = str(n / 100)
        if "stop_loss" not in p or ("trailing_activation" in p) != ("trailing_delta" in p):
            raise ValueError("请输入止损，并完整填写选择的追踪条件")
        p["time_limit"] = int(number(form.get("days"), "持仓天数") * 86400)
    return p


def preset_order(client, form):
    """Resolve a displayed preset against fresh Runtime evidence before creating the intent."""
    symbol = str(form.get("symbol", "")).strip().upper()
    if not SYMBOL.fullmatch(symbol):
        raise ValueError("股票代码无效")
    session = form.get("session")
    kind = form.get("kind")
    side = form.get("side")
    offset = int(str(form.get("offset", 0)))
    requested = str(form.get("preset", ""))
    view = client.desk_read("ticket", symbol=symbol, session=session, kind=kind, side=side, offset=offset)
    option = next((item for item in view["options"] if item["key"] == requested), None)
    if not option or not option.get("enabled"):
        raise ValueError(option.get("reason") if option else "预设已不可用，请刷新")
    amount = str(number(option["amount"], "含费预算或股数"))
    wallet_sell = side == "SELL" and view.get("wallet_sell") is True
    if kind == "LIMIT":
        payload = order_input(client, "session_order", dict(
            symbol=symbol, session=session, side=side, offset_pct=offset, amount=amount,
        ))
        if wallet_sell:
            payload["wallet_sell"] = True
        return "session_order", payload, view, option
    payload = {"symbol": symbol, "side": side, "order_type": "MARKET", "activation_policy": "QUEUE_IF_CLOSED"}
    if side == "BUY":
        payload.update(
            amount=str(option.get("shares") or 1),
            quote_budget=str(number(option["market_principal"], "市价本金")), market_total_budget=amount,
        )
    else:
        payload["amount"] = amount
        if wallet_sell:
            payload["wallet_sell"] = True
    return "order", payload, view, option
