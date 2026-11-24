"""One explicitly authorized migration of a verified live round while dispatch is stopped."""

from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
import re

from stocks_runtime.executor_config import session_round_owner
from stocks_runtime.ledger import LedgerConflict


EVENT = "SESSION_ROUND_BUY_DISPATCH_MIGRATED"
TARGET = "PARALLEL_LIMITS"


@dataclass(frozen=True)
class VerifiedRoundBuy:
    child_id: str
    client_order_id: str
    exchange_order_id: str
    filled_base: Decimal
    filled_quote: Decimal
    fee: Decimal


@dataclass(frozen=True)
class RoundDispatchEvidence:
    operation_id: str
    round_id: str
    symbol: str
    terms_sha256: str
    anchor: Decimal
    buys: tuple[VerifiedRoundBuy, ...]
    wallet_available: Decimal
    wallet_total: Decimal
    wallet_observed_ms: int


def round_terms_sha256(raw_terms):
    """Fingerprint the original SQL terms, without filling API defaults or applying an override."""
    return hashlib.sha256(json.dumps(raw_terms, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _json(value):
    return json.loads(value) if isinstance(value, str) else value


def _amount(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise LedgerConflict("成交与账户快照金额无效") from exc
    if not number.is_finite() or number < 0:
        raise LedgerConflict("成交与账户快照金额无效")
    return number


def _audit_payload(evidence):
    snapshot = asdict(evidence)
    return {**snapshot, "before": "ON_TRIGGER", "after": TARGET}


def _encode(value):
    if isinstance(value, Decimal):
        return format(value.normalize(), "f")
    raise TypeError(f"Unsupported migration evidence: {type(value).__name__}")


def _verify_progress(terms, progress, completed, evidence):
    from stocks_runtime.session_orders import common_increment
    from stocks_runtime.session_rounds import indicative_levels

    if (completed or terms.get("id") != evidence.round_id or terms.get("symbol") != evidence.symbol
            or round_terms_sha256(terms) != evidence.terms_sha256
            or terms.get("buy_dispatch", "ON_TRIGGER") != "ON_TRIGGER"
            or _amount(progress.get("anchor")) != evidence.anchor
            or progress.get("state") not in {"WAITING", "BUYING"}
            or any(progress.get(key) for key in ("stop_buys", "buy_paused", "exiting", "force_close"))):
        raise LedgerConflict("原策略参数、基准或运行状态已改变")
    tick = _amount(progress.get("projection_rules", {}).get("tick_size"))
    if tick <= 0:
        raise LedgerConflict("原策略报价步长无法核实")
    planned = indicative_levels(terms, evidence.anchor, common_increment(tick, Decimal(".01")))
    levels = progress.get("levels", [])
    if len(levels) != len(planned) or any(
        (_amount(a.get("price")), _amount(a.get("budget"))) != (_amount(b["price"]), _amount(b["budget"]))
        for a, b in zip(levels, planned)
    ):
        raise LedgerConflict("原策略锁定的价格或预算档位已改变")
    children = progress.get("children", [])
    if (len(children) != len(evidence.buys) or len(children) >= len(levels)
            or any(type(child.get("level")) is not int or child["level"] != i for i, child in enumerate(children))):
        raise LedgerConflict("策略子单数量与签收凭证不符")
    for child, buy in zip(children, evidence.buys):
        level = levels[child["level"]]
        if (child.get("id") != buy.child_id or child.get("side") != "BUY" or child.get("state") != "FILLED"
                or child.get("exchange_order_id") != buy.exchange_order_id
                or _amount(child.get("price")) != _amount(level["price"])
                or _amount(child.get("size")) != _amount(level["budget"])
                or _amount(child.get("cumulative_base")) != buy.filled_base
                or _amount(child.get("cumulative_quote")) != buy.filled_quote
                or _amount(child.get("cumulative_fee")) != buy.fee):
            raise LedgerConflict("原策略进度与签收成交凭证不符")
    quantity = sum((buy.filled_base for buy in evidence.buys), Decimal(0))
    gross = sum((buy.filled_quote for buy in evidence.buys), Decimal(0))
    fees = sum((buy.fee for buy in evidence.buys), Decimal(0))
    if (_amount(progress.get("qty")) != quantity or _amount(progress.get("buy_cost")) != gross + fees
            or _amount(progress.get("sale_net")) != 0):
        raise LedgerConflict("原策略成交汇总与签收凭证不符")
    return children, (quantity, gross, fees)


async def _verify_orders(db, terms, children, evidence):
    rows = await db.fetch("""
        SELECT s.id,s.request,s.state,s.client_order_id,s.locked_price,s.quantity,
               i.config,i.status AS intent_status,i.executor_type,i.symbol,i.side,i.requested_base,
               o.executor_id,o.client_order_id AS managed_client_id,o.symbol AS order_symbol,o.side AS order_side,o.order_type,
               o.exchange_order_id,o.status AS order_status,o.verified_terminal_base,
               o.requested_base AS order_quantity,o.cumulative_base,o.cumulative_quote,o.cumulative_fee
        FROM binance_stocks.executor_intents i
        LEFT JOIN binance_stocks.session_orders s ON s.id=i.executor_id
        LEFT JOIN binance_stocks.managed_orders o ON o.executor_id=i.executor_id
        WHERE s.request->>'round_id'=$1 OR i.config->>'round_id'=$1
        FOR UPDATE OF i
    """, evidence.round_id)
    by_id = {row["id"]: row for row in rows}
    if set(by_id) != {buy.child_id for buy in evidence.buys} or len(rows) != len(by_id):
        raise LedgerConflict("策略另有未核实子单")
    for child, buy in zip(children, evidence.buys):
        row = by_id[buy.child_id]
        request = _json(row["request"])
        if (request != _json(row["config"]) or request.get("round_id") != evidence.round_id
                or request.get("id") != buy.child_id or request.get("symbol") != evidence.symbol
                or request.get("side") != "BUY" or request.get("session") != terms.get("session")
                or _amount(request.get("quote_budget")) != _amount(child.get("size"))
                or row["executor_type"] != "session_limit" or row["symbol"] != evidence.symbol
                or row["order_symbol"] != evidence.symbol or row["side"] != "BUY" or row["order_side"] != "BUY"
                or row["order_type"] != "LIMIT" or row["executor_id"] != buy.child_id
                or row["state"] != "FILLED" or row["intent_status"] != "FILLED" or row["order_status"] != "FILLED"
                or row["client_order_id"] != buy.client_order_id or row["managed_client_id"] != buy.client_order_id
                or row["exchange_order_id"] != buy.exchange_order_id
                or row["locked_price"] != _amount(child.get("price"))
                or row["locked_price"] != _amount(request.get("strategy_price"))
                or row["quantity"] != row["requested_base"] or row["quantity"] != row["order_quantity"]
                or (row["verified_terminal_base"] or row["quantity"]) != buy.filled_base
                or row["cumulative_base"] != buy.filled_base or row["cumulative_quote"] != buy.filled_quote
                or row["cumulative_fee"] != buy.fee):
            raise LedgerConflict("策略原委托、交易所回执及成交金额不匹配")


async def migrate_round_buy_dispatch(db, evidence: RoundDispatchEvidence, *, tx_lock_id: int) -> bool:
    """Persist a parallel-buy override and its audit record on the existing verified round."""
    if (not isinstance(evidence.operation_id, str) or not evidence.operation_id.strip()
            or len(evidence.operation_id) > 128 or not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", evidence.round_id)
            or not re.fullmatch(r"[A-Z][A-Z0-9.]{0,14}", evidence.symbol)
            or not re.fullmatch(r"[0-9a-f]{64}", evidence.terms_sha256) or not evidence.buys
            or len({buy.child_id for buy in evidence.buys}) != len(evidence.buys)
            or _amount(evidence.anchor) <= 0 or _amount(evidence.wallet_available) > _amount(evidence.wallet_total)
            or type(evidence.wallet_observed_ms) is not int):
        raise LedgerConflict("迁移授权或账户证据无效")
    for buy in evidence.buys:
        if (not all((buy.child_id, buy.client_order_id, buy.exchange_order_id))
                or _amount(buy.filled_base) <= 0 or _amount(buy.filled_quote) <= 0):
            raise LedgerConflict("签收成交凭证无效")
        _amount(buy.fee)
    payload = json.dumps(_audit_payload(evidence), sort_keys=True, default=_encode)
    async with db.transaction():
        await db.execute("SELECT pg_advisory_xact_lock($1)", tx_lock_id)
        row = await db.fetchrow("""
            SELECT terms,progress,completed,buy_dispatch_override FROM binance_stocks.session_rounds
            WHERE id=$1 FOR UPDATE
        """, evidence.round_id)
        if row is None:
            raise LedgerConflict("未找到待迁移的原策略")
        audit = await db.fetchrow("""
            SELECT event_type,severity,payload=$2::jsonb AS identical FROM binance_stocks.audit_events
            WHERE event_id=$1
        """, evidence.operation_id, payload)
        if audit is not None:
            if (audit["event_type"] == EVENT and audit["severity"] == "INFO" and audit["identical"]
                    and row["buy_dispatch_override"] == TARGET
                    and round_terms_sha256(_json(row["terms"])) == evidence.terms_sha256):
                return False
            raise LedgerConflict("迁移编号已用于不同操作")
        if row["buy_dispatch_override"] is not None:
            raise LedgerConflict("原策略已存在调度覆盖，需核对迁移记录")
        state = await db.fetchrow("""
            SELECT live_authorized,external_activity_latched FROM binance_stocks.runtime_state
            WHERE singleton FOR UPDATE
        """)
        if state is None or state["live_authorized"] is not False or state["external_activity_latched"]:
            raise LedgerConflict("需要在实盘派单暂停且成交归属已核实后迁移")
        now = await db.fetchval("SELECT floor(extract(epoch FROM clock_timestamp())*1000)::bigint")
        if not 0 <= now - evidence.wallet_observed_ms <= 30000:
            raise LedgerConflict("签名资金钱包快照已失效")
        terms, progress = _json(row["terms"]), _json(row["progress"])
        children, (quantity, gross, fees) = _verify_progress(terms, progress, row["completed"], evidence)
        await _verify_orders(db, terms, children, evidence)
        lot = await db.fetchrow("""
            SELECT total_base,available_base,cost_quote,fees_quote,realized_pnl_quote
            FROM binance_stocks.inventory_lots WHERE owner_id=$1 AND symbol=$2 FOR UPDATE
        """, session_round_owner(evidence.round_id), evidence.symbol)
        if (lot is None or lot["total_base"] != quantity or lot["available_base"] != quantity
                or lot["cost_quote"] != gross or lot["fees_quote"] != fees or lot["realized_pnl_quote"] != 0
                or evidence.wallet_available < quantity):
            raise LedgerConflict("策略专属库存、费用和签名钱包余额不匹配")
        await db.execute("UPDATE binance_stocks.session_rounds SET buy_dispatch_override=$2 WHERE id=$1",
                         evidence.round_id, TARGET)
        await db.execute("""
            INSERT INTO binance_stocks.audit_events(event_id,event_type,severity,payload)
            VALUES($1,$2,'INFO',$3::jsonb)
        """, evidence.operation_id, EVENT, payload)
    return True
