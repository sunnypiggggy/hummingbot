"""Read-only risk evidence and immutable, pending-only management requests.

This is not a budget approval or a recovery executor. It cannot reset an anchor,
clear a latch, alter a risk policy or call a trading service.
"""
from __future__ import annotations

from contextlib import closing
from copy import deepcopy
from datetime import datetime
from decimal import Decimal
from html import escape
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import zlib

from management_bot.clients import ContractReader

try:
    from continuous_risk_budget import canonical_sha256, policy_for, validate_continuous_state
except ModuleNotFoundError:
    from scripts.continuous_risk_budget import canonical_sha256, policy_for, validate_continuous_state


GRID = "grid-live-fdusd-400"
DCA = {"BTC-USDT": "dca-live-btcusdt-200", "ETH-USDT": "dca-live-ethusdt-200"}
EVENT_KEYS = ("source", "strategy", "bot", "pair", "mechanism", "transition", "phase_from",
              "phase_to", "correlation_id", "reason")


def _number(value):
    if value is None or isinstance(value, bool):
        raise ValueError("missing number")
    result = Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError("invalid number")
    return result


def _stamp(value):
    try:
        return float(_number(value))
    except (ValueError, ArithmeticError):
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def _fresh(value, now, age=90):
    stamp = _stamp(value)
    if stamp <= 0 or not -5 <= now - stamp <= age:
        raise ValueError("untrusted clock")
    return stamp


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def current_view(strategy, snapshot):
    sources = snapshot.get("sources", {}) if isinstance(snapshot, dict) else {}
    if not isinstance(sources, dict):
        return {}
    source = sources.get(strategy, {})
    if strategy == "grid":
        export = sources.get("runtime_risk", {})
        grid = export.get("grid", {}) if isinstance(export, dict) else {}
        if isinstance(grid, dict) and "continuous_risk" in grid:
            return grid["continuous_risk"]
    return source.get("continuous_risk", {}) if isinstance(source, dict) else {}


def needs_review(strategy, snapshot):
    view = current_view(strategy, snapshot)
    if not isinstance(view, dict) or view.get("mode") != "enforce":
        return False
    pairs = view.get("pairs")
    if not isinstance(pairs, dict):
        return True
    rows = [view.get("portfolio"), *pairs.values()]
    return any(not isinstance(row, dict) or row.get("ordinary_entry_allowed") is not True
               or row.get("latched") is True for row in rows)


def read_events(path: Path, strategy: str):
    """Use the existing report archive without creating or maintaining its DB."""
    bots = (GRID, "walk-forward-portfolio-grid-fdusd") if strategy == "grid" else tuple(DCA.values())
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
            db.execute("PRAGMA query_only=ON")
            marks = ",".join("?" for _ in bots)
            mechanisms = ("cumulative_risk_budget", "v22_weekly_buy_gate", "fomc_gate", "strategy_loss_breaker",
                          "strategy_drawdown_breaker", "portfolio_loss_breaker", "portfolio_drawdown_breaker",
                          "position_protection", "infrastructure_integrity_breaker")
            risk_marks = ",".join("?" for _ in mechanisms)
            rows = db.execute(f"SELECT payload FROM events WHERE bot IN ({marks}) AND mechanism IN ({risk_marks}) "
                              "ORDER BY occurred DESC LIMIT 500", (*bots, *mechanisms))
            return [json.loads(zlib.decompress(row[0])) for row in rows]
    except (OSError, ValueError, sqlite3.Error, zlib.error, UnicodeError):
        return []


def _event_for(events, strategy, bot, pair, recovery, now):
    trigger = _number(recovery["triggered_at"])
    for event in events:
        if not isinstance(event, dict):
            continue
        try:
            aliases = {bot, "walk-forward-portfolio-grid-fdusd"} if strategy == "grid" else {bot}
            sources = {"grid-live-guard", "grid-live-strategy"} if strategy == "grid" else {"dca-live-guard"}
            pair_value = event.get("pair")
            portfolio_pairs = {"BTC-FDUSD", "ETH-FDUSD"} if strategy == "grid" else set(DCA)
            pair_ok = pair_value == pair or (recovery.get("scope") == "portfolio" and (
                pair_value in {None, "", "PORTFOLIO"} or isinstance(pair_value, str)
                and len(pair_value.split(",")) == 2 and set(pair_value.split(",")) == portfolio_pairs))
            if (event.get("schema") != "ethbtc-telegram-event-v1" or event.get("strategy") != strategy
                    or event.get("source") not in sources
                    or event.get("bot") not in aliases or event.get("requires_manual_action") is not True
                    or event.get("phase_to") != "LATCHED" or event.get("mechanism") != recovery["mechanism"]
                    or not pair_ok):
                continue
            identity = {k: event.get(k) for k in EVENT_KEYS}
            if not event.get("correlation_id"):
                identity["occurred_at"] = event.get("occurred_at")
            if canonical_sha256(identity) != event.get("event_id"):
                continue
            when = _stamp(event["occurred_at"])
            if not float(trigger) <= when <= now + 5:
                continue
            details = event.get("details", {})
            episode = details.get("recovery_episode") or details.get("recovery") or {}
            event_trigger = episode.get("triggered_at", event.get("correlation_id"))
            if _number(event_trigger) == trigger:
                return {"event_id": event["event_id"], "sha256": canonical_sha256(event), "occurred_at": when}
        except (ValueError, TypeError, KeyError, ArithmeticError, AttributeError):
            continue
    raise ValueError("current canonical manual event missing")


def _grid_native(grid, latest, pair, recovery):
    """Accept existing completion evidence, never infer verification from dust."""
    execution = recovery.get("execution", {})
    if not isinstance(execution, dict) or execution.get("target") != "quote_only":
        raise ValueError("missing exit execution")
    receipt = latest.get("flatten_fill_reconciliation", {})
    if (not isinstance(receipt, dict) or receipt.get("status") not in {"applied", "unchanged"}
            or latest.get("runtime_state_sha256") != grid["runtime_sha256"]
            or ("raw_sha256" in receipt and receipt["raw_sha256"] != grid["runtime_sha256"])):
        raise ValueError("missing accounting receipt")
    intent = (grid.get("flatten_intents") or {}).get(pair)
    pair_proof = (receipt.get("pairs") or {}).get(pair, {})
    if intent is None:
        # A verified historical fold or an already-empty native exit has no
        # pending ID. Its real execution result must explicitly prove dust.
        flatten = execution.get("flatten") or execution.get("result") or {}
        if not (isinstance(flatten, dict) and flatten.get("status") == "dust"
                and receipt.get("stopped_writer") is True and pair_proof):
            raise ValueError("native completion missing")
        return
    if (not isinstance(intent, dict) or intent.get("state") not in {"COMPLETED", "PARTIAL_TERMINAL"}
            or intent.get("legacy_checkpoint") is not False or not intent.get("order_id")
            or not intent.get("exchange_order_id")):
        raise ValueError("native order not reconciled")
    candidates = [grid.get("pair_recovery", {}).get(pair), recovery]
    native_recovery = None
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        identity = hashlib.sha256(json.dumps({"pair": pair, **{k: candidate.get(k) for k in (
            "triggered_at", "mechanism", "scope")}}, sort_keys=True, default=str).encode()).hexdigest()
        if identity == intent.get("episode_id"):
            native_recovery = candidate
            break
    if native_recovery is None:
        raise ValueError("native episode mismatch")
    execution = native_recovery["execution"]
    if execution.get("target") != "quote_only":
        raise ValueError("native target mismatch")
    original = execution.get("order_ids", {}).get(pair) if isinstance(execution.get("order_ids"), dict) else execution.get("order_id")
    if original != intent["order_id"]:
        raise ValueError("execution original order mismatch")
    if not (_stamp(native_recovery["triggered_at"]) <= _stamp(intent["submitted_at"])
            <= _stamp(intent["terminal_observed_at"]) <= _stamp(intent["reconciled_at"])
            <= _stamp(native_recovery["exit_completed_at"]) <= _stamp(recovery["exit_completed_at"])):
        raise ValueError("native terminal clock mismatch")
    ids = intent.get("applied_trade_ids")
    if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
        raise ValueError("native trade cursor missing")
    receipts = grid.get("exit_fill_receipts")
    if not isinstance(receipts, dict):
        raise ValueError("native fills missing")
    amount = Decimal(0)
    for trade in ids:
        key = canonical_sha256({"pair": pair, "order_id": intent["order_id"], "trade_id": trade})
        fill = receipts[key]
        if (fill.get("pair"), fill.get("order_id"), fill.get("trade_id"), fill.get("side")) != (
                pair, intent["order_id"], trade, "SELL"):
            raise ValueError("native fill identity mismatch")
        amount += _number(fill["amount"])
        _number(fill["fee_quote"])
    if amount <= 0 or amount != _number(intent["applied_amount"]) or amount > _number(intent["requested_amount"]):
        raise ValueError("native fill amount mismatch")


def build_review(strategy, bot, snapshot, status, events, *, now):
    """Build a content-bound review; an incomplete result has no confirm action."""
    missing, budgets, checks, event_bindings, observations = [], {}, {}, {}, {}
    sources = snapshot.get("sources", {})
    source = sources.get(strategy, {})
    inventory = sources.get("inventory", {})
    grid = sources.get("runtime_risk", {}).get("grid", {}) if strategy == "grid" else {}
    view = current_view(strategy, snapshot)
    currency = "FDUSD" if strategy == "grid" else "USDT"
    expected = {"BTC-" + currency, "ETH-" + currency}
    states = grid.get("continuous_risk_states", {}) if strategy == "grid" else source.get("continuous_risk_states", {})
    def check(label, work):
        try:
            work()
        except (ValueError, TypeError, KeyError, ArithmeticError, AttributeError, OverflowError):
            missing.append(label)
    def clocks():
        if not _number(now) > 0 or ContractReader.errors_for_strategy(snapshot, strategy):
            raise ValueError("source unavailable")
        _fresh(source["last_success_at"], now)
        _fresh(inventory["generated_at"], now)
        _fresh(status["generated_at"], now, 180)
        if inventory.get("sources_healthy") is not True:
            raise ValueError("inventory unhealthy")
        if strategy == "grid":
            export = sources["runtime_risk"]
            _fresh(export["generated_at"], now)
            if export.get("schema") != "runtime-risk-review-v1" or grid.get("bot") != bot:
                raise ValueError("wrong runtime")
    check("当前来源与可信时间", clocks)
    def budget():
        if (not needs_review(strategy, snapshot) or not isinstance(view, dict) or view.get("mode") != "enforce"
                or not isinstance(view.get("pairs"), dict) or set(view["pairs"]) != expected
                or not isinstance(states, dict) or set(states.get("pairs", {})) != expected):
            raise ValueError("budget scopes missing")
        for scope in ["portfolio", *sorted(expected)]:
            state = states["portfolio"] if scope == "portfolio" else states["pairs"][scope]
            decision = view["portfolio"] if scope == "portfolio" else view["pairs"][scope]
            kind = "portfolio" if scope == "portfolio" else "pair"
            owner = ("grid:" + GRID + ":" + scope if strategy == "grid" else
                     "dca:portfolio" if scope == "portfolio" else "dca:" + DCA[scope])
            validate_continuous_state(state, policy=policy_for(strategy, kind), owner=owner, quote_asset=currency)
            if (not isinstance(decision, dict) or decision.get("source_valid") is not True
                    or decision.get("status") not in {"BREACHED", "HEALTHY"}
                    or decision.get("state_sha256") != state["state_sha256"]
                    or decision.get("latched") is not state["latched"]):
                raise ValueError("untrusted decision")
            budgets[scope] = {k: deepcopy(state[k]) for k in (
                "identity", "policy", "bootstrap", "nav", "high_water_nav", "equity",
                "units", "initial_equity_quote", "net_external_cashflow_quote", "applied_cashflows",
                "historical_max_loss_quote", "latched", "breach")}
            observations[scope] = {"state_sha256": state["state_sha256"], "observed_at": state["last_observed_at"]}
            budgets[scope]["loss_quote"] = decision["loss_quote"]
            budgets[scope]["drawdown_pct"] = decision["drawdown_pct"]
            budgets[scope]["cumulative_pnl_quote"] = str(_number(state["equity"]) - _number(state["initial_equity_quote"])
                - Decimal(str(state["net_external_cashflow_quote"])))
            _number(decision["loss_quote"]); _number(decision["drawdown_pct"])
    check("历史锚点／HWM／预算与当前累计状态", budget)
    portfolio_latched = isinstance(view, dict) and isinstance(view.get("portfolio"), dict) and view["portfolio"].get("latched") is True
    pairs = expected if strategy == "grid" or portfolio_latched else {p for p, name in DCA.items() if name == bot}
    if not pairs:
        missing.append("机器人与交易对身份")
    for pair in sorted(pairs):
        name = bot if strategy == "grid" else DCA[pair]
        def current_pair():
            state = source["bots"][name]
            latest = state["latest"]
            _fresh(latest["observed_at"], now)
            robot = inventory["runtime"]["robots"][name]
            if type(robot.get("running")) is not bool:
                raise ValueError("process unknown")
            owner = "grid:" + GRID if strategy == "grid" else "dca:" + name
            asset = inventory["assets"][pair.split("-")[0]]
            owned = _number(asset["owners"][owner])
            if _number(asset["ownership_deficit"]) != 0:
                raise ValueError("ownership deficit")
            orders = inventory["open_order_counts"][pair]
            if type(orders) is not int or orders != 0:
                raise ValueError("orders unresolved")
            if strategy == "grid":
                if latest.get("runtime_state_sha256") != grid.get("runtime_sha256") or not _sha(grid.get("runtime_sha256")):
                    raise ValueError("runtime mismatch")
                if robot["running"]:
                    _fresh(grid["source_time"], now)
                recovery = grid["portfolio_recovery"] if grid["portfolio_recovery"].get("phase") != "ACTIVE" else grid["pair_recovery"][pair]
                ledger = grid["ledgers"][pair]
                if (ledger.get("halted") is not True or ledger.get("open_order_ids") != []
                        or owned != _number(ledger["base"]) or owned != _number(latest["pairs"][pair]["owned_base"])
                        or grid.get("pending_flatten") or grid.get("flatten_order_ids")):
                    raise ValueError("native ledger unresolved")
                exchange = grid["exchange_order_snapshot"]
                if exchange.get("schema") != "grid-exchange-orders-v1" or exchange.get("account_fingerprint") != inventory.get("account_fingerprint"):
                    raise ValueError("exchange account mismatch")
                _fresh(exchange["pairs"][pair]["sampled_at"], now, 30)
                if exchange["pairs"][pair]["orders"] != []:
                    raise ValueError("exchange orders unresolved")
                _grid_native(grid, latest, pair, recovery)
            else:
                recovery = state["recovery"]
                if owned != _number(latest["owned_base"]) or latest.get("reconciliation_status") != "RECONCILED":
                    raise ValueError("owned mismatch")
                counts = latest["executor_counts"]
                if any(type(counts.get(k)) is not int or counts[k] != 0 for k in (
                    "active_buy_executors", "trading_buy_executors", "active_sell_executors", "trading_sell_executors", "open_orders")):
                    raise ValueError("executors unresolved")
                verify = recovery["exit_verification"]
                if any(verify.get(k) is not True for k in ("order_verified", "trade_verified", "balance_verified",
                        "runtime_verified", "residual_below_exchange_minimum")):
                    raise ValueError("native exit not verified")
            if (recovery.get("phase") != "LATCHED" or recovery.get("latch_after_exit") is not True
                    or not 0 < _stamp(recovery["triggered_at"]) <= _stamp(recovery["exit_completed_at"]) <= now + 5):
                raise ValueError("episode incomplete")
            event_bindings[pair] = _event_for(events, strategy, name, pair, recovery, now)
            rows = [r for r in status["robots"] if r.get("strategy") == strategy and r.get("pair") == pair and r.get("bot") == name]
            if len(rows) != 1 or rows[0].get("phase") != "LATCHED":
                raise ValueError("status scope mismatch")
            gates = rows[0]["gate_statuses"]
            by_id = {g["mechanism"]: g for g in gates}
            for required in ("v22_weekly_buy_gate", "fomc_gate", "infrastructure_integrity_breaker", "inventory_ownership_gate", "controller_application_gate"):
                gate = by_id[required]
                if (type(gate.get("enabled")) is not bool or type(gate.get("applicable")) is not bool
                        or gate.get("health") not in {"HEALTHY", "DEGRADED", "FAILED"}
                        or (gate["enabled"] and gate["applicable"] and
                            (type(gate.get("buy_enabled")) is not bool or type(gate.get("sell_enabled")) is not bool))):
                    raise ValueError("gate evidence missing")
                if (required != "controller_application_gate" and gate["enabled"] and gate["applicable"]
                        and gate["health"] != "HEALTHY"):
                    raise ValueError("gate source unhealthy")
            if by_id["infrastructure_integrity_breaker"]["health"] != "HEALTHY":
                raise ValueError("infrastructure unavailable")
            # Freshness is verified on every read; heartbeat clocks and state
            # observation hashes do not turn unchanged economics into new consent.
            stable_gates = [{k: g.get(k) for k in ("mechanism", "enabled", "applicable", "state", "health", "buy_enabled", "sell_enabled")}
                            for g in gates]
            checks[pair] = {"bot": name, "phase": recovery["phase"], "episode": {k: recovery[k] for k in ("triggered_at", "mechanism", "scope")},
                            "owned_base": str(owned), "open_orders": orders, "native_exit_verified": True,
                            "gates": stable_gates, "process_running": robot["running"],
                            "native_evidence_sha256": canonical_sha256({
                                "execution": recovery.get("execution"), "verification": recovery.get("exit_verification"),
                                "intent": grid.get("flatten_intents", {}).get(pair) if strategy == "grid" else None,
                                "original_pair_episode": {k: grid.get("pair_recovery", {}).get(pair, {}).get(k) for k in (
                                    "triggered_at", "mechanism", "scope", "exit_completed_at", "execution")} if strategy == "grid" else None,
                                "fill_receipts": grid.get("exit_fill_receipts") if strategy == "grid" else None}),
                            "economic_facts": {k: deepcopy((latest["pairs"][pair] if strategy == "grid" else latest)[k])
                                               for k in ("owned_base", "quote_balance", "fees_quote", "pnl_quote")
                                               if k in (latest["pairs"][pair] if strategy == "grid" else latest)}}
        check(pair + " 当前归属／退出原单／事件／其他门", current_pair)
    content = {"schema": "risk-budget-review-material-v1", "strategy": strategy, "bot": bot,
               "quote_asset": currency, "budgets": budgets, "checks": checks, "events": event_bindings,
               "request_scope": "manual_budget_review_only", "execution_authorized": False,
               "backend_available": False, "new_budget": None}
    return {"ready": not missing, "missing": missing, "content": content, "sha256": canonical_sha256(content),
            "observations": observations}


def render(review):
    content = review["content"]
    lines = ["累计预算人工复核申请", "此操作仅提交待复核资料，未恢复交易。", "历史损失与 HWM 保留；真正恢复需明确批准新预算及后端执行。"]
    for scope, state in content["budgets"].items():
        p = state["policy"]
        lines += [f"{scope}：NAV {state['nav']}／HWM {state['high_water_nav']}",
                  f"份额 {state['units']}／净划拨 {state['net_external_cashflow_quote']}／累计收益 {state['cumulative_pnl_quote']} {content['quote_asset']}",
                  f"累计损失 {state['loss_quote']} {content['quote_asset']}／历史最大损失 {state['historical_max_loss_quote']}",
                  f"当前批准阈值：回撤 {p['max_drawdown_pct']}%／亏损 {p['max_loss_quote']} {content['quote_asset']}",
                  "锚点 " + state["bootstrap"]["history_sha256"][:16]]
    for pair, row in content["checks"].items():
        blocked = [g["mechanism"] for g in row["gates"] if g.get("enabled") and g.get("applicable") and (
            g.get("buy_enabled") is not True or g.get("sell_enabled") is not True or g.get("health") != "HEALTHY")]
        lines += [f"{pair}：{row['phase']}；归属与原单核验齐全", "当前仍有约束：" + "、".join(blocked)]
    if review["missing"]:
        lines += ["缺少可信资料，不能确认：", *review["missing"]]
    else:
        lines += ["资料已绑定当前事件；模型、宏观、Guard 等限制仍独立有效。", "确认后仅记录：待复核，未恢复交易。"]
    return "\n".join(escape(str(line)) for line in lines)


def record_request(root: Path, review, *, session_id, user_id, chat_id, message_id, now):
    if review.get("ready") is not True or canonical_sha256(review["content"]) != review.get("sha256"):
        raise ValueError("review evidence incomplete")
    content = review["content"]
    if (content.get("request_scope") != "manual_budget_review_only" or content.get("execution_authorized") is not False
            or content.get("backend_available") is not False or content.get("new_budget") is not None or not _number(now) > 0):
        raise ValueError("only pending review requests are supported")
    if (type(user_id) is not int or user_id <= 0 or type(chat_id) is not int or user_id != chat_id
            or type(message_id) is not int or message_id <= 0 or not isinstance(session_id, str)
            or not re.fullmatch("[A-Za-z0-9_-]{1,32}", session_id)):
        raise ValueError("review owner invalid")
    request_id = canonical_sha256({"material": review["sha256"], "owner": user_id, "chat": chat_id})
    value = {"schema": "risk-budget-manual-review-request-v1", "request_id": request_id,
             "status": "PENDING_BACKEND_REVIEW", "material_sha256": review["sha256"],
             "material": deepcopy(review["content"]), "confirmed_at": now,
             "confirmation_observations": deepcopy(review.get("observations", {})),
             "operator": {"user_id": user_id, "chat_id": chat_id, "message_id": message_id},
             "confirmation_session_sha256": hashlib.sha256(session_id.encode()).hexdigest(),
             "execution_authorized": False, "backend_available": False}
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = root / (request_id + ".json")
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        stable_keys = {"schema", "request_id", "status", "material_sha256", "material", "execution_authorized", "backend_available"}
        if (any(old.get(k) != value[k] for k in stable_keys)
                or old.get("operator", {}).get("user_id") != user_id or old.get("operator", {}).get("chat_id") != chat_id):
            raise ValueError("review request conflict")
        return old
    fd, temporary = tempfile.mkstemp(prefix=".review-", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            os.chmod(temporary, 0o600)
            json.dump(value, output, ensure_ascii=False, sort_keys=True, allow_nan=False)
            output.flush(); os.fsync(output.fileno())
        os.link(temporary, path)  # Immutable destination: never replace a prior request.
    finally:
        os.unlink(temporary)
    return value
