"""Read-only recovery of complete flatten fills absent from a stopped Grid checkpoint.

This is deliberately not a general TradeFill replay cursor. Schema 13 only
records a fill marker for flatten/reentry orders; ordinary fills are never
inferred from timestamps or buy/sell counters here.
"""
from __future__ import annotations

from copy import deepcopy
from contextlib import closing
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sqlite3
import time


SCALE = Decimal("1000000")


def _decimal(value, *, positive=False):
    if value is None or isinstance(value, bool):
        raise ValueError("missing numeric evidence")
    result = Decimal(str(value))
    if not result.is_finite() or (result <= 0 if positive else result < 0):
        raise ValueError("invalid numeric evidence")
    return result


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     default=str).encode()).hexdigest()


def flatten_candidates(runtime):
    """Return only current EXITING orders for which no fill was checkpointed."""
    result = {}
    portfolio = runtime.get("portfolio_recovery") or {}
    for pair, order_id in (runtime.get("flatten_order_ids") or {}).items():
        if pair in (runtime.get("flatten_intents") or {}):
            continue  # New checkpoints carry explicit per-trade accounting cursors.
        recovery = portfolio if portfolio.get("phase") == "EXITING" else (
            (runtime.get("pair_recovery") or {}).get(pair) or {})
        if recovery.get("phase") == "EXITING" and order_id and not recovery.get("last_exit_fill"):
            result[pair] = (str(order_id), recovery)
    return result


def native_flatten_candidates(runtime):
    """Only intents belonging to a still pending native exit need takeover proof."""
    intents = runtime.get("flatten_intents") or {}
    pending = set(runtime.get("pending_flatten") or [])
    portfolio = runtime.get("portfolio_recovery") or {}
    result = {}
    for pair, intent in intents.items():
        recovery = portfolio if portfolio.get("phase") == "EXITING" else (
            (runtime.get("pair_recovery") or {}).get(pair) or {})
        if pair in pending and recovery.get("phase") == "EXITING":
            result[pair] = intent
    return result


def native_intent_bindings(runtime, *, now):
    """Bind a pending native order to its original economic exit episode."""
    clock = _decimal(now, positive=True)
    if type(runtime.get("schema_version")) is not int or runtime["schema_version"] != 13:
        raise ValueError("unsupported native exit checkpoint schema")
    candidates = native_flatten_candidates(runtime)
    if not set(candidates) <= set(runtime.get("trading_pairs") or []):
        raise ValueError("native exit pair identity mismatch")
    bindings = {}
    for pair, intent in candidates.items():
        if (not isinstance(intent, dict) or intent.get("schema") != "grid-flatten-intent-v1"
                or intent.get("pair") != pair or intent.get("legacy_checkpoint") is not False):
            raise ValueError("native exit checkpoint identity requires reconciliation")
        def episode_id(state):
            return hashlib.sha256(json.dumps({"pair": pair, **{
                key: state.get(key) for key in ("triggered_at", "mechanism", "scope")
            }}, sort_keys=True, default=str).encode()).hexdigest()
        local = (runtime.get("pair_recovery") or {}).get(pair) or {}
        portfolio = runtime.get("portfolio_recovery") or {}
        recovery = (local if local.get("phase") == "EXITING" and intent.get("episode_id") == episode_id(local)
                    else portfolio if portfolio.get("phase") == "EXITING" else local)
        if (recovery.get("phase") != "EXITING" or not recovery.get("mechanism")
                or recovery.get("scope") not in {"technical", "position", "strategy", "portfolio", "infrastructure"}
                or intent.get("episode_id") != episode_id(recovery)):
            raise ValueError("native exit recovery episode mismatch")
        triggered = _decimal(recovery.get("triggered_at"), positive=True)
        submitted = _decimal(intent.get("submitted_at"), positive=True)
        requested = _decimal(intent.get("requested_amount"), positive=True)
        order_id = str(intent.get("order_id") or "")
        if (not order_id or (runtime.get("flatten_order_ids") or {}).get(pair) != order_id
                or submitted < triggered or submitted > clock + 5):
            raise ValueError("native exit submission binding is invalid")
        bindings[pair] = {"order_id": order_id, "requested": requested,
                          "submitted": submitted, "triggered": triggered}
    if len({row["order_id"] for row in bindings.values()}) != len(bindings):
        raise ValueError("native exit order identity is shared across pairs")
    return bindings


def verify_native_checkpoint(runtime, orders, fills, *, expected_config_basename=None, now=None):
    """Prove saved native fills were booked, never guess or mutate a ledger.

    A stopped writer with missing financial checkpoints needs original-order
    reconciliation. Independent compensation must not sell its old saved base.
    """
    candidates = native_flatten_candidates(runtime)
    receipt = {"status": "unchanged", "raw_sha256": _digest(runtime),
               "source": "grid-native-exit-checkpoint-v1", "pairs": {}}
    try:
        clock = _decimal(time.time() if now is None else now, positive=True)
        bindings = native_intent_bindings(runtime, now=clock)
        if not expected_config_basename or Path(expected_config_basename).name != expected_config_basename:
            raise ValueError("native exit expected config identity is missing")
        order_map = {str(row["id"]): row for row in orders}
        if len(order_map) != len(orders):
            raise ValueError("native exit original order identity is duplicated")
        saved_receipts = runtime.get("exit_fill_receipts") or {}
        for pair, intent in candidates.items():
            bound = bindings[pair]
            order_id = str(intent.get("order_id") or "")
            if not order_id or order_id not in order_map:
                raise ValueError("native exit submission outcome is unknown")
            order = order_map[order_id]
            if (order.get("symbol") != pair or order.get("market") != "binance"
                    or order.get("order_type") != "MARKET"
                    or order.get("last_status") not in (
                        "SellOrderCompleted", "OrderCancelled", "OrderCanceled", "OrderExpired", "OrderFailure", "MarketOrderFailure")
                    or order.get("strategy") != "walk_forward_portfolio_grid_live"
                    or Path(str(order.get("config_file_path") or "")).name != expected_config_basename):
                raise ValueError("native exit original order is not verified terminal")
            created = _decimal(order.get("creation_timestamp"), positive=True) / 1000
            terminal = _decimal(order.get("last_update_timestamp"), positive=True) / 1000
            quantity = _decimal(order.get("amount"), positive=True) / SCALE
            if (created + 1 < bound["submitted"] or terminal < created
                    or terminal > clock + 5 or terminal + 1 < bound["submitted"]
                    or quantity > bound["requested"] or not order.get("exchange_order_id")
                    or intent.get("exchange_order_id") and str(intent["exchange_order_id"]) != str(order["exchange_order_id"])):
                raise ValueError("native exit original order time, quantity or exchange identity disagrees")
            wanted = [row for row in fills if str(row.get("order_id")) == order_id]
            identities = [str(row.get("exchange_trade_id") or "") for row in wanted]
            applied = [str(value) for value in intent.get("applied_trade_ids", [])]
            marked = [row.get("trade_id") for row in saved_receipts.values()
                      if isinstance(row, dict) and row.get("order_id") == order_id]
            if (len(set(identities)) != len(identities) or len(set(applied)) != len(applied)
                    or set(identities) != set(applied) or set(marked) != set(applied)
                    or len(marked) != len(applied) or any(not value for value in identities)):
                raise ValueError("native exit fills are not fully checkpointed")
            gross = Decimal(0)
            for fill, trade_id in zip(wanted, identities):
                key = hashlib.sha256(json.dumps({"pair": pair, "order_id": order_id, "trade_id": trade_id},
                                                sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                marker = saved_receipts.get(key)
                if not isinstance(marker, dict):
                    raise ValueError("native exit financial receipt missing")
                fee = fill.get("trade_fee")
                fee = json.loads(fee) if isinstance(fee, str) else fee
                if (not isinstance(fee, dict) or _decimal(fee.get("percent", 0)) != 0
                        or not isinstance(fee.get("flat_fees"), list)
                        or any(not isinstance(row, dict) or row.get("token") != pair.rsplit("-", 1)[1]
                               for row in fee["flat_fees"])):
                    raise ValueError("native exit fee evidence requires reconciliation")
                amount = _decimal(fill.get("amount"), positive=True) / SCALE
                price = _decimal(fill.get("price"), positive=True) / SCALE
                quote_fee = sum((_decimal(row.get("amount")) for row in fee.get("flat_fees", [])), Decimal(0))
                filled = _decimal(fill.get("timestamp"), positive=True) / 1000
                if filled + 1 < created or filled + 1 < bound["submitted"] or filled > terminal + 1 or filled > clock + 5:
                    raise ValueError("native exit fill time is outside the verified original order")
                if abs(quote_fee - _decimal(fill.get("trade_fee_in_quote")) / SCALE) >= Decimal("0.000001"):
                    raise ValueError("native exit quote fee evidence disagrees")
                if (fill.get("symbol") != pair or fill.get("trade_type") != "SELL"
                        or fill.get("order_type") != "MARKET"
                        or any(fill.get(key) != order.get(key) for key in ("market", "strategy", "config_file_path"))
                        or any(marker.get(key) != value for key, value in (
                            ("pair", pair), ("order_id", order_id), ("trade_id", trade_id), ("side", "SELL")))
                        or _decimal(marker.get("amount")) != amount or _decimal(marker.get("price")) != price
                        or _decimal(marker.get("fee_quote")) != quote_fee):
                    raise ValueError("native exit financial receipt disagrees")
                gross += amount
            if gross != _decimal(intent.get("applied_amount", "0")):
                raise ValueError("native exit accounted quantity disagrees")
            if gross > quantity:
                raise ValueError("native exit fills exceed the original requested quantity")
            if order["last_status"] == "SellOrderCompleted" and gross != _decimal(order.get("amount")) / SCALE:
                raise ValueError("native exit terminal fill set is incomplete")
            receipt["pairs"][pair] = {"order_sha256": _digest(order_id), "gross_amount": str(gross),
                                      "trade_ids": sorted(identities), "checkpointed": True}
        return deepcopy(runtime), receipt
    except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
        receipt.update(status="unverifiable", reason=str(exc), pairs={})
        return deepcopy(runtime), receipt


def fold_flatten_fills(runtime, orders, fills, *, stopped):
    """Return a disposable view and receipt; never mutate a producer document."""
    original = deepcopy(runtime)
    receipt = {"status": "unchanged", "stopped_writer": stopped,
               "raw_sha256": _digest(runtime), "pairs": {}}
    candidates = flatten_candidates(runtime)
    if not candidates:
        return original, receipt
    if stopped is not True:
        receipt.update(status="unverifiable", reason="stopped Grid writer not proven")
        return original, receipt
    try:
        if runtime.get("schema_version") != 13:
            raise ValueError("unsupported flatten checkpoint schema")
        if set(runtime.get("trading_pairs", [])) != set(runtime.get("ledgers", {})):
            raise ValueError("runtime pair identity is incomplete")
        triggers = [_decimal(state.get("triggered_at"), positive=True)
                    for _, state in candidates.values()]
        trigger = min(triggers)
        for intent in (runtime.get("reentry_intents") or {}).values():
            if intent.get("state") != "COMPLETED":
                raise ValueError("reentry checkpoint is not complete")
            for key in ("submitted_at", "terminal_observed_at", "reconciled_at"):
                if _decimal(intent.get(key), positive=True) > trigger:
                    raise ValueError("reentry checkpoint overlaps flatten episode")
        wanted = {order_id for order_id, _ in candidates.values()}
        if len(wanted) != len(candidates):
            raise ValueError("flatten order identity overlaps pairs")
        # Reject concurrent ordinary/reentry fills rather than guessing whether
        # they compensated an already-booked flatten fill in the saved balance.
        if any(str(fill.get("order_id")) not in wanted for fill in fills):
            raise ValueError("other fills overlap flatten episode")
        order_map = {}
        for order in orders:
            key = str(order.get("id"))
            if key in order_map:
                raise ValueError("duplicate order evidence")
            order_map[key] = order
        view = deepcopy(runtime)
        seen = set()
        for pair, (order_id, state) in candidates.items():
            raw = runtime["ledgers"][pair]
            if raw.get("trading_pair") != pair:
                raise ValueError("runtime ledger pair identity disagrees")
            if order_id not in raw.get("open_order_ids", []):
                raise ValueError("flatten order lacks saved ownership")
            if "last_exit_fill" in state and state["last_exit_fill"] is not None:
                raise ValueError("invalid saved exit fill marker")
            episode = _decimal(state.get("triggered_at"), positive=True)
            first = _decimal(state.get("first_exit_order_at"), positive=True)
            updated = _decimal(runtime.get("updated_at"), positive=True)
            if not episode <= first <= updated:
                raise ValueError("flatten episode timestamps disagree")
            order = order_map[order_id]
            if not all(order.get(key) for key in ("market", "strategy", "config_file_path")):
                raise ValueError("order source identity is missing")
            created = _decimal(order.get("creation_timestamp"), positive=True) / 1000
            completed = _decimal(order.get("last_update_timestamp"), positive=True) / 1000
            if (order.get("symbol") != pair or order.get("order_type") != "MARKET"
                    or order.get("last_status") != "SellOrderCompleted"
                    or not episode <= first <= created <= completed):
                raise ValueError("flatten order is not a current completed market sell")
            amount = _decimal(order.get("amount"), positive=True) / SCALE
            pair_fills = [f for f in fills if str(f.get("order_id")) == order_id]
            if not pair_fills:
                raise ValueError("completed flatten has no fills")
            total = Decimal(0)
            decoded = []
            for fill in pair_fills:
                identity = (fill.get("market"), pair, str(fill.get("exchange_trade_id") or ""))
                if not identity[2] or identity in seen:
                    raise ValueError("missing or duplicate trade identity")
                seen.add(identity)
                stamp = _decimal(fill.get("timestamp"), positive=True) / 1000
                if (fill.get("symbol") != pair or fill.get("trade_type") != "SELL"
                        or fill.get("order_type") != "MARKET"
                        or any(fill.get(key) != order.get(key)
                               for key in ("market", "strategy", "config_file_path"))
                        or not int(created) <= stamp <= int(completed) + 1):
                    raise ValueError("fill is outside its flatten order")
                quantity = _decimal(fill.get("amount"), positive=True) / SCALE
                price = _decimal(fill.get("price"), positive=True) / SCALE
                fee = fill.get("trade_fee")
                fee = json.loads(fee) if isinstance(fee, str) else fee
                if not isinstance(fee, dict) or _decimal(fee.get("percent", 0)) != 0:
                    raise ValueError("unsupported flatten fee evidence")
                quote_fee = Decimal(0)
                flat_fees = fee.get("flat_fees", [])
                if not isinstance(flat_fees, list) or any(not isinstance(item, dict) for item in flat_fees):
                    raise ValueError("invalid flatten fee structure")
                for item in flat_fees:
                    if item.get("token") != pair.rsplit("-", 1)[1]:
                        raise ValueError("non-quote flatten fee requires review")
                    quote_fee += _decimal(item.get("amount"))
                reported = _decimal(fill.get("trade_fee_in_quote", 0)) / SCALE
                if abs(quote_fee - reported) >= Decimal("0.000001"):
                    raise ValueError("flatten fee evidence disagrees")
                if quote_fee >= quantity * price:
                    raise ValueError("flatten fee exhausts the fill proceeds")
                decoded.append((quantity, price, quote_fee, identity))
                total += quantity
            if total != amount:
                raise ValueError("flatten fills do not cover the completed order")
            base = _decimal(raw.get("base"))
            # Extra consistency only: absence of the schema-13 marker plus the
            # exclusion of overlapping reentry checkpoints provides the replay
            # proof. A residual/counter alone cannot establish an unbooked fill.
            if base < amount or any(quantity <= base - amount for quantity, *_ in decoded):
                raise ValueError("saved base is inconsistent with the unbooked whole flatten")
            ledger = view["ledgers"][pair]
            quote = _decimal(raw.get("quote"))
            cost = _decimal(raw.get("base_cost_quote"))
            fees = _decimal(raw.get("fees_quote"))
            sells = raw.get("sells")
            if type(sells) is not int or sells < 0:
                raise ValueError("invalid saved sell count")
            for quantity, price, fee, _ in decoded:
                remaining = base - quantity
                cost *= remaining / base
                base = remaining
                quote += price * quantity - fee
                fees += fee
                sells += 1
            ledger.update(base=str(base), quote=str(quote), base_cost_quote=str(cost),
                          fees_quote=str(fees), sells=sells)
            receipt["pairs"][pair] = {"order_sha256": _digest(order_id),
                "trade_sha256": [_digest(x[3]) for x in decoded],
                "applied_fill_count": len(decoded), "base_before": raw["base"],
                "base_after": str(base)}
        receipt.update(status="applied", view_sha256=_digest(view))
        return view, receipt
    except (ArithmeticError, ValueError, TypeError, KeyError) as exc:
        reason = "missing flatten proof" if isinstance(exc, KeyError) else str(exc)
        receipt.update(status="unverifiable", reason=reason, pairs={})
        return original, receipt


def read_grid_accounting_view(runtime, database, *, stopped, runtime_path=None):
    """Read Order and TradeFill in one RO transaction, then verify the source CAS."""
    native = native_flatten_candidates(runtime)
    if native:
        if stopped is not True:
            return deepcopy(runtime), {"status": "unchanged", "raw_sha256": _digest(runtime),
                                       "source": "grid-native-exit-live-checkpoint-v1"}
        try:
            ids = [str(intent.get("order_id") or "") for intent in native.values()]
            if not all(ids) or flatten_candidates(runtime):
                raise ValueError("native exit submission or mixed legacy checkpoint requires reconciliation")
            if runtime_path is not None and Path(runtime_path).resolve().parent != Path(database).resolve().parent:
                raise ValueError("Grid database is outside its checkpoint directory")
            placeholders = ",".join("?" for _ in ids)
            with closing(sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA query_only=ON"); db.execute("BEGIN")
                orders = [dict(row) for row in db.execute(f'SELECT * FROM "Order" WHERE id IN ({placeholders})', ids)]
                fills = [dict(row) for row in db.execute(
                    f"SELECT * FROM TradeFill WHERE order_id IN ({placeholders}) ORDER BY timestamp,rowid", ids)]
            if runtime_path is not None and json.loads(Path(runtime_path).read_text(encoding="utf-8")) != runtime:
                raise ValueError("native exit checkpoint changed during read")
            return verify_native_checkpoint(runtime, orders, fills,
                                            expected_config_basename=Path(database).with_suffix(".yml").name,
                                            now=time.time())
        except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
            return deepcopy(runtime), {"status": "unverifiable", "reason": str(exc), "raw_sha256": _digest(runtime)}
    candidates = flatten_candidates(runtime)
    if not candidates or stopped is not True:
        return fold_flatten_fills(runtime, [], [], stopped=stopped)
    try:
        trigger = min(_decimal(state.get("triggered_at"), positive=True)
                      for _, state in candidates.values())
        ids = [order_id for order_id, _ in candidates.values()]
        placeholders = ",".join("?" for _ in ids)
        with closing(sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            orders = [dict(row) for row in db.execute(
                f'SELECT * FROM "Order" WHERE id IN ({placeholders})', ids)]
            fills = [dict(row) for row in db.execute(
                "SELECT * FROM TradeFill WHERE timestamp>=? ORDER BY timestamp,rowid",
                (int(trigger) * 1000,))]
        if runtime_path is not None:
            if Path(runtime_path).resolve().parent != Path(database).resolve().parent:
                raise ValueError("Grid database is outside its checkpoint directory")
            current = json.loads(Path(runtime_path).read_text(encoding="utf-8"))
            if current != runtime:
                raise ValueError("Grid checkpoint changed during fill read")
        return fold_flatten_fills(runtime, orders, fills, stopped=stopped)
    except (OSError, sqlite3.Error, ArithmeticError, ValueError, TypeError) as exc:
        return deepcopy(runtime), {"status": "unverifiable", "stopped_writer": stopped,
                                   "reason": type(exc).__name__, "raw_sha256": _digest(runtime), "pairs": {}}
