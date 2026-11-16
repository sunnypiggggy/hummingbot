"""A stopped producer's unknown or unbooked exit never authorizes compensation."""
from copy import deepcopy
from contextlib import closing
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "live_guard")]
from grid_fill_reconciliation import flatten_candidates, read_grid_accounting_view, verify_native_checkpoint
from grid_live_guard import Guard

PAIR, ORDER, TRADE = "ETH-FDUSD", "original-native-exit", "native-trade"


def fixture():
    key = hashlib.sha256(json.dumps({"pair": PAIR, "order_id": ORDER, "trade_id": TRADE},
                                    sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    runtime = {"schema_version": 13, "trading_pairs": [PAIR], "pending_flatten": [PAIR],
               "portfolio_recovery": {"phase": "EXITING", "triggered_at": 900.0,
                                      "mechanism": "portfolio_loss_breaker", "scope": "portfolio"},
               "flatten_order_ids": {PAIR: ORDER},
               "flatten_intents": {PAIR: {"schema": "grid-flatten-intent-v1", "pair": PAIR,
                   "state": "COMPLETED", "order_id": ORDER, "exchange_order_id": "native-order",
                   "legacy_checkpoint": False, "submitted_at": 990.0, "requested_amount": "0.04",
                   "applied_trade_ids": [TRADE], "applied_amount": "0.04"}},
               "exit_fill_receipts": {key: {"pair": PAIR, "order_id": ORDER, "trade_id": TRADE,
                   "side": "SELL", "price": "2000", "amount": "0.04", "fee_quote": "0.08"}}}
    order = {"id": ORDER, "symbol": PAIR, "market": "binance", "strategy": "walk_forward_portfolio_grid_live",
             "config_file_path": "grid.yml", "order_type": "MARKET", "last_status": "SellOrderCompleted", "amount": 40000,
             "creation_timestamp": 990000, "last_update_timestamp": 1000000, "exchange_order_id": "native-order"}
    fill = {**{k: order[k] for k in ("symbol", "market", "strategy", "config_file_path", "order_type")},
            "order_id": ORDER, "trade_type": "SELL", "exchange_trade_id": TRADE, "price": 2000000000,
            "amount": 40000, "trade_fee_in_quote": 80000, "timestamp": 1000000,
            "trade_fee": {"percent": 0, "flat_fees": [{"token": "FDUSD", "amount": "0.08"}]}}
    native = {"symbol": "ETHFDUSD", "clientOrderId": ORDER, "orderId": "native-order", "side": "SELL",
              "type": "MARKET", "status": "FILLED", "executedQty": "0.04", "origQty": "0.04",
              "time": 990000, "updateTime": 1000000, "fills": [{
                  "tradeId": TRADE, "qty": "0.04", "price": "2000", "commission": "0.08", "commissionAsset": "FDUSD"}]}
    recovery = runtime["portfolio_recovery"]
    runtime["flatten_intents"][PAIR]["episode_id"] = hashlib.sha256(json.dumps({
        "pair": PAIR, **{key: recovery[key] for key in ("triggered_at", "mechanism", "scope")},
    }, sort_keys=True, default=str).encode()).hexdigest()
    return runtime, order, fill, native


def verified(runtime, orders, fills):
    return verify_native_checkpoint(runtime, orders, fills, expected_config_basename="grid.yml", now=1000)


def test_native_receipts_are_not_replayed_as_legacy_fills():
    runtime, order, fill, _ = fixture()
    original = deepcopy(runtime)
    assert flatten_candidates(runtime) == {}
    view, receipt = verified(runtime, [order], [fill])
    assert receipt["status"] == "unchanged" and receipt["pairs"][PAIR]["checkpointed"]
    assert view == runtime == original


@pytest.mark.parametrize("fault", ["unknown", "unbooked", "receipt", "partial", "duplicate", "legacy", "fee"])
def test_unverified_native_evidence_cannot_be_compensated(fault):
    runtime, order, fill, _ = fixture()
    intent = runtime["flatten_intents"][PAIR]
    fills = [fill]
    if fault == "unknown": intent["order_id"] = None
    elif fault == "unbooked": intent["applied_trade_ids"] = []
    elif fault == "receipt": runtime["exit_fill_receipts"] = {}
    elif fault == "partial": order["amount"] = 80000
    elif fault == "duplicate": fills.append(deepcopy(fill))
    elif fault == "legacy": intent["legacy_checkpoint"] = True
    elif fault == "fee": fill["trade_fee_in_quote"] = 0
    _, receipt = verified(runtime, [order], fills)
    assert receipt["status"] == "unverifiable"


@pytest.mark.parametrize("fault", [None, "unknown", "unbooked", "native_pending", "native_price"])
def test_guard_queries_original_order_and_never_submits_when_uncertain(fault):
    runtime, _, _, native = fixture()
    guard = Guard.__new__(Guard)
    guard.emergency_exchange = Mock()
    guard.emergency_exchange.order_by_client_id.return_value = native
    if fault == "unknown": runtime["flatten_intents"][PAIR]["order_id"] = None
    elif fault == "unbooked": runtime["flatten_intents"][PAIR]["applied_amount"] = "0"
    elif fault == "native_pending": native["status"] = "PARTIALLY_FILLED"
    elif fault == "native_price": native["fills"][0]["price"] = "1000"
    if fault:
        with pytest.raises(RuntimeError):
            guard._verify_native_exit_orders(runtime["flatten_intents"], runtime, now=1000)
    else:
        guard._verify_native_exit_orders(runtime["flatten_intents"], runtime, now=1000)
    guard.emergency_exchange.market_order.assert_not_called()


@pytest.mark.parametrize("fault", [
    "strategy", "config", "episode", "flatten_id", "requested", "oversized_cancel", "old_order",
    "old_fill", "future_terminal", "schema_float", "missing_clock", "exchange_id", "fee_shape", "negative_fee",
    "missing_quote_fee", "extra_marker", "duplicate_cursor", "requested_nan",
])
def test_strict_native_source_episode_quantity_time_and_fee_boundaries(fault):
    runtime, order, fill, _ = fixture()
    intent = runtime["flatten_intents"][PAIR]
    if fault == "strategy":
        order["strategy"] = fill["strategy"] = "external"
    elif fault == "config":
        order["config_file_path"] = fill["config_file_path"] = "other.yml"
    elif fault == "episode": intent["episode_id"] = "old-episode"
    elif fault == "flatten_id": runtime["flatten_order_ids"][PAIR] = "different-order"
    elif fault == "requested": intent["requested_amount"] = ".02"
    elif fault == "oversized_cancel": order.update(last_status="OrderCancelled", amount=20000)
    elif fault == "old_order": order["creation_timestamp"] = 899000
    elif fault == "old_fill": fill["timestamp"] = 899000
    elif fault == "future_terminal": order["last_update_timestamp"] = 1006000
    elif fault == "schema_float": runtime["schema_version"] = 13.0
    elif fault == "missing_clock": order.pop("last_update_timestamp")
    elif fault == "exchange_id": order["exchange_order_id"] = "other-native-order"
    elif fault == "fee_shape": fill["trade_fee"]["flat_fees"] = {"token": "FDUSD", "amount": ".08"}
    elif fault == "negative_fee": fill["trade_fee"]["flat_fees"][0]["amount"] = "-.08"
    elif fault == "missing_quote_fee": fill.pop("trade_fee_in_quote")
    elif fault == "extra_marker":
        marker = deepcopy(next(iter(runtime["exit_fill_receipts"].values())))
        marker["trade_id"] = "untracked-trade"
        runtime["exit_fill_receipts"]["extra"] = marker
    elif fault == "duplicate_cursor": intent["applied_trade_ids"].append(TRADE)
    elif fault == "requested_nan": intent["requested_amount"] = "NaN"
    original = deepcopy(runtime)
    view, receipt = verified(runtime, [order], [fill])
    assert receipt["status"] == "unverifiable"
    assert runtime == view == original


@pytest.mark.parametrize("fault", ["episode", "flatten_id", "future_submit", "legacy"])
def test_invalid_intent_is_rejected_before_any_original_order_get(fault):
    runtime, _, _, native = fixture()
    if fault == "episode": runtime["flatten_intents"][PAIR]["episode_id"] = "wrong"
    elif fault == "flatten_id": runtime["flatten_order_ids"][PAIR] = "wrong"
    elif fault == "future_submit": runtime["flatten_intents"][PAIR]["submitted_at"] = 1006
    elif fault == "legacy": runtime["flatten_intents"][PAIR]["legacy_checkpoint"] = True
    guard = Guard.__new__(Guard)
    guard.emergency_exchange = Mock()
    guard.emergency_exchange.order_by_client_id.return_value = native
    with pytest.raises(RuntimeError, match="original-episode"):
        guard._verify_native_exit_orders(runtime["flatten_intents"], runtime, now=1000)
    guard.emergency_exchange.order_by_client_id.assert_not_called()
    guard.emergency_exchange.market_order.assert_not_called()


@pytest.mark.parametrize("fault", ["old_order", "future_terminal", "exceeds_original", "exceeds_request", "negative_fee", "duplicate_cursor"])
def test_native_get_must_agree_with_submitted_quantity_episode_clock_and_fees(fault):
    runtime, _, _, native = fixture()
    if fault == "old_order": native["time"] = 899000
    elif fault == "future_terminal": native["updateTime"] = 1006000
    elif fault == "exceeds_original": native.update(origQty=".02", status="CANCELED")
    elif fault == "exceeds_request": native["origQty"] = ".08"
    elif fault == "negative_fee":
        native["fills"][0]["commission"] = "-.08"
        next(iter(runtime["exit_fill_receipts"].values()))["fee_quote"] = "-.08"
    elif fault == "duplicate_cursor": runtime["flatten_intents"][PAIR]["applied_trade_ids"].append(TRADE)
    guard = Guard.__new__(Guard)
    guard.emergency_exchange = Mock()
    guard.emergency_exchange.order_by_client_id.return_value = native
    with pytest.raises(RuntimeError):
        guard._verify_native_exit_orders(runtime["flatten_intents"], runtime, now=1000)
    guard.emergency_exchange.market_order.assert_not_called()


def test_pair_exit_identity_survives_a_later_portfolio_integrity_escalation():
    runtime, order, fill, _ = fixture()
    runtime["pair_recovery"] = {PAIR: deepcopy(runtime["portfolio_recovery"])}
    runtime["portfolio_recovery"] = {"phase": "EXITING", "triggered_at": 995,
                                     "mechanism": "infrastructure_integrity_breaker", "scope": "infrastructure"}
    _, receipt = verified(runtime, [order], [fill])
    assert receipt["status"] == "unchanged"


def test_native_read_path_binds_database_basename_and_runtime_cas(tmp_path):
    runtime, order, fill, _ = fixture()
    database = tmp_path / "grid.sqlite"
    runtime_path = tmp_path / "live_grid_runtime_state.json"
    runtime_path.write_text(json.dumps(runtime))
    with closing(sqlite3.connect(database)) as db, db:
        for name, row in (("Order", order), ("TradeFill", fill)):
            db.execute(f'CREATE TABLE "{name}" ({",".join(chr(34)+key+chr(34) for key in row)})')
            values = [json.dumps(value) if isinstance(value, dict) else value for value in row.values()]
            db.execute(f'INSERT INTO "{name}" VALUES ({",".join("?" for _ in row)})', values)
    view, receipt = read_grid_accounting_view(runtime, database, stopped=True, runtime_path=runtime_path)
    assert receipt["status"] == "unchanged" and view == runtime
    with closing(sqlite3.connect(database)) as db, db:
        db.execute('UPDATE "Order" SET config_file_path="external.yml"')
        db.execute('UPDATE TradeFill SET config_file_path="external.yml"')
    _, receipt = read_grid_accounting_view(runtime, database, stopped=True, runtime_path=runtime_path)
    assert receipt["status"] == "unverifiable"
    runtime_path.write_text(json.dumps({**runtime, "updated_at": 1001}))
    _, receipt = read_grid_accounting_view(runtime, database, stopped=True, runtime_path=runtime_path)
    assert receipt["status"] == "unverifiable" and "changed during read" in receipt["reason"]
