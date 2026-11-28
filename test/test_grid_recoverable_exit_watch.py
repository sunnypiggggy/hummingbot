import hashlib
import json
import sqlite3
import sys
from copy import deepcopy
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from live_guard.grid_live_guard import Guard
from live_guard.account_inventory import canonical_sha256


BTC, ETH = "BTC-FDUSD", "ETH-FDUSD"


def exit_state(trigger=100, portfolio=False):
    return {"phase": "EXITING", "triggered_at": trigger, "scope": "portfolio" if portfolio else "technical",
            "mechanism": "portfolio_loss_breaker" if portfolio else "v22_weekly_buy_gate"}


class ExitWatch:
    def __init__(self, root):
        self.path = root / "live_grid_runtime_state.json"
        self.snap = {"database": str(root / "bot.sqlite")}
        self.runtime = {"schema_version": 13, "trading_pairs": [BTC, ETH],
                        "portfolio_recovery": {"phase": "ACTIVE"}, "pair_recovery": {BTC: exit_state()},
                        "ledgers": {BTC: {"open_order_ids": ["bid"]}, ETH: {"open_order_ids": []}},
                        "pending_flatten": [BTC], "flatten_intents": {}, "flatten_order_ids": {}}
        self.guard = Guard.__new__(Guard)
        self.guard.state = {}
        self.guard.audit = Mock()
        self.guard.emergency_exchange = Mock()
        self.guard.emergency_exchange.order_by_client_id.return_value = None

    def check(self, at, tick=None):
        self.path.write_text(json.dumps(self.runtime), encoding="utf-8")
        with patch("live_guard.grid_live_guard.time.time", return_value=at), patch(
            "live_guard.grid_live_guard.time.monotonic", return_value=at if tick is None else tick,
        ):
            return self.guard._stuck_recoverable_exit(self.snap)

    def status(self, scope=BTC):
        return self.guard.state["recoverable_exit_observations"][scope]

    def book(self, pair, stamp, *ids):
        payload = {"schema": "grid-exchange-orders-v1", "account_fingerprint": "a" * 64,
                   "pairs": {pair: {"sampled_at": stamp, "orders": [
                       {"symbol": pair.replace("-", ""), "clientOrderId": oid} for oid in ids]}}}
        self.path.with_name("grid_exchange_order_snapshot.json").write_text(json.dumps(payload), encoding="utf-8")

    def submit(self, pair, order_id="exit", created=112):
        recovery = self.runtime["pair_recovery"][pair]
        episode = {"pair": pair, **{k: recovery[k] for k in ("triggered_at", "scope", "mechanism")}}
        self.runtime["flatten_intents"][pair] = {"schema": "grid-flatten-intent-v1", "pair": pair,
            "legacy_checkpoint": False, "submitted_at": created, "requested_amount": "1",
            "order_id": order_id, "exchange_order_id": "851", "state": "SUBMITTED",
            "episode_id": hashlib.sha256(json.dumps(episode, sort_keys=True).encode()).hexdigest()}
        self.runtime["flatten_order_ids"][pair] = order_id
        response = {"symbol": pair.replace("-", ""), "clientOrderId": order_id, "orderId": "851",
                    "side": "SELL", "type": "MARKET", "time": created * 1000, "updateTime": created * 1000,
                    "origQty": "1", "executedQty": "0", "status": "NEW"}
        self.guard.emergency_exchange.order_by_client_id.return_value = response
        return response


def test_thresholds_warning_once_and_restart(tmp_path):
    w = ExitWatch(tmp_path)
    for at, status in [(100, "observing"), (102.99, "observing"), (103.01, "verifying"), (109.99, "verifying"),
                       (110, "delayed"), (159.99, "delayed")]:
        assert not w.check(at)[0]
        assert w.status()["status"] == status
    w.guard.state = json.loads(json.dumps(w.guard.state))
    assert w.check(160) == (True, "recoverable BTC-FDUSD exit remained incomplete for 60.0s")
    assert w.guard.audit.call_count == 1
    w.guard.emergency_exchange.market_order.assert_not_called()


def test_partial_fill_and_terminal_only_credit_verified_milestones(tmp_path):
    w = ExitWatch(tmp_path)
    w.check(100)
    order = w.submit(BTC)
    w.check(113)
    assert w.status()["last_progress_at"] == 112
    order.update(status="PARTIALLY_FILLED", executedQty=".2", updateTime=150000)
    assert not w.check(150)[0]
    assert w.status()["last_progress_at"] == 150
    order.update(updateTime=189000)
    w.runtime["flatten_intents"][BTC]["last_attempt_at"] = 189
    w.check(190)
    assert w.status()["last_progress_at"] == 150
    order.update(status="FILLED", executedQty="1", updateTime=205000)
    assert not w.check(205)[0]
    assert w.status()["last_progress_at"] == 205
    order["updateTime"] = 264000
    assert not w.check(264)[0]
    assert w.check(265)[0]
    w.guard.emergency_exchange.market_order.assert_not_called()


@pytest.mark.parametrize("field,bad", [("clientOrderId", "other"), ("symbol", "ETHFDUSD"), ("side", "BUY"),
                                        ("orderId", "wrong"), ("time", 5000), ("updateTime", 999999)])
def test_unbound_or_future_original_order_never_resets_deadline(tmp_path, field, bad):
    w = ExitWatch(tmp_path)
    w.check(100)
    order = w.submit(BTC)
    order.update(status="PARTIALLY_FILLED", executedQty=".2", updateTime=154000)
    order[field] = bad
    assert w.check(160)[0]
    assert w.status()["last_progress_at"] == 100


def test_cancellations_are_bound_to_initial_owned_ids_and_fresh_exchange_snapshot(tmp_path):
    w = ExitWatch(tmp_path)
    w.book(BTC, 100, "bid", "foreign")
    w.check(100)
    w.book(BTC, 130, "bid")
    w.check(130)
    assert w.status()["last_progress_at"] == 100
    w.book(BTC, 99)
    w.check(131)
    assert w.status()["last_progress_at"] == 100
    w.book(BTC, 134)
    w.check(135)
    assert w.status()["last_progress_at"] == 134
    w.book(BTC, 149, "reappearing")
    w.check(150)
    w.book(BTC, 193)
    assert w.check(194)[0]


def test_simultaneous_pair_exits_have_independent_deadlines(tmp_path):
    w = ExitWatch(tmp_path)
    w.runtime["pair_recovery"][ETH] = exit_state(100)
    w.runtime["pending_flatten"].append(ETH)
    w.check(100)
    w.submit(BTC, created=155)
    assert w.check(160) == (True, "recoverable ETH-FDUSD exit remained incomplete for 60.0s")
    assert w.status(BTC)["last_progress_at"] == 155
    w.runtime["pair_recovery"][ETH]["phase"] = "COOLDOWN"
    assert not w.check(161)[0]
    assert ETH not in w.guard.state["recoverable_exit_observations"]


def test_original_order_completion_during_final_check_does_not_trip(tmp_path):
    w = ExitWatch(tmp_path)
    w.check(100)
    w.submit(BTC)
    def finish(*_):
        runtime = deepcopy(w.runtime)
        runtime["pair_recovery"][BTC]["phase"] = "COOLDOWN"
        w.path.write_text(json.dumps(runtime), encoding="utf-8")
        return None
    w.guard.emergency_exchange.order_by_client_id.side_effect = finish
    assert not w.check(160)[0]


def test_new_fill_checkpoint_during_takeover_read_is_checked_before_stopping(tmp_path):
    w = ExitWatch(tmp_path)
    w.check(100)
    order = w.submit(BTC)
    def late_fill(*_):
        runtime = deepcopy(w.runtime)
        runtime["flatten_intents"][BTC]["applied_trade_ids"] = ["37"]
        w.path.write_text(json.dumps(runtime), encoding="utf-8")
        w.guard.emergency_exchange.order_by_client_id.side_effect = None
        w.guard.emergency_exchange.order_by_client_id.return_value = {
            **order, "status": "PARTIALLY_FILLED", "executedQty": ".1", "updateTime": 158000}
        return None
    w.guard.emergency_exchange.order_by_client_id.side_effect = late_fill
    assert not w.check(160)[0]
    assert w.status()["last_progress_at"] == 158


def test_verified_recorded_partial_fill_progress_survives_exchange_timeout(tmp_path):
    w = ExitWatch(tmp_path)
    w.check(100)
    w.submit(BTC)
    w.guard.emergency_exchange.order_by_client_id.side_effect = TimeoutError("mock timeout")
    key = canonical_sha256({"pair": BTC, "order_id": "exit", "trade_id": "81"})
    w.runtime["flatten_intents"][BTC]["applied_trade_ids"] = ["81"]
    w.runtime["exit_fill_receipts"] = {key: {"pair": BTC, "side": "SELL", "order_id": "exit",
                                             "trade_id": "81", "amount": ".2", "price": "100"}}
    with closing(sqlite3.connect(w.snap["database"])) as db:
        db.execute("CREATE TABLE TradeFill(timestamp,amount,price,config_file_path,market,strategy,symbol,"
                   "order_id,exchange_trade_id,trade_type,order_type)")
        db.execute("INSERT INTO TradeFill VALUES(150000,200000,100000000,'bot.yml','binance',"
                   "'walk_forward_portfolio_grid_live',?,'exit','81','SELL','MARKET')", (BTC,))
        db.commit()
    assert not w.check(160)[0]
    assert w.status()["last_progress_at"] == 150
    w.runtime["exit_fill_receipts"][key]["recorded_at"] = 209
    assert not w.check(209)[0]
    assert w.check(210)[0]


def test_widening_portfolio_honors_original_pair_order_without_lending_time_to_other_pair(tmp_path):
    w = ExitWatch(tmp_path)
    w.check(100)
    w.runtime["portfolio_recovery"] = exit_state(105, portfolio=True)
    w.check(105)
    order = w.submit(BTC, created=112)
    w.check(112)
    order.update(status="PARTIALLY_FILLED", executedQty=".2", updateTime=159000)
    assert not w.check(165)[0]
    assert w.status()["last_progress_at"] == w.status("PORTFOLIO")["last_progress_at"] == 159


def test_replacement_order_acceptance_does_not_rearm_without_real_new_fills(tmp_path):
    w = ExitWatch(tmp_path)
    w.check(100)
    w.submit(BTC, created=110)
    w.check(111)
    w.submit(BTC, order_id="next", created=161)
    assert w.check(170)[0]


def test_warning_emits_one_alert_and_no_action(tmp_path):
    w = ExitWatch(tmp_path)
    w.guard.shadow = False
    w.guard.audit_path = tmp_path / "audit.jsonl"
    w.guard.notification_path = tmp_path / "events.jsonl"
    del w.guard.audit
    w.check(100)
    w.check(110)
    w.check(120)
    events = [json.loads(line) for line in w.guard.notification_path.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 1
    event = events[0]
    assert (event["pair"], event["transition"], event["severity"]) == (BTC, "EXIT_DELAY", "warning")
    assert event["details"]["exit_progress"]["no_progress_seconds"] == 10
    w.guard.emergency_exchange.market_order.assert_not_called()


def test_portfolio_exit_shadow_is_observational(tmp_path):
    w = ExitWatch(tmp_path)
    w.runtime["pair_recovery"] = {}
    w.runtime["portfolio_recovery"] = exit_state(portfolio=True)
    w.guard.state["bots"] = {}
    w.guard.shadow = True
    w.guard.save = Mock()
    w.guard._secure_stop = Mock()
    w.check(100)
    stuck, reason = w.check(160)
    assert stuck and "PORTFOLIO" in reason
    w.guard.trip("FDUSD", reason, w.snap)
    assert w.guard.state["bots"]["grid-live-fdusd-400"]["would_trip"]["reason"] == reason
    w.guard._secure_stop.assert_not_called()


def test_legacy_first_observation_and_clock_jumps_do_not_immediately_stop(tmp_path):
    w = ExitWatch(tmp_path)
    assert not w.check(1000)[0]
    assert not w.check(1011)[0]
    assert not w.check(2000, tick=1012)[0]
    assert not w.check(1900, tick=1013)[0]
    assert not w.check(1948.99, tick=1061.99)[0]
    assert w.check(1949, tick=1062)[0]


def test_restart_keeps_observed_wait_without_crediting_unmonitored_downtime(tmp_path):
    w = ExitWatch(tmp_path)
    w.check(100)
    w.check(150)
    restarted = ExitWatch(tmp_path)
    restarted.guard.state = json.loads(json.dumps(w.guard.state))
    assert not restarted.check(400)[0]
    assert not restarted.check(409.99)[0]
    assert restarted.check(410)[0]
