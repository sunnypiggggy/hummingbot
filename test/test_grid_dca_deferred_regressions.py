"""Known audit defects outside the BTC v23 and P0 release scope."""
from collections import Counter
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import json
import sqlite3
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "live_guard")]

from live_guard import dca_live_guard as dca, emergency_clients as clients, grid_live_guard as grid  # noqa: E402
from live_guard.telegram_notifications import RuntimeErrorChannel  # noqa: E402
from test.test_dca_live_safety import FakeEmergencyExchange  # noqa: E402

PAIRS = tuple(dca.LIVE_PAIRS)
BOTS = tuple(dca.LIVE_PAIRS[pair].bot_name for pair in PAIRS)


def macro(buy=True):
    return {"healthy": True, "buy_enabled": buy, "sell_enabled": True, "reason": "fixture"}


def technical(buy=True):
    return {"healthy": True, "pairs": {
        pair: dict(macro(buy), source_pair=pair, force_exit=False, execution_authorized=True)
        for pair in PAIRS
    }}


@pytest.fixture
def guard_cycle(tmp_path, monkeypatch):
    monkeypatch.setattr("requests.Session.request", Mock(side_effect=OSError("simulation only")))
    guard = dca.Guard.__new__(dca.Guard)
    guard.state = {"bots": {}}
    for name in (
        "_observe_v22_contract", "_recover_pending_exit_fills", "_reconcile_account_inventory",
        "_consume_position_stop_event", "_trigger_recoverable", "_clear_integrity_failure",
        "_update_continuous_risk", "_record_read_retry_events", "_process_recoverable",
        "_commit_reentries", "_audit", "_save", "_market_telemetry",
    ):
        setattr(guard, name, Mock())
    guard._consume_position_stop_event.return_value = (None, False)
    guard._market_telemetry.return_value = {}
    guard._price = Mock(return_value=D(100))
    guard._managed_base_target = lambda pair: D("1") if pair == PAIRS[0] else D("1.05")
    guard.inventory_ledger = Mock()
    guard.inventory_ledger.economic_fills.return_value = []
    guard.api = SimpleNamespace(status=lambda: BOTS)
    guard.telemetry_path = tmp_path / "telemetry.json"
    guard._quote_budget_status = Mock(return_value={"buy_ready": True, "reason": "fixture"})
    guard._continuous_gate_allowed = Mock(return_value=True)
    guard._continuous_mode = Mock(return_value="disabled")
    guard._set_effective_gates = Mock(side_effect=lambda *args, **kw: {
        "status": "applied", "macro_buy_enabled": kw["buy_enabled"], "macro_sell_enabled": kw["sell_enabled"],
    })
    databases = {bot: tmp_path / (pair + ".sqlite") for bot, pair in zip(BOTS, PAIRS)}
    for path in databases.values():
        with sqlite3.connect(path) as connection:
            connection.executescript(
                "CREATE TABLE TradeFill(trade_type,price,amount,trade_fee_in_quote,timestamp,"
                "trade_fee,symbol,exchange_trade_id);"
                "CREATE TABLE Executors(id,close_timestamp,custom_info,close_type,is_active,is_trading,config);"
                "CREATE TABLE Controllers(id,timestamp,config);"
            )
    guard._database = databases.get
    guard._macro_gate = Mock(return_value=macro())
    guard._v21_gate = Mock(return_value=technical())
    return guard, databases


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="DCA rereads its contracts within a cycle")
def test_controller_and_recovery_share_one_gate_read(guard_cycle):
    guard, _ = guard_cycle
    guard._macro_gate = Mock(side_effect=[macro(), macro(False)])
    guard._v21_gate = Mock(side_effect=[technical(), technical(False)])
    guard.cycle()
    assert guard._macro_gate.call_count == guard._v21_gate.call_count == 1
    assert guard._set_effective_gates.call_args.kwargs["buy_enabled"] == (
        guard._process_recoverable.call_args.kwargs["macro"]["buy_enabled"]
    )


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Incomplete DCA snapshots overwrite portfolio valuation")
def test_incomplete_snapshot_preserves_last_verified_portfolio(guard_cycle):
    guard, databases = guard_cycle
    guard.cycle()
    previous = guard.state["combined_equity"], guard.state["combined_drawdown_pct"]
    del databases[BOTS[-1]]
    guard.cycle()
    assert (guard.state["combined_equity"], guard.state["combined_drawdown_pct"]) == previous


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="DCA counts the same executors again for telemetry")
def test_executor_counts_are_reused_within_cycle(guard_cycle):
    guard, databases = guard_cycle
    original = guard._executor_counts
    guard._executor_counts = Mock(wraps=original)
    guard.cycle()
    assert Counter(call.args[0] for call in guard._executor_counts.call_args_list) == Counter(databases.values())


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="DCA error observations keep the first timestamp")
def test_error_age_advances_for_continuing_guard_failure(tmp_path, monkeypatch):
    class Finished(BaseException):
        pass

    guard = dca.Guard.__new__(dca.Guard)
    guard.state = {"bots": {bot: {"latest": {}, "tripped": False} for bot in BOTS}}
    guard.runtime_errors = RuntimeErrorChannel(
        event_path=tmp_path / "events.jsonl", state_path=tmp_path / "errors.json",
        source="DCA", strategy="DCA", bot="fixture", pair="fixture",
    )
    guard._save = Mock()
    guard._trip = Mock()
    guard.cycle = Mock(side_effect=ValueError("synthetic failure"))
    guard.fail_closed_seconds, guard.interval = 60, 10
    clock = [100]

    def sleep(_):
        if clock[0] == 170:
            raise Finished
        clock[0] = 170

    monkeypatch.setattr(dca.time, "time", lambda: clock[0])
    monkeypatch.setattr(dca.time, "sleep", sleep)
    with pytest.raises(Finished):
        guard.run()
    assert guard._trip.call_count == len(BOTS)
    row = guard.runtime_errors.state["components"]["guard_cycle"]
    assert (row["first_seen_at"], row["last_seen_at"]) == (100, 170)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="DCA exit retries cancel the whole shared pair")
def test_exit_retry_leaves_foreign_order_and_skips_empty_book():
    guard = dca.Guard.__new__(dca.Guard)
    guard.emergency_exchange = FakeEmergencyExchange()
    guard.state = {"bots": {BOTS[0]: {"recovery": dca.trigger_state(
        mechanism="v22_weekly_buy_gate", scope="technical", now=100,
        trigger_value="fixture", signal_price=100, reason="fixture",
    )}}}
    guard._lot_filter = Mock(return_value=(D(".001"), D(5)))
    guard._settle_reentry_before_exit = Mock(return_value=True)
    snapshot = {"pair": PAIRS[0], "mark_price": "100", "owned_base": "0.05"}
    guard._snapshot = Mock(return_value=snapshot)
    guard._exit_runtime_status = Mock(return_value={"terminal": False, "active_executors": 1})
    guard._save = Mock()
    guard._audit = Mock()
    guard.inventory_ledger = Mock()
    guard.inventory_ledger.has_registered_pair.return_value = True
    for timestamp in (104, 112):
        if timestamp == 112:
            guard.emergency_exchange.open_order_values = [{"clientOrderId": "foreign-owner"}]
        guard._process_recoverable(
            BOTS[0], snapshot, macro=macro(False), technical=technical(False)["pairs"][PAIRS[0]], now=timestamp,
        )
    assert guard.emergency_exchange.open_order_values == [{"clientOrderId": "foreign-owner"}]
    assert not guard.emergency_exchange.cancel_all_calls


class Response:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status
        self.text = json.dumps(payload)
        self.content = self.text.encode()

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code != 200:
            raise RuntimeError("synthetic HTTP failure")


def exchange(session):
    client = clients.BinanceEmergencyClient.__new__(clients.BinanceEmergencyClient)
    client.session, client.base_url, client.api_secret = session, "https://mock.invalid", b"fixture"
    client.time_offset_ms = 0
    return client


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Repeated -1021 causes unbounded signed retries")
def test_signed_time_sync_retries_at_most_once():
    session = Mock()
    session.get.return_value = Response({"serverTime": int(time.time() * 1000)})
    error = Response({"code": -1021, "msg": "timestamp"}, 400)
    session.request.side_effect = [error, error, error, Response({})]
    try:
        exchange(session)._signed("GET", "/api/v3/account")
    except RuntimeError:
        pass
    assert session.request.call_count == 2 and session.get.call_count == 1


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Emergency Unix socket has no timeout")
def test_docker_socket_gets_a_bounded_timeout(monkeypatch):
    sock = Mock()
    monkeypatch.setattr(clients.socket, "socket", Mock(return_value=sock))
    monkeypatch.setattr(clients.socket, "AF_UNIX", 1, raising=False)
    clients._UnixHTTPConnection("/no-real-socket").connect()
    assert sock.settimeout.called
    assert 0 < sock.settimeout.call_args.args[0] <= 60


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Grid preflight fetches duplicate account and order snapshots")
def test_grid_preflight_shares_account_and_order_evidence(tmp_path):
    session = Mock()
    session.get.return_value = Response({"serverTime": int(time.time() * 1000)})
    payloads = {
        "/api/v3/account": {"canTrade": True, "balances": [
            {"asset": asset, "free": "1", "locked": "0"} for asset in ("BTC", "ETH")
        ]},
        "/sapi/v1/bnbBurn": {"spotBNBBurn": False},
        "/sapi/v1/account/apiRestrictions": {"ipRestrict": True},
        "/api/v3/openOrders": [],
        "/sapi/v1/asset/tradeFee": [{"makerCommission": "0.001", "takerCommission": "0.001"}],
        "/api/v3/order/test": {},
    }
    session.request.side_effect = lambda method, url, **kw: Response(payloads[url.removeprefix("https://mock.invalid")])
    guard = grid.Guard.__new__(grid.Guard)
    guard.emergency_exchange, guard.bots_path = exchange(session), tmp_path
    guard.inventory_ledger = SimpleNamespace(status_path=tmp_path / "inventory.json")
    guard.inventory_ledger.status_path.write_text(json.dumps({
        "schema": "account-inventory-status-v3", "generated_at": time.time(), "sources_healthy": True,
        "account_fingerprint": "a" * 64, "evidence_sha256": "b" * 64, "active_order_count": 0,
        "healthy": True, "assets": {asset: {"ownership_deficit": "0", "owners": {"grid:grid-live-fdusd-400": "0"}}
                                    for asset in ("BTC", "ETH")},
    }), encoding="utf-8")
    guard.verify_shadow_exchange_ready(["BTC-FDUSD", "ETH-FDUSD"])
    counts = Counter(call.args[1].removeprefix("https://mock.invalid") for call in session.request.call_args_list)
    assert counts["/api/v3/account"] == 1 and counts["/api/v3/openOrders"] == 2


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="DCA lacks Hummingbot API reconnect telemetry")
def test_dca_guard_records_hummingbot_api_recovery():
    guard = dca.Guard.__new__(dca.Guard)
    guard.state, guard.runtime_errors = {}, Mock()
    guard.binance_reads = Mock()
    guard.binance_reads.consume_read_retry_events.return_value = []
    guard.api = Mock()
    guard.api.consume_read_retry_events.return_value = [
        {"attempts": 2, "pool_replaced": True, "duration_seconds": 1.0, "reason": "synthetic reconnect"}
    ]
    guard._record_read_retry_events()
    row = guard.state["read_retry_telemetry"].get("hummingbot_api", {})
    assert row.get("pool_replacements") == 1
