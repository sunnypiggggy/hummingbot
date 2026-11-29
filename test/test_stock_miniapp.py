import hashlib
import hmac
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from types import SimpleNamespace
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest

from management_bot.clients import ServiceError, StocksClient
from management_bot.stock_chat import intent_page, rule_editor
from management_bot.stock_desk import StockDesk, order_input
from management_bot.stock_miniapp import MiniApp
from management_bot.storage import BotStore


class FakeRuntime:
    mode = "LIVE"
    timeout = False
    phase = "ACTIVE"

    def __init__(self):
        self.executed = []
        self.sent_mode = None

    def health(self):
        live = self.mode == "LIVE"
        return dict(runtime_mode=self.mode, economic_requests_enabled=live, live_authorized=live, new_risk_enabled=live)

    @contextmanager
    def expect_mode(self, mode):
        assert self.mode == mode
        self.sent_mode = mode
        yield

    def quote(self, symbol):
        return {"symbol": symbol, "bidPrice": "9.9", "askPrice": "10", "eventTime": int(time.time() * 1000)}

    def market_status(self, symbol):
        return {"symbol": symbol, "market_phase": "MARKET_OPEN"}

    def preview_order(self, p):
        return {"allowed": True, "execution_scope": self.mode.lower()}

    def create_order(self, p):
        self.executed.append(p)
        if self.timeout:
            raise ServiceError("response lost")
        return {"disposition": "CREATED", "executor": {"status": "RUNNING"}}

    def executor(self, key):
        return {"ledger": {"executor_id": key, "symbol": "AAPL", "orders": [{"status": "PARTIALLY_FILLED"}]}}

    def scheduled_detail(self, key):
        raise ServiceError("missing", 404)

    def account_positions(self):
        return {"status": "unavailable", "items": None}

    def preview_adopt(self, p):
        return {"status": "PREVIEW", "runtime_mode": "LIVE", "available": "3"}

    def adopt(self, p):
        self.executed.append(p)
        return {"status": "PENDING", "executor_id": p["id"]}


def test_strategy_force_close_needs_explicit_confirmation_and_tracks_the_original_operation(system):
    cfg, client, desk, app = system
    token = login(cfg, app)
    current = {"id": "round-force-test", "symbol": "MU", "session": "24H", "state": "BUYING", "qty": "0.5"}
    calls = []

    def endpoint(action, operation, value, *, operation_id=None):
        assert action == "session_round"
        if operation == "preview":
            return dict(allowed=True)
        if operation in {"confirm", "get"}:
            return dict(current)
        assert operation == "close" and value == current["id"] and operation_id
        calls.append(operation_id)
        current.update(operations={operation_id: "close"}, force_close=True, state="EXITING")
        raise ServiceError("simulated timeout after durable acceptance")

    client.session_rule = endpoint
    terms = dict(symbol="MU", session="24H", first_drop=2, first_amount=50, adds=1, add_amount=50,
                 spacing=3, take_mode="NET", take_value=5)
    desk.prepare(client, cfg.admin_user_id, "session_round", terms, key=current["id"])
    desk.confirm(client, cfg, cfg.admin_user_id, current["id"])
    client.health = lambda: dict(runtime_mode="LIVE", economic_requests_enabled=True, live_authorized=True,
                                 new_risk_enabled=False)
    code, preview = http(app, "api/preview", dict(action="round_close", mode="LIVE", target=current["id"]), token)
    assert code == 200 and preview["preview"]["qty"] == "0.5" and not calls
    key = preview["id"]

    assert http(app, "api/confirm", {"id": key}, token)[1]["state"] == "UNKNOWN"
    assert http(app, f"api/intents/{key}", token=token)[1]["state"] == "ACCEPTED"
    assert http(app, "api/confirm", {"id": key}, token)[1]["state"] == "ACCEPTED"
    assert calls == [key]

    current["children"] = [{"force_close": True, "state": "PARTIALLY_FILLED"}]
    assert http(app, f"api/intents/{key}", token=token)[1]["state"] == "PARTIAL"
    current.update(state="COMPLETED", qty="0")
    assert http(app, f"api/intents/{key}", token=token)[1]["state"] == "FILLED"
    assert calls == [key]


def test_strategy_take_profit_migration_binds_evidence_to_shared_confirmation(system):
    cfg, client, desk, app = system
    token = login(cfg, app)
    current = {"id": "round-profit-test", "symbol": "ANT", "session": "24H", "state": "WAITING",
               "take_profit_timing": "ON_TOUCH", "early_take_profit_action": "MIGRATE"}
    calls = []

    def endpoint(action, operation, value, **kwargs):
        assert action == "session_round"
        if operation == "preview":
            return {"allowed": True}
        if operation in {"confirm", "get"}:
            return dict(current)
        assert value == current["id"]
        if operation == "early-take-profit/preview":
            return {"id": value, "allowed": True, "symbol": "ANT", "session": "24H", "shares": "1.72056630",
                    "target": "89.43", "mode": "MIGRATE", "take_profit_timing": "AFTER_BUYS", "evidence": "verified"}
        assert operation == "early-take-profit" and kwargs["evidence"] == "verified"
        calls.append(kwargs["operation_id"])
        current.update(take_profit_timing="AFTER_BUYS", operations={calls[-1]: operation})
        raise ServiceError("lost after durable migration")

    client.session_rule = endpoint
    desk.prepare(client, cfg.admin_user_id, "session_round", {"symbol": "ANT", "session": "24H"}, key=current["id"])
    desk.confirm(client, cfg, cfg.admin_user_id, current["id"])
    action = "session_round_early_take_profit"
    code, ticket = http(app, "api/preview", {"action": action, "mode": "LIVE", "target": current["id"],
                                             "evidence": "browser-supplied"}, token)
    assert code == 200 and not calls and current["take_profit_timing"] == "ON_TOUCH"
    assert "89.43" in intent_page(ticket)[0]
    assert ticket["payload"]["evidence"] == "verified"
    with pytest.raises(ValueError):
        desk.confirm(client, cfg, cfg.admin_user_id + 1, ticket["id"])
    key = ticket["id"]
    assert desk.confirm(client, cfg, cfg.admin_user_id, key)["state"] == "UNKNOWN"
    assert http(app, f"api/intents/{key}", token=token)[1]["state"] == "FILLED"
    assert http(app, "api/confirm", {"id": key}, token)[1]["state"] == "FILLED"
    assert calls == [key]


def test_strategy_cancel_binds_original_venue_child_and_waits_for_terminal_receipt(system):
    cfg, client, desk, app = system
    token = login(cfg, app)
    child = {"id": "rnd-profit-test", "side": "SELL", "state": "PARTIALLY_FILLED", "day": "2026-11-27",
             "price": "89.43", "cumulative_base": "0.2", "exchange_order_id": "exchange-test"}
    current = {"id": "round-cancel-profit", "symbol": "ANT", "session": "24H", "state": "EXITING", "children": [child]}
    calls = []

    def endpoint(action, operation, value, **kwargs):
        assert action == "session_round"
        if operation == "preview":
            return {"allowed": True}
        if operation in {"confirm", "get"}:
            return {**current, "projection": {"accounting_verified": True, "take_profit_order": {
                "id": child["id"], "state": child["state"], "limit_price": "89.43",
                "filled_qty": "0.2", "remaining_qty": "0.3",
            }}}
        assert operation == "early-take-profit/cancel" and value == current["id"]
        calls.append(kwargs)
        assert kwargs["child_id"] == child["id"]
        child["state"] = "CANCEL_PENDING"
        current["operations"] = {kwargs["operation_id"]: operation}
        return dict(current)

    client.session_rule = endpoint
    desk.prepare(client, cfg.admin_user_id, "session_round", {"symbol": "ANT", "session": "24H"}, key=current["id"])
    original = desk.confirm(client, cfg, cfg.admin_user_id, current["id"])
    assert "剩余 0.3 股" in intent_page(original)[0]
    code, ticket = http(app, "api/preview", {"action": "session_round_cancel_take_profit", "mode": "LIVE",
                                             "target": current["id"], "child_id": "browser-supplied"}, token)
    assert code == 200 and ticket["payload"]["child_id"] == child["id"] and not calls
    key = ticket["id"]
    assert http(app, "api/confirm", {"id": key}, token)[1]["state"] == "ACCEPTED"
    child["state"] = "CANCELED"
    assert http(app, f"api/intents/{key}", token=token)[1]["state"] == "CANCELED"
    assert calls == [{"operation_id": key, "child_id": child["id"]}]


def test_runtime_client_uses_dedicated_take_profit_routes(monkeypatch):
    client = StocksClient("https://example.test", "user", "test")
    requests = []
    monkeypatch.setattr(client, "request", lambda *args: requests.append(args))
    try:
        client.session_rule("session_round", "early-take-profit/preview", "round-1")
        client.session_rule("session_round", "early-take-profit", "round-1", operation_id="op-1", evidence="digest")
        client.session_rule("session_round", "early-take-profit/cancel", "round-1", operation_id="op-2", child_id="child-1")
    finally:
        client.session.close()
    assert requests == [
        ("POST", "/stocks/session-rounds/round-1/early-take-profit/preview", {}),
        ("POST", "/stocks/session-rounds/round-1/early-take-profit", {"id": "op-1", "evidence": "digest"}),
        ("POST", "/stocks/session-rounds/round-1/early-take-profit/cancel", {"id": "op-2", "child_id": "child-1"}),
    ]


def test_mobile_market_preset_binds_runtime_budget_to_one_confirmation(system):
    cfg, client, _, app = system
    token = login(cfg, app)
    requested = []

    def ticket(route, **terms):
        requested.append((route, terms))
        return {"options": [
            {"key": "50%", "enabled": True, "amount": "100.00", "market_principal": "99.65", "shares": "9.965"},
        ]}

    client.desk_read = ticket
    form = dict(action="desk_order", mode="LIVE", symbol="AAPL", side="BUY", session="RTH", kind="MARKET",
                preset="50%", offset=0, amount="999", shares="999")
    code, preview = http(app, "api/preview", form, token)
    assert code == 200
    assert requested == [("ticket", dict(symbol="AAPL", session="RTH", kind="MARKET", side="BUY", offset=0))]
    assert preview["preview"]["desk"]["option"]["amount"] == "100.00"
    assert not client.executed
    for _ in range(2):
        assert http(app, "api/confirm", {"id": preview["id"]}, token)[0] == 200
    assert len(client.executed) == 1
    assert client.executed[0]["quote_budget"] == "99.65"
    assert client.executed[0]["market_total_budget"] == "100.00"
    assert client.executed[0]["amount"] == "9.965"


def test_wallet_sell_status_blocks_confirmation_until_wallet_is_verified(system):
    cfg, client, desk, app = system
    token = login(cfg, app)
    permission = {"allowed": False, "reason": "wallet_unavailable"}
    client.health = lambda: dict(
        runtime_mode="LIVE", economic_requests_enabled=True, live_authorized=True,
        trade_permissions={"ordinary_sell": permission},
    )
    client.desk_read = lambda *_args, **_kwargs: {
        "wallet_sell": True, "options": [{"key": "25%", "enabled": True, "amount": "1.5"}],
    }
    form = dict(action="desk_order", mode="LIVE", symbol="MU", side="SELL", session="RTH", kind="MARKET",
                preset="25%")
    code, preview = http(app, "api/preview", form, token)
    assert code == 200 and preview["payload"]["wallet_sell"] is True
    assert http(app, "api/status", token=token)[1]["trade_permissions"]["ordinary_sell"] == permission
    code, result = http(app, "api/confirm", {"id": preview["id"]}, token)
    assert code == 403 and "资金钱包待核实" in result["error"] and not client.executed
    assert desk.get(cfg.admin_user_id, preview["id"])["state"] == "READY"

    permission.update(allowed=True, reason=None)
    assert http(app, "api/status", token=token)[1]["trade_permissions"]["ordinary_sell"]["allowed"] is True
    assert http(app, "api/confirm", {"id": preview["id"]}, token)[1]["state"] == "ACCEPTED"
    assert len(client.executed) == 1


@pytest.mark.parametrize("kind,buy_dispatch", [
    ("session_order", None),
    ("session_round", None),
    ("session_round", "ON_TRIGGER"),
    ("session_round", "PARALLEL_LIMITS"),
])
def test_24h_rule_uses_same_confirmation_and_get_after_lost_reply(system, kind, buy_dispatch):
    cfg, client, desk, app = system
    token = login(cfg, app)
    stored = {}
    reads, posts = [], []

    def endpoint(action, operation, value, **kwargs):
        assert action == kind
        if operation == "preview":
            assert value.get("buy_dispatch") == buy_dispatch
            assert value.get("take_profit_timing") == ("AFTER_BUYS" if kind == "session_round" else None)
            return {"allowed": True, "locked_price": None}
        if operation == "confirm":
            posts.append(dict(value))
            stored.update(value, state="WAITING_QUOTE" if action == "session_order" else "WAITING_ANCHOR")
            raise ServiceError("simulated missing reply")
        if operation == "get":
            reads.append(value)
            assert value == stored["id"]
            return dict(stored)
        raise AssertionError(operation)

    client.session_rule = endpoint
    form = (dict(amount="100", offset_pct=-2, side="BUY") if kind == "session_order" else
            dict(first_drop=2, first_amount=100, spacing=3, adds=2, add_amount=50, take_mode="NET", take_value=10))
    if buy_dispatch is not None:
        form["buy_dispatch"] = buy_dispatch
    code, ticket = http(app, "api/preview", dict(action=kind, symbol="MU", mode="LIVE", **form), token)
    assert code == 200 and ticket["id"] == ticket["payload"]["id"] and not posts
    if buy_dispatch is None:
        assert "buy_dispatch" not in ticket["payload"]
    key = ticket["id"]
    receipt, _ = intent_page(ticket)
    assert "确认后" in receipt
    if buy_dispatch == "PARALLEL_LIMITS":
        assert "整组预留上限 200 USDC（含费）" in receipt and "限价单按整组排队" in receipt
        assert http(app, "api/confirm", {"id":key,"buy_dispatch":"ON_TRIGGER"}, token)[0] == 404
        assert not posts
    else:
        assert "整组预留" not in receipt
    assert desk.confirm(client, cfg, 7, key)["state"] == "UNKNOWN"
    assert http(app, "api/confirm", {"id":key}, token)[1]["state"] == "QUEUED"
    stored.update(state="OPEN" if kind=="session_order" else "BUYING", anchor=100)
    assert http(app, "api/intents/"+key, token=token)[1]["state"] == "ACCEPTED"
    stored.update(state="UNKNOWN" if kind=="session_order" else "RECONCILING")
    assert desk.reconcile(client, 7, key)["state"] == "UNKNOWN"
    assert posts == [ticket["payload"]] and set(reads) == {key}


def test_invalid_round_buy_dispatch_does_not_send_runtime_preflight(system):
    cfg, client, _, app = system
    token = login(cfg, app)
    client.session_rule = lambda *args: pytest.fail("invalid dispatch reached Runtime")
    form = dict(action="session_round", mode="LIVE", symbol="MU", session="24H",
                first_drop=2, first_amount=100, spacing=3, adds=2, add_amount=50,
                take_mode="NET", take_value=10, buy_dispatch="UNSUPPORTED")
    code, body = http(app, "api/preview", form, token)
    assert code == 400 and "买入方式无效" in body["error"]


def test_private_chat_can_select_full_ladder_before_preview(system, tmp_path):
    _, client, desk, _ = system
    calls = []

    def endpoint(action, operation, value):
        calls.append((action, operation, dict(value)))
        return {"allowed": True, "total_budget": 200}

    client.session_rule = endpoint
    store = BotStore(tmp_path / "chat.sqlite")
    bot = SimpleNamespace(store=store, stocks=client, stock_desk=desk, _enabled_symbols=lambda: ["MU"])
    with closing(store.db):
        _, symbols = rule_editor(bot, "d:rule:session_round", 7, 7, 8)
        _, editor = rule_editor(bot, symbols[0][0][1], 7, 7, 8)
        action = next(callback for row in editor for label, callback in row if label.startswith("买入方式"))
        _, choices = rule_editor(bot, action, 7, 7, 8)
        action = next(callback for row in choices for label, callback in row if label == "全档限价预挂")
        _, editor = rule_editor(bot, action, 7, 7, 8)
        assert not calls
        preview = next(callback for row in editor for label, callback in row if label == "预检")
        receipt, _ = rule_editor(bot, preview, 7, 7, 8)
    assert len(calls) == 1
    assert calls[0][:2] == ("session_round", "preview")
    assert calls[0][2]["buy_dispatch"] == "PARALLEL_LIMITS"
    assert calls[0][2]["take_profit_timing"] == "AFTER_BUYS"
    assert "整组预留上限 200 USDC" in receipt


@pytest.fixture
def system(tmp_path):
    cfg = SimpleNamespace(
        stocks_miniapp_public_url="https://example.test/stocks",
        admin_user_id=7,
        stocks_live_trading_enabled=True,
        read_token=lambda: "11:fake-test-token",
    )
    client = FakeRuntime()
    desk = StockDesk(tmp_path / "state.db")
    return cfg, client, desk, MiniApp(cfg, desk, lambda: client)


def signed(cfg, user=7, stamp=None, **context):
    fields = dict(user=json.dumps({"id": user}), auth_date=str(int(time.time()) if stamp is None else stamp),
                  **context)
    key = hmac.digest(b"WebAppData", cfg.read_token().encode(), "sha256")
    fields["hash"] = hmac.new(
        key, "\n".join(f"{k}={v}" for k, v in sorted(fields.items())).encode(), hashlib.sha256
    ).hexdigest()
    return urlencode(fields)


def http(app, route, body=None, token="", origin="https://example.test", query=None):
    raw = json.dumps(body).encode() if body is not None else b""
    out = []
    environ = dict(
        REQUEST_METHOD="POST" if raw else "GET",
        PATH_INFO="/stocks/" + route,
        CONTENT_LENGTH=str(len(raw)),
        CONTENT_TYPE="application/json",
        HTTP_ORIGIN=origin,
        HTTP_AUTHORIZATION="Bearer " + token if token else "",
        QUERY_STRING=urlencode(query or {}),
    )
    environ["wsgi.input"] = io.BytesIO(raw)
    result = b"".join(app(environ, lambda status, headers: out.append(status)))
    return int(out[0][:3]), (json.loads(result) if route.startswith("api/") else result)


def login(cfg, app):
    launch = parse_qs(urlsplit(app.launch(7)).query)["launch"][0]
    body = {"initData": signed(cfg), "launch": launch}
    code, data = http(app, "api/login", body)
    assert code == 200
    assert http(app, "api/login", body)[0] == 403
    return data["session"]


def test_private_direct_menu_rejects_forgery_and_claims_signed_query_once(system):
    cfg, client, desk, app = system
    form = dict(entry="menu", initData=signed(cfg, query_id="query_A1"))
    invalid = [
        signed(cfg), signed(cfg, user=8, query_id="other-admin"),
        signed(cfg, stamp=int(time.time()) - 301, query_id="old"),
        signed(cfg, query_id="group", chat_type="group"), form["initData"] + "X",
    ]
    for init_data in invalid:
        assert http(app, "api/login", dict(entry="menu", initData=init_data))[0] == 403
    assert http(app, "api/login", form, origin="https://other.test")[0] == 403
    launch = parse_qs(urlsplit(app.launch(cfg.admin_user_id)).query)["launch"][0]
    assert http(app, "api/login", dict(form, launch=launch))[0] == 403
    with ThreadPoolExecutor(max_workers=4) as pool:
        attempts = list(pool.map(lambda _: http(app, "api/login", form), range(4)))
    assert sorted(result[0] for result in attempts) == [200, 403, 403, 403]
    session = next(value["session"] for status, value in attempts if status == 200)
    restarted = MiniApp(cfg, desk, lambda: client)
    assert http(restarted, "api/status", token=session)[0] == 200
    assert http(restarted, "api/login", form)[0] == 403
    assert http(restarted, "api/login", dict(initData=signed(cfg), launch=launch))[0] == 200


def test_mobile_assets_and_invalid_identity_are_read_only(system):
    cfg, client, desk, app = system
    for asset in ("", "desk.css", "desk.js"):
        assert http(app, asset)[0] == 200
    assert http(app, "api/positions")[0] == 403
    for data in (signed(cfg, 8), signed(cfg, 7, 0), signed(cfg) + "X", signed(cfg) + "&auth_date=1"):
        launch = parse_qs(urlsplit(app.launch(7)).query)["launch"][0]
        assert http(app, "api/login", {"initData": data, "launch": launch})[0] == 403
    token = login(cfg, app)
    assert http(app, "api/positions", token=token) == (200, {"status": "unavailable", "items": None})
    assert not client.executed


def test_cross_surface_confirmation_replay_and_mode_binding(system):
    cfg, client, desk, app = system
    token = login(cfg, app)
    ticket = {
        "action": "order",
        "side": "BUY",
        "mode": "LIVE",
        "symbol": "AAPL",
        "order_type": "LIMIT",
        "price": "10",
        "amount": "100",
        "basis": "USDC",
    }
    status, intent = http(app, "api/preview", ticket, token)
    assert status == 200 and intent["payload"]["amount"] == "10.000000"
    assert intent["id"] in intent_page(desk.get(7, intent["id"]))[0]
    assert http(app, "api/confirm", {"id": intent["id"], "amount": "900"}, token)[0] == 404
    assert http(app, "api/confirm", {"id": intent["id"]}, token, "https://other.test")[0] == 403
    client.mode = "SHADOW"
    assert http(app, "api/confirm", {"id": intent["id"]}, token)[0] == 403
    client.mode = "LIVE"
    # The private bot calls the same authority while the Mini App submits the original id.
    with ThreadPoolExecutor(max_workers=2) as pool:
        barrier = threading.Barrier(2)

        def send(channel):
            barrier.wait()
            if channel == "chat":
                return desk.confirm(client, cfg, 7, intent["id"])["state"]
            return http(app, "api/confirm", {"id": intent["id"]}, token)[1]["state"]

        states = list(pool.map(send, ["chat", "web"]))
    assert len(client.executed) == 1 and client.sent_mode == "LIVE"
    assert set(states) <= {"UNKNOWN", "ACCEPTED", "PARTIAL"}
    assert http(app, "api/intents/" + intent["id"], token=token)[1]["state"] == "PARTIAL"


def test_timeout_and_restart_query_original_order_without_resubmission(system):
    cfg, client, desk, _ = system
    client.timeout = True
    p = {
        "id": "tg-fixed-id",
        "symbol": "AAPL",
        "amount": "1",
        "order_type": "LIMIT",
        "side": "BUY",
        "price": "10",
        "activation_policy": "QUEUE_IF_CLOSED",
    }
    row = desk.prepare(client, 7, "order", p)
    assert desk.confirm(client, cfg, 7, row["id"])["state"] == "UNKNOWN"
    restarted = StockDesk(desk.path)
    assert restarted.confirm(client, cfg, 7, row["id"])["state"] == "PARTIAL"
    assert len(client.executed) == 1
    with pytest.raises(ValueError):
        restarted.confirm(client, cfg, 9, row["id"])


def test_runtime_adoption_contract_and_expired_or_disabled_confirmation(system):
    cfg, client, desk, app = system
    token = login(cfg, app)
    ticket = dict(
        action="adopt",
        symbol="MSFT",
        mode="LIVE",
        amount="0.5",
        cost_basis="120",
        stop_loss="2",
        take_profit="5",
        days="3",
        trailing_activation="3",
        trailing_delta="1",
    )
    code, row = http(app, "api/preview", ticket, token)
    assert code == 200 and row["payload"]["stop_loss"] == "0.02"
    cfg.stocks_live_trading_enabled = False
    assert http(app, "api/confirm", {"id": row["id"]}, token)[0] == 403
    cfg.stocks_live_trading_enabled = True
    with desk.connect() as db:
        db.execute("UPDATE stock_intents SET expires=0 WHERE id=?", (row["id"],))
    assert http(app, "api/confirm", {"id": row["id"]}, token)[0] == 400
    row = http(app, "api/preview", ticket, token)[1]
    assert http(app, "api/confirm", {"id": row["id"]}, token)[1]["state"] == "ACCEPTED"
    assert len(client.executed) == 1 and client.executed[0]["time_limit"] == 259200
    with pytest.raises(ValueError):
        order_input(client, "adopt", {**ticket, "stop_loss": "NaN"})


def test_exit_actions_use_the_selected_managed_batch_and_runtime_receipts(system):
    cfg, client, desk, app = system
    token = login(cfg, app)
    client.executor = lambda target: {
        "ledger": {"executor_id": target, "symbol": "AAPL", "executor_type": "position_executor"}
    }
    client.positions = lambda: {
        "items": [
            {"owner_id": "batch-one", "available_base": "1", "total_base": "2"},
            {"owner_id": "batch-two", "available_base": "20", "total_base": "20"},
        ]
    }
    client.reduce = lambda target, amount, key: client.executed.append((target, amount, key)) or {
        "executor": {"status": "RUNNING"}
    }
    client.close = lambda target: client.executed.append(target) or {
        "executor_id": target,
        "status": "EXIT_REQUESTED",
    }
    client.pause = lambda target: client.executed.append(target) or {
        "executor_id": target,
        "status": "ENTRY_CANCEL_REQUESTED",
    }
    oversized = dict(action="reduce", mode="LIVE", target="batch-one", amount="2")
    assert http(app, "api/preview", oversized, token)[0] == 400
    for action in ("reduce", "pause", "close"):
        code, row = http(app, "api/preview", dict(oversized, action=action, amount="0.5"), token)
        assert code == 200
        if action in {"reduce", "close"}:
            assert row["preview"]["managed_available"] == "1"
        assert desk.confirm(client, cfg, 7, row["id"])["state"] == "ACCEPTED"
    assert len(client.executed) == 3 and client.executed[0][:2] == ("batch-one", "0.5")


def test_retired_mode_cannot_prepare_or_confirm_legacy_intents(system):
    cfg, client, desk, app = system
    token = login(cfg, app)
    p = dict(symbol="AAPL", side="BUY", order_type="LIMIT", price="10", amount="1")
    original = desk.prepare(client, 7, "order", p)
    with closing(desk.connect()) as db:
        db.execute("UPDATE stock_intents SET mode='PAPER' WHERE id=?", (original["id"],))
    assert not desk.get(7, original["id"])["can_confirm"] and not desk.recent(7)
    assert desk.discard(7, original["id"])["state"] == "READY"
    client.mode = "PAPER"
    assert http(app, "api/preview", {**p, "mode": client.mode, "action": "order"}, token)[0] == 400
    assert http(app, "api/confirm", {"id": original["id"]}, token)[0] == 403
    with pytest.raises(ValueError, match="Runtime 模式变化"):
        desk.prepare(client, 7, "order", p)
    assert not client.executed


def test_live_permission_can_block_prepared_trade(system):
    cfg, client, desk, app = system
    p = dict(symbol="AAPL", side="BUY", order_type="LIMIT", price="10", amount="1")
    client.mode = "LIVE"
    live = desk.prepare(client, 7, "order", p)
    cfg.stocks_live_trading_enabled = False
    with pytest.raises(PermissionError, match="Telegram 实盘提交权限关闭"):
        desk.confirm(client, cfg, 7, live["id"])
    cfg.stocks_live_trading_enabled = True
    assert desk.confirm(client, cfg, 7, live["id"])["state"] == "ACCEPTED"


def test_cancel_preview_keeps_original_limit_even_if_quote_is_unavailable(system):
    _, client, desk, _ = system
    client.scheduled_detail = lambda _: dict(
        status="WAITING_SESSION",
        target_session="EXTENDED",
        request_payload={
            "symbol": "AAPL",
            "order_type": "LIMIT",
            "side": "SELL",
            "price": "35.00",
            "amount": "2",
        },
    )

    def unavailable(symbol):
        raise ServiceError("quote unavailable", 503)

    client.quote = unavailable
    row = desk.prepare(client, 7, "cancel_schedule", {"target": "one"})
    text, _ = intent_page(row)
    assert "SELL · LIMIT · 2 股" in text and "35.00 USD/股" in text
    assert "当前时段 MARKET_OPEN" in text and "预检买一 / 卖一 — / —" in text


@pytest.mark.parametrize("action", ["order", "adopt"])
def test_shadow_preview_remains_read_only_after_switch_to_live(system, action):
    cfg, client, desk, app = system
    token = login(cfg, app)
    client.mode = "SHADOW"
    client.preview_adopt = lambda p: {"runtime_mode": "SHADOW", "status": "PREVIEW", "available": "2"}
    ticket = dict(
        action=action,
        mode="SHADOW",
        symbol="AAPL",
        amount="1",
        side="BUY",
        price="10",
        order_type="LIMIT",
        stop_loss="2",
        days="1",
        cost_basis="9",
    )
    code, row = http(app, "api/preview", ticket, token)
    assert code == 200 and row["state"] == "PREVIEW_ONLY" and row["can_confirm"] is False
    msg, buttons = intent_page(row)
    assert "只读预检" in msg and not any(cb.startswith("d:confirm:") for line in buttons for _, cb in line)
    assert http(app, "api/confirm", {"id": row["id"]}, token)[0] == 403
    client.mode = "LIVE"
    assert http(app, "api/confirm", {"id": row["id"]}, token)[0] == 403
    assert desk.reconcile(client, 7, row["id"])["state"] == "PREVIEW_ONLY" and client.executed == []


def test_manage_uncertain_writes_reconcile_without_sending_again(system):
    cfg, client, desk, _ = system
    record = {
        "executor_id": "batch-one",
        "executor_type": "position_executor",
        "symbol": "AAPL",
        "status": "ACTIVE",
        "orders": [{"side": "BUY", "client_order_id": "buy-1", "status": "PARTIALLY_FILLED"}],
    }
    client.positions = lambda: {
        "items": [{"owner_id": "batch-one", "total_base": "2", "available_base": "2"}]
    }
    client.executor = lambda _target: {"ledger": record}

    def uncertain(*_):
        raise ServiceError("runtime response unresolved", 409)

    client.pause = client.reduce = client.close = uncertain
    for action in ("pause", "close", "reduce"):
        row = desk.prepare(client, 7, action, {"target": "batch-one", "amount": "0.5"})
        assert desk.confirm(client, cfg, 7, row["id"])["state"] == "UNKNOWN"
        if action == "pause":
            record["orders"][0]["status"] = "CANCELED"
            assert desk.reconcile(client, 7, row["id"])["state"] == "CANCELED"
        elif action == "close":
            record["status"] = "EARLY_STOP"
            assert desk.reconcile(client, 7, row["id"])["state"] == "FILLED"
        else:
            client.executor = lambda eid: {
                "ledger": {
                    "executor_id": eid,
                    "orders": [
                        {
                            "side": "SELL",
                            "status": "FILLED",
                            "cumulative_base": ".5",
                            "cumulative_quote": "5",
                            "cumulative_fee": ".01",
                        }
                    ],
                }
            }
            checked = desk.reconcile(client, 7, row["id"])
            assert checked["state"] == "FILLED" and checked["fills"][0]["quantity"] == ".5"
