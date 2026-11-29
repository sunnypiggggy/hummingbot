import json
import time
from contextlib import closing

from management_bot.clients import StocksClient

from test.test_stock_miniapp import http, login, system


def save_receipt(desk, identifier, broker_key, state, *, owner=7, mode="LIVE", created):
    payload = {"id": broker_key, "symbol": "ANT"}
    with closing(desk.connect()) as db:
        db.execute(
            """INSERT INTO stock_intents(id,owner,mode,action,payload,preview,state,result,expires,created)
               VALUES(?,?,?,'session_round',?,'{}',?,'{}',?,?)""",
            (identifier, owner, mode, json.dumps(payload), state, time.time() + 60, created),
        )


def test_order_feed_combines_runtime_and_local_cards_in_pages_of_twenty(system):
    cfg, client, desk, app = system
    session = login(cfg, app)
    ts = int(time.time())
    save_receipt(desk, "local-preview", "new-round", "READY", created=ts + 1)
    save_receipt(desk, "old-ant", "round-ant", "QUEUED", created=ts - 1)
    save_receipt(desk, "other-owner", "another-account", "READY", owner=8, created=ts)
    save_receipt(desk, "shadow-preview", "shadow-round", "READY", mode="SHADOW", created=ts)
    received = []

    def feed(route, **params):
        assert route == "order-feed"
        received.append(params)
        assert set(params["intent_ids"].split(",")) == {"new-round", "round-ant"}
        start = int(params.get("cursor") or 0)
        items = [
            {"key": f"order:managed-{i}", "cursor": str(i + 1), "sort_at_ms": ts * 1000 - i,
             "state": "COMPLETED", "symbol": "ANT"}
            for i in range(start, min(start + 20, 24))
        ]
        return {"runtime_mode": "LIVE", "items": items, "next_cursor": "20" if start == 0 else None,
                "matched_intent_ids": ["round-ant"], "warnings": []}

    client.desk_read = feed
    code, first = http(app, "api/order-feed", token=session)
    assert code == 200
    assert len(first["items"]) == 19
    assert [item["id"] for item in first["drafts"]] == ["local-preview"]
    assert first["drafts"][0]["can_confirm"] is True
    code, second = http(app, "api/order-feed", token=session, query={"cursor": first["next_cursor"]})
    assert code == 200
    assert [item["key"] for item in second["items"]] == [f"order:managed-{i}" for i in range(19, 24)]
    assert not second["drafts"]
    assert second["next_cursor"] is None
    assert received[-1]["cursor"] == "19"
    assert not client.executed
    code, _ = http(app, "api/order-feed", token=session, query={"cursor": first["next_cursor"], "view": "filled"})
    assert code == 400


def test_order_feed_shows_unmatched_accepted_receipt_as_pending_reconciliation(system):
    cfg, client, desk, app = system
    session = login(cfg, app)
    save_receipt(desk, "accepted", "original-round", "QUEUED", created=time.time())
    client.desk_read = lambda *args, **kw: {
        "runtime_mode": "LIVE", "items": [], "matched_intent_ids": [], "warnings": ["盘口数据待核对"],
    }
    code, feed = http(app, "api/order-feed", token=session, query={"view": "pending"})
    assert code == 200
    assert feed["drafts"][0]["state"] == "UNKNOWN"
    assert feed["drafts"][0]["payload"]["id"] == "original-round"
    assert feed["warnings"] == ["盘口数据待核对"]
    assert desk.get(7, "accepted")["state"] == "QUEUED"


def test_order_feed_detail_requires_an_admin_session_and_keeps_original_id(system):
    cfg, client, _, app = system
    session = login(cfg, app)
    calls = []
    client.order_feed_detail = lambda key: calls.append(key) or {"key": key, "orders": []}
    assert http(app, "api/order-feed/round:round-ant")[0] == 403
    assert http(app, "api/order-feed/round:round-ant/path", token=session)[0] == 400
    code, detail = http(app, "api/order-feed/round:round-ant", token=session)
    assert code == 200
    assert detail["key"] == "round:round-ant"
    assert calls == ["round:round-ant"]
    assert not client.executed


def test_order_feed_client_uses_read_only_runtime_paths(monkeypatch):
    client = StocksClient("http://runtime.test", "reader", "fixture")
    calls = []
    monkeypatch.setattr(client, "request", lambda *args: calls.append(args))
    client.desk_read("order-feed", view="filled", round_id="round-ant")
    client.order_feed_detail("round:round-ant")
    assert calls == [
        ("GET", "/stocks/desk/order-feed?view=filled&round_id=round-ant"),
        ("GET", "/stocks/desk/order-feed/round%3Around-ant"),
    ]
