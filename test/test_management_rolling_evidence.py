"""Management rolling evidence tests. Fake Telegram captures actual stamped PNG bytes."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from management_bot import rolling_evidence as roll
from management_bot.app import TradingManagementBot
from management_bot.approvals import ApprovalStore
from management_bot.storage import BotStore
from management_bot.telegram_api import TelegramError
from scripts.v22_rolling_identity import snapshot_sha256


NOW = 1795358400


def catalog():
    # The optional input runs this same private-chat flow using a public
    # read-only OCI parameter export. All writes still go under pytest's temp.
    export = os.environ.get("V22_ROLLING_TEST_CATALOG")
    if export:
        value = json.loads(Path(export).read_text(encoding="utf-8-sig"))
    else:
        fields = {"capital_limit_quote": 420, "strategy_budget_quote": 200, "pair_budget_quote": 200,
                  "side_budget_quote": 100, "reserve_quote": 20, "fee_rate": 0}
        value = {
            "grid": {"application_state": "APPLIED", "configured": fields,
                     "runtime": {"active_parameter_sha256": "f" * 64},
                     "pairs": {p: {"effective": {"grid_range": .12}, "runtime_available": True}
                               for _, p in roll.IMAGES[:2]}},
            "dca": {p: {"application_state": "APPLIED", "effective": {"total_amount_quote": 190},
                        "parameter_sha256": snapshot_sha256({"total_amount_quote": 190})} for _, p in roll.IMAGES[2:]},
            "risks": {s: {"enabled": {"loss": True}, "parameters": {"loss": {"amount": 6}}} for s in ("grid", "dca")},
            "models": {"active": {"release_sha256": "a" * 64, "model_sha256": "b" * 64}},
        }
    value["models"]["candidate"] = [{"release_sha256": "c"*64, "model_sha256": "d"*64,
                                      "effective_start": NOW + 86400, "status": "AWAITING_APPROVAL"}]
    return value


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class Capture:
    def __init__(self):
        self.messages, self.photos = [], []

    def send(self, chat, message, rows=None):
        self.messages.append((chat, message))

    def send_file(self, chat, path):
        self.photos.append((chat, Path(path).read_bytes()))


def harness(tmp_path, data):
    app = TradingManagementBot.__new__(TradingManagementBot)
    app.settings = SimpleNamespace(state_dir=tmp_path, rolling_root=tmp_path/"shared", admin_user_id=77)
    app.store = BotStore(tmp_path/"private.sqlite")
    app.rolling = roll.RollingEvidence(app.settings.rolling_root, app.store)
    app.parameters = SimpleNamespace(catalog=lambda: data)
    app.approvals = ApprovalStore(tmp_path/"approval", tmp_path/"evidence", tmp_path/"decisions")
    app.telegram = Capture()
    return app


def result(root, req):
    directory = root / "results" / req["key"]
    directory.mkdir(parents=True, exist_ok=True)
    images = []
    for strategy, pair in roll.IMAGES:
        png = directory / f"{pair}.png"
        Image.new("RGB", (1440, 2400), "#edf1f5").save(png)
        images.append(dict(strategy=strategy, pair=pair, path=png.name, sha256=hashlib.sha256(png.read_bytes()).hexdigest()))
    manifest = dict({k: req[k] for k in (*roll.IDENTITY, "window_start", "key")}, images=images)
    write(directory/"manifest.json", manifest)
    return directory, manifest


def click(app, data, now, monkeypatch, scope="current", strategy="grid", asset="BTC"):
    monkeypatch.setattr("management_bot.app.time.time", lambda: now)
    subject = data["models"]["active"] if scope == "current" else data["models"]["candidate"][0]
    token = subject["release_sha256"][:16]
    return app._handle_parameters(f"p:roll:{scope}:{token}:{strategy}:{asset}", 77)[0]


def test_private_resume_same_slot_dedup_and_stamp_actual_click(tmp_path, monkeypatch):
    data = catalog()
    app = harness(tmp_path, data)
    root = app.settings.rolling_root
    assert "已受理" in click(app, data, NOW+1, monkeypatch)
    assert "已受理" in click(app, data, NOW+31, monkeypatch)
    click(app, data, NOW+41, monkeypatch, strategy="dca", asset="ETH")
    files = list((root/"requests").glob("*.json"))
    assert len(files) == 1
    req = json.loads(files[0].read_text(encoding="utf-8"))
    assert req["window_end"] == NOW and req["window_start"] == NOW - 360*86400
    assert req["key"] == snapshot_sha256({k: req[k] for k in roll.IDENTITY})
    assert "chat" not in req and "chat_id" not in req
    assert len(app.rolling.pending()) == 2
    app._notify_rolling()
    assert not app.telegram.photos
    app.store.close()
    app = harness(tmp_path, data)
    directory, manifest = result(root, req)
    app._notify_rolling()
    assert not app.rolling.pending() and len(app.telegram.photos) == 2
    assert all(chat == 77 for chat, _ in app.telegram.photos)
    assert app.telegram.photos[0][1] != app.telegram.photos[1][1]  # distinct click time in the stamp
    assert hashlib.sha256((directory/"BTC-FDUSD.png").read_bytes()).hexdigest() == manifest["images"][0]["sha256"]
    assert "已命中" in click(app, data, NOW+53, monkeypatch)
    app._notify_rolling()
    assert len(app.telegram.photos) == 3
    assert app.telegram.photos[2][1] != app.telegram.photos[0][1]
    assert len(list((root/"requests").glob("*.json"))) == 1
    app.store.close()


def test_candidate_approval_request_withdrawal_and_shared_result(tmp_path, monkeypatch):
    data = catalog()
    app = harness(tmp_path, data)
    root = app.settings.rolling_root
    candidate = data["models"]["candidate"][0]
    release = candidate["release_sha256"]
    approval = {"release_sha256": release, "model_sha256": candidate["model_sha256"],
                "activation_boundary": candidate["effective_start"]}
    immutable = tmp_path/"approval"/f"approval-request-{release}.json"
    write(immutable, approval)
    write(tmp_path/"approval"/"automation_state.json", {"phase": "AWAITING_APPROVAL", "candidate_release_sha256": release})
    callback = {"message": {"chat": {"id": 77}}}
    monkeypatch.setattr("management_bot.app.time.time", lambda: NOW+12)
    text, _ = app._handle_model_approval(f"a:{release[:16]}:rolling", callback, 12)
    assert "已受理" in text and len(app.rolling.pending()) == 4
    req = json.loads(app.rolling.pending()[0]["request_json"])
    assert req["candidate_week_start"] == NOW+86400
    result(root, req)
    # Promotion relabels this subscription's evidence. A new current view can
    # reuse the same key but must show its own scope and time.
    data["models"]["active"] = dict(candidate)
    data["models"]["candidate"] = []
    app._notify_rolling()
    assert len(app.telegram.photos) == 4 and not app.telegram.messages
    with Image.open(BytesIO(app.telegram.photos[0][1])) as sent:
        assert "查看时的候选（已激活）" in sent.info["view_label"]
    assert not app.rolling.pending()
    click(app, data, NOW+26, monkeypatch)
    app._notify_rolling()
    assert len(app.telegram.photos) == 5
    assert len(list((root/"requests").glob("*.json"))) == 1
    assert json.loads(immutable.read_text()) == approval
    assert not list((tmp_path/"decisions").glob("*.json"))
    app.store.close()


def test_corrupt_fourth_image_blocks_all_delivery_and_reports_matching_last_success(tmp_path, monkeypatch):
    data = catalog()
    app = harness(tmp_path, data)
    root = app.settings.rolling_root
    earlier = roll.prepare_request(data, data["models"]["active"], "current", NOW-300)
    result(root, earlier)
    click(app, data, NOW+9, monkeypatch)
    req = json.loads(app.rolling.pending()[0]["request_json"])
    directory, manifest = result(root, req)
    (directory/manifest["images"][-1]["path"]).write_bytes(b"broken")
    app._notify_rolling()
    assert not app.telegram.photos and not app.rolling.pending()
    assert roll.local_time(NOW-300) in app.telegram.messages[-1][1]
    assert roll.local_time(req["window_start"]) in app.telegram.messages[-1][1]
    assert roll.local_time(req["window_end"]) in app.telegram.messages[-1][1]
    app.store.close()


def test_cache_hash_binding_parameter_change_and_send_retry(tmp_path, monkeypatch):
    data = catalog()
    app = harness(tmp_path, data)
    root = app.settings.rolling_root
    click(app, data, NOW+1, monkeypatch)
    req = json.loads(app.rolling.pending()[0]["request_json"])
    result(root, req)
    transport = app.telegram
    app.telegram = SimpleNamespace(send_file=lambda *_: (_ for _ in ()).throw(TelegramError("timeout")))
    with pytest.raises(TelegramError):
        app._notify_rolling()
    assert len(app.rolling.pending()) == 1
    app.telegram = transport
    data["grid"]["configured"]["reserve_quote"] = 999
    data["models"]["active"] = {"model_sha256": "1"*64, "release_sha256": "2"*64, "model_week": 600}
    app._notify_rolling()
    assert len(app.telegram.photos) == 1 and not app.rolling.pending()
    with Image.open(BytesIO(app.telegram.photos[0][1])) as sent:
        assert "查看时的模型（已切换）" in sent.info["view_label"] and "查看时原参数" in sent.info["view_label"]
        assert "600" not in sent.info["view_label"]
    app.store.close()


def test_explicit_candidate_rejection_cancels_without_sending_cached_images(tmp_path, monkeypatch):
    data = catalog()
    candidate = data["models"]["candidate"][0]
    release = candidate["release_sha256"]
    write(tmp_path/"approval"/"automation_state.json", {"phase": "AWAITING_APPROVAL", "candidate_release_sha256": release})
    app = harness(tmp_path, data)
    click(app, data, NOW+1, monkeypatch, scope="candidate")
    req = json.loads(app.rolling.pending()[0]["request_json"])
    result(app.settings.rolling_root, req)
    write(tmp_path/"decisions"/f"{release}.json", {"decision": "reject"})
    app._notify_rolling()
    assert not app.telegram.photos and not app.rolling.pending()
    assert "候选已撤回" in app.telegram.messages[0][1]
    app.store.close()


def test_user_retry_after_failure_advances_request_once_ignores_old_status(tmp_path, monkeypatch):
    data = catalog()
    app = harness(tmp_path, data)
    root = app.settings.rolling_root
    click(app, data, NOW+1, monkeypatch)
    request_file, = (root/"requests").glob("*.json")
    status = root/"status"/request_file.name
    write(status, {"state": "failed", "reason": "历史行情缺失"})
    os.utime(status, ns=(request_file.stat().st_mtime_ns+50, request_file.stat().st_mtime_ns+50))
    app._notify_rolling()
    assert len(app.telegram.messages) == 1 and not app.rolling.pending()
    click(app, data, NOW+3, monkeypatch)
    first_retry = request_file.stat().st_mtime_ns
    assert first_retry > status.stat().st_mtime_ns
    app._notify_rolling()
    click(app, data, NOW+10, monkeypatch)
    assert request_file.stat().st_mtime_ns == first_retry
    assert len(app.telegram.messages) == 1 and len(app.rolling.pending()) == 1
    req = json.loads(app.rolling.pending()[0]["request_json"])
    result(root, req)
    app._notify_rolling()
    assert len(app.telegram.photos) == 1 and not app.rolling.pending()
    app.store.close()


@pytest.mark.parametrize("entry", ["current", "candidate", "approval"])
def test_callback_uses_received_time_even_when_handling_crosses_5m_boundary(tmp_path, monkeypatch, entry):
    data = catalog()
    app = harness(tmp_path, data)
    app.settings.stocks_paper_paused = False
    app.telegram.answer_callback = lambda *args: None
    app.telegram.edit = lambda *args: None
    subject = data["models"]["active"] if entry == "current" else data["models"]["candidate"][0]
    release = subject["release_sha256"]
    if entry != "current":
        write(tmp_path/"approval"/"automation_state.json", {"phase": "AWAITING_APPROVAL", "candidate_release_sha256": release})
        write(tmp_path/"approval"/f"approval-request-{release}.json", {
            "release_sha256": release, "model_sha256": subject["model_sha256"], "activation_boundary": subject["effective_start"]})
    if entry == "approval":
        _, rows = app._approval_detail(release[:16])
        assert ("查看滚动 360 天回测", f"a:{release[:16]}:rolling") in [button for row in rows for button in row]
    received = NOW + 299
    clock = [received]
    monkeypatch.setattr("management_bot.app.time.time", lambda: clock[0])
    original_authorized = app._authorized
    def delayed_authorization(*args):
        clock[0] = NOW + 322
        return original_authorized(*args)
    app._authorized = delayed_authorization
    callback = f"a:{release[:16]}:rolling" if entry == "approval" else f"p:roll:{entry}:{release[:16]}:grid:BTC"
    app._handle_callback(100, {"id": "private-callback", "data": callback, "from": {"id": 77},
                               "message": {"date": NOW-86400, "message_id": 1, "chat": {"id": 77, "type": "private"}}})
    request, = (app.settings.rolling_root/"requests").glob("*.json")
    saved = json.loads(request.read_text(encoding="utf-8"))
    assert (saved["requested_at"], saved["window_end"]) == (received, NOW)
    assert len(app.rolling.pending()) == (4 if entry == "approval" else 1)
    app.store.close()


def test_candidate_footer_explicitly_marks_no_closed_data_through_week_start(tmp_path, monkeypatch):
    from PIL import ImageDraw

    data = catalog()
    subject = data["models"]["candidate"][0]
    week = subject["effective_start"]
    image = tmp_path/"source.png"
    Image.new("RGB", (1440, 2400), "white").save(image)
    text = []
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", lambda self, xy, value, **kwargs: text.append(value))
    for offset in (-300, 0, 300):
        text.clear()
        req = roll.prepare_request(data, subject, "candidate", week+offset)
        roll.stamp(image, tmp_path/"view.png", req)
        assert ("候选新周尚无已收盘数据" in text[-1]) == (offset <= 0)
