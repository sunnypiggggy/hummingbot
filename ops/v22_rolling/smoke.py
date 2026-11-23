"""Exercise the management Bot's private queue and delivery with a local Telegram recorder.

Run submit then collect with the same --private-dir, even from different processes.
The shared queue is the only non-private write. This harness does not construct
a Telegram client, read tokens, contact Telegram or write decisions.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from management_bot import rolling_evidence as rolling
from management_bot.app import TradingManagementBot
from management_bot.approvals import ApprovalStore
from management_bot.clients import ParameterCatalogReader
from management_bot.storage import BotStore


TEST_CHAT = 17


class Recorder:
    def __init__(self, app):
        self.app = app
        self.messages = []
        self.photos = []

    def send(self, chat, text, rows=None):
        if chat != TEST_CHAT:
            raise ValueError("unexpected chat")
        self.messages.append(text)

    def send_file(self, chat, image):
        if chat != TEST_CHAT:
            raise ValueError("unexpected chat")
        path = Path(image)
        with Image.open(path) as png:
            viewed_at, scope = int(png.info["viewed_at"]), png.info["model_scope"]
            sent = png.convert("RGB")
        for row in self.app.rolling.pending():
            req = json.loads(row["request_json"])
            if (req["requested_at"], req["scope"]) != (viewed_at, scope):
                continue
            photos = rolling.verified_images(self.app.settings.rolling_root, req)
            if not photos:
                continue
            original = photos[(row["strategy"], row["pair"])]
            with Image.open(original) as png:
                source = png.convert("RGB")
            change = ImageChops.difference(source, sent).getbbox()
            if change is None or change[1] < 2280:
                continue
            # Exact pixel agreement includes the visible time text, not just PNG metadata.
            with tempfile.TemporaryDirectory(dir=self.app.settings.state_dir) as temp:
                expected = Path(temp) / "expected.png"
                delivery = self.app._rolling_delivery_request(self.app.parameters.catalog(), req)
                rolling.stamp(original, expected, delivery)
                with Image.open(expected) as png:
                    if ImageChops.difference(png.convert("RGB"), sent).getbbox():
                        continue
            self.photos.append({"strategy": row["strategy"], "pair": row["pair"], "scope": scope,
                                "viewed_at": viewed_at, "viewed_at_taipei": rolling.local_time(viewed_at),
                                "footer_pixels_checked": True, "original_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
                                "sent_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            return
        raise AssertionError("stamped photo did not match any pending subscription")


def main(args):
    state = args.private_dir.resolve()
    root = args.rolling_root.resolve()
    if state == root or root in state.parents or state == Path("/state") or Path("/state") in state.parents:
        raise ValueError("use a separate temporary private directory")
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    app = TradingManagementBot.__new__(TradingManagementBot)
    app.settings = SimpleNamespace(state_dir=state, rolling_root=root, admin_user_id=TEST_CHAT)
    app.store = BotStore(state / "smoke.sqlite")
    app.rolling = rolling.RollingEvidence(root, app.store)
    app.parameters = ParameterCatalogReader(args.catalog, Path("/unused-model-evidence.json"), args.catalog.parent, 300)
    app.approvals = ApprovalStore(args.approval_root, Path("/unused-evidence"), args.decision_root)
    app.telegram = Recorder(app)
    try:
        if args.operation == "collect":
            before = len(app.rolling.pending())
            app._notify_rolling()
            left = len(app.rolling.pending())
            print(json.dumps({"before": before, "pending": left, "photos": app.telegram.photos,
                              "messages": app.telegram.messages, "telegram_network_calls": 0}, ensure_ascii=False))
            if app.telegram.messages:
                return 1
            return 3 if left else 0
        now = int(time.time())
        clicked_at = args.clicked_at if args.clicked_at is not None else now
        if clicked_at > now:
            raise ValueError("click time cannot be in the future")
        report = app.parameters.catalog()
        outcomes = []
        requested = ("current", "candidate") if args.scope == "both" else (args.scope,)
        for scope in requested:
            subjects = ([report["models"]["active"]] if scope == "current" else report["models"].get("candidate") or [])
            if not subjects:
                outcomes.append({"scope": scope, "available": False})
                continue
            subject = subjects[0]
            req = rolling.prepare_request(report, subject, scope, clicked_at)
            job = root / "requests" / f"{req['key']}.json"
            hit = bool(rolling.verified_images(root, req))
            existed = job.is_file()
            requested_images = (rolling.IMAGES if args.pair is None else
                                [item for item in rolling.IMAGES if item[1] == args.pair])
            text, _ = app._request_rolling(TEST_CHAT, scope, subject["release_sha256"][:16],
                                           requested_images, requested_at=clicked_at)
            if not text.startswith(("已受理", "已命中")):
                outcomes.append({"scope": scope, "available": False, "reason": text})
                continue
            outcomes.append({"scope": scope, "available": True, "key": req["key"], "cache_hit": hit,
                             "existing_job": existed, "clicked_at": clicked_at, "window_end": req["window_end"],
                             "candidate_week_start": req.get("candidate_week_start"), "wanted": requested_images})
        print(json.dumps({"requests": outcomes, "private_waiters": len(app.rolling.pending()),
                          "telegram_network_calls": 0}, ensure_ascii=False))
        return int(not any(row["available"] for row in outcomes))
    finally:
        app.store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("submit", "collect"))
    parser.add_argument("--scope", choices=("current", "candidate", "both"), default="both")
    parser.add_argument("--pair", choices=[pair for _, pair in rolling.IMAGES], help="default: all four images")
    parser.add_argument("--clicked-at", type=int, help="UTC Unix seconds for testing same-window cache hits")
    parser.add_argument("--private-dir", type=Path, default=Path("/tmp/v22-rolling-smoke"))
    parser.add_argument("--rolling-root", type=Path, default=Path(os.getenv("V22_ROLLING_ROOT", "/rolling")))
    parser.add_argument("--catalog", type=Path, default=Path("/reports/management_parameter_catalog.json"))
    parser.add_argument("--approval-root", type=Path, default=Path("/approvals/weekly"))
    parser.add_argument("--decision-root", type=Path, default=Path("/approvals/decisions"))
    raise SystemExit(main(parser.parse_args()))
