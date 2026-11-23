"""Durable private-chat subscriptions to hash-bound, rolling 360-day evidence."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo
from scripts.v22_rolling_identity import parameter_snapshot, snapshot_sha256


PROTOCOL = "v22-rolling-360d-v1"
SUBJECT = ("protocol", "release_sha256", "model_sha256", "parameter_sha256")
IDENTITY = (*SUBJECT, "window_end")
IMAGES = (("grid", "BTC-FDUSD"), ("grid", "ETH-FDUSD"), ("dca", "BTC-USDT"), ("dca", "ETH-USDT"))
LOCAL = timezone(timedelta(hours=8))


def local_time(ts):
    return datetime.fromtimestamp(int(ts), LOCAL).strftime("%Y-%m-%d %H:%M:%S")


def prepare_request(catalog, subject, scope, requested_at):
    if scope not in {"current", "candidate"}:
        raise ValueError("不支持的模型范围")
    release, model = (subject.get(k) for k in ("release_sha256", "model_sha256"))
    if not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in (release, model)):
        raise ValueError("模型身份不完整，请刷新模型页面")
    try:
        snapshot = parameter_snapshot(catalog)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("当前 Grid、DCA 生效参数或风控参数缺少可信记录") from exc
    end = int(requested_at) // 300 * 300
    identity = dict(protocol=PROTOCOL, release_sha256=release, model_sha256=model,
                    parameter_sha256=snapshot_sha256(snapshot), window_end=end)
    request = dict(**identity, key=snapshot_sha256(identity), window_start=end - 360 * 86400,
                   requested_at=int(requested_at), scope=scope, parameter_snapshot=snapshot)
    if subject.get("model_week") is not None:
        request["view_model_week"] = int(subject["model_week"])
    period = subject.get("week_start") if scope == "current" else subject.get("effective_start")
    if isinstance(period, int) and period > 0:
        request["view_week_start"] = period
    if scope == "candidate":
        week = subject.get("effective_start")
        if not isinstance(week, int) or week <= 0:
            raise ValueError("候选模型缺少可信的新增周起点")
        request["candidate_week_start"] = week
    return request


def _read(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("证据文件格式无效")
    return value


def publish_request(root, request, *, retry_failed=False):
    directory = root / "requests"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{request['key']}.json"
    if not target.exists():
        with tempfile.NamedTemporaryFile("w", dir=directory, prefix=".request-", suffix=".tmp",
                                         encoding="utf-8", delete=False) as f:
            temp = Path(f.name)
            try:
                json.dump(request, f, ensure_ascii=False, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                f.close()
                temp.unlink(missing_ok=True)
                raise
        try:
            # A request carries no private chat identifiers. The first publisher wins;
            # when a candidate is promoted, the same calculation remains reusable.
            os.chmod(temp, 0o644)
            try:
                os.link(temp, target)
            except FileExistsError:
                pass
        finally:
            temp.unlink(missing_ok=True)
    saved = _read(target)
    if any(saved.get(k) != request[k] for k in (*IDENTITY, "key", "window_start", "parameter_snapshot")):
        raise ValueError("计算队列中的请求身份不匹配")
    if retry_failed and not (root / "results" / request["key"] / "manifest.json").is_file():
        status = root / "status" / target.name
        if status.is_file() and _read(status).get("state") == "failed":
            failed_at = status.stat().st_mtime_ns
            stat = target.stat()
            if stat.st_mtime_ns <= failed_at:
                # The worker compares file mtimes. Only a user click retries a
                # terminal failure. Repeated clicks coalesce into that one retry.
                os.utime(target, ns=(stat.st_atime_ns, max(time.time_ns(), failed_at + 1)))


def verified_images(root, request):
    directory = root / "results" / request["key"]
    path = directory / "manifest.json"
    if not path.exists():
        return None
    if directory.is_symlink() or path.is_symlink():
        raise ValueError("回测证据目录无效")
    manifest = _read(path)
    if any(manifest.get(k) != request[k] for k in (*IDENTITY, "key", "window_start")):
        raise ValueError("回测证据身份或窗口不匹配")
    result = {}
    filenames = set()
    for item in manifest.get("images", []):
        which = (item["strategy"], item["pair"])
        filename = item.get("path")
        if (which not in IMAGES or which in result or not isinstance(filename, str)
                or filename in filenames or not re.fullmatch(r"[A-Za-z0-9_.-]+\.png", filename)):
            raise ValueError("回测图片清单无效")
        photo = directory / filename
        if photo.is_symlink() or not photo.is_file() or hashlib.sha256(photo.read_bytes()).hexdigest() != item.get("sha256"):
            raise ValueError("回测图片缺失或校验失败")
        with Image.open(photo) as image:
            if image.format != "PNG" or image.size != (1440, 2400):
                raise ValueError("回测图片尺寸或格式不符")
            image.verify()
        filenames.add(filename)
        result[which] = photo
    if set(result) != set(IMAGES):
        raise ValueError("四张回测图尚未齐备")
    return result


def last_success(root, request):
    candidates = []
    for path in (root / "results").glob("*/manifest.json"):
        try:
            item = _read(path)
            end = item["window_end"]
            if (all(item.get(k) == request[k] for k in SUBJECT) and type(end) is int
                    and item.get("window_start") == end - 360 * 86400
                    and path.parent.name == item["key"] == snapshot_sha256({k: item[k] for k in IDENTITY})):
                candidates.append((end, item))
        except (ValueError, OSError, KeyError):
            continue
    for end, item in sorted(candidates, key=lambda row: row[0], reverse=True):
        try:
            if verified_images(root, item):
                return end
        except (ValueError, OSError, KeyError):
            continue
    return None


def stamp(path, output, request):
    with Image.open(path) as source:
        if source.format != "PNG" or source.size != (1440, 2400):
            raise ValueError("回测图片尺寸或格式不符")
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 2280, 1439, 2399), fill="#f1f5f9")
    font_file = next((p for p in (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                                  Path("C:/Windows/Fonts/msyh.ttc")) if p.is_file()), None)
    font = ImageFont.truetype(str(font_file), 28) if font_file else None
    if font is None:
        raise ValueError("中文绘图字体不可用")
    label = request.get("delivery_label") or ("候选模型" if request["scope"] == "candidate" else "当前模型")
    if request.get("view_model_week") is not None:
        label += f" · 第{request['view_model_week']}周"
    elif request.get("view_week_start"):
        label += f" · {local_time(request['view_week_start'])[:10]} 起"
    if request.get("original_parameters"):
        label += " · 查看时原参数"
    draw.text((48, 2290), f"{label}　查看时间（台北） {local_time(request['requested_at'])}",
              font=font, fill="#17334c")
    if request["scope"] == "candidate":
        week = request["candidate_week_start"]
        detail = f"新增周始于 {local_time(week)}"
        if request["window_end"] <= week:
            detail += "。候选新周尚无已收盘数据"
        draw.text((48, 2339), detail, font=font, fill="#17334c")
    metadata = PngInfo()
    metadata.add_text("viewed_at", str(request["requested_at"]))
    metadata.add_text("model_scope", request["scope"])
    metadata.add_text("view_label", label)
    image.save(output, format="PNG", pnginfo=metadata)


class RollingEvidence:
    def __init__(self, root, store):
        self.root = root
        self.db = store.db
        self.db.execute("""CREATE TABLE IF NOT EXISTS rolling_evidence_waiters(
            key TEXT, scope TEXT, chat INTEGER, strategy TEXT, pair TEXT, request_json TEXT NOT NULL,
            PRIMARY KEY(key,scope,chat,strategy,pair))""")
        self.db.commit()

    def subscribe(self, request, chat_id, wanted):
        if not wanted or any(tuple(pair) not in IMAGES for pair in wanted):
            raise ValueError("请选择支持的交易对")
        with self.db:
            for strategy, pair in wanted:
                self.db.execute("INSERT OR REPLACE INTO rolling_evidence_waiters VALUES(?,?,?,?,?,?)",
                                (request["key"], request["scope"], chat_id, strategy, pair,
                                 json.dumps(request, ensure_ascii=False)))
        publish_request(self.root, request, retry_failed=True)

    def pending(self):
        return [dict(row) for row in self.db.execute("SELECT * FROM rolling_evidence_waiters ORDER BY rowid")]

    def finish(self, row, *, group=False):
        where = "key=? AND scope=? AND chat=?"
        fields = ("key", "scope", "chat")
        if not group:
            where += " AND strategy=? AND pair=?"
            fields += ("strategy", "pair")
        with self.db:
            self.db.execute(f"DELETE FROM rolling_evidence_waiters WHERE {where}", tuple(row[k] for k in fields))

    def inspect(self, request):
        images = verified_images(self.root, request)
        if images:
            return images
        status = self.root / "status" / f"{request['key']}.json"
        if status.is_file():
            state = _read(status)
            if state.get("state") == "failed":
                queued = self.root / "requests" / f"{request['key']}.json"
                if queued.is_file() and queued.stat().st_mtime_ns > status.stat().st_mtime_ns:
                    return None
                raise ValueError(str(state.get("reason") or "计算任务失败")[:160])
            if state.get("state") == "complete":
                raise ValueError("任务已完成，但结果清单缺失")
        publish_request(self.root, request)
        return None
