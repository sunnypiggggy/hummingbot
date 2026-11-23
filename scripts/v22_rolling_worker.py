"""Single-consumer filesystem queue for the Telegram rolling v22 evidence worker."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

from PIL import Image


PROTOCOL = "v22-rolling-360d-v1"
EXPECTED = {("grid", "BTC-FDUSD"), ("grid", "ETH-FDUSD"),
            ("dca", "BTC-USDT"), ("dca", "ETH-USDT")}
IDENTITY = ("protocol", "release_sha256", "model_sha256", "parameter_sha256", "window_end")
LOG = logging.getLogger("v22-rolling")


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        try:
            json.dump(data, handle, ensure_ascii=False, allow_nan=False, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            Path(handle.name).unlink(missing_ok=True)
            raise
    os.chmod(handle.name, 0o644)
    os.replace(handle.name, path)


def valid_request(request, key):
    from v22_rolling_identity import snapshot_sha256
    if request.get("protocol") != PROTOCOL or request.get("key") != key:
        raise ValueError("回测请求身份无效")
    for field in ("release_sha256", "model_sha256", "parameter_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", str(request.get(field, ""))):
            raise ValueError("模型或参数身份缺失")
    end = request["window_end"]
    if (type(end) is not int or end % 300 or request["window_start"] != end - 360 * 86400
            or int(request["requested_at"]) // 300 * 300 != end or end > time.time()):
        raise ValueError("回测时间窗与查看时间不符")
    identity = {field: request[field] for field in IDENTITY}
    raw = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(raw.encode()).hexdigest() != key or snapshot_sha256(request["parameter_snapshot"]) != request["parameter_sha256"]:
        raise ValueError("回测请求或参数指纹不一致")


def verify_images(result, output, request):
    images = result["images"]
    if len(images) != 4 or {(r["strategy"], r["pair"]) for r in images} != EXPECTED:
        raise ValueError("缺少四个交易对的完整证据图")
    for row in images:
        if (row["window_start"] != request["window_start"] or row["window_end"] != request["window_end"]
                or row.get("points") != 103680 or row.get("point_unit") != "complete_5m_bars"
                or row.get("first_bar_open") != request["window_start"] or row.get("last_bar_close") != request["window_end"]):
            raise ValueError("图片窗口与请求不一致")
        name = row["path"]
        if Path(name).name != name or not name.endswith(".png"):
            raise ValueError("图片文件名无效")
        path = output / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("图片完整性校验失败")
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != (1440, 2400):
                raise ValueError("图片格式或尺寸不符")
            image.verify()


def run_one(path, root, releases, cache, seed):
    import resource
    key = path.stem
    status = root / "status" / path.name
    final = root / "results" / key
    if (final / "manifest.json").is_file():
        return
    started = time.time()
    common = {"key": key, "started_at": int(started)}
    stage = None
    try:
        request = json.loads(path.read_text(encoding="utf-8"))
        valid_request(request, key)
        common.update({field: request[field] for field in (*IDENTITY, "window_start")})
        atomic_json(status, {**common, "state": "running", "updated_at": int(started)})
        from v22_rolling_inputs import prepare_inputs
        from v22_rolling_replay import render_replay
        frames, signals, filters, params = prepare_inputs(request, releases, cache, seed_dir=seed)
        stage = Path(tempfile.mkdtemp(prefix=".building-" + key + "-", dir=final.parent))
        result = render_replay(request, frames, signals, filters, stage, params=params)
        verify_images(result, stage, request)
        metrics = {"elapsed_seconds": round(time.time() - started, 2),
                   "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        atomic_json(stage / "manifest.json", {**result, **common, "completed_at": int(time.time()),
                                              "input_provenance": signals.attrs, "resources": metrics})
        os.chmod(stage, 0o755)
        os.rename(stage, final)
        atomic_json(status, {**common, "state": "complete", "updated_at": int(time.time()), **metrics})
        LOG.info("published %.12s in %.1fs", key, metrics["elapsed_seconds"])
    except Exception as exc:
        # Only locally generated ValueError messages are intended to be displayed.
        reason = str(exc)[:360] if isinstance(exc, ValueError) else "行情、已签名模型或回放程序暂不可用"
        atomic_json(status, {**common, "state": "failed", "reason": reason,
                             "error_type": type(exc).__name__, "updated_at": int(time.time())})
        LOG.exception("rolling job %.12s failed", key)
        raise
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)


def serve(args):
    import fcntl
    import subprocess
    import sys
    for name in ("status", "results"):
        (args.root / name).mkdir(parents=True, exist_ok=True)
    with (args.cache / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            pending = []
            for path in (args.root / "requests").glob("*.json"):
                if not re.fullmatch("[0-9a-f]{64}", path.stem) or path.is_symlink():
                    continue
                status = args.root / "status" / path.name
                if (args.root / "results" / path.stem / "manifest.json").is_file():
                    continue
                if status.exists():
                    row = json.loads(status.read_text(encoding="utf-8"))
                    if row.get("state") == "failed" and path.stat().st_mtime_ns <= status.stat().st_mtime_ns:
                        continue
                pending.append(path)
            for path in sorted(pending, key=lambda p: p.stat().st_mtime_ns):
                # Release the complete simulation's memory at job completion.
                child = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--job", path.stem])
                if child.returncode and not (args.root / "results" / path.stem / "manifest.json").is_file():
                    status = args.root / "status" / path.name
                    if not status.exists() or json.loads(status.read_text()).get("state") != "failed":
                        atomic_json(status, {"key": path.stem, "state": "failed", "updated_at": int(time.time()),
                                             "reason": "回测进程中止，可刷新重试"})
            time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/rolling"))
    parser.add_argument("--releases", type=Path, default=Path("/releases"))
    parser.add_argument("--cache", type=Path, default=Path("/cache"))
    parser.add_argument("--seed", type=Path, default=Path("/seed"))
    parser.add_argument("--job")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.job:
        if not re.fullmatch("[0-9a-f]{64}", args.job):
            raise ValueError("invalid job key")
        run_one(args.root / "requests" / (args.job + ".json"), args.root, args.releases, args.cache, args.seed)
    else:
        serve(args)
