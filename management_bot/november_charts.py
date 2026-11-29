"""Read version-bound PNGs for November replay evidence."""

import hashlib
import json
import re
from pathlib import Path


SCHEMA = "model-november-backtest-png/1"
WINDOWS = {
    "comparison": "11 月 3–24 日 v22 / v23 同图对比",
    "full": "11 月 11–24 日完整触发过程",
    "nov12": "11 月 12–15 日主跌",
    "nov18": "11 月 18–21 日主跌",
}
ROBOTS = {"grid": "Grid BTC-FDUSD", "dca": "DCA BTC-USDT"}
FILENAMES = {f"{window}_{strategy}_btc.png" for window in ("nov12", "nov18") for strategy in ROBOTS}
# Window boundaries in Taipei, through all of November 24.
REPLAY_END = 1795536000
REPLAY_WINDOWS = {
    "full": ("november_full", "model-november-full-backtest-png/1", 1794326400),
    "comparison": ("november_comparison", "model-november-comparison-png/1", 1793635200),
}


def images(root: Path, model: str, release: str, window: str, *, model_sha: str = "",
           evidence_sha: str = "") -> list[tuple[Path, str]]:
    if model not in {"v22", "v23"} or window not in WINDOWS or not re.fullmatch(r"[0-9a-f]{64}", release):
        raise ValueError("回测图的模型身份或时段无效")
    extended = window in REPLAY_WINDOWS
    directory, schema, start = REPLAY_WINDOWS.get(window, ("november", SCHEMA, None))
    expected_files = {f"{window}_{strategy}_btc.png" for strategy in ROBOTS} if extended else FILENAMES
    try:
        root = root.resolve()
        folder = (root / directory / model / release).resolve(strict=True)
        folder.relative_to(root)
        manifest_path = (folder / "manifest.json").resolve(strict=True)
        manifest_path.relative_to(folder)
        manifest = json.loads(manifest_path.read_bytes())
        files = manifest["images"]
    except FileNotFoundError:
        raise ValueError("这版模型的 11 月回测图尚未发布") from None
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        raise ValueError("11 月回测图的证据清单无效") from None
    if (manifest.get("schema") != schema or manifest.get("model") != model
            or manifest.get("release_sha256") != release or manifest.get("slippage_bps") != 2
            or (model == "v22" and (not model_sha or manifest.get("model_sha256") != model_sha))
            or (model == "v23" and (not evidence_sha or manifest.get("evidence_sha256") != evidence_sha))
            or not isinstance(files, dict) or files.keys() != expected_files):
        raise ValueError("11 月回测图与所选模型或审批证据不匹配")
    if extended and (
        (manifest.get("window_start"), manifest.get("window_end_exclusive"), manifest.get("equity_marks"))
        != (start, REPLAY_END, (REPLAY_END - start) // 300 + 1)
        or not re.fullmatch(r"[0-9a-f]{64}", str(manifest.get("replay_manifest_sha256") or ""))
    ):
        raise ValueError("11 月完整回放的时间范围或来源校验失败")
    paths = []
    try:
        if extended:
            replay_manifest = (folder / "replay_manifest.json").resolve(strict=True)
            replay_manifest.relative_to(folder)
            proof_bytes = replay_manifest.read_bytes()
            if hashlib.sha256(proof_bytes).hexdigest() != manifest["replay_manifest_sha256"]:
                raise ValueError("invalid replay manifest")
            if window == "comparison":
                proof = json.loads(proof_bytes)
                v23 = proof["candidate_release_sha256"]
                if (manifest.get("comparison_v23_release_sha256") != v23
                        or (model == "v23" and (v23 != release or proof["candidate_weekly_evidence_sha256"] != evidence_sha))
                        or (model == "v22" and proof["v22_releases"][release]["model_sha256"] != model_sha)):
                    raise ValueError("mismatched comparison")
        for name, expected in files.items():
            path = (folder / name).resolve(strict=True)
            path.relative_to(folder)
            content = path.read_bytes()
            if not content.startswith(b"\x89PNG\r\n\x1a\n") or hashlib.sha256(content).hexdigest() != expected:
                raise ValueError("invalid chart")
            if name.startswith(f"{window}_"):
                paths.append((path, ROBOTS[name.split("_")[1]]))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        raise ValueError("11 月回测图缺档或校验失败") from None
    return sorted(paths, key=lambda item: item[1], reverse=True)
