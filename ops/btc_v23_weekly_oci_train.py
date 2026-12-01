"""Run weekly research in a capped container with public BTC market access."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


DECISION_SCHEMA = "btc-v23-weekly-decision/1"
PNG_SCHEMA = "model-november-backtest-png/1"
REVIEW_PNGS = {
    f"{window}_{strategy}_btc.png"
    for window in ("nov12", "nov18")
    for strategy in ("grid", "dca")
}


def render_review_pngs(run: Path, fonts: Path, sandbox: list[str], image: str) -> None:
    decision = json.loads((run / "decision.json").read_bytes())
    if decision.get("schema") != DECISION_SCHEMA:
        raise ValueError("Unknown BTC v23 research decision")
    if decision.get("passed") is False and decision.get("status") == "REPLAY_REJECTED":
        return
    release = decision.get("release_sha256")
    gates = decision.get("gates")
    if (decision.get("passed") is not True or decision.get("status") != "PASSED"
            or not isinstance(release, str) or not re.fullmatch(r"[0-9a-f]{64}", release)
            or not isinstance(gates, dict) or not gates or any(value is not True for value in gates.values())):
        raise ValueError("BTC v23 research decision cannot authorize review PNGs")

    manifest_path = run / "release" / "manifest.json"
    evidence_path = run / "release" / "weekly_evidence.json"
    evidence_sha256 = sha256(evidence_path.read_bytes()).hexdigest()
    manifest_bytes = manifest_path.read_bytes()
    if (sha256(manifest_bytes).hexdigest() != release or decision.get("evidence_sha256") != evidence_sha256
            or json.loads(manifest_bytes)["files"].get("weekly_evidence.json") != evidence_sha256):
        raise ValueError("BTC v23 research decision does not match its review release")

    destination = run / "review_png"
    if destination.exists() or destination.is_symlink():
        raise ValueError("BTC v23 review PNGs already exist")
    with TemporaryDirectory(prefix=".review-png-", dir=run) as temporary:
        staging = Path(temporary) / "review_png"
        staging.mkdir()
        run_mount = f"type=bind,source={run},target=/run,readonly"
        font_mount = f"type=bind,source={fonts},target=/usr/share/fonts/opentype/noto,readonly"
        chart_mount = f"type=bind,source={staging},target=/review"
        result = subprocess.run(
            [*sandbox, "--network", "none", "--mount", run_mount, "--mount", font_mount,
             "--mount", chart_mount, "--entrypoint", "python", image, "-B",
             "/code/scripts/render_btc_v23_november_png.py", "--run", "/run",
             "--replay-source", "/replay", "--output-dir", "/review", "--release-sha256", release],
            check=True, stdout=subprocess.PIPE, encoding="utf-8",
        )
        report = json.loads(result.stdout)
        if report.get("release_sha256") != release or report.get("slippage_bps") != 2:
            raise ValueError("BTC v23 review renderer returned a different release")
        images = {Path(item["path"]).name: item["sha256"] for item in report["images"]}
        if (len(report["images"]) != len(REVIEW_PNGS) or images.keys() != REVIEW_PNGS
                or {path.name for path in staging.iterdir()} != REVIEW_PNGS):
            raise ValueError("Incomplete BTC v23 review PNGs")
        for name, digest in images.items():
            image_path = staging / name
            if image_path.is_symlink():
                raise ValueError(f"Invalid BTC v23 review PNG: {name}")
            data = image_path.read_bytes()
            if not data.startswith(b"\x89PNG\r\n\x1a\n") or sha256(data).hexdigest() != digest:
                raise ValueError(f"Invalid BTC v23 review PNG: {name}")
        evidence = {
            "schema": PNG_SCHEMA, "model": "v23", "release_sha256": release,
            "evidence_sha256": evidence_sha256, "slippage_bps": 2, "images": images,
        }
        (staging / "manifest.json").write_text(json.dumps(evidence, sort_keys=True) + "\n", encoding="utf-8")
        (staging / "report.json").write_text(result.stdout, encoding="utf-8")
        staging.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--reference-release", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--replay-source", type=Path, required=True)
    parser.add_argument("--as-of", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--review-font-dir", type=Path, help="Noto CJK font directory for isolated review PNG rendering")
    parser.add_argument("--training-method", choices=("replace", "preserve-protection", "hold-until-recovered",
                                                        "hold-until-price-confirmed"),
                        default="replace")
    options = parser.parse_args()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", options.image):
        parser.error("the research image must be pinned by its immutable ID")
    destination = options.output.absolute()
    if destination.exists() or destination.parent.resolve(strict=True) != destination.parent:
        parser.error("research output must be a new directory in its existing work root")
    fonts = options.review_font_dir
    if fonts is not None:
        fonts = fonts.resolve(strict=True)
        if not fonts.is_dir() or not (fonts / "NotoSansCJK-Regular.ttc").is_file():
            parser.error("review font directory must contain NotoSansCJK-Regular.ttc")
    sandbox = [
        "docker", "run", "--rm", "--read-only",
        "--cpus", ".75", "--cpu-shares", "128", "--memory", "2g", "--memory-swap", "2g", "--pids-limit", "96",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m",
        "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONPATH=/code:/code/scripts",
        "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1", "-e", "MKL_NUM_THREADS=1",
        "--user", "0:0",
    ]
    for source, target in ((options.source_dir, "/code"), (options.replay_source, "/replay")):
        resolved = source.resolve(strict=True)
        if not resolved.is_dir():
            parser.error(f"{target} input must be a directory")
        sandbox += ["--mount", f"type=bind,source={resolved},target={target},readonly"]
    reference = options.reference_release.resolve(strict=True)
    if not reference.is_dir():
        parser.error("/reference input must be a directory")
    arguments = [
        *sandbox, "--network", "bridge", "--mount", f"type=bind,source={reference},target=/reference,readonly",
        "--mount", f"type=bind,source={destination.parent},target=/output",
        "--entrypoint", "python", options.image, "-B", "/code/scripts/train_btc_v23_weekly.py",
        "--reference-release", "/reference", "--reference-sha256", options.reference_sha256,
        "--replay-source", "/replay", "--as-of", str(options.as_of), "--devices", "cpu",
        "--workers", "2", "--threads", "1", "--output", f"/output/{destination.name}",
        "--training-method", options.training_method,
    ]
    subprocess.run(arguments, check=True)
    if fonts is not None:
        render_review_pngs(destination, fonts, sandbox, options.image)


if __name__ == "__main__":
    main()
