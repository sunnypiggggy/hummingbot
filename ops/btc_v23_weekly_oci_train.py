"""Run weekly research in a capped container with public BTC market access."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--reference-release", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--replay-source", type=Path, required=True)
    parser.add_argument("--as-of", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--training-method", choices=("replace", "preserve-protection", "hold-until-recovered",
                                                        "hold-until-price-confirmed"),
                        default="replace")
    options = parser.parse_args()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", options.image):
        parser.error("the research image must be pinned by its immutable ID")
    destination = options.output.absolute()
    if destination.exists() or destination.parent.resolve(strict=True) != destination.parent:
        parser.error("research output must be a new directory in its existing work root")
    readonly = (
        (options.source_dir, "/code"),
        (options.reference_release, "/reference"),
        (options.replay_source, "/replay"),
    )
    arguments = [
        "docker", "run", "--rm", "--network", "bridge", "--read-only",
        "--cpus", ".75", "--cpu-shares", "128", "--memory", "2g", "--memory-swap", "2g", "--pids-limit", "96",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m",
        "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONPATH=/code:/code/scripts",
        "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1", "-e", "MKL_NUM_THREADS=1",
        "--user", "0:0",
    ]
    for source, target in readonly:
        resolved = source.resolve(strict=True)
        if not resolved.is_dir():
            parser.error(f"{target} input must be a directory")
        arguments += ["--mount", f"type=bind,source={resolved},target={target},readonly"]
    arguments += ["--mount", f"type=bind,source={destination.parent},target=/output",
                  "--entrypoint", "python", options.image, "-B", "/code/scripts/train_btc_v23_weekly.py",
                  "--reference-release", "/reference", "--reference-sha256", options.reference_sha256,
                  "--replay-source", "/replay", "--as-of", str(options.as_of), "--devices", "cpu",
                  "--workers", "2", "--threads", "1", "--output", f"/output/{destination.name}",
                  "--training-method", options.training_method]
    subprocess.run(arguments, check=True)


if __name__ == "__main__":
    main()
