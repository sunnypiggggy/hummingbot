"""Parallel, SHA-verified download of the exact public SAC base image.

No credentials are read. An anonymous registry token is kept only in memory.
Downloaded bytes, manifest and image configuration must match the pinned OCI
digests before an optional local Docker load. Existing images are not removed.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "hummingbot/hummingbot"
INDEX = "sha256:e222f070d42814013fb5ea7fe537926f790b259512950369da1e15a69dcbd38f"
PLATFORM = "sha256:b73f05fef8c9a60a55596d19c743c318409b1bc32538165bfd0ac1d46a13e51b"
TAG = "hummingbot/hummingbot:version-2.16.0"
BASE = "https://registry-1.docker.io/v2/" + REPOSITORY


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return "sha256:" + value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/backtests/eth_fdusd_sac_200_20261031/container_acceptance/base_cache")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--load", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    auth = requests.get("https://auth.docker.io/token", params={"service": "registry.docker.io",
        "scope": "repository:" + REPOSITORY + ":pull"}, timeout=30)
    auth.raise_for_status()
    headers = {"Authorization": "Bearer " + auth.json()["token"],
        "Accept": "application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json"}

    def manifest(digest, name):
        response = requests.get(BASE + "/manifests/" + digest, headers=headers, timeout=30)
        response.raise_for_status()
        if "sha256:" + hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError("Registry manifest digest mismatch")
        (args.output / name).write_bytes(response.content)
        return response.json()

    index = manifest(INDEX, "registry_index.json")
    if not any(row["digest"] == PLATFORM and row["platform"].get("architecture") == "amd64"
               and row["platform"].get("os") == "linux" for row in index["manifests"]):
        raise ValueError("Pinned platform is not part of reviewed index")
    image = manifest(PLATFORM, "registry_manifest.json")
    descriptors = [image["config"], *image["layers"]]
    jobs, chunk_size = [], 8 * 1024 * 1024
    for item in descriptors:
        target = args.output / item["digest"].split(":")[1]
        if target.exists() and sha(target) == item["digest"]:
            continue
        for start in range(0, item["size"], chunk_size):
            end = min(start + chunk_size, item["size"]) - 1
            part = target.with_name(target.name + f".part{start}")
            if not part.exists() or part.stat().st_size != end - start + 1:
                jobs.append((item, start, end, part))

    def download(job):
        item, start, end, part = job
        for attempt in range(4):
            try:
                with requests.get(BASE + "/blobs/" + item["digest"],
                        headers={**headers, "Range": f"bytes={start}-{end}"},
                        timeout=(20, 45), stream=True) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{item['size']}":
                        raise ValueError("Registry did not honor verified byte range")
                    temporary = part.with_suffix(part.suffix + ".tmp")
                    with temporary.open("wb") as output:
                        for chunk in response.iter_content(256 * 1024):
                            output.write(chunk)
                    if temporary.stat().st_size != end - start + 1:
                        raise ValueError("Incomplete byte range")
                    temporary.replace(part)
                return end - start + 1
            except Exception:
                if attempt == 3:
                    raise RuntimeError("Public image range download failed; cached completed parts retained") from None
                time.sleep(1 + attempt)

    completed, began = 0, time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            completed += future.result()
            if count % 8 == 0 or count == len(jobs):
                print(json.dumps({"parts": count, "total_parts": len(jobs), "bytes": completed,
                                  "elapsed_seconds": round(time.monotonic() - began, 1)}), flush=True)
    for item in descriptors:
        target = args.output / item["digest"].split(":")[1]
        if not target.exists() or sha(target) != item["digest"]:
            with target.open("wb") as output:
                for start in range(0, item["size"], chunk_size):
                    with target.with_name(target.name + f".part{start}").open("rb") as part:
                        shutil.copyfileobj(part, output)
        if sha(target) != item["digest"]:
            raise ValueError("Reassembled image blob SHA mismatch")
    config_name = image["config"]["digest"].split(":")[1]
    config = json.loads((args.output / config_name).read_text())
    archive = args.output / "base-image.docker.tar"
    exported = [{"Config": config_name + ".json", "RepoTags": [TAG],
        "Layers": [item["digest"].split(":")[1] + "/layer.tar" for item in image["layers"]],
        "LayerSources": dict(zip(config["rootfs"]["diff_ids"], image["layers"]))}]
    with tarfile.open(archive, "w") as tar:
        payload = json.dumps(exported).encode()
        metadata = tarfile.TarInfo("manifest.json")
        metadata.size = len(payload)
        tar.addfile(metadata, io.BytesIO(payload))
        tar.add(args.output / config_name, arcname=config_name + ".json", recursive=False)
        for item in image["layers"]:
            digest = item["digest"].split(":")[1]
            tar.add(args.output / digest, arcname=digest + "/layer.tar", recursive=False)
    receipt = {"verified": True, "registry_index": INDEX, "platform_manifest": PLATFORM,
               "image_config": image["config"]["digest"], "layers": image["layers"],
               "archive_sha256": sha(archive), "loaded": False}
    if args.load:
        subprocess.run(["docker", "load", "--input", str(archive)], check=True)
        actual = json.loads(subprocess.check_output(["docker", "image", "inspect", TAG], text=True))[0]["Id"]
        if actual != image["config"]["digest"]:
            raise ValueError("Loaded image ID differs from pinned configuration")
        receipt["loaded"] = True
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"verified": True, "loaded": receipt["loaded"], "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
