"""Stage exact public CPU wheels with parallel ranges and an offline hash lock."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.parse import unquote, urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/backtests/eth_fdusd_sac_200_20261031/container_acceptance/wheels")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--offline", action="store_true", help="Reverify cached wheels and regenerate a canonical LF hash lock")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    text = (ROOT / "docker/sac-cpu-requirements.lock").read_text()
    pins = re.findall(r"^([a-zA-Z0-9-]+)==([^\s]+)$", text, re.M)
    torch_urls = re.findall(r"torch @ (https://\S+) ;", text)
    if args.offline:
        receipt = json.loads((args.output / "receipt.json").read_text())
        if receipt["source_lock_sha256"] != hashlib.sha256(text.encode()).hexdigest():
            raise ValueError("Offline wheel cache belongs to a different source lock")
        expected = {package.lower() + "==" + version for package, version in pins} | {"torch==2.14.0+cpu"}
        actual = {item["package"].lower() + "==" + item["version"] for item in receipt["files"]}
        if actual != expected:
            raise ValueError("Cached dependency versions differ from declared pins")
        grouped = {}
        for item in receipt["files"]:
            if file_sha(args.output / item["filename"]) != item["sha256"]:
                raise ValueError("Cached CPU wheel SHA mismatch")
            grouped.setdefault(item["package"] + "==" + item["version"], []).append(item["sha256"])
        lock = "\n".join(key + " " + " ".join("--hash=sha256:" + value for value in values)
                         for key, values in sorted(grouped.items())) + "\n"
        (args.output / "requirements.hashed.lock").write_bytes(lock.encode())
        receipt["requirements_sha256"] = file_sha(args.output / "requirements.hashed.lock")
        receipt["offline_reverified"] = True
        (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"passed": True, "offline_reverified": True, "wheels": len(receipt["files"])}), flush=True)
        return
    wheels = []
    for item in torch_urls:
        url, expected = item.split("#sha256=")
        response = requests.head(url, allow_redirects=True, timeout=30)
        response.raise_for_status()
        wheels.append({"package": "torch", "version": "2.14.0+cpu", "url": url,
                       "filename": unquote(Path(urlparse(url).path).name),
                       "sha256": expected, "size": int(response.headers["Content-Length"])})

    def package_metadata(pin):
        package, version = pin
        response = requests.get(f"https://pypi.org/pypi/{package}/{version}/json", timeout=30)
        response.raise_for_status()
        files = [row for row in response.json()["urls"] if row["packagetype"] == "bdist_wheel"]
        pure = [row for row in files if row["filename"].endswith("-none-any.whl")]
        chosen = pure[:1]
        if not chosen:
            for abi in ("cp312", "cp313", "cp314"):
                compatible = [row for row in files if f"-{abi}-{abi}-" in row["filename"]
                              and "manylinux" in row["filename"] and row["filename"].endswith("x86_64.whl")]
                if not compatible:
                    raise ValueError(f"Missing approved Linux CPU wheel for {package}/{abi}")
                chosen.append(sorted(compatible, key=lambda row: row["filename"])[0])
        return [{"package": package, "version": version, "filename": row["filename"],
                 "url": row["url"], "sha256": row["digests"]["sha256"], "size": row["size"]} for row in chosen]

    with ThreadPoolExecutor(max_workers=8) as pool:
        for result in pool.map(package_metadata, pins):
            wheels.extend(result)
    (args.output / "sources.json").write_text(json.dumps(wheels, indent=2) + "\n")
    jobs, block = [], 8 * 1024 * 1024
    for item in wheels:
        target = args.output / item["filename"]
        if target.exists() and file_sha(target) == item["sha256"]:
            continue
        for start in range(0, item["size"], block):
            end = min(start + block, item["size"]) - 1
            part = target.with_name(target.name + f".part{start}")
            if not part.exists() or part.stat().st_size != end - start + 1:
                jobs.append((item, start, end, part))

    def fetch(job):
        item, start, end, part = job
        for attempt in range(4):
            try:
                with requests.get(item["url"], headers={"Range": f"bytes={start}-{end}"},
                                  timeout=(20, 45), stream=True) as response:
                    full = start == 0 and end == item["size"] - 1 and response.status_code == 200
                    if not full and (response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{item['size']}"):
                        raise ValueError("Public file server did not honor range")
                    temporary = part.with_suffix(part.suffix + ".tmp")
                    with temporary.open("wb") as output:
                        for chunk in response.iter_content(256 * 1024):
                            output.write(chunk)
                    if temporary.stat().st_size != end - start + 1:
                        raise ValueError("Incomplete CPU wheel range")
                    temporary.replace(part)
                    return end - start + 1
            except Exception:
                if attempt == 3:
                    raise RuntimeError("CPU wheel download failed; completed parts retained") from None
                time.sleep(1 + attempt)

    count_bytes, began = 0, time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, future in enumerate(as_completed([pool.submit(fetch, job) for job in jobs]), 1):
            count_bytes += future.result()
            if count % 8 == 0 or count == len(jobs):
                print(json.dumps({"parts": count, "total_parts": len(jobs), "bytes": count_bytes,
                                  "elapsed_seconds": round(time.monotonic() - began, 1)}), flush=True)
    by_package = {}
    for item in wheels:
        target = args.output / item["filename"]
        if not target.exists() or file_sha(target) != item["sha256"]:
            with target.open("wb") as output:
                for start in range(0, item["size"], block):
                    output.write(target.with_name(target.name + f".part{start}").read_bytes())
        if file_sha(target) != item["sha256"]:
            raise ValueError("CPU wheel SHA mismatch: " + item["filename"])
        key = item["package"] + "==" + item["version"]
        by_package.setdefault(key, []).append(item["sha256"])
    lock = "\n".join(key + " " + " ".join("--hash=sha256:" + value for value in hashes)
                     for key, hashes in sorted(by_package.items())) + "\n"
    (args.output / "requirements.hashed.lock").write_bytes(lock.encode())
    receipt = {"passed": True, "wheels": len(wheels), "source_lock_sha256": hashlib.sha256(text.encode()).hexdigest(),
               "requirements_sha256": hashlib.sha256(lock.encode()).hexdigest(), "files": wheels,
               "python_versions": ["3.12", "3.13", "3.14"], "cpu_only": True}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"passed": True, "wheels": len(wheels), "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
