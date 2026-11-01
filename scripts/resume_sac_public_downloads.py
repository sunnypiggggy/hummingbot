"""Continue interrupted verified public downloads, preserving every cached prefix."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import json
from pathlib import Path
import threading
import time
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--direct", action="store_true", help="Bypass environment proxy only for these public downloads")
    args = parser.parse_args()
    root = ROOT / "results/backtests/eth_fdusd_sac_200_20261031/container_acceptance"
    base, wheels = root / "base_cache", root / "wheels"
    def new_session():
        session = requests.Session()
        session.trust_env = False  # never load .netrc account credentials
        if not args.direct:
            session.proxies.update(requests.utils.get_environ_proxies("https://auth.docker.io"))
        return session

    def get_token():
        for attempt in range(8):
            try:
                with new_session() as session:
                    response = session.get("https://auth.docker.io/token", params={"service": "registry.docker.io",
                        "scope": "repository:hummingbot/hummingbot:pull", "_sac_nonce": str(time.time_ns())},
                        headers={"Cache-Control": "no-cache"}, timeout=(10, 20))
                    response.raise_for_status()
                    return response.json()["token"]
            except Exception:
                if attempt == 7:
                    raise RuntimeError("Public registry authentication unavailable; cache retained") from None
                time.sleep(min(8, attempt + 1))
    token = get_token()
    image = json.loads((base / "registry_manifest.json").read_text())
    objects = [{"url": "https://registry-1.docker.io/v2/hummingbot/hummingbot/blobs/" + item["digest"],
                "size": item["size"], "path": base / item["digest"].split(":")[1], "registry": True}
               for item in [image["config"], *image["layers"]]]
    objects += [{"url": item["url"], "size": item["size"], "path": wheels / item["filename"], "registry": False}
                for item in json.loads((wheels / "sources.json").read_text())]
    jobs, old_block = [], 8 * 1024 * 1024
    retained = 0
    for item in objects:
        if urlparse(item["url"]).hostname not in {"registry-1.docker.io", "files.pythonhosted.org", "download-r2.pytorch.org"}:
            raise ValueError("Unexpected source host")
        for start in range(0, item["size"], old_block):
            end = min(start + old_block, item["size"]) - 1
            part = item["path"].with_name(item["path"].name + f".part{start}")
            temp = part.with_suffix(part.suffix + ".tmp")
            if part.exists() and part.stat().st_size == end - start + 1:
                retained += part.stat().st_size
                continue
            if temp.exists():
                if temp.stat().st_size > end - start + 1:
                    raise ValueError("Cached prefix exceeds its verified range")
                retained += temp.stat().st_size
            jobs.append((item, start, end, part, temp))
    print(json.dumps({"pending_blocks": len(jobs), "retained_bytes": retained, "workers": args.workers}), flush=True)
    local = threading.local()

    def fetch(job):
        item, start, end, part, temp = job
        if not hasattr(local, "session"):
            local.session = new_session()
            local.token = token
        session = local.session
        offset = temp.stat().st_size if temp.exists() else 0
        while start + offset <= end:
            begin = start + offset
            finish = min(end, begin + 1024 * 1024 - 1)
            for attempt in range(8):
                try:
                    headers = {"Range": f"bytes={begin}-{finish}", "Cache-Control": "no-cache"}
                    if item["registry"]:
                        headers["Authorization"] = "Bearer " + local.token
                    url = item["url"] + (("?sac_range=" + str(begin) + "&sac_nonce=" + str(time.time_ns())) if item["registry"] else "")
                    with session.get(url, headers=headers, timeout=(15, 30), stream=True) as response:
                        if response.status_code == 401 and item["registry"]:
                            local.token = get_token()
                            raise ValueError("Anonymous registry token refreshed")
                        full = begin == 0 and finish == item["size"] - 1 and response.status_code == 200
                        if not full and (response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {begin}-{finish}/{item['size']}"):
                            raise ValueError("Public server did not honor range")
                        data = response.content
                        if len(data) != finish - begin + 1:
                            raise ValueError("Incomplete public range")
                    with temp.open("ab") as output:
                        output.write(data)
                    offset += len(data)
                    break
                except Exception:
                    if attempt == 7:
                        raise RuntimeError("Public range still unavailable; cached prefix retained") from None
                    time.sleep(min(8, 1 + attempt))
        temp.replace(part)
        return end - start + 1

    began = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, future in enumerate(as_completed([pool.submit(fetch, job) for job in jobs]), 1):
            future.result()
            if count % 4 == 0 or count == len(jobs):
                print(json.dumps({"completed_blocks": count, "pending_at_start": len(jobs),
                                  "elapsed_seconds": round(time.monotonic() - began, 1)}), flush=True)
    (root / "resumed_public_downloads.json").write_text(json.dumps({"completed": True, "retained_bytes": retained,
          "completed_blocks": len(jobs), "final_sha_verification_required": True}, indent=2) + "\n")


if __name__ == "__main__":
    main()
