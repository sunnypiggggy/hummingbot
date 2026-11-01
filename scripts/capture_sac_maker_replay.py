"""Record public market events and test maker scenarios. No keys or order APIs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sac_runtime.replay import replay_scenario


def public_get(path, params):
    from urllib.parse import urlencode
    if path not in {"ticker/bookTicker", "aggTrades"}:
        raise ValueError("Recorder endpoint is not an allowed public market query")
    url = "https://api.binance.com/api/v3/" + path + "?" + urlencode({"symbol": "ETHFDUSD", **params})
    with urlopen(url, timeout=10) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--output", type=Path, default=ROOT / "results/backtests/eth_fdusd_sac_200_20261031/maker_public_replay")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 300:
        parser.error("Capture duration must be 1..300 seconds")
    args.output.mkdir(parents=True, exist_ok=True)
    events, failures, cursor = [], [], None
    started, until = time.time(), time.monotonic() + args.seconds
    while time.monotonic() < until:
        try:
            book = public_get("ticker/bookTicker", {})
            events.append({"kind": "book", "observed_at_ms": int(time.time() * 1000), "data": book})
            rows = public_get("aggTrades", {"limit": 1000, **({"fromId": cursor} if cursor is not None else {})})
            for row in rows:
                events.append({"kind": "trade", "observed_at_ms": int(time.time() * 1000), "data": row})
            if rows:
                cursor = int(rows[-1]["a"]) + 1
        except Exception as error:
            failures.append({"at": time.time(), "error_type": type(error).__name__})
        time.sleep(min(2., max(0., until - time.monotonic())))
    event_file = args.output / "events.jsonl"
    event_file.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in events), encoding="utf-8")
    receipt = {"collected_at": datetime.now(timezone.utc).isoformat(), "symbol": "ETHFDUSD",
               "elapsed_seconds": time.time() - started, "events": len(events), "failures": failures,
               "events_sha256": hashlib.sha256(event_file.read_bytes()).hexdigest(),
               "private_requests": 0, "economic_requests": 0, "real_orders": 0,
               "historical_queue_reconstruction": False, "passed": False}
    try:
        receipt["scenarios"] = [replay_scenario(events, side=side) for side in ("BUY", "SELL")]
        receipt["passed"] = not failures and any(row["kind"] == "trade" for row in events)
    except Exception as error:
        receipt["error"] = f"{type(error).__name__}: {error}"
    (args.output / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": receipt["passed"], "events": len(events), "output": str(args.output), "failures": len(failures)}))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
