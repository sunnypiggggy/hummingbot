"""Bounded public transport preflight for a frozen ETH maker research cohort.

This observer has no broker, account credentials, order API, trading loop, or
invented fills. It records what a future causal paper execution experiment can
observe, and explicitly cannot manufacture daily decisions before their time.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import urlopen


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class PublicClient:
    ALLOWED = {"time", "exchangeInfo", "depth"}

    def __init__(self, output):
        self.output = Path(output)
        self.requests = []

    def get(self, endpoint, **params):
        if endpoint not in self.ALLOWED:
            raise ValueError("Only the three explicit public market endpoints are admitted")
        query = urlencode(params)
        url = "https://data-api.binance.vision/api/v3/" + endpoint + ("?" + query if query else "")
        received_before = time.time_ns()
        with urlopen(url, timeout=15) as response:
            data = json.load(response)
            status = response.status
        record = {"endpoint": endpoint, "arguments": params, "http_status": status,
                  "receive_before_ns": received_before, "receive_after_ns": time.time_ns(),
                  "data": data, "method": "GET", "api_key_used": False}
        file = self.output / f"request_{len(self.requests):04d}_{endpoint}.json"
        write(file, record)
        self.requests.append({"path": file.name, "sha256": sha(file), "endpoint": endpoint})
        return data


class PublicBook:
    """Binance U/u/lastUpdateId consistency, without a queue-priority claim."""
    def __init__(self):
        self.last = None
        self.bids, self.asks = {}, {}
        self.synced = False

    def snapshot(self, data):
        self.last = int(data["lastUpdateId"])
        self.bids = {Decimal(p): Decimal(q) for p, q in data["bids"] if Decimal(q) > 0}
        self.asks = {Decimal(p): Decimal(q) for p, q in data["asks"] if Decimal(q) > 0}
        self.synced = False

    def update(self, data):
        if self.last is None:
            raise ValueError("A public depth snapshot is required")
        lower, upper = int(data["U"]), int(data["u"])
        if upper <= self.last:
            return False
        if not lower <= self.last + 1 <= upper:
            self.synced = False
            raise ValueError("Depth sequence gap; no fill inference is permitted")
        for table, key in ((self.bids, "b"), (self.asks, "a")):
            for price, quantity in data[key]:
                price, quantity = Decimal(price), Decimal(quantity)
                if price <= 0 or quantity < 0:
                    raise ValueError("Invalid public price/quantity")
                if quantity:
                    table[price] = quantity
                else:
                    table.pop(price, None)
        self.last, self.synced = upper, True
        if not self.bids or not self.asks or max(self.bids) >= min(self.asks):
            self.synced = False
            raise ValueError("Incomplete or crossed public book")
        return True


def execute(root, source_study, protocol_sha256, seconds=120):
    import websocket

    root, source_study = Path(root), Path(source_study)
    if sha(root / "protocol.json") != protocol_sha256:
        raise ValueError("Research protocol bytes changed")
    protocol = read(root / "protocol.json")
    if seconds != protocol["maker_forward"]["bounded_capture_pilot_seconds"]:
        raise ValueError("Use the prespecified bounded pilot duration")
    output = root / "maker_pilot"
    output.mkdir(parents=True, exist_ok=False)
    models = []
    for seed in range(30):
        folder = source_study / "models" / "sac" / f"seed{seed}"
        manifest = read(folder / "manifest.json")
        model = folder / manifest["model_file"]
        if manifest["trained_symbol"] != "ETHUSDT" or sha(model) != manifest["model_sha256"]:
            raise ValueError("Frozen source model identity failed")
        models.append({"seed": seed, "path": str(model), "sha256": sha(model),
                       "manifest_sha256": sha(folder / "manifest.json")})
    write(output / "frozen_models.json", models)
    client = PublicClient(output)
    clock = client.get("time")
    venue_ms = int(clock["serverTime"])
    venue_now = datetime.fromtimestamp(venue_ms / 1000, timezone.utc)
    first_day = (venue_now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    info = client.get("exchangeInfo", symbol="ETHFDUSD")
    if len(info["symbols"]) != 1 or info["symbols"][0]["symbol"] != "ETHFDUSD":
        raise ValueError("Unexpected public market identity")
    symbol = info["symbols"][0]
    if symbol["status"] != "TRADING" or "LIMIT_MAKER" not in symbol["orderTypes"]:
        raise ValueError("Public market is not eligible for the intended future maker study")
    write(output / "market_preflight.json", {"symbol": "ETHFDUSD", "public_rules": symbol,
        "server_time": venue_ms, "venue_observed_at_utc": venue_now.isoformat(),
        "first_possible_daily_decision_utc": first_day.isoformat(),
        "actual_account_commission_verified": False, "models": len(models)})

    counts = Counter()
    failures, first_event, last_event, last_trade = [], None, None, None
    observed_first, observed_last = None, None
    book = PublicBook()
    path = output / "public_events.jsonl.gz"
    url = "wss://data-stream.binance.vision/stream?streams=ethfdusd@depth@100ms/ethfdusd@aggTrade"
    started = utc_now()
    began = time.monotonic()
    until = began + seconds
    ws = None
    try:
        ws = websocket.create_connection(url, timeout=5)
        snapshot = client.get("depth", symbol="ETHFDUSD", limit=1000)
        book.snapshot(snapshot)
        with gzip.open(path, "xt", encoding="utf-8") as out:
            while time.monotonic() < until:
                try:
                    message = json.loads(ws.recv())
                except websocket.WebSocketTimeoutException:
                    counts["receive_timeouts"] += 1
                    continue
                received = time.time_ns()
                data = message["data"]
                kind = data.get("e")
                exchange_ms = int(data["E"])
                row = {"received_at_ns": received, "exchange_event_ms": exchange_ms,
                       "stream": message["stream"], "data": data}
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
                first_event = exchange_ms if first_event is None else first_event
                last_event = exchange_ms
                observed_first = received if observed_first is None else observed_first
                observed_last = received
                counts["events"] += 1
                counts[str(kind)] += 1
                if kind == "depthUpdate":
                    try:
                        if book.update(data):
                            counts["synchronized_depth_updates"] += 1
                    except ValueError:
                        counts["depth_gaps_or_invalid_book"] += 1
                        book.snapshot(client.get("depth", symbol="ETHFDUSD", limit=1000))
                elif kind == "aggTrade":
                    trade_id = int(data["a"])
                    if last_trade is not None and trade_id != last_trade + 1:
                        counts["trade_sequence_gaps"] += 1
                    last_trade = trade_id
    except Exception as error:
        failures.append({"at": utc_now(), "error_type": type(error).__name__, "detail": str(error)[:240]})
    finally:
        if ws is not None:
            ws.close()
    passed = bool(counts["aggTrade"] and counts["synchronized_depth_updates"] and not failures
                  and not counts["depth_gaps_or_invalid_book"] and not counts["trade_sequence_gaps"])
    receipt = {"schema": "frozen-eth-maker-public-transport-preflight-v1", "passed": passed,
        "started_at_utc": started, "finished_at_utc": utc_now(), "elapsed_seconds": time.monotonic() - began,
        "source_sha256": sha(__file__), "protocol_sha256": protocol_sha256,
        "scope": "bounded market transport preflight; no daily strategy execution engine was started",
        "symbol": "ETHFDUSD", "capital_fdusd_per_future_account": 200, "models": 30,
        "primary_seed": 0, "first_possible_daily_decision_utc": first_day.isoformat(),
        "counts": dict(counts), "failures": failures, "requests": client.requests,
        "first_exchange_event_ms": first_event, "last_exchange_event_ms": last_event,
        "first_received_ns": observed_first, "last_received_ns": observed_last,
        "events_path": path.name if path.exists() else None,
        "events_sha256": sha(path) if path.exists() else None,
        "frozen_models_sha256": sha(output / "frozen_models.json"),
        "mature_daily_decisions": 0, "eligible_intents": 0, "simulated_orders": 0, "simulated_fills": 0,
        "intent_completion_rate": None, "quantity_completion_rate": None,
        "net_return": None, "max_drawdown": None, "queue_identified": False,
        "account_commission_verified": False, "future_observation_horizon_days_planned": 30,
        "future_continuous_runner_started": False, "training_performed": False,
        "private_requests": 0, "real_orders": 0, "deployment_performed": False}
    write(output / "receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--source-study", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--seconds", type=int, default=120)
    args = parser.parse_args()
    result = execute(args.root, args.source_study, args.protocol_sha256, args.seconds)
    print(json.dumps({key: result[key] for key in ("passed", "elapsed_seconds", "counts", "failures", "mature_daily_decisions")}))
    raise SystemExit(0 if result["passed"] else 1)
