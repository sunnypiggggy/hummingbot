"""Read an independent, release-pinned BTC exit signal beside the v22 contract."""

from __future__ import annotations

import json
from pathlib import Path
import re
import time


SCHEMA = "btc-v23-guard/1"
HOUR = 3600
DELAY = 300
MAX_HEARTBEAT_AGE = 90
TARGETS = {"grid": "BTC-FDUSD", "dca": "BTC-USDT"}


def eligible_hour(now):
    return (int(now) - DELAY) // HOUR * HOUR


def valid_release(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _decision(packet, release, strategy, target_hour):
    if (packet["schema"] != SCHEMA or packet["release_sha256"] != release
            or packet["source_pair"] != TARGETS["grid"] or packet["healthy"] is not True
            or type(packet["signal_ts"]) is not int or packet["signal_ts"] != target_hour
            or (strategy == "grid" and type(packet["effective_ts"]) is not int)
            or packet["effective_ts"] != target_hour + DELAY):
        raise ValueError("invalid v23 decision")
    risk_off = packet["risk_off"][strategy]
    began = packet["episode_start"][strategy]
    if (type(risk_off) is not bool or (risk_off and (
            type(began) is not int or began > target_hour or began % HOUR)) or (not risk_off and began is not None)):
        raise ValueError("invalid v23 exit episode")
    return risk_off, began


def read_v23_buy_gate(native_path, strategy, pair, *, now=None):
    if pair != TARGETS[strategy]:
        return {"enabled": False, "buy_enabled": True, "reason": "outside_btc_scope"}
    path = Path(native_path).parent / "btc_v23"
    try:
        activation = json.loads((path / "activation.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"enabled": False, "buy_enabled": True, "reason": "v23_disabled"}
    except (OSError, ValueError):
        return {"enabled": True, "healthy": False, "buy_enabled": False, "reason": "v23_activation_unavailable"}
    if not isinstance(activation, dict) or activation.get("schema") != SCHEMA:
        return {"enabled": True, "healthy": False, "buy_enabled": False, "reason": "v23_activation_invalid"}
    if activation.get("enabled") is False:
        return {"enabled": False, "buy_enabled": True, "reason": "v23_disabled"}
    release = activation.get("release_sha256")
    result = {"enabled": True, "healthy": False, "buy_enabled": False, "release_sha256": release}
    if (activation.get("enabled") is not True or activation.get("action") != "liquidate_owned"
            or not valid_release(release)):
        return {**result, "reason": "v23_activation_invalid"}
    if now is None and strategy == "dca":
        now = time.time()
    provenance = {}
    try:
        gate = json.loads((path / "signal.json").read_text(encoding="utf-8"))
        if now is None:
            now = time.time()
        generated = gate["generated_at"]
        signal_ts = gate["signal_ts"]
        target_hour = eligible_hour(now)
        if (type(generated) is not int or not 0 <= now - generated <= MAX_HEARTBEAT_AGE
                or type(signal_ts) is not int or generated < signal_ts + DELAY):
            raise ValueError("unready v23 heartbeat")
        if signal_ts == target_hour:
            risk_off, began = _decision(gate, release, strategy, target_hour)
        elif strategy == "grid" and signal_ts == target_hour - HOUR:
            _decision(gate, release, strategy, signal_ts)
            staged = gate["next_signal"]
            prepared = staged["prepared_at"]
            if type(prepared) is not int or not target_hour <= prepared <= generated < target_hour + DELAY:
                raise ValueError("unready staged v23 Grid decision")
            risk_off, began = _decision(staged, release, strategy, target_hour)
            signal_ts = target_hour
            provenance["prepared_at"] = prepared
        else:
            raise ValueError("missing current v23 decision")
    except (OSError, ValueError, KeyError, TypeError):
        return {**result, "reason": "v23_signal_unavailable"}
    return {**result, **provenance, "healthy": True, "buy_enabled": not risk_off, "force_exit": risk_off,
            "signal_ts": signal_ts, "generated_at": generated,
            "event_id": f"{release}:{strategy}:{began}" if risk_off else None,
            "reason": "v23_btc_owned_exit" if risk_off else "v23_btc_buy_open"}
