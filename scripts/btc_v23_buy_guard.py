"""Read an independent, release-pinned BTC exit signal beside the v22 contract."""

from __future__ import annotations

import json
from pathlib import Path
import re
import time


SCHEMA = "btc-v23-guard/1"
WEEKLY_ACTIVE_SCHEMA = "btc-v23-weekly-active/1"
WEEKLY_SIGNALS_SCHEMA = "btc-v23-weekly-signals/1"
WEEKLY_READER_SCHEMA = "btc-v23-weekly-reader/1"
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


def read_weekly_activation(path, now):
    """Read the single release pointer shared by Grid and DCA."""
    try:
        value = json.loads((Path(path) / "active.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if (not isinstance(value, dict) or value.get("schema") != WEEKLY_ACTIVE_SCHEMA
            or value.get("source_pair") != TARGETS["grid"] or value.get("action") != "liquidate_owned"
            or not all(valid_release(value.get(key)) for key in (
                "release_sha256", "baseline_release_sha256", "authorization_sha256",
            ))
            or value["release_sha256"] == value["baseline_release_sha256"]
            or type(value.get("activated_at")) is not int or not 0 < value["activated_at"] <= now):
        raise ValueError("invalid weekly v23 activation")
    return value


def read_weekly_signals(path, release):
    """Return the two packets from a single atomic publisher snapshot."""
    if not valid_release(release):
        raise ValueError("invalid weekly v23 release")
    payload = json.loads((Path(path) / release / "signals.json").read_text(encoding="utf-8"))
    if (not isinstance(payload, dict) or payload.get("schema") != WEEKLY_SIGNALS_SCHEMA
            or payload.get("release_sha256") != release):
        raise ValueError("wrong weekly v23 signal bundle")
    grid, dca = payload.get("grid"), payload.get("dca")
    if (not isinstance(grid, dict) or not isinstance(dca, dict)
            or "next_signal" in dca or {k: v for k, v in grid.items() if k != "next_signal"} != dca):
        raise ValueError("divergent weekly v23 packets")
    return {"grid": grid, "dca": dca}


def read_v23_decision(gate, release, strategy, now):
    generated = gate["generated_at"]
    signal_ts = gate["signal_ts"]
    target_hour = eligible_hour(now)
    if (type(generated) is not int or not 0 <= now - generated <= MAX_HEARTBEAT_AGE
            or type(signal_ts) is not int or generated < signal_ts + DELAY):
        raise ValueError("unready v23 heartbeat")
    provenance = {}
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
    return {**provenance, "healthy": True, "buy_enabled": not risk_off, "force_exit": risk_off,
            "signal_ts": signal_ts, "generated_at": generated,
            "event_id": f"{release}:{strategy}:{began}" if risk_off else None,
            "reason": "v23_btc_owned_exit" if risk_off else "v23_btc_buy_open"}


def read_v23_buy_gate(native_path, strategy, pair, *, now=None, weekly_root=None):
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
    weekly_root = path / "weekly" if weekly_root is None else weekly_root
    reader_checked_at = time.time() if now is None else now
    result.update(weekly_reader_schema=WEEKLY_READER_SCHEMA,
                  weekly_reader_checked_at=int(reader_checked_at),
                  weekly_activation_path=str(Path(weekly_root).absolute() / "active.json"))
    try:
        weekly = read_weekly_activation(weekly_root, reader_checked_at)
    except (OSError, ValueError, KeyError, TypeError):
        return {**result, "reason": "v23_activation_invalid"}
    if weekly is not None:
        release = weekly["release_sha256"]
        result.update(release_sha256=release)
    try:
        if weekly is None:
            gate = json.loads((path / "signal.json").read_text(encoding="utf-8"))
        else:
            gate = read_weekly_signals(weekly_root, release)[strategy]
        return {**result, **read_v23_decision(gate, release, strategy, time.time() if now is None else now)}
    except (OSError, ValueError, KeyError, TypeError):
        return {**result, "reason": "v23_signal_unavailable"}
