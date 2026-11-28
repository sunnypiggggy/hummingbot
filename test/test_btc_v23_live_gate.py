import json

import pytest

from scripts.btc_v23_buy_guard import DELAY, HOUR, SCHEMA, read_v23_buy_gate


def test_only_current_authenticated_btc_signal_can_authorize_an_exit(tmp_path):
    native = tmp_path / "xgboost_risk_gate.json"
    signal = 500000 * HOUR
    now = signal + DELAY + 8
    release = "a" * 64
    control = tmp_path / "btc_v23"
    assert read_v23_buy_gate(native, "grid", "BTC-FDUSD", now=now)["buy_enabled"]
    control.mkdir()
    (control / "activation.json").write_text(json.dumps(dict(
        schema=SCHEMA, enabled=True, release_sha256=release, action="liquidate_owned",
    )), encoding="utf-8")
    packet = dict(schema=SCHEMA, release_sha256=release, source_pair="BTC-FDUSD", healthy=True,
                  signal_ts=signal, effective_ts=signal+DELAY, generated_at=now-1,
                  risk_off={"grid": True, "dca": False}, episode_start={"grid": signal-HOUR, "dca": None})
    target = control / "signal.json"
    target.write_text(json.dumps(packet), encoding="utf-8")
    grid = read_v23_buy_gate(native, "grid", "BTC-FDUSD", now=now)
    assert grid["force_exit"] and not grid["buy_enabled"]
    assert grid["event_id"] == f"{release}:grid:{signal-HOUR}"
    assert read_v23_buy_gate(native, "dca", "BTC-USDT", now=now)["buy_enabled"]
    assert read_v23_buy_gate(native, "grid", "ETH-FDUSD", now=now)["buy_enabled"]
    assert read_v23_buy_gate(native, "dca", "ETH-USDT", now=now)["buy_enabled"]
    for invalid in ({"release_sha256": "b" * 64}, {"healthy": False}, {"generated_at": now - 91},
                    {"episode_start": {"grid": signal+HOUR}}, {"risk_off": {"grid": "true"}}):
        target.write_text(json.dumps(packet | invalid), encoding="utf-8")
        rejected = read_v23_buy_gate(native, "grid", "BTC-FDUSD", now=now)
        assert not rejected["buy_enabled"] and not rejected.get("force_exit")


@pytest.fixture
def handoff(tmp_path):
    hour = 500000 * HOUR
    release = "a" * 64
    control = tmp_path / "btc_v23"
    control.mkdir()
    (control / "activation.json").write_text(json.dumps(dict(
        schema=SCHEMA, enabled=True, release_sha256=release, action="liquidate_owned",
    )), encoding="utf-8")
    packet = dict(schema=SCHEMA, release_sha256=release, source_pair="BTC-FDUSD", healthy=True,
                  signal_ts=hour-HOUR, effective_ts=hour-HOUR+DELAY, generated_at=hour+DELAY-1,
                  risk_off={"grid": False, "dca": False}, episode_start={"grid": None, "dca": None})
    staged = dict(packet, signal_ts=hour, effective_ts=hour+DELAY, prepared_at=hour+120,
                  risk_off={"grid": True, "dca": False}, episode_start={"grid": hour, "dca": None})
    del staged["generated_at"]
    packet["next_signal"] = staged

    def read(now, strategy="grid"):
        (control / "signal.json").write_text(json.dumps(packet), encoding="utf-8")
        pair = "BTC-FDUSD" if strategy == "grid" else "BTC-USDT"
        return read_v23_buy_gate(tmp_path / "native.json", strategy, pair, now=now)

    return hour, packet, read


def test_grid_handoff_uses_effective_hour_and_preserves_actual_heartbeat(handoff):
    hour, packet, read = handoff
    before = read(hour + DELAY - 0.01)
    assert before["buy_enabled"] and before["signal_ts"] == hour - HOUR
    selected = read(hour + DELAY)
    assert selected["healthy"] and selected["force_exit"] and selected["signal_ts"] == hour
    assert selected["prepared_at"] == hour + 120 and selected["generated_at"] == hour + DELAY - 1
    assert selected["event_id"] == f"{packet['release_sha256']}:grid:{hour}"
    assert read(hour + DELAY - 0.01, "dca")["buy_enabled"]
    assert not read(hour + DELAY, "dca")["healthy"]
    packet.update(signal_ts=hour, effective_ts=hour+DELAY, generated_at=hour+DELAY)
    assert read(hour + DELAY)["buy_enabled"]  # Current top-level supersedes the prepared value.
    packet["risk_off"]["grid"] = "invalid"
    assert not read(hour + DELAY)["healthy"]  # Never fall back from an invalid current decision.


def test_expired_handoff_cannot_renew_an_old_envelope_after_the_boundary(handoff):
    hour, packet, read = handoff
    last = packet["generated_at"]
    assert read(last + 90)["healthy"]
    assert not read(last + 91)["healthy"]
    packet["generated_at"] = hour + 1800
    assert not read(hour + 1801)["healthy"]


@pytest.mark.parametrize(("slot", "field", "replacement"), [
    ("outer", "schema", "other"), ("outer", "source_pair", "ETH-FDUSD"),
    ("outer", "healthy", False), ("outer", "release_sha256", "b"*64),
    ("outer", "heartbeat_offset", -91), ("outer", "heartbeat_offset", 1),
    ("outer", "signal_ts", False), ("outer", "next_signal", None),
    ("staged", "schema", "other"), ("staged", "source_pair", "BTC-USDT"),
    ("staged", "release_sha256", "b"*64), ("staged", "healthy", 1),
    ("staged", "signal_offset", -HOUR), ("staged", "signal_offset", HOUR),
    ("staged", "effective_offset", DELAY - 1),
    ("staged", "prepared_offset", -1), ("staged", "prepared_offset", DELAY),
    ("staged", "prepared_at", None), ("staged", "risk_off", {"grid": 0}),
    ("staged", "episode_start", {"grid": None}),
])
def test_invalid_handoff_never_authorizes_buy_or_exit(handoff, slot, field, replacement):
    hour, packet, read = handoff
    target = packet if slot == "outer" else packet["next_signal"]
    offsets = {"prepared_offset": "prepared_at", "signal_offset": "signal_ts",
               "effective_offset": "effective_ts", "heartbeat_offset": "generated_at"}
    if field in offsets:
        replacement += hour + (DELAY if field == "heartbeat_offset" else 0)
        field = offsets[field]
    target[field] = replacement
    result = read(hour + DELAY)
    assert result["enabled"] and not result["healthy"]
    assert not result["buy_enabled"] and not result.get("force_exit")
