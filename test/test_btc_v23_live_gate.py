import json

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
