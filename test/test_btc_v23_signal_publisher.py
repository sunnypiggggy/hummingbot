import json
from pathlib import Path
import sys
import threading

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import btc_v23_live as live
from btc_v23_buy_guard import DELAY, HOUR, SCHEMA


CLOSE = 500_000 * HOUR
RELEASE = "a" * 64


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


class Model:
    release_sha256 = RELEASE

    def __init__(self):
        self.calls = []
        self.fail = None

    def advance(self, hour):
        self.calls.append(hour)
        if self.fail == hour:
            raise ValueError("market unavailable")

    def decision(self, hour):
        active = hour == CLOSE
        return dict(schema=SCHEMA, release_sha256=RELEASE, source_pair="BTC-FDUSD", healthy=True,
                    signal_ts=hour, effective_ts=hour + DELAY, risk_off={"grid": active, "dca": False},
                    episode_start={"grid": hour if active else None, "dca": None})


def test_only_closed_candles_are_prepared_and_only_grid_sees_the_staged_hour():
    clock, model = Clock(CLOSE - 1), Model()
    publisher = live.SignalPublisher(model, True, clock)
    publisher.prepare()
    assert model.calls == [CLOSE - HOUR]
    legacy, grid = publisher.snapshots()
    assert grid == legacy and "next_signal" not in legacy

    clock.now = CLOSE
    publisher.prepare()
    for offset in (0, 27, DELAY - 1):
        clock.now = CLOSE + offset
        publisher.prepare()
        legacy, grid = publisher.snapshots()
        assert legacy == {**model.decision(CLOSE - HOUR), "generated_at": clock.now}
        assert grid == {**legacy, "next_signal": {**model.decision(CLOSE), "prepared_at": CLOSE}}
    clock.now = CLOSE + DELAY
    publisher.prepare()
    legacy, grid = publisher.snapshots()
    assert grid == legacy == {**model.decision(CLOSE), "generated_at": clock.now}
    assert model.calls == [CLOSE - HOUR, CLOSE]


def test_failed_preparation_preserves_legacy_then_fails_closed_until_retried():
    clock, model = Clock(CLOSE + 3), Model()
    model.fail = CLOSE
    publisher = live.SignalPublisher(model, True, clock)
    publisher.prepare()
    clock.now = CLOSE + DELAY - 1
    legacy, grid = publisher.snapshots()
    assert legacy == grid == {**model.decision(CLOSE - HOUR), "generated_at": clock.now}
    clock.now += 1
    legacy, grid = publisher.snapshots()
    assert legacy == grid and not legacy["healthy"] and legacy["reason"] == "ValueError"
    assert "risk_off" not in legacy and "signal_ts" not in legacy and "next_signal" not in grid
    model.fail = None
    publisher.prepare()
    assert publisher.snapshots()[0] == {**model.decision(CLOSE), "generated_at": clock.now}


def test_slow_inference_cannot_hold_the_heartbeat_and_late_decision_is_never_staged():
    clock, model = Clock(CLOSE - 1), Model()
    publisher = live.SignalPublisher(model, True, clock)
    publisher.prepare()
    started, finish = threading.Event(), threading.Event()
    advance = model.advance

    def wait_for_candle(hour):
        started.set()
        assert finish.wait(4)
        advance(hour)

    model.advance = wait_for_candle
    clock.now = CLOSE + 1
    thread = threading.Thread(target=publisher.prepare)
    thread.start()
    try:
        assert started.wait(3)
        clock.now = CLOSE + DELAY - 1
        legacy, grid = publisher.snapshots()
        assert legacy == grid and legacy["healthy"] and legacy["generated_at"] == clock.now
        clock.now += 1
        assert not publisher.snapshots()[1]["healthy"]
    finally:
        finish.set()
        thread.join(4)
    assert not thread.is_alive()
    legacy, grid = publisher.snapshots()
    assert legacy == grid == {**model.decision(CLOSE), "generated_at": clock.now}


@pytest.mark.parametrize("with_grid", [True, False])
def test_once_keeps_legacy_files_and_stdout_compatible(tmp_path, monkeypatch, capsys, with_grid):
    model = Model()
    monkeypatch.setattr(live, "FrozenSignal", lambda *_: model)
    cls = live.SignalPublisher
    monkeypatch.setattr(live, "SignalPublisher", lambda model, enabled: cls(model, enabled, Clock(CLOSE + 10)))
    normal, extra, grid = (tmp_path / name for name in ("dca.json", "second.json", "grid.json"))
    argv = ["signal", "--once", "--release", ".", "--release-sha256", RELEASE,
            "--output", str(normal), "--output", str(extra)]
    if with_grid:
        argv += ["--grid-output", str(grid)]
    monkeypatch.setattr(sys, "argv", argv)
    assert live.main() == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet == json.loads(normal.read_bytes()) == json.loads(extra.read_bytes())
    assert packet == {**model.decision(CLOSE - HOUR), "generated_at": CLOSE + 10}
    if with_grid:
        assert json.loads(grid.read_bytes()) == {**packet, "next_signal": {
            **model.decision(CLOSE), "prepared_at": CLOSE + 10,
        }}
        assert model.calls == [CLOSE - HOUR, CLOSE]
    else:
        assert model.calls == [CLOSE - HOUR]


def test_overlapping_legacy_and_grid_paths_rejected_before_model_load(tmp_path, monkeypatch):
    path = tmp_path / "signal.json"
    monkeypatch.setattr(sys, "argv", ["signal", "--release", ".", "--release-sha256", RELEASE,
                                    "--output", str(path), "--grid-output", str(path), "--once"])
    with pytest.raises(SystemExit) as result:
        live.main()
    assert result.value.code == 2 and not path.exists()


@pytest.fixture
def revisable_model(monkeypatch):
    market = pd.DataFrame({"volume": [10., 10., 10.]}, index=[CLOSE - HOUR, CLOSE, CLOSE + HOUR])
    model = live.FrozenSignal.__new__(live.FrozenSignal)
    model.release_sha256 = RELEASE
    model.seed = model.market = market.iloc[:1].copy()
    model.manifest = {"models": {name: {"fold": 1, "thresholds": {}} for name in ("weak", "backstop")},
                      "policy": {}}
    model.history = model.frozen_history = {
        name: pd.DataFrame({"score": [0.1], "fold": [1]}, index=model.seed.index)
        for name in ("weak", "backstop")
    }

    def state(_market, weak, _backstop, _policy):
        return pd.DataFrame({"grid": weak.score.ge(.5), "dca": weak.score.ge(.5)})

    monkeypatch.setattr(live, "decision_path", state)
    monkeypatch.setattr(live, "persistence_features", lambda frame: frame)
    monkeypatch.setattr(live, "btc_features", lambda frame: frame)
    model._score = lambda _name, matrix, times: matrix.loc[times, "volume"] / 100
    model.state = state(model.market, model.history["weak"], None, None)
    return model, market


def test_late_candle_correction_rebuilds_future_without_replacing_active_signal(revisable_model):
    model, market = revisable_model
    provisional = market.copy()
    provisional.at[CLOSE, "volume"] = 60
    model._fetch = lambda start, stop: provisional.loc[start:stop]
    clock = Clock(CLOSE + 1)
    publisher = live.SignalPublisher(model, True, clock)
    publisher.prepare()
    assert publisher.snapshots()[1]["next_signal"]["risk_off"] == {"grid": True, "dca": True}
    clock.now = CLOSE + DELAY
    active, _ = publisher.snapshots()
    assert active["signal_ts"] == CLOSE and active["risk_off"]["grid"] is True

    calls = []

    def fetch(start, stop):
        calls.append((start, stop))
        return market.loc[start:stop]

    model._fetch = fetch
    clock.now = CLOSE + HOUR + 3
    publisher.prepare()
    legacy, grid = publisher.snapshots()
    assert calls == [(CLOSE, CLOSE + HOUR), (CLOSE - HOUR, CLOSE + HOUR)]
    assert legacy == {**active, "generated_at": clock.now}
    assert grid["next_signal"]["risk_off"] == {"grid": False, "dca": False}
    pd.testing.assert_frame_equal(model.market, market)
    assert model.history["weak"].loc[CLOSE, "score"] == 0.1
    clock.now = CLOSE + HOUR + DELAY
    assert publisher.snapshots()[0]["signal_ts"] == CLOSE + HOUR
    assert publisher.snapshots()[0]["healthy"] is True


def test_correction_cannot_replace_signed_seed_and_failed_rebuild_leaves_cache_intact(revisable_model):
    model, market = revisable_model
    original = market.copy()
    original.at[CLOSE, "volume"] = 60
    model._fetch = lambda start, stop: original.loc[start:stop]
    model.advance(CLOSE)
    previous_market, previous_state = model.market, model.state
    conflicting = market.copy()
    conflicting.at[CLOSE - HOUR, "volume"] = 20
    model._fetch = lambda start, stop: conflicting.loc[start:stop]

    with pytest.raises(live.CandleOverlapError) as exc:
        model.advance(CLOSE + HOUR)
    assert exc.value.close_ts == CLOSE - HOUR
    assert model.market is previous_market and model.state is previous_state
    assert model.decision(CLOSE)["risk_off"]["grid"] is True


def test_frozen_incremental_scores_match_release_and_preserve_order(monkeypatch):
    root = ROOT / "results/backtests/v23_btc_persistence_20261122/live_liquidation_release"
    if not (root / "manifest.json").is_file():
        pytest.skip("local immutable reference release is unavailable")
    model = live.FrozenSignal(root, "ef131cf5370c6c3e866e7f5c6d0d00dd6133e98395e36fc4f2ea2718ff3600aa")
    expected = model.state.copy()
    cutoff = int(expected.index[-4])
    model.state = expected.loc[:cutoff]
    model.history = {key: frame.loc[:cutoff] for key, frame in model.history.items()}
    scored = []
    score = model._score

    def capture(name, matrix, times):
        scored.append((name, tuple(times)))
        return score(name, matrix, times)

    monkeypatch.setattr(model, "_score", capture)
    first = cutoff + HOUR
    last = cutoff + 3*HOUR
    model.advance(first)
    previous = model.decision(first)
    model.advance(last)
    model.advance(first)
    assert model.decision(first) == previous
    assert scored == [(family, batch) for batch in [(first,), (first + HOUR, last)]
                      for family in ("weak", "backstop")]
    pd.testing.assert_frame_equal(model.state, expected)
