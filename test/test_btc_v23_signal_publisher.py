import json
from pathlib import Path
import shutil
import sys
import threading

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import btc_v23_live as live
from btc_v23_buy_guard import DELAY, HOUR, SCHEMA
from btc_v23_policy import STABLE_OR_REBOUND, anchored_protection_path, bounded_state, price_confirmed_recovery


CLOSE = 500_000 * HOUR
RELEASE = "a" * 64
FIXED_ROOT = ROOT / "results/backtests/v23_btc_persistence_20261122/live_liquidation_release"
FIXED_RELEASE = "ef131cf5370c6c3e866e7f5c6d0d00dd6133e98395e36fc4f2ea2718ff3600aa"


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


def test_weekly_snapshot_keeps_both_consumer_signals_in_one_file(tmp_path, monkeypatch, capsys):
    model = Model()
    monkeypatch.setattr(live, "FrozenSignal", lambda *_: model)
    cls = live.SignalPublisher
    monkeypatch.setattr(live, "SignalPublisher", lambda model, enabled: cls(model, enabled, Clock(CLOSE + 10)))
    destination = tmp_path / "signals.json"
    monkeypatch.setattr(sys, "argv", ["signal", "--release", ".", "--release-sha256", RELEASE,
                                    "--once", "--combined-output", str(destination)])
    assert live.main() == 0
    snapshot = json.loads(destination.read_bytes())
    assert snapshot["schema"] == live.WEEKLY_SIGNALS_SCHEMA and snapshot["release_sha256"] == RELEASE
    assert snapshot["dca"] == json.loads(capsys.readouterr().out) == {
        **model.decision(CLOSE - HOUR), "generated_at": CLOSE + 10,
    }
    assert snapshot["grid"] == {**snapshot["dca"], "next_signal": {
        **model.decision(CLOSE), "prepared_at": CLOSE + 10,
    }}
    assert list(tmp_path.iterdir()) == [destination]


def test_weekly_publisher_cannot_write_legacy_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["signal", "--release", ".", "--release-sha256", RELEASE,
                                    "--combined-output", str(tmp_path / "signals.json"),
                                    "--output", str(tmp_path / "signal.json")])
    with pytest.raises(SystemExit) as result:
        live.main()
    assert result.value.code == 2 and not list(tmp_path.iterdir())


@pytest.fixture
def revisable_model(monkeypatch):
    market = pd.DataFrame({"volume": [10., 10., 10.]}, index=[CLOSE - HOUR, CLOSE, CLOSE + HOUR])
    model = live.FrozenSignal.__new__(live.FrozenSignal)
    model.release_sha256 = RELEASE
    model.anchor = None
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
    if not (FIXED_ROOT / "manifest.json").is_file():
        pytest.skip("local immutable reference release is unavailable")
    model = live.FrozenSignal(FIXED_ROOT, FIXED_RELEASE)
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


def test_anchored_policy_delays_each_recovery_by_at_most_one_hour():
    hours = [CLOSE + i * HOUR for i in range(7)]
    fixed = pd.DataFrame({"grid": [False, True, False, False, True, False, False],
                          "dca": [False, False, True, False, False, False, False]}, index=hours)
    challenger = pd.DataFrame({"grid": [True, False, True, True, False, False, True],
                               "dca": [True, True, False, True, True, False, True],
                               "previous_pause": [False] * 7}, index=hours)
    close = pd.Series(100.0, index=[CLOSE + i * HOUR for i in range(-96, len(hours))])
    close.loc[hours[2:4]] = 90.0

    combined = anchored_protection_path(challenger, fixed, close)

    assert list(combined.grid) == [False, True, True, False, True, False, False]
    assert list(combined.dca) == [False, False, True, True, False, False, False]
    assert list(combined.challenger_grid) == list(challenger.grid)
    assert list(combined.anchor_dca) == list(fixed.dca)
    assert list(combined.previous_pause) == list(challenger.previous_pause)
    assert "anchor_grid" not in challenger and "challenger_dca" not in fixed


def test_weak_protection_can_require_consecutive_recovery_without_an_expiry():
    breaks = [False] * 222
    breaks[0] = breaks[217] = breaks[218] = True
    eligible = [True] * len(breaks)
    eligible[217] = False
    recovered = [False] * 121 + [True] * 47 + [False] + [True] * 48 + [False] * 5

    legacy = bounded_state(breaks, recovered, 48, 120, eligible=eligible)
    held = bounded_state(breaks, recovered, 48, None, eligible=eligible)

    assert legacy[:120].all() and not legacy[120]
    assert held[:216].all()
    assert list(held[216:]) == [False, False, True, True, True, True]


def test_supplemental_confirmation_waits_for_deadline_and_fresh_break_renews_protection():
    breaks = [True, False, False, True, False, False, False, False]
    eligible = [True] + [False] * 7
    stabilized = [False, True, False, True, False, True, True, False]

    held = bounded_state(breaks, [False] * 8, 48, 3, eligible=eligible, expiry_recovery=stabilized)

    assert list(held) == [True, True, True, True, True, True, False, False]
    ordinary = bounded_state([True, False, False], [False, True, True], 2, 120, expiry_recovery=[False] * 3)
    assert list(ordinary) == [True, True, False]
    late = bounded_state([True] + [False] * 4, [False] * 5, 48, 2,
                         expiry_recovery=[False, False, False, True, False])
    assert list(late) == [True, True, True, False, False]


def test_price_confirmation_requires_two_hours_in_one_rule_and_scores_below_q95():
    hours = [CLOSE + i * HOUR for i in range(83)]
    market = pd.DataFrame({"close": [100.] * 83, "low": [100.] * 83}, index=hours)
    market.loc[hours[76], "close"] = 108.
    market.loc[hours[80]:, "close"] = [102., 101., 101.1]
    scores = pd.DataFrame({"score": [.5] * 3, "q95": [.6] * 3}, index=hours[80:])

    assert list(price_confirmed_recovery(market, scores, 4)) == [False, False, True]
    scores.loc[hours[81], "score"] = .6
    assert not price_confirmed_recovery(market, scores, 4).any()


def test_rebound_requires_a_close_strictly_above_the_prior_support():
    hours = [CLOSE + i * HOUR for i in range(81)]
    market = pd.DataFrame({"close": [105.] * 81, "low": [100.] * 81}, index=hours)
    market.loc[hours[50]:, "low"] = 103.
    market.loc[hours[79]:, "close"] = 103.
    scores = pd.DataFrame({"score": [.5, .5], "q95": [.6, .6]}, index=hours[79:])

    assert not price_confirmed_recovery(market, scores, 4).any()
    market.loc[hours[79]:, "close"] = 103.1
    assert list(price_confirmed_recovery(market, scores, 4)) == [False, True]


@pytest.mark.parametrize(("recovery_close", "delays"), [(90.0, True), (100.0, False), (110.0, False)])
def test_recovery_delay_requires_close_strictly_below_ema_warmed_before_protection(recovery_close, delays):
    hours = [CLOSE, CLOSE + HOUR]
    fixed = pd.DataFrame({"grid": [True, False], "dca": [True, False]}, index=hours)
    challenger = pd.DataFrame({"grid": [False, True], "dca": [False, True]}, index=hours)
    close = pd.Series(100.0, index=[CLOSE + i * HOUR for i in range(-96, 3)])
    close.loc[hours[-1]] = recovery_close
    close.iloc[-1] = 1000.0

    combined = anchored_protection_path(challenger, fixed, close)

    assert list(combined.grid) == list(combined.dca) == [True, delays]
    with pytest.raises(ValueError, match="warm EMA96"):
        anchored_protection_path(challenger, fixed, close.loc[hours])


def test_anchored_policy_rejects_missing_and_unverified_hours():
    complete = pd.DataFrame({"grid": [True, False, True], "dca": [False, True, True]},
                            index=[CLOSE, CLOSE + HOUR, CLOSE + 2 * HOUR])
    close = pd.Series(100.0, index=[CLOSE + i * HOUR for i in range(-96, len(complete))])
    missing = complete.iloc[[0, 2]]
    with pytest.raises(ValueError, match="closed hour"):
        anchored_protection_path(complete, missing, close)
    with pytest.raises(ValueError, match="closed hour"):
        anchored_protection_path(missing, missing, close)
    with pytest.raises(ValueError, match="consecutive closed BTC prices"):
        anchored_protection_path(complete, complete, close.drop(CLOSE + HOUR))
    nullable = complete.astype("boolean")
    nullable.loc[CLOSE, "grid"] = pd.NA
    with pytest.raises(ValueError, match="complete boolean states"):
        anchored_protection_path(complete, nullable, close)
    close.loc[CLOSE] = float("inf")
    with pytest.raises(ValueError, match="finite prices"):
        anchored_protection_path(complete, complete, close)


@pytest.fixture(scope="module")
def anchored_release(tmp_path_factory):
    if not (FIXED_ROOT / "manifest.json").is_file():
        pytest.skip("local immutable reference release is unavailable")
    incumbent = live.FrozenSignal(FIXED_ROOT, FIXED_RELEASE)
    anchor = live.ProtectionAnchor(FIXED_ROOT, FIXED_RELEASE)
    fixed = anchor.state_for_market(incumbent.seed)
    pd.testing.assert_frame_equal(fixed.loc[incumbent.state.index], incumbent.state)

    root = tmp_path_factory.mktemp("btc-v23-anchored")
    manifest = {**incumbent.manifest, "weekly_protection_anchor": anchor.copy_to(root)}
    for name in incumbent.manifest["files"]:
        shutil.copyfile(FIXED_ROOT / name, root / name)
    history = live._project_history(incumbent.seed, incumbent.history, incumbent.manifest, incumbent._score)
    for name, data in history.items():
        data.to_csv(root / f"{name}_history.csv.gz", float_format="%.17g")
    policy = manifest["policy"]
    challenger = live.decision_path(incumbent.seed, history["weak"], history["backstop"], policy)
    combined = anchored_protection_path(challenger.loc[fixed.index], fixed, incumbent.seed.close)
    combined.to_csv(root / "evidence_flags.csv.gz")
    manifest["files"] = {file.name: live.sha(file) for file in root.iterdir()}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root, combined


def test_anchored_release_inference_and_next_week_use_the_same_fixed_predictor(anchored_release, tmp_path):
    root, combined = anchored_release
    release = live.sha(root / "manifest.json")
    model = live.FrozenSignal(root, release)
    pd.testing.assert_frame_equal(model.state, combined)

    contract = model.anchor.copy_to(tmp_path)
    assert contract == {"schema": live.ANCHOR_SCHEMA, "anchor_release_sha256": FIXED_RELEASE}
    assert {file.name for file in tmp_path.iterdir()} == {
        f"anchor_{name}" for name in ("manifest.json", *live.ANCHOR_FILES)
    }
    for copied in tmp_path.iterdir():
        assert live.sha(copied) == live.sha(FIXED_ROOT / copied.name.removeprefix("anchor_"))

    future = model.seed.iloc[-1:].copy()
    last_hour = int(future.index[-1])
    future.loc[last_hour + HOUR] = future.iloc[-1]
    model._fetch = lambda start, stop: future.loc[start:stop]
    model.advance(last_hour + HOUR)
    pd.testing.assert_frame_equal(model.state.loc[combined.index], combined)
    assert model.decision(last_hour + HOUR)["release_sha256"] == release
    modified = model.seed.copy()
    modified.iloc[0, modified.columns.get_loc("volume")] += 1
    with pytest.raises(AssertionError):
        model.anchor.state_for_market(modified)


@pytest.mark.parametrize("qualify_expiry", [False, True])
def test_signed_recovery_policy_changes_only_the_weak_expiry(anchored_release, tmp_path, qualify_expiry):
    source, legacy = anchored_release
    updated = tmp_path / "hold-until-recovered"
    shutil.copytree(source, updated)
    manifest_path = updated / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if qualify_expiry:
        manifest["policy"]["weak_release_mode"] = STABLE_OR_REBOUND
    else:
        manifest["policy"]["max_hours_since_confirmed_break"] = None
    incumbent = live.FrozenSignal(source, live.sha(source / "manifest.json"))
    adjusted = incumbent.anchor.state_for_market(incumbent.seed, recovery_policy=manifest["policy"])
    flag_path = updated / "evidence_flags.csv.gz"
    adjusted.to_csv(flag_path)
    manifest["files"]["evidence_flags.csv.gz"] = live.sha(flag_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    held = live.FrozenSignal(updated, live.sha(manifest_path))

    expired_hour = 1793754000  # Taipei 2026-11-04 09:00 close.
    assert not legacy.loc[expired_hour, ["grid", "dca"]].any()
    assert held.state.loc[expired_hour, ["grid", "dca"]].all()
    pd.testing.assert_series_equal(held.anchor.state_for_market(held.seed).previous_pause,
                                   held.state.previous_pause)
    for name in live.ANCHOR_FILES:
        assert live.sha(updated / f"anchor_{name}") == live.sha(source / f"anchor_{name}")
    altered = {**manifest["policy"], "recovery_hours": 1}
    with pytest.raises(ValueError, match="only disable or qualify the weak expiry"):
        held.anchor.state_for_market(held.seed, recovery_policy=altered)


def test_anchor_is_verified_against_original_even_if_candidate_repins_a_file(anchored_release, tmp_path):
    source, _ = anchored_release
    clone = tmp_path / "modified-release"
    shutil.copytree(source, clone)
    filename = "anchor_weak.ubj"
    altered = clone / filename
    altered.write_bytes(altered.read_bytes() + b"modified")
    manifest_path = clone / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["files"][filename] = live.sha(altered)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=f"anchor artefact identity mismatch for {filename}"):
        live.FrozenSignal(clone, live.sha(manifest_path))
