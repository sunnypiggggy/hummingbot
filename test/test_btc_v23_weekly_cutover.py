import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ops import btc_v23_weekly_cutover as cut
from scripts.btc_v23_buy_guard import DELAY, HOUR, SCHEMA, WEEKLY_SIGNALS_SCHEMA, read_v23_buy_gate


OLD = "b" * 64
BOUNDARY = 500000 * HOUR
NOW = BOUNDARY + DELAY + 100


def put(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def packet(release, *, off=False, now=NOW):
    return {"schema": SCHEMA, "release_sha256": release, "source_pair": "BTC-FDUSD",
            "healthy": True, "generated_at": now, "signal_ts": BOUNDARY, "effective_ts": BOUNDARY + DELAY,
            "risk_off": {"grid": off, "dca": off},
            "episode_start": {"grid": BOUNDARY if off else None, "dca": BOUNDARY if off else None}}


@pytest.fixture
def setup(tmp_path):
    releases = tmp_path / "releases"
    releases.mkdir()
    staging = tmp_path / "staging"
    staging.mkdir()
    for name in cut.REQUIRED_FILES - {"weekly_evidence.json"}:
        (staging / name).write_bytes(name.encode())
    evidence = {"schema": cut.EVIDENCE_SCHEMA, "source_pair": "BTC-FDUSD", "feature_sources": ["BTC-FDUSD"],
                "holdout_mode": "weekly_asof_walk_forward", "effective_week": BOUNDARY,
                "reference_release_sha256": OLD, "training_as_of": BOUNDARY - 16 * HOUR, "passed": True,
                "checks": dict.fromkeys(sorted(cut.REQUIRED_GATES), True)}
    put(staging / "weekly_evidence.json", evidence)
    files = {p.name: cut.digest(p) for p in staging.iterdir()}
    manifest = {"schema": SCHEMA, "source_pair": "BTC-FDUSD", "action": "liquidate_owned", "files": files,
                "models": {name: {"sha256": files[f"{name}.ubj"]} for name in ("weak", "backstop")}}
    put(staging / "manifest.json", manifest)
    release = cut.digest(staging / "manifest.json")
    package = releases / release
    staging.rename(package)
    auth_dir = tmp_path / "authorizations"
    auth_dir.mkdir(mode=0o700)
    authorization = auth_dir / f"{release}.json"
    put(authorization, {"schema": cut.AUTH_SCHEMA, "release_sha256": release, "baseline_release_sha256": OLD,
                        "evidence_sha256": files["weekly_evidence.json"], "approval_request_sha256": "a" * 64,
                        "decision_sha256": "d" * 64, "approved_at": BOUNDARY - 60,
                        "activate_not_before": BOUNDARY, "activate_before": BOUNDARY + HOUR})
    authorization.chmod(0o600)
    grid = tmp_path / "grid" / "btc_v23"
    dca = tmp_path / "dca" / "btc_v23"
    for control in (grid, dca):
        control.mkdir(parents=True)
        put(control / "activation.json", {"schema": SCHEMA, "action": "liquidate_owned", "enabled": True,
                                          "release_sha256": OLD})
        put(control / "signal.json", packet(OLD))
    shared = grid / "weekly"
    (shared / release).mkdir(parents=True)
    signals = shared / release / "signals.json"
    put(signals, {"schema": WEEKLY_SIGNALS_SCHEMA, "release_sha256": release,
                  "grid": packet(release), "dca": packet(release)})
    return package, authorization, grid, dca, shared, signals


def put_automatic_decision(authorization, **changes):
    receipt = cut.load_object(authorization)
    deadline = BOUNDARY - cut.REVIEW_PREWARM_LEAD
    proof = dict(
        schema=cut.AUTO_DECISION_SCHEMA, default_decision="approve",
        review_started_at=deadline - cut.AUTO_REVIEW_SECONDS, review_deadline=deadline,
        approved_at=deadline + 30, activation_boundary=BOUNDARY, evidence_delivery_sha256="f" * 64,
        **{key: receipt[key] for key in (
            "release_sha256", "baseline_release_sha256", "approval_request_sha256", "evidence_sha256",
        )},
    ) | changes
    path = authorization.with_name(f"{receipt['release_sha256']}.auto-decision.json")
    put(path, proof)
    path.chmod(0o600)
    receipt.update(approval_mode="automatic_default", approved_at=proof["approved_at"],
                   decision_sha256=cut.digest(path), evidence_delivery_sha256="f" * 64)
    put(authorization, receipt)
    return path


def test_automatic_decision_uses_same_shared_signal_cutover(setup):
    package, authorization, grid, dca, shared, signals = setup
    put_automatic_decision(authorization)
    approved = cut.verify_release(package, authorization, OLD, NOW)
    assert approved.activate_not_before == BOUNDARY
    assert approved.activate_before == BOUNDARY + HOUR

    blocked = cut.load_object(signals)
    blocked["dca"] = packet(approved.release, off=True)
    put(signals, blocked)
    assert cut.promote(approved, shared, grid, dca, NOW)["status"] == "WAITING"
    assert not (shared / "active.json").exists()

    blocked["dca"] = packet(approved.release)
    put(signals, blocked)
    assert cut.promote(approved, shared, grid, dca, NOW)["status"] == "ACTIVE"


@pytest.mark.parametrize("changes", [
    {"default_decision": "manual"},
    {"baseline_release_sha256": "c" * 64},
    {"approval_request_sha256": "c" * 64},
    {"evidence_delivery_sha256": "c" * 64},
    {"approved_at": BOUNDARY - cut.REVIEW_PREWARM_LEAD - 1},
    {"approved_at": BOUNDARY},
    {"review_started_at": BOUNDARY - cut.REVIEW_PREWARM_LEAD - cut.AUTO_REVIEW_SECONDS + 1},
    {"review_started_at": BOUNDARY - 16 * HOUR - 1, "review_deadline": BOUNDARY - 4 * HOUR - 1},
    {"review_started_at": BOUNDARY - cut.AUTO_REVIEW_SECONDS - 60, "review_deadline": BOUNDARY - 60,
     "approved_at": BOUNDARY - 30},
])
def test_automatic_decision_with_rehashed_invalid_identity_or_window_cannot_activate(setup, changes):
    package, authorization, _, _, shared, _ = setup
    put_automatic_decision(authorization, **changes)
    with pytest.raises(cut.CutoverError):
        cut.verify_release(package, authorization, OLD, NOW)
    assert not (shared / "active.json").exists()


def test_automatic_activation_requires_the_exact_private_decision(setup):
    package, authorization, _, _, shared, _ = setup
    path = put_automatic_decision(authorization)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(cut.CutoverError, match="does not match the authorization receipt"):
        cut.verify_release(package, authorization, OLD, NOW)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        cut.verify_release(package, authorization, OLD, NOW)
    assert not (shared / "active.json").exists()


def test_shared_promotion_is_atomic_and_keeps_legacy_controls(setup):
    package, authorization, grid, dca, shared, _ = setup
    approved = cut.verify_release(package, authorization, OLD, NOW)
    grid_context = (grid.parent / "native.json", "grid", "BTC-FDUSD")
    dca_context = (dca.parent / "native.json", "dca", "BTC-USDT")
    assert read_v23_buy_gate(*grid_context, now=NOW)["release_sha256"] == OLD
    assert read_v23_buy_gate(*dca_context, now=NOW, weekly_root=shared)["release_sha256"] == OLD
    out = cut.promote(approved, shared, grid, dca, NOW)
    assert out["status"] == "ACTIVE"
    assert cut.promote(approved, shared, grid, dca, NOW+1) == out
    for context in (grid_context, dca_context):
        decision = read_v23_buy_gate(*context, now=NOW, weekly_root=shared)
        assert decision["healthy"] and decision["release_sha256"] == approved.release
    assert all(cut.legacy_pointer(p) == OLD for p in (grid, dca))
    assert cut.load_object(dca / "signal.json")["release_sha256"] == OLD


@pytest.mark.parametrize(("file", "tamper"), [
    ("authorization", {"baseline_release_sha256": "c" * 64}),
    ("authorization", {"decision_sha256": None}),
    ("authorization", {"activate_not_before": BOUNDARY + HOUR}),
    ("weekly_evidence.json", {"feature_sources": ["ETH-FDUSD"]}),
    ("manifest.json", {"source_pair": "ETH-FDUSD"}),
])
def test_wrong_approval_or_changed_candidate_never_activates(setup, file, tamper):
    package, authorization, _, _, shared, _ = setup
    target = authorization if file == "authorization" else package / file
    put(target, cut.load_object(target) | tamper)
    with pytest.raises(cut.CutoverError):
        cut.verify_release(package, authorization, OLD, NOW)
    assert not (shared / "active.json").exists()


def test_no_approval_and_unlisted_code_are_rejected(setup):
    package, authorization, _, _, _, _ = setup
    (package / "untrusted.py").write_text("unlisted", encoding="utf-8")
    with pytest.raises(cut.CutoverError, match="Unlisted"):
        cut.verify_release(package, authorization, OLD, NOW)
    authorization.unlink()
    with pytest.raises(FileNotFoundError):
        cut.verify_release(package, authorization, OLD, NOW)


@pytest.mark.parametrize("bad", ["risk-off-candidate", "risk-off-baseline", "stale", "mismatched", "missing", "boundary"])
def test_unready_or_already_protected_accounts_keep_current_release(setup, bad):
    package, authorization, grid, dca, shared, signals = setup
    approved = cut.verify_release(package, authorization, OLD, NOW)
    data = cut.load_object(signals)
    old = grid / "signal.json"
    now = NOW
    if bad == "risk-off-candidate":
        data["grid"] = data["dca"] = packet(approved.release, off=True)
    elif bad == "risk-off-baseline":
        put(old, packet(OLD, off=True))
    elif bad == "stale":
        data["grid"] = data["dca"] = packet(approved.release, now=NOW - 70)
    elif bad == "mismatched":
        data["dca"] = packet(OLD)
    elif bad == "boundary":
        now = BOUNDARY + DELAY
    put(signals, data)
    if bad == "missing":
        signals.unlink()
    result = cut.promote(approved, shared, grid, dca, now)
    assert result["status"] == "WAITING"
    assert not (shared / "active.json").exists()
    assert cut.legacy_pointer(grid) == cut.legacy_pointer(dca) == OLD


def test_active_weekly_signal_loss_fails_closed_and_leaves_eth_alone(setup):
    package, authorization, grid, dca, shared, signals = setup
    approved = cut.verify_release(package, authorization, OLD, NOW)
    cut.promote(approved, shared, grid, dca, NOW)
    signals.unlink()
    for strategy, control, pair in (("grid", grid, "BTC-FDUSD"), ("dca", dca, "BTC-USDT")):
        result = read_v23_buy_gate(control.parent / "native.json", strategy, pair, now=NOW, weekly_root=shared)
        assert result["enabled"] and not result["healthy"] and not result["buy_enabled"]
        assert result["release_sha256"] == approved.release and not result.get("force_exit", False)
    assert read_v23_buy_gate(grid.parent / "native.json", "grid", "ETH-FDUSD", now=NOW, weekly_root=shared)[
        "buy_enabled"]


def test_expired_candidate_does_not_replace_the_running_model(setup):
    package, authorization, grid, dca, shared, _ = setup
    approved = cut.verify_release(package, authorization, OLD, NOW)
    status = cut.promote(approved, shared, grid, dca, BOUNDARY + HOUR)
    assert status["status"] == "EXPIRED"
    assert not (shared / "active.json").exists()


def test_old_shadow_heartbeat_cannot_authorize_a_restarted_publisher(setup):
    package, authorization, grid, dca, shared, _ = setup
    approved = cut.verify_release(package, authorization, OLD, NOW)
    result = cut.promote(approved, shared, grid, dca, NOW+2, candidate_started_at=NOW+1)
    assert result["status"] == "WAITING"
    assert not (shared / "active.json").exists()


def test_publisher_mounts_cannot_reach_the_active_pointer(setup):
    package, authorization, _, _, shared, _ = setup
    approved = cut.verify_release(package, authorization, OLD, NOW)
    mounts = cut.publisher_mounts(approved, shared, Path("/local/trusted/btc_v23_live.py"))
    assert mounts["/shadow"] == (shared / approved.release, True)
    assert all(not rw for dest, (_, rw) in mounts.items() if dest != "/shadow")
    assert shared not in {source for source, _ in mounts.values()}


def publish_reader_states(shared, control, release, *, grid_at=NOW, dca_at=NOW):
    def row(path, observed):
        return {"weekly_reader_checked_at": observed, "weekly_reader_schema": cut.WEEKLY_READER_SCHEMA,
                "weekly_activation_path": path, "release_sha256": release, "healthy": True}
    put(shared.parents[1] / "live_grid_runtime_state.json", {
        "technical_buy_gate": {"pairs": {"BTC-FDUSD": {"signal": {"btc_v23": row(cut.GRID_READER_PATH, grid_at)}}}},
    })
    guard_state = control.parents[1] / "dca-live-data/guard_state.json"
    guard_state.parent.mkdir(exist_ok=True)
    put(guard_state, {
        "gate_aggregate": {"bots": {"dca-live-btcusdt-200": {"btc_v23": row(cut.DCA_READER_PATH, dca_at)}}},
    })


def test_actual_reader_markers_have_to_match_both_models_and_paths(setup):
    _, _, _, dca, shared, _ = setup
    publish_reader_states(shared, dca, OLD)
    cut.require_readers(shared, dca, OLD, NOW, signal_since=NOW)
    with pytest.raises(cut.CutoverError, match="Grid"):
        cut.require_readers(shared, dca, "c" * 64, NOW)
    publish_reader_states(shared, dca, OLD, dca_at=NOW-cut.MAX_READER_AGE-1)
    with pytest.raises(cut.CutoverError, match="DCA"):
        cut.require_readers(shared, dca, OLD, NOW)


def test_consumer_acknowledgment_failure_rolls_back_exact_pointer(setup, monkeypatch):
    package, authorization, grid, dca, shared, _ = setup
    approved = cut.verify_release(package, authorization, OLD, NOW)
    previous = {"schema": cut.WEEKLY_ACTIVE_SCHEMA, "source_pair": "BTC-FDUSD", "action": "liquidate_owned",
                "release_sha256": OLD, "baseline_release_sha256": "c" * 64,
                "authorization_sha256": "e" * 64, "activated_at": NOW-100}
    cut.write_pointer(shared, previous)
    (shared / OLD).mkdir()
    put(shared / OLD / "signals.json", {"schema": WEEKLY_SIGNALS_SCHEMA, "release_sha256": OLD,
                                       "grid": packet(OLD), "dca": packet(OLD)})
    result = cut.promote(approved, shared, grid, dca, NOW)
    assert result["status"] == "ACTIVE"
    publish_reader_states(shared, dca, OLD)
    times = iter((0, 1, cut.MAX_READER_AGE + 1))
    monkeypatch.setattr(cut, "time", SimpleNamespace(monotonic=lambda:next(times), time=lambda:NOW, sleep=lambda _:None))
    result = cut.acknowledge_promotion(result, previous, shared, dca, approved)
    assert result["status"] == "WAITING"
    assert cut.load_object(shared / "active.json") == previous


def test_actual_readers_acknowledge_new_version(setup):
    package, authorization, grid, dca, shared, _ = setup
    approved = cut.verify_release(package, authorization, OLD, NOW)
    result = cut.promote(approved, shared, grid, dca, NOW)
    publish_reader_states(shared, dca, approved.release)
    cut.require_readers(shared, dca, approved.release, NOW, signal_since=NOW)
    assert result["status"] == "ACTIVE"
