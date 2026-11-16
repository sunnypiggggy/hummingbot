"""Resource admission must never change research or account rules."""
import pytest
from sac_runtime.distributional_rl_study import replay_worker_limit
from sac_runtime.distributional_rl_study import PINNED_UPSTREAM, validate_upstream


def test_pinned_source_requires_both_complete_official_identities():
    validate_upstream(dict(PINNED_UPSTREAM))
    for key in PINNED_UPSTREAM:
        missing = dict(PINNED_UPSTREAM)
        missing.pop(key)
        with pytest.raises(ValueError, match="complete, pinned"):
            validate_upstream(missing)
        changed = dict(PINNED_UPSTREAM, **{key: "changed"})
        with pytest.raises(ValueError, match="complete, pinned"):
            validate_upstream(changed)


def test_replay_workers_use_measured_memory_with_headroom():
    gib = 1024 ** 3
    plan = replay_worker_limit(77, 92 * gib, 2 * gib)
    assert plan['selected_workers'] == 30
    assert plan['estimated_worker_bytes'] == 2.75 * gib
    assert plan['reserved_memory_bytes'] == 8 * gib
    assert plan['learning_or_account_rules_changed'] is False


def test_replay_workers_retain_77_when_memory_allows():
    assert replay_worker_limit(77, 512 * 1024 ** 3, 1024 ** 3)['selected_workers'] == 77
    assert replay_worker_limit(5, 512 * 1024 ** 3, 1024 ** 3)['selected_workers'] == 5


def test_replay_memory_exhaustion_stops_without_retraining():
    with pytest.raises(RuntimeError, match='preserve all trained models'):
        replay_worker_limit(77, 1024 ** 3, 1024 ** 3)
    with pytest.raises(ValueError):
        replay_worker_limit(0, 1024, 1024)
