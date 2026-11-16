"""Author-body parity, complete resume and inference boundaries for TD7."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sac_runtime import td7_study_model as adapter

VENDOR = Path(os.environ.get("TD7_VENDOR", str(adapter.DEFAULT_VENDOR)))


def config(**extra):
    return {"vendor_dir": VENDOR, **extra}


class Space:
    def __init__(self):
        self.shape = (1,)
        self.low, self.high = np.array([-1], dtype=np.float32), np.array([1], dtype=np.float32)
        self.dtype = np.dtype("float32")
        self.seed(0)

    def seed(self, value):
        self.np_random = np.random.default_rng(value)

    def sample(self):
        return self.np_random.uniform(-1, 1, 1).astype(np.float32)


class ToyEnv:
    """Deterministic toy transitions, no market data or financial conclusion."""
    def __init__(self, episode_days=4):
        self.observation_space = type("ObservationSpace", (), {"shape": (13,)})()
        self.action_space = Space()
        self.episode_days = episode_days
        self.np_random = np.random.default_rng()
        self.training_episode_history = []
        self.reset_calls = 0
        self.unwrapped = self

    def reset(self, seed=None):
        self.reset_calls += 1
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.first = int(self.np_random.integers(0, 10000))
        self.index = 0
        self.training_episode_history.append({"start_index": self.first})
        return self._obs(), {}

    def _obs(self):
        return np.asarray([((self.first + self.index + i) % 17 - 8) / 8 for i in range(13)], dtype=np.float32)

    def step(self, action):
        self.index += 1
        reward = float(action[0]) * 0.01 + self.index * 0.001
        return self._obs(), reward, False, self.index == self.episode_days, {}


def fill_replay(agent, rows=24):
    rng = np.random.default_rng(63)
    for _ in range(rows):
        state = rng.normal(size=13).astype(np.float32)
        agent.replay_buffer.add(state, rng.uniform(-1, 1, 1).astype(np.float32),
            state + 0.1, float(rng.normal() / 100), False)


def assert_networks_equal(left, right):
    for name in adapter.NETWORKS:
        a, b = getattr(left, name).state_dict(), getattr(right, name).state_dict()
        assert set(a) == set(b)
        for key in a:
            assert torch.equal(a[key].cpu(), b[key].cpu()), (name, key)


def test_vendor_and_native_checkpoint_threshold_semantics():
    assert adapter.verify_vendor(VENDOR)["commit"] == adapter.UPSTREAM_COMMIT
    upstream = adapter.load_upstream(VENDOR)
    assert upstream.Hyperparameters().steps_before_checkpointing == 750000
    model = adapter.create_model(None, 0, config=config(batch_size=8, buffer_size=64))
    assert model.agent.max_eps_before_update == 1
    fill_replay(model.agent)
    model.agent.maybe_train_and_checkpoint(2, 0.2)
    assert model.agent.training_steps == 2
    assert model.agent.best_min_return == 0.2
    assert model.agent.max_eps_before_update == 1


def test_exact_author_train_body_and_optimizer_counts():
    model = adapter.create_model(None, 0, config=config(batch_size=8, buffer_size=64))
    upstream = adapter.load_upstream(VENDOR)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    control = upstream.Agent(13, 1, 1.0, offline=False, hp=adapter._hp(upstream, model.params))
    assert_networks_equal(model.agent, control)
    fill_replay(model.agent); fill_replay(control)
    for _ in range(2):
        before = torch.get_rng_state().clone()
        control.train()
        after = torch.get_rng_state().clone()
        torch.set_rng_state(before)
        model.agent.train()
        assert torch.equal(torch.get_rng_state(), after)
        assert_networks_equal(model.agent, control)
        assert torch.equal(model.agent.replay_buffer.priority, control.replay_buffer.priority)
        for name in adapter.SCALARS:
            assert getattr(model.agent, name) == getattr(control, name)
    counts = adapter.actual_counters(model)
    assert counts["optimizer_steps"] == {"encoder": 2, "critic": 2, "actor": 1}


def test_collector_no_extra_reset_budget_and_truncation_bootstrap():
    env = ToyEnv()
    model = adapter.create_model(env, 0, config=config(batch_size=8, buffer_size=64,
        episode_days=4, learning_starts=8))
    assert env.reset_calls == 0
    result = adapter.train_model(model, env, 32, 0)
    assert env.reset_calls == 8
    assert len(result["training_episodes"]) == 8
    assert result["counters"]["environment_steps"] == 32
    assert result["counters"]["optimizer_steps"] == {"encoder": 24, "critic": 24, "actor": 12}
    assert result["counters"]["checkpoint_evaluated_episodes"] == 6
    assert result["counters"]["deferred_gradient_updates"] == 0
    assert np.array_equal(model.agent.replay_buffer.not_done[:32], np.ones((32, 1)))
    assert all(x["training_only"] and not x["validation_or_evaluation_read"]
               for x in result["train_only_checkpoint_history"])


def test_complete_cpu_resume_matches_uninterrupted_learning(tmp_path):
    settings = config(batch_size=8, buffer_size=64, episode_days=4, learning_starts=8)
    whole = adapter.create_model(ToyEnv(), 0, config=settings)
    adapter.train_model(whole, ToyEnv(), 32, 0)
    split = adapter.create_model(ToyEnv(), 0, config=settings)
    adapter.train_model(split, ToyEnv(), 16, 0)
    path = tmp_path / "complete.pt"
    adapter.save_model(split, path)
    restored = adapter.load_model(path, vendor_dir=VENDOR, restore_rng=True)
    adapter.train_model(restored, ToyEnv(), 16, 0)
    assert_networks_equal(whole.agent, restored.agent)
    assert adapter.actual_counters(whole) == adapter.actual_counters(restored)
    assert whole.training_episodes == restored.training_episodes
    assert torch.equal(whole.agent.replay_buffer.priority, restored.agent.replay_buffer.priority)
    for name in ("state", "action", "next_state", "reward", "not_done"):
        assert np.array_equal(getattr(whole.agent.replay_buffer, name), getattr(restored.agent.replay_buffer, name))


def test_cpu_load_is_rng_neutral_and_never_initializes_cuda(tmp_path, monkeypatch):
    model = adapter.create_model(None, 0, config=config(batch_size=8, buffer_size=64))
    fill_replay(model.agent)
    model.agent.train()
    path = tmp_path / "model.pt"
    adapter.save_model(model, path)
    random.seed(18); np.random.seed(18); torch.manual_seed(18)
    before = adapter._rng_state()
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: (_ for _ in ()).throw(AssertionError("CPU load initialized CUDA")))
    restored = adapter.load_model(path, vendor_dir=VENDOR)
    after = adapter._rng_state()
    assert before["python"] == after["python"]
    assert before["numpy"] == after["numpy"]
    assert torch.equal(before["torch_cpu"], after["torch_cpu"])
    assert adapter.parameter_digest(restored) == adapter.parameter_digest(model)


def test_fp64_inference_promotes_exact_weights_without_mutation():
    model = adapter.create_model(None, 1, config=config(batch_size=8, buffer_size=64))
    observations = np.random.default_rng(12).normal(size=(9, 13)).astype(np.float32)
    before = adapter.parameter_digest(model)
    policy = adapter.create_inference(model)
    actual = policy.predict(observations)[0]
    native = model.predict(observations)[0]
    assert actual.dtype == np.float32 and actual.shape == (9, 1)
    assert np.max(np.abs(.95 * np.maximum(native, 0) - .95 * np.maximum(actual, 0))) <= 2e-5
    for i, row in enumerate(observations):
        assert np.max(np.abs(policy.raw_actions(row) - policy.raw_actions(observations)[i])) <= 2e-12
    assert before == adapter.parameter_digest(model)


def test_incomplete_budget_rejected_without_silent_gradient_flush():
    env = ToyEnv()
    model = adapter.create_model(env, 0, config=config(batch_size=8, buffer_size=64, episode_days=4, learning_starts=8))
    with pytest.raises(ValueError, match="complete training/checkpoint boundary"):
        adapter.train_model(model, env, 15, 0)
    assert model.counts["environment_steps"] == 15
    assert model.collector_state["episode_steps"] == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU parity requires a genuine GPU")
def test_gpu_math_and_complete_gpu_training_roundtrip(tmp_path):
    model = adapter.create_model(None, 0, device="cuda:0", config=config(batch_size=8, buffer_size=64))
    fill_replay(model.agent)
    model.agent.train()
    observations = np.random.default_rng(11).normal(size=(8, 13)).astype(np.float32)
    cpu = adapter.create_inference(model, "cpu")
    gpu = adapter.create_inference(model, "cuda:0")
    assert np.max(np.abs(cpu.raw_actions(observations) - gpu.raw_actions(observations))) <= 2e-12
    path = tmp_path / "gpu.pt"
    adapter.save_model(model, path)
    restored = adapter.load_model(path, device="cuda:0", vendor_dir=VENDOR, restore_rng=True)
    rng = adapter._rng_state("cuda:0")
    model.agent.train()
    adapter._restore_rng(rng, "cuda:0")
    restored.agent.train()
    assert_networks_equal(model.agent, restored.agent)
    assert adapter.actual_counters(model) == adapter.actual_counters(restored)
