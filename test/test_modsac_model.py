"""Focused EMA repair, real optimizer, replay, and complete-resume checks."""
from pathlib import Path
import json
import math
import os
import shutil

import numpy as np
import pytest

from sac_runtime import modsac_model as mod

VENDOR = Path(os.environ.get("MODSAC_VENDOR", Path(__file__).resolve().parents[1] /
    "results/backtests/eth_fdusd_modsac_sac_30seeds_20261101/vendor/ElegantRL"))


def test_exact_ema_old_weight_definition():
    assert mod.ema_step(1., 10., .995) == .995 + .0050000000000000044 * 10
    assert mod.ema_step(2., 2., .99) == 2.


@pytest.mark.parametrize("previous,loss,tau", [(1., float('nan'), .995), (1., -1., .995), (1., 1., 0.), (1., 1., 1.), (float('inf'), 1., .995)])
def test_ema_rejects_invalid_state(previous, loss, tau):
    with pytest.raises(ValueError):
        mod.ema_step(previous, loss, tau)


def test_high_and_low_losses_change_real_gate_threshold():
    counts = []
    for loss in (.001, 10.):
        value, count = 1., 0
        for index in range(mod.GATE_WINDOW):
            value = mod.ema_step(value, loss, .99)
            yes, lam, threshold = mod.actor_gate(value, count, index)
            assert 0 <= lam <= 1 and .5 <= threshold <= 1
            count += int(yes)
        counts.append(count)
    assert counts[0] > counts[1] and counts[1] >= 256


def test_gate_requires_frozen_window():
    with pytest.raises(ValueError):
        mod.actor_gate(1., 0, 512)
    with pytest.raises(ValueError):
        mod.actor_gate(1., -1, 0)


def test_vendor_and_license_are_pinned(tmp_path):
    if not VENDOR.exists():
        pytest.skip("Pinned official source is not staged")
    assert mod.verify_vendor(VENDOR)["files_sha256"] == mod.PINNED_FILES
    copied = tmp_path / 'vendor'
    shutil.copytree(VENDOR, copied)
    with (copied / 'elegantrl/agents/AgentSAC.py').open('ab') as stream:
        stream.write(b'\n# tamper\n')
    with pytest.raises(ValueError):
        mod.verify_vendor(copied)


class ToyEnv:
    """Causal13obs/32day stand-in; no prices, exchanges, or performance claim."""
    def __init__(self):
        from gymnasium.spaces import Box
        self.symbol, self.capital, self.protective_stop, self.training = 'ETHFDUSD', 200., False, True
        self.start, self.end = '2024-02-21T00:00:00Z', '2025-04-23T00:00:00Z'
        self.costs = dict(fee=.001, slippage=.0002)
        self.observation_space = Box(-10., 10., shape=(13,), dtype=np.float32)
        self.action_space = Box(-1., 1., shape=(1,), dtype=np.float32)
        self.training_episode_history = []
        self.np_random = np.random.default_rng(0)

    def reset(self, seed=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self._steps = 0
        self._obs = self.np_random.normal(0, .1, 13).astype(np.float32)
        self.training_episode_history.append(dict(start=int(self.np_random.integers(10000)), completed_steps=0))
        return self._obs.copy(), {}

    def step(self, action):
        reward = float(.03 * self._obs[0] + .02 * action[0] - .001 * action[0] ** 2)
        self._obs = self.np_random.normal(0, .1, 13).astype(np.float32)
        self._steps += 1
        truncated = self._steps == 32
        self.training_episode_history[-1].update(completed_steps=self._steps, truncated=truncated)
        return self._obs.copy(), reward, False, truncated, {}


@pytest.fixture
def native():
    torch = pytest.importorskip('torch')
    pytest.importorskip('gymnasium')
    if not VENDOR.exists():
        pytest.skip("Pinned official source is not staged")
    return torch


def small_model(env, seed=7, trace=None):
    return mod.create_model(env, seed, vendor=VENDOR, device='cpu', parameters=dict(net_dims=[16, 16], batch_size=8,
        buffer_size=2048, learning_starts=512, critic_tau=.99), trace_path=trace)


def test_actual_ema_actor_skip_gradients_and_window_reset(native, tmp_path):
    env = ToyEnv()
    trace = tmp_path / 'optimizer.jsonl'
    model = small_model(env, trace=trace)
    record = mod.train_model(model, env, steps=1056, seed=7)
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    c = record['counters']
    assert c['critic_updates'] == c['entropy_updates'] == len(rows) == 544
    assert 0 < c['actor_updates'] < c['critic_updates']
    assert c['truncations'] == 33 and c['replay_size'] == 1056
    assert c['gradient_nonzero_steps']['critic'] and c['gradient_nonzero_steps']['actor']
    value = 1.
    for index, row in enumerate(rows):
        assert row['global_critic_update_index'] == index and row['update_t'] == index % 512
        value = .99 * value + .01 * row['critic_loss']
        assert math.isclose(row['ema_after'], value, rel_tol=0., abs_tol=1e-14)
        before = row['actor_count_window_before']
        expected = before / (row['update_t'] + 1) < 1 / (2 - math.exp(-value ** 2))
        assert row['actor_updated'] == expected
        assert row['critic_grad_finite'] and row['entropy_grad_finite']
        assert row['actor_grad_finite'] is (True if expected else None)
    assert rows[512]['actor_count_window_before'] == 0
    assert np.ptp([r['reliable_lambda'] for r in rows]) > 0
    assert model.agent.__class__.__mro__[1].__name__ == 'AgentModSAC'
    assert model.agent.num_ensembles == 8 and model.agent.target_entropy == 0.
    assert not model.agent.if_use_per and model.agent.lambda_fit_cum_r == 0.


def test_full_checkpoint_preserves_inference_optimizer_ema_and_replay(native, tmp_path):
    env = ToyEnv()
    model = small_model(env)
    model.experiment_identity = {"protocol_sha256": "unit-probe", "seed": 7, "symbol": "ETHFDUSD"}
    record = mod.train_model(model, env, steps=800)
    probes = np.asarray(record['parity_observations'], dtype=np.float32)
    expected = model.predict(probes)[0]
    path = tmp_path / 'complete.pt'
    mod.save_model(model, path)
    loaded = mod.load_model(path, vendor=VENDOR)
    assert np.array_equal(expected, loaded.predict(probes)[0])
    assert mod.actual_counters(model) == mod.actual_counters(loaded)
    assert mod.parameter_digest(model) == mod.parameter_digest(loaded)
    assert model.replay.transition_sha256 == loaded.replay.transition_sha256
    assert loaded.experiment_identity == model.experiment_identity


def test_split_and_resume_matches_uninterrupted_training(native, tmp_path):
    whole_env = ToyEnv()
    whole = small_model(whole_env)
    mod.train_model(whole, whole_env, steps=1024)
    part_env = ToyEnv()
    part = small_model(part_env)
    mod.train_model(part, part_env, steps=800)
    path = tmp_path / 'resume.pt'
    mod.save_model(part, path)
    loaded = mod.load_model(path, vendor=VENDOR)
    mod.train_model(loaded, ToyEnv(), steps=1024)
    assert mod.parameter_digest(whole) == mod.parameter_digest(loaded)
    assert mod.actual_counters(whole) == mod.actual_counters(loaded)
    assert whole.replay.transition_sha256 == loaded.replay.transition_sha256
    assert whole.training_episode_history == loaded.training_episode_history


def test_missing_or_nonfinite_objective_cannot_count_optimizer_step(native):
    env = ToyEnv()
    model = small_model(env)
    class BadReplay:
        def sample(self, n):
            torch = native
            return (torch.full((n, 13), float('nan')), torch.zeros(n, 1), torch.zeros(n),
                torch.ones(n), torch.ones(n), torch.zeros(n, 13))
    with pytest.raises((FloatingPointError, ValueError)):
        model.agent.update_objectives(BadReplay(), 0)
    assert model.agent.critic_steps == model.agent.actor_steps == model.agent.entropy_steps == 0


def test_truncation_stores_real_next_state_and_bootstraps(native):
    replay = mod.ExactReplay(32)
    state, final = np.zeros(13, dtype=np.float32), np.full(13, 7., dtype=np.float32)
    replay.add(state, np.array([.5], dtype=np.float32), 1., False, True, final)
    assert replay.arrays[3][0].item() == 1. and replay.timeouts == 1
    assert np.array_equal(replay.arrays[-1][0].numpy(), final)
    sample = replay.sample(1)
    assert sample[2].shape == sample[3].shape == sample[4].shape == (1,)


def test_cpu_parity_load_preserves_already_initialized_cuda_rng(native, tmp_path):
    torch = native
    if not torch.cuda.is_available():
        pytest.skip('CUDA context is not available')
    torch.cuda.init()
    env = ToyEnv()
    model = small_model(env)
    mod.train_model(model, env, steps=544)
    path = tmp_path / 'cpu_parity.pt'
    mod.save_model(model, path)
    torch.cuda.manual_seed_all(812)
    before = [x.clone() for x in torch.cuda.get_rng_state_all()]
    mod.load_model(path, vendor=VENDOR, device='cpu')
    assert all(torch.equal(a, b) for a, b in zip(before, torch.cuda.get_rng_state_all()))
