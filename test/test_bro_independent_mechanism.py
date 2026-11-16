"""Independent BRO formulas from pinned author JAX sources, no market data.

Reference values are NumPy/scalar loops, never the adapter's loss helpers.
"""
import copy
import json
import math
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from sac_runtime import bro_study_model as implementation


def small_model():
    torch.set_num_threads(1)
    return implementation.BROModel(3, "cpu", {"actor_hidden": 8, "critic_hidden": 8,
        "n_quantiles": 3, "buffer_size": 128, "batch_size": 4})


def test_quantile_loss_value_and_gradient_against_independent_scalar_loops():
    prediction = np.asarray([[-.7, .4], [1.27, -.1]], dtype=np.float64)
    target = np.asarray([[-1.3, .8, 2.], [.2, -.6, 1.7]], dtype=np.float64)
    taus = np.asarray([[.25, .75]], dtype=np.float64)
    def reference(values):
        total = 0.
        for b in range(2):
            for i in range(2):
                for j in range(3):
                    error = target[b, j] - values[b, i]
                    huber = .5 * error ** 2 if abs(error) <= 1 else abs(error) - .5
                    total += abs(taus[0, i] - float(error < 0)) * huber
        return total / (2 * 3)  # sum predicted quantiles; mean batch and target quantiles
    value = torch.tensor(prediction, requires_grad=True)
    got = implementation.quantile_huber(value, torch.tensor(target), torch.tensor(taus))
    assert float(got.detach()) == pytest.approx(reference(prediction), abs=1e-14)
    got.backward()
    numerical = np.zeros_like(prediction)
    for b in range(2):
        for i in range(2):
            left, right = prediction.copy(), prediction.copy()
            left[b, i] -= 1e-6; right[b, i] += 1e-6
            numerical[b, i] = (reference(right) - reference(left)) / 2e-6
    np.testing.assert_allclose(value.grad.numpy(), numerical, atol=2e-9, rtol=0)


def test_target_reward_mask_entropy_and_no_pessimism_minimum():
    rewards = np.asarray([2., -3.])
    masks = np.asarray([1., 0.])
    q1 = np.asarray([[1., 2., 3.], [6., 7., 8.]])
    q2 = np.asarray([[5., 6., 7.], [-5., -6., -7.]])
    logp = np.asarray([[-.4], [.7]])
    expected = np.empty_like(q1)
    for b in range(2):
        for j in range(3):
            expected[b, j] = rewards[b] + .995 * masks[b] * ((q1[b, j] + q2[b, j]) / 2 - .8 * logp[b, 0])
    got = implementation.critic_target(*(torch.tensor(v) for v in (rewards, masks, q1, q2, logp)),
                                         .8, .995)
    np.testing.assert_allclose(got.numpy(), expected, atol=1e-14, rtol=0)
    assert np.all(got.numpy()[1] == -3.)


def test_kl_is_optimistic_unscaled_to_exploitation_gaussian():
    mc = np.asarray([[.2, -.1], [.5, .7]])
    sc = np.asarray([[.4, .8], [.7, 1.1]])
    mo = np.asarray([[.7, -.8], [-.2, .3]])
    so = np.asarray([[.3, .6], [.4, .8]])
    expected = []
    for b in range(2):
        value = 0.
        for d in range(2):
            sigma_q = so[b, d] / .75
            value += math.log(sc[b, d] / sigma_q) + (sigma_q ** 2 + (mo[b, d] - mc[b, d]) ** 2) / (2 * sc[b, d] ** 2) - .5
        expected.append(value)
    got = implementation.gaussian_kl(*(torch.tensor(x) for x in (mc, sc, mo, so)), .75)
    np.testing.assert_allclose(got.numpy(), expected, atol=1e-14, rtol=0)


def test_real_update_reads_next_observation_and_follows_author_order(monkeypatch):
    model = small_model()
    obs = torch.zeros((4, 13)); nxt = torch.full((4, 13), .7)
    batch = {"observation": obs, "next_observation": nxt,
             "action": torch.full((4, 1), .1), "reward": torch.arange(4, dtype=torch.float32),
             "mask": torch.tensor([1., 0., 1., 0.])}
    actor_inputs, target_inputs, target_has_grad, order = [], [], [], []
    model.actor.register_forward_pre_hook(lambda _, inputs: actor_inputs.append(inputs[0].detach().clone()))
    model.target_critic.register_forward_pre_hook(lambda _, inputs: target_inputs.append(inputs[0].detach().clone()))
    original_target = implementation.critic_target
    def watch_target(*args, **kwargs):
        result = original_target(*args, **kwargs)
        target_has_grad.append(result.requires_grad)
        return result
    monkeypatch.setattr(implementation, "critic_target", watch_target)
    old_target = [p.detach().clone() for p in model.target_critic.parameters()]
    original_step = model._step
    def watch_step(name, loss):
        if name == "actor":
            for before, current, updated in zip(old_target, model.critic.parameters(), model.target_critic.parameters()):
                torch.testing.assert_close(updated, before * .995 + current.detach() * .005, atol=1e-7, rtol=1e-6)
        order.append(name)
        return original_step(name, loss)
    monkeypatch.setattr(model, "_step", watch_step)
    model.update(batch)
    assert torch.equal(actor_inputs[0], nxt) and torch.equal(target_inputs[0], nxt)
    assert target_has_grad == [False]
    assert order == ["critic", "actor", "optimistic_actor", "temperature", "optimism", "regularizer"]
    assert all(value == 1 for value in model.counters["optimizer_steps"].values())


def test_dual_gradient_directions_and_inverse_parameterization():
    for requested in (.25, 1., 2.):
        raw = torch.tensor(implementation.adjustment_initial_raw(requested), dtype=torch.float64, requires_grad=True)
        value = implementation.adjustment(raw)
        assert float(value.detach()) == pytest.approx(requested, rel=1e-14)
        value.backward()
        expected_derivative = requested * 8.75 * (1 - math.tanh(float(raw.detach())) ** 2)
        assert float(raw.grad) == pytest.approx(expected_derivative, rel=1e-13)
    # H above target -> alpha falls; KL above target -> optimism falls and KL penalty rises.
    log_alpha = torch.tensor(.2, dtype=torch.float64, requires_grad=True)
    (log_alpha.exp() * (.3 - (-.5))).backward()
    assert float(log_alpha.grad) > 0
    for sign in (1., -1.):
        raw = torch.tensor(implementation.adjustment_initial_raw(1.), dtype=torch.float64, requires_grad=True)
        (sign * implementation.adjustment(raw) * (.2 - .05)).backward()
        assert math.copysign(1., float(raw.grad)) == sign


def test_reset_reconstructs_same_initial_model_preserves_replay_env_and_global_rng():
    model = small_model()
    initial = implementation.parameter_digest(model)
    initial_sampling_rng = model.torch_rng.get_state().clone()
    for _ in range(4):
        model.replay.add(np.zeros(13, np.float32), np.zeros(1, np.float32), 1., np.ones(13, np.float32), False)
    model.update(model.replay.sample(4, model.device))
    model.collector_state = {"marker": "must stay"}
    model.warmup_rng.normal(size=7)
    replay = model.replay
    replay_rng = copy.deepcopy(replay.rng.bit_generator.state)
    warmup_rng = copy.deepcopy(model.warmup_rng.bit_generator.state)
    state_py, state_np, state_torch = random.getstate(), copy.deepcopy(np.random.get_state()), torch.get_rng_state().clone()
    model.counters["environment_steps"] = 15001
    assert model.reset_networks_if_due()
    assert implementation.parameter_digest(model) == initial
    assert torch.equal(model.torch_rng.get_state(), initial_sampling_rng)
    assert model.replay is replay and replay.size == 4
    assert model.replay.rng.bit_generator.state == replay_rng
    assert model.warmup_rng.bit_generator.state == warmup_rng
    assert model.collector_state == {"marker": "must stay"}
    assert model.counters["gradient_update_rounds"] == 1 and model.counters["resets"] == 1
    assert all(not opt.state for opt in model.optimizers.values())
    assert random.getstate() == state_py
    assert np.array_equal(np.random.get_state()[1], state_np[1])
    assert torch.equal(torch.get_rng_state(), state_torch)
    assert not model.reset_networks_if_due()


def test_rr2_and_truncation_bootstrap_mask_use_real_collected_steps():
    class Toy:
        def __init__(self):
            self.training_episode_history = []
        def reset(self, seed=None):
            self.at = 0
            self.training_episode_history.append({"start": len(self.training_episode_history), "completed_steps": 0})
            return np.zeros(13, np.float32), {}
        def step(self, action):
            self.at += 1
            self.training_episode_history[-1]["completed_steps"] += 1
            return np.ones(13, np.float32) * self.at / 10, .1, False, self.at == 2, {}
    model = implementation.BROModel(0, "cpu", {"actor_hidden": 8, "critic_hidden": 8,
        "n_quantiles": 3, "buffer_size": 128, "batch_size": 4, "learning_starts": 2})
    record = implementation.train_model(model, Toy(), 6, 0)
    assert record["counters"]["environment_steps"] == 6
    assert record["counters"]["gradient_update_rounds"] == 8
    assert all(value == 8 for value in record["counters"]["optimizer_steps"].values())
    assert np.all(model.replay.mask[:6] == 1.)
    assert not np.array_equal(model.replay.observation[:6], model.replay.next_observation[:6])
