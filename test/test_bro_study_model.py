import copy
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sac_runtime.bro_study_model import (
    BROModel, Replay, actual_counters, adjustment, adjustment_initial_raw,
    create_inference, create_model, critic_target, gaussian_kl, load_model,
    parameter_digest, quantile_huber, save_model, squash_sample, train_model,
)


SMALL = {"actor_hidden": 8, "critic_hidden": 8, "n_quantiles": 4,
         "buffer_size": 64, "batch_size": 4, "learning_starts": 4, "reset_steps": [9]}


class TinyEnv:
    def __init__(self):
        self.observation_space = SimpleNamespace(shape=(13,))
        self.action_space = SimpleNamespace(shape=(1,))
        self.reset_calls = 0
        self.training_episode_history = []

    def reset(self, seed=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.reset_calls += 1
        self.start = int(self.np_random.integers(1000))
        self.elapsed = 0
        self.training_episode_history.append({"start": self.start, "completed_steps": 0})
        return np.full(13, self.start / 1000, np.float32), {}

    def step(self, action):
        self.elapsed += 1
        self.training_episode_history[-1]["completed_steps"] += 1
        obs = np.full(13, (self.start + self.elapsed) / 1000, np.float32)
        return obs, -float(action[0]) ** 2 * .01, False, self.elapsed == 4, {}


def make(seed=3, device="cpu"):
    return BROModel(seed, device, SMALL)


def test_source_quantile_huber_matches_hand_arithmetic():
    prediction = torch.tensor([[0.]], dtype=torch.float64)
    target = torch.tensor([[2.]], dtype=torch.float64)
    assert float(quantile_huber(prediction, target, torch.tensor([[.5]]))) == .75
    p = np.array([[0., 1.], [2., -1.]])
    t = np.array([[.4, 3.], [-2., .5]])
    tau = np.array([[.25, .75]])
    errors = t[:, None, :] - p[:, :, None]
    huber = np.where(abs(errors) <= 1, .5 * errors ** 2, abs(errors) - .5)
    expected = (abs(tau[:, :, None] - (errors < 0)) * huber).sum(1).mean()
    actual = quantile_huber(torch.tensor(p), torch.tensor(t), torch.tensor(tau))
    assert float(actual) == pytest.approx(expected, abs=1e-14)


def test_bellman_target_bootstraps_truncation_and_uses_both_quantiles():
    target = critic_target(torch.tensor([2., 2.]), torch.tensor([1., 0.]),
        torch.tensor([[2., 4.], [2., 4.]]), torch.tensor([[4., 6.], [4., 6.]]),
        torch.tensor([[-.5], [-.5]]), torch.tensor(.2), .995)
    np.testing.assert_allclose(target.numpy(), [[2 + .995 * 3.1, 2 + .995 * 5.1], [2, 2]], rtol=1e-6)
    replay = Replay(4, 0)
    replay.add(np.zeros(13), np.zeros(1), 1, np.ones(13), False)
    replay.add(np.zeros(13), np.zeros(1), 1, np.ones(13), True)
    assert replay.mask[:2].tolist() == [1., 0.]


def test_kl_removes_sampling_std_multiplier_exactly():
    zero = torch.zeros((3, 1), dtype=torch.float64)
    std = torch.tensor([[.2], [.3], [.5]], dtype=torch.float64)
    assert torch.equal(gaussian_kl(zero, std, zero, .75 * std, .75), torch.zeros(3, dtype=torch.float64))
    actual = gaussian_kl(zero, std, zero + .1, .75 * std, .75)
    np.testing.assert_allclose(actual.numpy(), (.1 ** 2 / (2 * std.numpy() ** 2)).ravel(), atol=1e-15)


def test_bounded_dual_adjustments_and_gradient_directions():
    for value in (1., .25):
        raw = torch.tensor(adjustment_initial_raw(value), dtype=torch.float64, requires_grad=True)
        assert float(adjustment(raw).detach()) == pytest.approx(value, abs=1e-14)
        (adjustment(raw) * (.2 - .05)).backward()
        assert float(raw.grad) > 0  # Optimism falls when KL exceeds its target.
        raw.grad = None
        (-adjustment(raw) * (.2 - .05)).backward()
        assert float(raw.grad) < 0  # KL regularizer rises for the same excess.


def test_tanh_jacobian_matches_independent_density():
    mu = torch.tensor([[.1], [-.3]], dtype=torch.float64)
    std = torch.tensor([[.5], [.8]], dtype=torch.float64)
    noise = torch.tensor([[.2], [-.1]], dtype=torch.float64)
    action, logp = squash_sample(mu, std, noise=noise)
    x = mu.numpy() + std.numpy() * noise.numpy()
    expected = -.5 * noise.numpy() ** 2 - np.log(std.numpy()) - .5 * math.log(2 * math.pi) - np.log1p(-np.tanh(x) ** 2)
    np.testing.assert_allclose(action.numpy(), np.tanh(x), atol=1e-15)
    np.testing.assert_allclose(logp.numpy(), expected, atol=1e-14)


def test_create_does_not_consume_training_episode_and_seeded_calendar_repeats():
    env = TinyEnv()
    model = create_model(env, 3, "cpu", SMALL)
    assert env.reset_calls == 0
    result = train_model(model, env, 10, 3)
    expected = np.random.default_rng(3).integers(1000, size=3).tolist()
    assert [row["start"] for row in result["training_episodes"]] == expected
    assert actual_counters(model)["environment_steps"] == 10
    assert actual_counters(model)["gradient_update_rounds"] == 12
    assert set(actual_counters(model)["optimizer_steps"].values()) == {12}
    assert set(actual_counters(model)["optimizer_current_stage_steps"].values()) == {4}
    assert model.reset_log[0]["environment_step"] == 9


def test_reset_restores_same_initial_weights_but_retains_replay_and_global_counts():
    model, fresh = make(), make()
    initial = parameter_digest(fresh)
    for i in range(8):
        model.replay.add(np.ones(13) * i, np.array([.1]), .1, np.ones(13) * (i + 1), False)
    model.update(model.replay.sample(4, model.device))
    assert parameter_digest(model) != initial
    model.counters["environment_steps"] = 9
    assert model.reset_networks_if_due()
    assert parameter_digest(model) == initial
    assert model.replay.size == 8 and model.counters["gradient_update_rounds"] == 1
    assert model.reset_log[0]["all_optimizers_fresh"]
    assert not model.reset_networks_if_due()


def test_critic_target_action_is_sampled_from_next_observation():
    model = make()
    calls = []
    hook = model.actor.register_forward_pre_hook(lambda module, inputs: calls.append(inputs[0].detach().cpu().clone()))
    model.update({"observation": torch.zeros((4, 13)), "next_observation": torch.ones((4, 13)),
        "action": torch.zeros((4, 1)), "reward": torch.zeros(4), "mask": torch.ones(4)})
    hook.remove()
    assert torch.equal(calls[0], torch.ones((4, 13)))
    assert torch.equal(calls[1], torch.zeros((4, 13)))


def test_training_samples_optimistic_policy_but_deterministic_eval_uses_base_mean():
    model = make()
    with torch.no_grad():
        model.actor.mu.weight.zero_(); model.actor.mu.bias.zero_()
    model.optimistic_actor.forward = lambda obs, mu, std, multiplier: (mu + 1, std * multiplier)
    obs = np.ones(13, np.float32)
    assert model.predict(obs, deterministic=True)[0][0] == 0
    assert model.predict(obs, deterministic=False)[0][0] > .5


def test_full_checkpoint_resume_is_exact_without_global_rng_changes(tmp_path):
    direct, split = make(), make()
    train_model(direct, TinyEnv(), 10, 3)
    train_model(split, TinyEnv(), 6, 3)
    checkpoint = tmp_path / "full.pt"
    receipt = save_model(split, checkpoint)
    assert receipt["full_checkpoint"]
    torch_before, numpy_before, python_before = torch.get_rng_state().clone(), np.random.get_state(), random.getstate()
    loaded = load_model(checkpoint)
    assert torch.equal(torch_before, torch.get_rng_state())
    assert np.array_equal(numpy_before[1], np.random.get_state()[1])
    assert python_before == random.getstate()
    train_model(loaded, TinyEnv(), 10, 3)
    assert parameter_digest(direct) == parameter_digest(loaded)
    assert direct.training_episodes == loaded.training_episodes
    assert actual_counters(direct) == actual_counters(loaded)
    assert torch.equal(direct.torch_rng.get_state(), loaded.torch_rng.get_state())
    np.testing.assert_array_equal(direct.replay.observation, loaded.replay.observation)
    assert direct.replay.rng.bit_generator.state == loaded.replay.rng.bit_generator.state


def test_inference_promotion_keeps_weights_rng_and_api_contract(tmp_path):
    model = make()
    train_model(model, TinyEnv(), 6, 3)
    digest, random_state = parameter_digest(model), model.torch_rng.get_state().clone()
    obs = np.random.default_rng(11).normal(size=(16, 13)).astype(np.float32)
    inference = create_inference(model)
    assert inference.raw_actions(obs).dtype == np.float64
    assert inference.predict(obs)[0].dtype == np.float32
    assert inference.raw_actions(obs).shape == (16, 1)
    assert parameter_digest(model) == digest
    assert torch.equal(model.torch_rng.get_state(), random_state)
    path = tmp_path / "full.pt"
    save_model(model, path)
    restored = create_inference(load_model(path))
    np.testing.assert_array_equal(inference.raw_actions(obs), restored.raw_actions(obs))


def test_invalid_config_and_nonfinite_observation_rejected():
    with pytest.raises(ValueError, match="RR2"):
        BROModel(0, config={"replay_ratio": 10})
    with pytest.raises(ValueError, match="Unknown"):
        BROModel(0, config={"phantom": 1})
    with pytest.raises(ValueError, match="Finite"):
        make().predict(np.full(13, np.nan))


def test_checkpoint_is_immutable_and_wrong_recipe_is_rejected(tmp_path):
    path = tmp_path / "immutable.pt"
    model = make()
    train_model(model, TinyEnv(), 6, 3)
    save_model(model, path)
    with pytest.raises(FileExistsError, match="immutable"):
        save_model(model, path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["recipe"]["source_commit"] = "wrong"
    corrupted = tmp_path / "wrong-recipe.pt"
    torch.save(payload, corrupted)
    with pytest.raises(ValueError, match="recipe/config identity"):
        load_model(corrupted)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Actual CUDA device required")
def test_full_native_architecture_cpu64_gpu64_and_native_target_gates():
    model = BROModel(0, "cuda:0")
    obs = np.random.default_rng(391).normal(size=(65, 13)).astype(np.float32)
    cpu, gpu = create_inference(model, "cpu"), create_inference(model, "cuda:0")
    error = abs(cpu.raw_actions(obs) - gpu.raw_actions(obs)).max()
    assert error <= 2e-12
    native, canonical = model.predict(obs)[0], cpu.predict(obs)[0]
    assert abs(.95 * np.maximum(native, 0) - .95 * np.maximum(canonical, 0)).max() <= 2e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Actual CUDA device required")
def test_cuda_full_resume_preserves_owned_sampling_rng_and_adam(tmp_path):
    direct, split = make(device="cuda:0"), make(device="cuda:0")
    train_model(direct, TinyEnv(), 10, 3)
    train_model(split, TinyEnv(), 6, 3)
    path = tmp_path / "cuda-full.pt"
    save_model(split, path)
    loaded = load_model(path, device="cuda:0")
    train_model(loaded, TinyEnv(), 10, 3)
    assert parameter_digest(direct) == parameter_digest(loaded)
    assert torch.equal(direct.torch_rng.get_state(), loaded.torch_rng.get_state())
    assert actual_counters(direct) == actual_counters(loaded)
