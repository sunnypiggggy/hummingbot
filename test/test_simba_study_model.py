"""Mechanism checks use a synthetic Gym environment, never market outcomes."""
import copy
import hashlib
import json
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
gym = pytest.importorskip("gymnasium")

from sac_runtime.simba_study_model import (
    PARAMETERS, RECIPE, SimBaEncoder, SimBaResidual, actual_counters,
    create_inference, create_model, load_model, parameter_digest, save_model, train_model,
)


class SyntheticEnv(gym.Env):
    SYMBOLS = ("ETHUSDT",)
    capital, cash_floor, max_asset_weight, training = 10000., .05, .95, True
    observation_space = gym.spaces.Box(-10., 10., shape=(13,), dtype=np.float32)
    action_space = gym.spaces.Box(-1., 1., shape=(1,), dtype=np.float32)

    def __init__(self):
        self.training_episode_history = []
        self.resets = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.at = 0
        self.resets += 1
        self.offset = self.np_random.uniform(-.3, .3, 10).astype(np.float32)
        self.training_episode_history.append({"start": self.resets, "completed_steps": 0})
        return self.obs(), {}

    def obs(self):
        return np.r_[self.offset + self.at / 100., 0., 1., 0.].astype(np.float32)

    def step(self, action):
        self.at += 1
        self.training_episode_history[-1]["completed_steps"] += 1
        return self.obs(), float(-float(action[0]) ** 2 * .01), False, self.at == 32, {}


def test_residual_matches_independent_numpy_pre_norm_equation():
    block = SimBaResidual(2).double()
    with torch.no_grad():
        block.norm.weight.copy_(torch.tensor([1.2, .8], dtype=torch.float64))
        block.norm.bias.copy_(torch.tensor([.1, -.2], dtype=torch.float64))
        block.expand.weight.copy_(torch.arange(16, dtype=torch.float64).reshape(8, 2) / 10 - .6)
        block.expand.bias.fill_(.01)
        block.contract.weight.copy_(torch.arange(16, dtype=torch.float64).reshape(2, 8) / 20 - .2)
        block.contract.bias.fill_(-.03)
    x = np.asarray([[1., 3.], [-2., .5]], dtype=np.float64)
    mean = x.mean(axis=1, keepdims=True)
    norm = (x - mean) / np.sqrt(((x - mean) ** 2).mean(axis=1, keepdims=True) + 1e-6)
    norm = norm * np.asarray([1.2, .8]) + np.asarray([.1, -.2])
    expanded = np.maximum(norm @ (np.arange(16).reshape(8, 2) / 10 - .6).T + .01, 0.)
    expected = x + expanded @ (np.arange(16).reshape(2, 8) / 20 - .2).T - .03
    np.testing.assert_allclose(block(torch.from_numpy(x)).detach().numpy(), expected, atol=1e-14, rtol=1e-14)


def test_architecture_and_optimizer_ownership_are_real():
    env = SyntheticEnv()
    model = create_model(env, 0, device="cpu")
    assert env.resets == 0  # Constructor never consumes the training calendar.
    assert len(model.actor.latent_pi.blocks) == 1
    assert all(len(q[0].blocks) == 2 for q in model.critic.q_networks)
    assert model.actor.latent_pi.final_norm.eps == 1e-6
    assert model.target_entropy == -1. and model.ent_coef == "auto"
    assert model.ent_coef_optimizer.param_groups[0]["lr"] == .0003
    assert model.actor.optimizer.param_groups[0]["weight_decay"] == 0
    assert model.actor.optimizer.param_groups[0]["eps"] == 1e-8
    assert set(map(id, model.actor.parameters())) == {id(p) for g in model.actor.optimizer.param_groups for p in g["params"]}
    assert set(map(id, model.critic.parameters())) == {id(p) for g in model.critic.optimizer.param_groups for p in g["params"]}
    assert all(torch.equal(a, b) for a, b in zip(model.critic.parameters(), model.critic_target.parameters()))
    assert isinstance(model.actor.latent_pi, SimBaEncoder)


def test_declared_recipe_is_architecture_ablation_not_author_hyperparameters():
    assert RECIPE["variant"] == "simba_architecture_original_sb3_sac_ablation"
    assert "512" in RECIPE["adaptations"]["critic_width"]
    assert "disabled" in RECIPE["adaptations"]["rsnorm"]
    with pytest.raises(ValueError, match="not a hyperparameter search"):
        create_model(SyntheticEnv(), 0, device="cpu", config={**PARAMETERS, "gamma": .9})
    with pytest.raises(ValueError, match="seed0..29"):
        create_model(SyntheticEnv(), 30, device="cpu")


def test_full_checkpoint_optimizer_replay_collector_and_rng_roundtrip(tmp_path):
    env = SyntheticEnv()
    model = create_model(env, 7, device="cpu")
    record = train_model(model, env, steps=520, seed=7)
    assert record["counters"]["optimizer_steps"] == {"actor": 8, "critic": 8, "entropy": 8}
    assert env.resets == 17 and len(record["parity_observations"]) == 2
    assert len(model.replay_buffer.timeout_records) == 16
    assert all(row["effective_done"] == 0. for row in model.replay_buffer.timeout_records)
    probes = np.asarray(record["parity_observations"], dtype=np.float32)
    cpu_math = create_inference(model)
    before = cpu_math.raw_actions(probes)
    manifest = save_model(model, tmp_path / "checkpoint")
    assert manifest["full_training_state_retained"] and not manifest["training_resume_api_enabled"]
    random.seed(91); np.random.seed(91); torch.manual_seed(91)
    python_state, numpy_state, torch_state = random.getstate(), copy.deepcopy(np.random.get_state()), torch.get_rng_state().clone()
    loaded = load_model(tmp_path / "checkpoint")
    assert random.getstate() == python_state
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert parameter_digest(loaded) == parameter_digest(model)
    assert actual_counters(loaded) == actual_counters(model)
    assert loaded.replay_buffer.transition_digest.hexdigest() == record["transition_sha256"]
    np.testing.assert_array_equal(create_inference(loaded).raw_actions(probes), before)
    assert isinstance(loaded._simba_environment_evidence, bytes) and loaded._simba_environment_evidence
    assert loaded._simba_collector_evidence["_last_obs"].shape == (1, 13)
    assert cpu_math.source_unchanged()
    with pytest.raises(ValueError, match="already-trained"):
        train_model(loaded, env, steps=520, seed=7)


def test_checkpoint_tampering_is_rejected(tmp_path):
    model = create_model(SyntheticEnv(), 0, device="cpu")
    train_model(model, model.get_env().envs[0].unwrapped, steps=1, seed=0)
    save_model(model, tmp_path / "checkpoint")
    file = tmp_path / "checkpoint" / "model.zip"
    file.write_bytes(file.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="bytes differ"):
        load_model(tmp_path / "checkpoint")


def test_cpu_canonical_float64_batch_and_single_actions_match():
    model = create_model(SyntheticEnv(), 3, device="cpu")
    observations = np.random.default_rng(20).normal(size=(6, 13)).astype(np.float32)
    inference = create_inference(model)
    actions = inference.raw_actions(observations)
    assert actions.dtype == np.float64
    for index in range(6):
        np.testing.assert_allclose(inference.raw_actions(observations[index]), actions[index], atol=2e-12, rtol=0.)
    assert inference.predict(observations)[0].dtype == np.float32
    assert np.all(np.abs(actions) <= 1.)
