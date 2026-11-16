import ast
import copy
import json
import math
import os
import pickle
from pathlib import Path
import random
import time
from types import SimpleNamespace
from typing import Dict, Tuple

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sac_runtime.dsact_study_model import (
    DSACTModel, PARAMETERS, RECIPE, Replay, actual_counters, create_inference,
    checkpoint_state_digest, create_model, distribution_critic_loss, distribution_targets, load_model,
    parameter_digest, save_model, squash_sample, train_model, verify_upstream,
)


UPSTREAM = Path(os.environ.get("DSACT_OFFICIAL_SOURCE", Path(__file__).resolve().parents[1] /
                              "results/backtests/eth_dsact_redq_30seeds_20261113/upstream/dsact"))
SMALL = {"hidden_sizes": [8, 8], "buffer_size": 64, "batch_size": 4, "learning_starts": 4}


@pytest.fixture(autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class TinyEnv:
    """Synthetic observations and economics only; no market/data/API access."""
    def __init__(self):
        self.observation_space = SimpleNamespace(shape=(13,))
        self.action_space = SimpleNamespace(shape=(1,), low=np.array([-1.]), high=np.array([1.]))
        self.reset_calls, self.training_episode_history = 0, []

    def reset(self, seed=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.reset_calls += 1
        self.start, self.elapsed, self.cash, self.inventory = int(self.np_random.integers(1000)), 0, 10000., 0.
        self.training_episode_history.append({"start": self.start, "completed_steps": 0})
        return np.full(13, self.start / 1000, np.float32), {}

    def step(self, action):
        assert action.shape == (1,) and -1 <= action[0] <= 1
        self.elapsed += 1
        self.training_episode_history[-1]["completed_steps"] += 1
        exposure = .95 * max(float(action[0]), 0.)
        self.inventory, self.cash = exposure * 10000, (1 - exposure) * 10000
        observation = np.full(13, (self.start + self.elapsed) / 1000, np.float32)
        return observation, -.001 * abs(float(action[0])), False, self.elapsed == 4, {}


def make(seed=3, device="cpu", config=None):
    return DSACTModel(seed, device, {**SMALL, **(config or {})})


def batch():
    rng = np.random.default_rng(42)
    return {"observation": torch.tensor(rng.normal(size=(4, 13)), dtype=torch.float32),
            "next_observation": torch.tensor(rng.normal(size=(4, 13)), dtype=torch.float32),
            "action": torch.tensor(rng.uniform(-1, 1, size=(4, 1)), dtype=torch.float32),
            "reward": torch.tensor([.01, -.02, .003, .1]), "mask": torch.tensor([1., 0., 1., 1.])}


def assert_tree_equal(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left.cpu(), right.cpu())
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert set(left) == set(right)
        for key in left:
            assert_tree_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_tree_equal(a, b)
    else:
        assert left == right


def test_pinned_source_and_json_recipe_disclose_native_differences():
    assert verify_upstream(UPSTREAM)["commit"] == RECIPE["upstream_commit"]
    assert json.loads(json.dumps(RECIPE)) == RECIPE
    assert "No license" in RECIPE["license"]
    assert PARAMETERS["hidden_sizes"] == [128, 128]
    assert RECIPE["study_adaptations"]["network"]["native"] == [256, 256, 256]
    rounds = 32768 - PARAMETERS["learning_starts"]
    assert rounds == 32256 and (rounds + 1) // PARAMETERS["policy_delay"] == 16128


def test_targets_use_expectation_and_min_mean_branch_with_q2_ties():
    double = lambda x: torch.tensor(x, dtype=torch.float64, requires_grad=True)
    rewards, masks = double([1, 2, 3, 4]), double([1, 1, 0, 1])
    current, running_std = double([0, 10, 1, 0]), double(2.)
    means1, samples1 = double([2, 3, -1, 2]), double([100, -40, 999, 100])
    means2, samples2 = double([3, 1, -2, 2]), double([-100, 40, -999, -100])
    logp = double([-.5, -.25, 99, -1])
    target, bound = distribution_targets(rewards, masks, current, running_std, means1, samples1,
                                         means2, samples2, logp, .2, .995)
    expected = np.array([1, 2, 3, 4]) + .995 * np.array([1, 1, 0, 1]) * (np.array([2, 1, -2, 2]) - .2 * logp.detach().numpy())
    np.testing.assert_allclose(target.numpy(), expected, atol=1e-14)
    np.testing.assert_allclose(bound.numpy(), [6, 16, 3, -6], atol=1e-14)
    assert not target.requires_grad and not bound.requires_grad


def test_output_mean_and_std_gradients_match_independent_hand_calculation():
    mean = torch.tensor([0., 100., -2.], dtype=torch.float64, requires_grad=True)
    std = torch.tensor([.5, 2., 20.], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([2., -100., 1.], dtype=torch.float64, requires_grad=True)
    bound = torch.tensor([1., 105., -5.], dtype=torch.float64, requires_grad=True)
    running = torch.tensor(3., dtype=torch.float64, requires_grad=True)
    loss = distribution_critic_loss(mean, std, target, bound, running)
    loss.backward()
    q, s, y, b = (x.detach().numpy() for x in (mean, std, target, bound))
    rho = np.clip(9 / (s ** 2 + .1), .1, 10)
    error = abs(q - b)
    huber = np.where(error <= 50, .5 * error ** 2, 50 * (error - 25))
    np.testing.assert_allclose(mean.grad.numpy(), rho * np.clip(q - y, -50, 50) / 3, atol=1e-14)
    np.testing.assert_allclose(std.grad.numpy(), rho * (s ** 2 - huber) / (s + .1) / 3, atol=1e-14)
    assert target.grad is None and bound.grad is None and running.grad is None


def test_tanh_density_uses_pinned_epsilon_and_no_extra_point95_action_scale():
    mean, std, noise = (torch.tensor(x, dtype=torch.float64) for x in ([[.1], [-.3]], [[.5], [.8]], [[.2], [-.1]]))
    action, logp = squash_sample(mean, std, noise=noise)
    a = np.tanh(mean.numpy() + std.numpy() * noise.numpy())
    expected = (-.5 * noise.numpy() ** 2 - np.log(std.numpy()) - .5 * math.log(2 * math.pi) - np.log(1 + 1e-6 - a ** 2)).sum(-1)
    np.testing.assert_allclose(action.numpy(), a, atol=1e-15)
    np.testing.assert_allclose(logp.numpy(), expected, atol=1e-14)
    model = make()
    with torch.no_grad():
        for p in model.actor.parameters():
            p.zero_()
        model.actor.policy[-2].bias[0] = 20
    assert float(model.predict(np.zeros(13, np.float32))[0][0]) == 1.


def test_std_ema_first_batch_and_smoothing_are_separate_and_detached():
    model = make(config={"learning_rate": 1e-30})
    for critic, bias in ((model.q1, 0.), (model.q2, 1.)):
        with torch.no_grad():
            for p in critic.parameters():
                p.zero_()
            critic.q[-2].bias[1] = bias
    model.update(batch())
    first = [float(model.mean_std1), float(model.mean_std2)]
    np.testing.assert_allclose(first, [math.log(2), math.log1p(math.e)], rtol=1e-7)
    with torch.no_grad():
        model.q1.q[-2].bias[1] = 2
        model.q2.q[-2].bias[1] = -1
    model.update(batch())
    expected = np.array(first) * .995 + .005 * np.logaddexp(0, [2., -1.])
    np.testing.assert_allclose([float(model.mean_std1), float(model.mean_std2)], expected, atol=1e-7)
    assert not model.mean_std1.requires_grad and not model.mean_std2.requires_grad


def test_target_actor_uses_next_observation_and_delayed_target_updates():
    model, data = make(), batch()
    seen = []
    hook = model.actor_target.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
    model.update(data)
    assert torch.equal(seen[0], data["next_observation"])
    targets = {name: copy.deepcopy(getattr(model, name).state_dict()) for name in ("actor_target", "q1_target", "q2_target")}
    model.update(data)
    hook.remove()
    for name, state in targets.items():
        assert_tree_equal(state, getattr(model, name).state_dict())
    counts = actual_counters(model)
    assert counts["critic_optimizer_steps"] == 2
    assert counts["actor_optimizer_steps"] == counts["entropy_optimizer_steps"] == counts["target_update_rounds"] == 1


def test_create_has_no_reset_and_collector_retains_original_seeded_episode_calendar():
    env = TinyEnv()
    model = create_model(env, 3, "cpu", SMALL)
    assert env.reset_calls == 0 and float(model.log_alpha.detach()) == 1.
    record = train_model(model, env, 10, 3)
    assert [x["start"] for x in record["training_episodes"]] == np.random.default_rng(3).integers(1000, size=3).tolist()
    count = actual_counters(model)
    assert count["environment_steps"] == count["replay_add_calls"] == count["replay_transitions"] == 10
    assert count["gradient_update_rounds"] == count["critic_optimizer_steps"] == 6
    assert count["actor_optimizer_steps"] == count["entropy_optimizer_steps"] == count["target_update_rounds"] == 3
    assert count["optimizer_current_stage_steps"] == {"q1": 6, "q2": 6, "actor": 3, "temperature": 3}
    assert record["parity_observations"].shape == (10, 13)
    assert model.replay.mask[:10].tolist() == [1.] * 10  # Four-step truncations bootstrap.
    replay = Replay(2, 0)
    replay.add(np.zeros(13), np.zeros(1), 0, np.ones(13), True)
    assert replay.mask[0] == 0


@pytest.mark.parametrize("split_at", [4, 5, 6, 8])
def test_full_checkpoint_continuation_is_exact_across_mid_episode_and_delay_boundaries(tmp_path, split_at):
    direct, split = make(), make()
    train_model(direct, TinyEnv(), 12, 3)
    train_model(split, TinyEnv(), split_at, 3)
    path = tmp_path / "full.pt"
    assert save_model(split, path)["full_checkpoint"]
    cpu_rng, np_rng, py_rng = torch.get_rng_state().clone(), copy.deepcopy(np.random.get_state()), random.getstate()
    loaded = load_model(path)
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert_tree_equal(np_rng, np.random.get_state())
    assert py_rng == random.getstate()
    train_model(loaded, TinyEnv(), 12, 3)
    assert parameter_digest(direct) == parameter_digest(loaded)
    assert_tree_equal(direct.replay.state_dict(), loaded.replay.state_dict())
    assert_tree_equal(direct.counters, loaded.counters)
    assert_tree_equal(direct.training_episodes, loaded.training_episodes)
    assert_tree_equal(direct.parity_observations, loaded.parity_observations)
    assert torch.equal(direct.torch_rng.get_state(), loaded.torch_rng.get_state())
    for name in direct.optimizers:
        assert_tree_equal(direct.optimizers[name].state_dict(), loaded.optimizers[name].state_dict())
    assert_tree_equal(pickle_environment(direct), pickle_environment(loaded))


def pickle_environment(model):
    import pickle
    state = pickle.loads(model.collector_state["environment_dict"])
    return {name: state[name] for name in ("cash", "inventory", "elapsed", "start", "training_episode_history", "reset_calls")}


def canonical_actions(model, observation):
    x = np.asarray(observation, dtype=np.float32).astype(np.float64)
    layers = list(model.actor.policy)
    for layer in layers:
        if isinstance(layer, torch.nn.Linear):
            x = x @ layer.weight.detach().cpu().numpy().astype(np.float64).T + layer.bias.detach().cpu().numpy().astype(np.float64)
        elif isinstance(layer, torch.nn.GELU):
            x = .5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
    return np.tanh(x[..., :1])


def test_cpu_fp64_inference_matches_independent_erf_math_and_keeps_source_rng():
    model = DSACTModel(3)
    observations = np.random.default_rng(44).normal(size=(128, 13)).astype(np.float32)
    source, rng = parameter_digest(model), model.torch_rng.get_state().clone()
    inference = create_inference(model)
    raw, canonical = inference.raw_actions(observations), canonical_actions(model, observations)
    np.testing.assert_allclose(raw, canonical, rtol=0, atol=2e-12)
    np.testing.assert_allclose(model.predict(observations)[0], raw, rtol=0, atol=2e-5)
    assert raw.dtype == np.float64 and inference.predict(observations)[0].dtype == np.float32
    assert parameter_digest(model) == source and torch.equal(rng, model.torch_rng.get_state())
    with pytest.raises(ValueError, match="deterministic"):
        inference.predict(observations, False)


@pytest.mark.parametrize("device", ["cuda:0", "cuda:1"])
def test_each_gpu_fp64_canonical_gate_and_exact_same_device_resume(tmp_path, device):
    if not torch.cuda.is_available() or torch.cuda.device_count() <= int(device[-1]):
        pytest.skip("Two GPUs are exercised on the V100 research host")
    direct, split = make(device=device), make(device=device)
    train_model(direct, TinyEnv(), 10, 3)
    train_model(split, TinyEnv(), 5, 3)
    path = tmp_path / "cuda_full.pt"
    save_model(split, path)
    resumed = load_model(path, device=device)
    train_model(resumed, TinyEnv(), 10, 3)
    assert parameter_digest(direct) == parameter_digest(resumed)
    assert_tree_equal(direct.optimizers["actor"].state_dict(), resumed.optimizers["actor"].state_dict())
    # Numeric gates also exercise the actual frozen128x128 architecture.
    direct = DSACTModel(3, device=device)
    observations = np.random.default_rng(44).normal(size=(128, 13)).astype(np.float32)
    math64 = canonical_actions(direct, observations)
    cpu64, gpu64 = create_inference(direct, "cpu"), create_inference(direct, device)
    np.testing.assert_allclose(cpu64.raw_actions(observations), math64, rtol=0, atol=2e-12)
    np.testing.assert_allclose(gpu64.raw_actions(observations), math64, rtol=0, atol=2e-12)
    np.testing.assert_allclose(direct.predict(observations)[0], math64, rtol=0, atol=2e-5)
    on_cpu = load_model(path, device="cpu")
    with pytest.raises(ValueError, match="device-generator"):
        train_model(on_cpu, TinyEnv(), 10, 3)


def test_original_single_pair_environment_with_synthetic_hourly_data_restores_exactly(tmp_path):
    import pandas as pd
    from scripts.single_pair_rl_env import SinglePairEnv
    index = pd.date_range("2019-01-01", "2025-01-01", freq="h", inclusive="left", tz="UTC")
    hour = np.arange(len(index), dtype=float)
    price = 1000 * np.exp(.00001 * hour + .01 * np.sin(hour / 37))
    values = {"open": price, "high": price * 1.002, "low": price * .998,
              "close": price * (1 + .0001 * np.sin(hour)), "volume": 1000 + 20 * np.cos(hour / 24)}
    data = {"hourly_" + name: pd.DataFrame({"ETHUSDT": value}, index=index) for name, value in values.items()}
    data["assets"] = {"ETHUSDT": {"symbol": "ETH", "quote": "USDT"}}

    def environment():
        return SinglePairEnv(data, "ETHUSDT", "2020-01-01", "2025-01-01", costs={"fee": .001, "slippage": .0002},
                             capital=10000., training=True, episode_days=32, record_history=False)

    direct_env, split_env = environment(), environment()
    direct, split = create_model(direct_env, 3, "cpu", SMALL), create_model(split_env, 3, "cpu", SMALL)
    assert not direct_env.training_episode_history and not split_env.training_episode_history
    train_model(direct, direct_env, 33, 3)
    train_model(split, split_env, 17, 3)
    path = tmp_path / "original_env_synthetic_full.pt"
    save_model(split, path)
    restored, restored_env = load_model(path), environment()
    train_model(restored, restored_env, 33, 3)
    assert parameter_digest(direct) == parameter_digest(restored)
    assert direct.training_episodes == restored.training_episodes
    assert [row["completed_steps"] for row in direct.training_episodes] == [32, 1]
    assert direct_env.ledger.cash == restored_env.ledger.cash
    assert direct_env.ledger.positions == restored_env.ledger.positions
    assert direct_env.current_date == restored_env.current_date


def test_checkpoint_immutable_recipe_ema_integrity_and_replay_requirement(tmp_path):
    model, path = make(), tmp_path / "full.pt"
    train_model(model, TinyEnv(), 6, 3)
    save_model(model, path)
    with pytest.raises(FileExistsError, match="immutable"):
        save_model(model, path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["scalars"]["mean_std1"] += 1
    bad = tmp_path / "bad_ema.pt"
    torch.save(payload, bad)
    with pytest.raises(ValueError, match="digest"):
        load_model(bad)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["recipe"]["upstream_commit"] = "wrong"
    payload["checkpoint_state_sha256"] = checkpoint_state_digest(payload)
    bad_recipe = tmp_path / "bad_recipe.pt"
    torch.save(payload, bad_recipe)
    with pytest.raises(ValueError, match="recipe"):
        load_model(bad_recipe)
    stripped = tmp_path / "no_replay.pt"
    save_model(model, stripped, include_replay=False)
    with pytest.raises(ValueError, match="full replay"):
        train_model(load_model(stripped), TinyEnv(), 10, 3)


@pytest.mark.parametrize("mutation", ["missing_optimizer", "empty_adam_state", "missing_parameter_state", "wrong_one_adam_step",
    "missing_moment", "wrong_optimizer_rate", "missing_scalar", "extra_scalar", "wrong_scalar_shape",
    "wrong_replay_size", "wrong_replay_shape", "wrong_replay_mask", "wrong_replay_action",
    "missing_collector", "wrong_collector_observation", "wrong_history", "missing_rng",
    "invalid_numpy_rng", "invalid_cpu_rng", "invalid_owned_rng", "invalid_environment_blob", "wrong_environment_history",
    "wrong_network_dtype"])
def test_recomputed_state_hash_cannot_bypass_checkpoint_structure_and_actual_steps(tmp_path, mutation):
    model, path = make(), tmp_path / "full.pt"
    train_model(model, TinyEnv(), 6, 3)
    save_model(model, path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    q_state = payload["optimizers"]["q1"]["state"]
    first = next(iter(q_state))
    if mutation == "missing_optimizer":
        payload["optimizers"] = {}
    elif mutation == "empty_adam_state":
        q_state.clear()
    elif mutation == "missing_parameter_state":
        q_state.pop(first)
    elif mutation == "wrong_one_adam_step":
        q_state[first]["step"].zero_()  # Other parameter steps remain correct.
    elif mutation == "missing_moment":
        q_state[first].pop("exp_avg")
    elif mutation == "wrong_optimizer_rate":
        payload["optimizers"]["q1"]["param_groups"][0]["lr"] = .5
    elif mutation == "missing_scalar":
        payload["scalars"].pop("mean_std1")
    elif mutation == "extra_scalar":
        payload["scalars"]["foreign"] = torch.tensor(0.)
    elif mutation == "wrong_scalar_shape":
        payload["scalars"]["mean_std1"] = payload["scalars"]["mean_std1"].reshape(1)
    elif mutation == "wrong_replay_size":
        payload["replay"]["size"] = 0
    elif mutation == "wrong_replay_shape":
        payload["replay"]["observation"] = np.zeros((0, 13), np.float32)
    elif mutation == "wrong_replay_mask":
        payload["replay"]["mask"][0] = 2
    elif mutation == "wrong_replay_action":
        payload["replay"]["action"][0] = 2
    elif mutation == "missing_collector":
        payload["collector_state"] = None
    elif mutation == "wrong_collector_observation":
        payload["collector_state"]["observation"] += 1
    elif mutation == "wrong_history":
        payload["training_episodes"][0]["completed_steps"] += 1
    elif mutation == "missing_rng":
        payload.pop("torch_generator_state")
    elif mutation == "invalid_numpy_rng":
        payload["numpy_global_rng_state"] = None
    elif mutation == "invalid_cpu_rng":
        payload["torch_cpu_rng_state"] = torch.zeros(1, dtype=torch.uint8)
    elif mutation == "invalid_owned_rng":
        payload["torch_generator_state"] = torch.zeros(1, dtype=torch.uint8)
    elif mutation == "invalid_environment_blob":
        payload["collector_state"]["environment_dict"] = b"not a pickle environment"
    elif mutation == "wrong_environment_history":
        environment = pickle.loads(payload["collector_state"]["environment_dict"])
        environment["training_episode_history"][0]["completed_steps"] += 1
        payload["collector_state"]["environment_dict"] = pickle.dumps(environment, protocol=5)
    elif mutation == "wrong_network_dtype":
        actor = payload["networks"]["actor"]
        name = next(iter(actor))
        actor[name] = actor[name].double()
    payload["checkpoint_state_sha256"] = checkpoint_state_digest(payload)
    corrupt = tmp_path / (mutation + ".pt")
    torch.save(payload, corrupt)
    with pytest.raises(ValueError):
        load_model(corrupt)


@pytest.mark.parametrize("mutation", ["zero_replay", "zero_moments", "different_owned_rng", "different_warmup_rng", "different_environment_blob"])
def test_valid_shaped_resume_state_tampering_fails_full_state_hash(tmp_path, mutation):
    model, path = make(), tmp_path / "full.pt"
    train_model(model, TinyEnv(), 6, 3)
    save_model(model, path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if mutation == "zero_replay":
        payload["replay"]["observation"].fill(0)
    elif mutation == "zero_moments":
        for state in payload["optimizers"]["q1"]["state"].values():
            state["exp_avg"].zero_()
    elif mutation == "different_owned_rng":
        payload["torch_generator_state"] = torch.Generator().manual_seed(991).get_state()
    elif mutation == "different_warmup_rng":
        payload["warmup_rng_state"] = np.random.default_rng(991).bit_generator.state
    elif mutation == "different_environment_blob":
        payload["collector_state"]["environment_dict"] += b"changed"
    corrupt = tmp_path / (mutation + ".pt")
    torch.save(payload, corrupt)
    with pytest.raises(ValueError, match="training-state digest"):
        load_model(corrupt)


@pytest.mark.parametrize("steps", [0, 3, 4, 5])
def test_fresh_warmup_and_odd_gradient_full_checkpoints_remain_valid(tmp_path, steps):
    model = make()
    if steps:
        train_model(model, TinyEnv(), steps, 3)
    path = tmp_path / "valid.pt"
    save_model(model, path)
    restored = load_model(path)
    assert parameter_digest(model) == parameter_digest(restored)
    assert actual_counters(model) == actual_counters(restored)
    direct = make()
    train_model(direct, TinyEnv(), 8, 3)
    train_model(restored, TinyEnv(), 8, 3)
    assert parameter_digest(direct) == parameter_digest(restored)


def test_invalid_config_observations_and_action_space_fail_closed():
    for config in ({"phantom": 1}, {"learning_rate": float("nan")}, {"policy_delay": 1}, {"hidden_sizes": [8]}, {"batch_size": 1000001}):
        with pytest.raises(ValueError):
            make(config=config)
    with pytest.raises(ValueError, match="Finite"):
        make().predict(np.full(13, np.nan))
    env = TinyEnv()
    env.action_space.low = np.array([-.95])
    with pytest.raises(ValueError, match="action space"):
        create_model(env, 0, "cpu", SMALL)


def test_one_update_matches_pinned_upstream_gradients_order_and_delayed_steps():
    """Execute the pinned class independently with controlled networks/RNG.

    AST selects only the official class to avoid importing its Gym/TensorBoard
    framework. No source body is changed and no market environment is involved.
    """
    tree = ast.parse((UPSTREAM / "dsac_v2.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DSAC_V2")
    namespace = {"torch": torch, "Normal": torch.distributions.Normal, "huber_loss": torch.nn.functional.huber_loss,
                 "Dict": Dict, "Tuple": Tuple, "time": time,
                 "tb_tags": {"loss_actor": "actor", "loss_critic": "critic", "alg_time": "time"}}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "pinned_dsac_v2.py", "exec"), namespace)
    dist_namespace = {}
    exec(compile((UPSTREAM / "utils/act_distribution_cls.py").read_text(), "pinned_distribution.py", "exec"), dist_namespace)
    port = make()
    clone = make()

    class CriticWrapper(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, obs, action):
            mean, std = self.net(obs, action)
            return torch.stack((mean, std), dim=-1)

    class ActorWrapper(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, obs):
            mean, std = self.net(obs)
            return torch.cat((mean, std), dim=-1)

    networks = SimpleNamespace(q1=CriticWrapper(clone.q1), q2=CriticWrapper(clone.q2),
        q1_target=CriticWrapper(clone.q1_target), q2_target=CriticWrapper(clone.q2_target),
        policy=ActorWrapper(clone.actor), policy_target=ActorWrapper(clone.actor_target), log_alpha=clone.log_alpha,
        q1_optimizer=clone.optimizers["q1"], q2_optimizer=clone.optimizers["q2"],
        policy_optimizer=clone.optimizers["actor"], alpha_optimizer=clone.optimizers["temperature"],
        create_action_distributions=dist_namespace["TanhGaussDistribution"])
    native = namespace["DSAC_V2"].__new__(namespace["DSAC_V2"])
    native.networks, native.gamma, native.tau, native.tau_b = networks, .995, .005, .005
    native.auto_alpha, native.target_entropy, native.delay_update = True, -1., 2
    native.mean_std1, native.mean_std2 = -1., -1.
    for iteration in range(3):
        data = batch()
        seed = 722 + iteration
        port.torch_rng.manual_seed(seed)
        port.update(data)
        torch.manual_seed(seed)
        native.local_update({"obs": data["observation"], "obs2": data["next_observation"], "act": data["action"],
                             "rew": data["reward"], "done": 1 - data["mask"]}, iteration)
        for name in ("q1", "q2", "actor", "q1_target", "q2_target", "actor_target"):
            for actual, expected in zip(getattr(port, name).parameters(), getattr(clone, name).parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=3e-7)
        torch.testing.assert_close(port.log_alpha, clone.log_alpha, rtol=0, atol=1e-7)
        torch.testing.assert_close(port.mean_std1, native.mean_std1, rtol=0, atol=1e-7)
        torch.testing.assert_close(port.mean_std2, native.mean_std2, rtol=0, atol=1e-7)
