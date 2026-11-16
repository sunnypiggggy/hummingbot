"""Synthetic-only REDQ mechanism checks against the pinned author's source."""
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from sac_runtime.redq_study_model import (
    REDQModel, Replay, actual_counters, checkpoint_state_digest, create_inference, create_model,
    load_model, parameter_digest, sample_action, save_model, train_model,
)

SMALL = {"hidden_sizes": [8, 8], "buffer_size": 64, "batch_size": 4, "learning_starts": 4}
OFFICIAL_SHA = {
    "redq/algos/core.py": "cb2ff8dd198a8531d06048bd26872f2606da16c53135b3609ca9d7b22a92dc35",
    "redq/algos/redq_sac.py": "0a113f8910e12fc8a2adcbb7b7d8b53882db43fa9bace8cc85583d897f31ed58",
}


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def official(monkeypatch):
    default = Path(__file__).resolve().parents[1] / "results/backtests/eth_dsact_redq_30seeds_20261113/upstream/redq"
    root = Path(os.environ.get("REDQ_OFFICIAL_SOURCE", default))
    for name, expected in OFFICIAL_SHA.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
    for name in ("redq", "redq.algos"):
        module = ModuleType(name)
        module.__path__ = [str(root / name.replace(".", "/"))]
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("redq.algos.core", "redq.algos.redq_sac"):
        spec = importlib.util.spec_from_file_location(name, root / (name.replace(".", "/") + ".py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    return sys.modules["redq.algos.redq_sac"]


def native_agent(official, seed=3):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return official.REDQSACAgent("synthetic", 13, 1, 1., torch.device("cpu"),
            hidden_sizes=(8, 8), replay_size=64, batch_size=4,
            lr=.0003, gamma=.995, polyak=.995, target_entropy="auto",
            start_steps=4, delay_update_steps=4, utd_ratio=20, num_Q=10,
            num_min=2, policy_update_delay=20)


class TinyEnv:
    def __init__(self, terminal=False):
        self.observation_space = SimpleNamespace(shape=(13,))
        self.action_space = SimpleNamespace(shape=(1,))
        self.reset_calls = 0
        self.training_episode_history = []
        self.terminal = terminal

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
        return obs, -float(action[0]) ** 2 * .01, self.terminal and self.elapsed == 4, not self.terminal and self.elapsed == 4, {}


def make(seed=3, device="cpu"):
    return REDQModel(seed, device, SMALL)


def test_initialization_matches_pinned_official_including_discarded_target_draws(official):
    native, model = native_agent(official), make()
    for name, value in native.policy_net.state_dict().items():
        assert torch.equal(value, model.actor.state_dict()[name]), name
    for index in range(10):
        for name, value in native.q_net_list[index].state_dict().items():
            assert torch.equal(value, model.critic.member_state(index)[name])
            assert torch.equal(value, model.target_critic.member_state(index)[name])
    assert float(model.alpha) == pytest.approx(.2)
    assert float(model.log_alpha.detach()) == 0.


def test_tanh_log_density_preserves_official_epsilon_and_variance(official):
    native, model = native_agent(official), make()
    observation = torch.tensor(np.random.default_rng(7).normal(size=(8, 13)), dtype=torch.float32)
    # The same random stream drives Normal.rsample and the adapter's owned generator.
    torch.manual_seed(85)
    before = torch.get_rng_state().clone()
    expected = native.policy_net(observation)
    model.torch_rng.set_state(before)
    action, logp = sample_action(model.actor, observation, model.torch_rng)
    torch.testing.assert_close(action, expected[0], rtol=0, atol=0)
    torch.testing.assert_close(logp, expected[3], rtol=0, atol=0)
    mean, logs = model.actor(observation)
    noise = torch.full_like(mean, .3)
    a, p = sample_action(model.actor, observation, noise=noise)
    z = mean + logs.exp() * noise
    hand = (-((z - mean).square()) / (2 * logs.exp().square()) - logs.exp().log()
            - math.log(math.sqrt(2 * math.pi)) - torch.log(1 - a.square() + 1e-6)).sum(-1, keepdim=True)
    torch.testing.assert_close(p, hand, rtol=0, atol=0)


def test_batched_ten_losses_gradients_and_adam_moments_match_independent_official_qs(official):
    native, model = native_agent(official), make()
    for q in native.q_net_list:
        q.double()
    model.critic.double()
    optimizers = [torch.optim.Adam(q.parameters(), lr=.0003, foreach=False) for q in native.q_net_list]
    optimizer = torch.optim.Adam(model.critic.parameters(), lr=.0003, foreach=False)
    rng = np.random.default_rng(72)
    for _ in range(3):
        obs, action, target = (torch.tensor(rng.normal(size=shape), dtype=torch.float64) for shape in ((7, 13), (7, 1), (7, 1)))
        reference = torch.cat([q(torch.cat((obs, action), 1)) for q in native.q_net_list], 1)
        batched = model.critic(obs, action)
        torch.testing.assert_close(batched, reference, rtol=1e-14, atol=1e-14)
        loss = torch.nn.functional.mse_loss(batched, target.expand_as(batched)) * 10
        expected_loss = torch.nn.functional.mse_loss(reference, target.expand_as(reference)) * 10
        optimizer.zero_grad(); [opt.zero_grad() for opt in optimizers]
        loss.backward(); expected_loss.backward()
        for member, q in enumerate(native.q_net_list):
            for parameter, current in zip(q.parameters(), model.critic.parameters()):
                torch.testing.assert_close(current.grad[member], parameter.grad, rtol=2e-13, atol=2e-14)
        optimizer.step(); [opt.step() for opt in optimizers]
        for member, (q, opt) in enumerate(zip(native.q_net_list, optimizers)):
            for parameter, current in zip(q.parameters(), model.critic.parameters()):
                torch.testing.assert_close(current[member], parameter, rtol=2e-12, atol=2e-14)
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(optimizer.state[current][key][member], opt.state[parameter][key], rtol=2e-12, atol=2e-14)
                assert optimizer.state[current]["step"] == opt.state[parameter]["step"]


def test_two_native_utd_blocks_preserve_sample_subset_gradient_and_update_order(official, monkeypatch):
    native, model = native_agent(official), make()
    data = np.random.default_rng(61)
    for i in range(32):
        obs, act, nxt = data.normal(size=13).astype(np.float32), data.uniform(-1, 1, size=1).astype(np.float32), data.normal(size=13).astype(np.float32)
        reward, done = float(data.normal()), bool(i % 7 == 0)
        native.store_data(obs, act, reward, nxt, done)
        model.replay.add(obs, act, reward, nxt, done)
    calls, indices, subsets, alpha_before_targets, q0_gradients = [], [], [], [], []
    gradient_errors, loss_errors, moment_errors, parameter_errors = [], [], [], []
    original_sample, original_target = native.replay_buffer.sample_batch, native.get_redq_q_target_no_grad
    def sampled(batch_size):
        value = original_sample(batch_size); indices.append(value["idxs"].copy()); return value
    def targeted(*args):
        alpha_before_targets.append(native.alpha)
        value = original_target(*args); subsets.append(value[1].copy()); return value
    monkeypatch.setattr(native.replay_buffer, "sample_batch", sampled)
    monkeypatch.setattr(native, "get_redq_q_target_no_grad", targeted)
    # Observe the true author's ordering rather than constructing a second adapter.
    for label, optimizer in (("alpha", native.alpha_optim), ("q0", native.q_optimizer_list[0]), ("actor", native.policy_optimizer)):
        original = optimizer.step
        def observed(*args, _old=original, _label=label, **kwargs):
            if _label == "q0":
                q0_gradients.append([p.grad.detach().clone() for p in native.q_net_list[0].parameters()])
                if calls and calls[-1] == "alpha":
                    assert any(p.grad is not None for p in native.policy_net.parameters())
            calls.append(_label); return _old(*args, **kwargs)
        monkeypatch.setattr(optimizer, "step", observed)
    np.random.seed(711); torch.manual_seed(711)
    np_before, torch_before = np.random.get_state(), torch.get_rng_state().clone()
    native_logs = []
    logger = SimpleNamespace(store=lambda **kwargs: native_logs.append(kwargs))
    native.train(logger); native.train(logger)
    model.numpy_rng.set_state(np_before); model.torch_rng.set_state(torch_before)
    adapter_calls = []
    for label, optimizer in (("alpha", model.optimizers["entropy"]), ("q0", model.optimizers["critic"]), ("actor", model.optimizers["actor"])):
        original = optimizer.step
        def observed(*args, _old=original, _label=label, **kwargs):
            if _label == "q0":
                for parameter, expected in zip(model.critic.parameters(), q0_gradients[len([x for x in adapter_calls if x == "q0"])]):
                    torch.testing.assert_close(parameter.grad[0], expected, rtol=3e-5, atol=2e-6)
                    gradient_errors.append(float((parameter.grad[0] - expected).abs().max()))
                if adapter_calls and adapter_calls[-1] == "alpha":
                    assert any(p.grad is not None for p in model.actor.parameters())
            adapter_calls.append(_label); return _old(*args, **kwargs)
        monkeypatch.setattr(optimizer, "step", observed)
    for i in range(40):
        batch, ids = model.replay.sample(4, "cpu")
        assert float(model.alpha) == pytest.approx(alpha_before_targets[i], abs=2e-7)
        result = model.update(batch, update_actor=i % 20 == 19)
        np.testing.assert_array_equal(ids, indices[i]); np.testing.assert_array_equal(result["subset"], subsets[i])
        if i % 20 == 19:
            expected = native_logs[i // 20]
            assert float(result["critic_loss"]) / 10 == pytest.approx(expected["LossQ1"], rel=3e-6, abs=3e-7)
            assert float(result["actor_loss"]) == pytest.approx(expected["LossPi"], rel=3e-6, abs=3e-7)
            assert float(result["alpha_loss"]) == pytest.approx(expected["LossAlpha"], rel=3e-6, abs=3e-7)
            loss_errors.extend([abs(float(result["critic_loss"]) / 10 - expected["LossQ1"]),
                abs(float(result["actor_loss"]) - expected["LossPi"]), abs(float(result["alpha_loss"]) - expected["LossAlpha"])])
    assert alpha_before_targets[:20] == [.2] * 20 and all(x > .9 for x in alpha_before_targets[20:])
    assert adapter_calls == calls
    assert calls[:19] == ["q0"] * 19 and calls[19:22] == ["alpha", "q0", "actor"]
    assert actual_counters(model)["gradient_update_rounds"] == 40
    assert actual_counters(model)["actor_optimizer_steps"] == 2
    assert actual_counters(model)["individual_critic_optimizer_steps"] == 400
    for name, value in native.policy_net.state_dict().items():
        torch.testing.assert_close(value, model.actor.state_dict()[name], rtol=2e-5, atol=2e-6)
        parameter_errors.append(float((value - model.actor.state_dict()[name]).abs().max()))
    for member in range(10):
        for name, value in native.q_net_list[member].state_dict().items():
            torch.testing.assert_close(value, model.critic.member_state(member)[name], rtol=2e-5, atol=2e-6)
            parameter_errors.append(float((value - model.critic.member_state(member)[name]).abs().max()))
        for name, value in native.q_target_net_list[member].state_dict().items():
            torch.testing.assert_close(value, model.target_critic.member_state(member)[name], rtol=2e-5, atol=2e-6)
        native_state = native.q_optimizer_list[member].state_dict()["state"]
        for index, parameter in enumerate(model.critic.parameters()):
            for name in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(native_state[index][name], model.optimizers["critic"].state[parameter][name][member], rtol=3e-5, atol=2e-7)
                moment_errors.append(float((native_state[index][name] - model.optimizers["critic"].state[parameter][name][member]).abs().max()))
    assert float(model.alpha) == pytest.approx(native.alpha, abs=2e-7)
    print("REDQ_NATIVE_REFERENCE " + json.dumps({"rounds": 40, "independent_q_networks": 10,
        "critic_steps_per_network": 40, "actor_steps": 2, "entropy_steps": 2,
        "fresh_minibatches_compared": 40, "random_subsets_compared": 40, "sample_and_subset_sequences_exact": True,
        "sample_sequence_sha256": hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest(),
        "subset_sequence_sha256": hashlib.sha256(np.asarray(subsets, dtype="<i8").tobytes()).hexdigest(),
        "native_order_matches": True, "alpha_first20_is_point2": True, "alpha_round21_above_point9": True,
        "critic_loss_scaling": "mean over batch and tenQs times10",
        "max_loss_abs_error": max(loss_errors), "max_q0_gradient_abs_error": max(gradient_errors),
        "max_adam_moment_abs_error": max(moment_errors), "max_final_parameter_abs_error": max(parameter_errors)}, sort_keys=True))


def test_create_no_reset_counters_exact_warmup_and_truncation_bootstrap():
    env = TinyEnv()
    model = create_model(env, 3, "cpu", SMALL)
    assert env.reset_calls == 0
    record = train_model(model, env, 8, 3)
    count = actual_counters(model)
    assert record["counters"] == count
    assert count["environment_steps"] == count["replay_add_calls"] == count["replay_transitions"] == 8
    assert count["gradient_update_rounds"] == count["target_update_rounds"] == count["replay_sample_calls"] == count["target_subset_draws"] == 80
    assert count["actor_optimizer_steps"] == count["entropy_optimizer_steps"] == 4
    assert count["critic_optimizer_steps"] == 80 and count["individual_critic_optimizer_steps"] == 800
    assert count["critic_optimizer_steps_per_network"] == [80] * 10
    assert [x["start"] for x in record["training_episodes"]] == np.random.default_rng(3).integers(1000, size=2).tolist()
    assert model.replay.mask[:8].tolist() == [1.] * 8
    terminal = make(); train_model(terminal, TinyEnv(True), 4, 3)
    assert terminal.replay.mask[:4].tolist() == [1., 1., 1., 0.]
    assert len({tuple(x["target_subset"]) for x in record["sampling_trace"]}) > 1
    assert any(len(set(x["replay_indices"])) < len(x["replay_indices"]) for x in record["sampling_trace"])


def test_owned_rng_global_isolation_and_exact_full_resume(tmp_path):
    direct, split = make(), make()
    state = torch.get_rng_state().clone(), np.random.get_state(), random.getstate()
    train_model(direct, TinyEnv(), 8, 3)
    train_model(split, TinyEnv(), 6, 3)
    file = tmp_path / "full.pt"; assert save_model(split, file)["full_checkpoint"]
    loaded = load_model(file)
    train_model(loaded, TinyEnv(), 8, 3)
    assert parameter_digest(direct) == parameter_digest(loaded)
    assert actual_counters(direct) == actual_counters(loaded)
    assert direct.training_episodes == loaded.training_episodes
    assert direct.sampling_trace == loaded.sampling_trace
    assert torch.equal(direct.torch_rng.get_state(), loaded.torch_rng.get_state())
    np.testing.assert_array_equal(direct.replay.action, loaded.replay.action)
    assert torch.equal(state[0], torch.get_rng_state())
    assert np.array_equal(state[1][1], np.random.get_state()[1]) and state[2] == random.getstate()


def test_checkpoint_immutable_wrong_recipe_and_missing_replay_fail(tmp_path):
    model = make(); train_model(model, TinyEnv(), 6, 3)
    file = tmp_path / "immutable.pt"; save_model(model, file)
    with pytest.raises(FileExistsError, match="immutable"):
        save_model(model, file)
    data = torch.load(file, weights_only=False); data["recipe"]["source_commit"] = "wrong"
    wrong = tmp_path / "wrong.pt"; torch.save(data, wrong)
    with pytest.raises(ValueError, match="identity"):
        load_model(wrong)
    inference_only = tmp_path / "inference.pt"; save_model(model, inference_only, include_replay=False)
    with pytest.raises(ValueError, match="full replay"):
        train_model(load_model(inference_only), TinyEnv(), 8, 3)


@pytest.mark.parametrize("damage", ["all_optimizers", "critic_optimizer", "adam_state", "adam_step_missing", "adam_step_wrong",
    "actor_step_wrong", "adam_moment_shape", "optimizer_lr", "network", "alpha_missing", "alpha_wrong", "counter_wrong"])
def test_incomplete_or_inconsistent_full_checkpoint_is_rejected(tmp_path, damage):
    model = make(); train_model(model, TinyEnv(), 6, 3)
    file = tmp_path / "full.pt"; save_model(model, file)
    payload = torch.load(file, weights_only=False)
    state = payload["optimizers"]["critic"]["state"]
    first = next(iter(state))
    if damage == "all_optimizers":
        payload["optimizers"] = {}
    elif damage == "critic_optimizer":
        del payload["optimizers"]["critic"]
    elif damage == "adam_state":
        state.clear()
    elif damage == "adam_step_missing":
        del state[first]["step"]
    elif damage == "adam_step_wrong":
        state[first]["step"] = torch.tensor(0.)
    elif damage == "actor_step_wrong":
        next(iter(payload["optimizers"]["actor"]["state"].values()))["step"] -= 1
    elif damage == "adam_moment_shape":
        state[first]["exp_avg"] = torch.zeros(1)
    elif damage == "optimizer_lr":
        payload["optimizers"]["critic"]["param_groups"][0]["lr"] = .01
    elif damage == "network":
        del payload["networks"]["target_critic"]
    elif damage == "alpha_missing":
        del payload["alpha"]
    elif damage == "alpha_wrong":
        payload["alpha"] = torch.tensor([.2])
    elif damage == "counter_wrong":
        payload["counters"]["gradient_update_rounds"] += 1
    payload["checkpoint_state_sha256"] = checkpoint_state_digest(payload)
    broken = tmp_path / "broken.pt"; torch.save(payload, broken)
    with pytest.raises(ValueError, match="REDQ checkpoint"):
        load_model(broken)


@pytest.mark.parametrize("damage", ["replay_zeroed", "environment_pickle", "numpy_global_rng", "network_double"])
@pytest.mark.parametrize("reseal", [False, True])
def test_full_state_digest_and_typed_validation_reject_corrupted_nonparameter_state(tmp_path, damage, reseal):
    model = make(); train_model(model, TinyEnv(), 6, 3)
    file = tmp_path / "full.pt"; save_model(model, file)
    payload = torch.load(file, weights_only=False)
    if damage == "replay_zeroed":
        for name in ("observation", "next_observation", "action", "reward", "mask"):
            payload["replay"][name].fill(0)
    elif damage == "environment_pickle":
        payload["collector_state"]["environment_dict"] = b"not a pickle environment"
    elif damage == "numpy_global_rng":
        payload["numpy_global_rng_state"] = None
    elif damage == "network_double":
        name = next(iter(payload["networks"]["actor"]))
        payload["networks"]["actor"][name] = payload["networks"]["actor"][name].double()
    assert payload["checkpoint_state_sha256"] != checkpoint_state_digest(payload)
    if reseal:
        # Exercise structural checks independently of the transport digest.
        payload["checkpoint_state_sha256"] = checkpoint_state_digest(payload)
    broken = tmp_path / "broken.pt"; torch.save(payload, broken)
    with pytest.raises(ValueError, match="REDQ checkpoint"):
        load_model(broken, restore_rng=False)


def test_inference_float64_immutable_float32_api(tmp_path):
    model = make(); train_model(model, TinyEnv(), 6, 3)
    obs = np.random.default_rng(91).normal(size=(16, 13)).astype(np.float32)
    digest, rng = parameter_digest(model), model.torch_rng.get_state().clone()
    inference = create_inference(model)
    assert inference.raw_actions(obs).dtype == np.float64 and inference.predict(obs)[0].dtype == np.float32
    assert inference.raw_actions(obs).shape == (16, 1)
    assert digest == parameter_digest(model) and torch.equal(rng, model.torch_rng.get_state())
    file = tmp_path / "full.pt"; save_model(model, file)
    np.testing.assert_array_equal(inference.raw_actions(obs), create_inference(load_model(file)).raw_actions(obs))
    with pytest.raises(ValueError, match="Finite"):
        model.predict(np.full(13, np.nan))
    with pytest.raises(ValueError, match="deterministic"):
        inference.predict(obs, False)


def test_invalid_recipe_cannot_silently_lower_redq_budget():
    for cfg in ({"replay_ratio": 2}, {"num_critics": 2}, {"target_subset_size": 1}, {"policy_delay": 1}):
        with pytest.raises(ValueError, match="N10/M2/UTD20"):
            REDQModel(0, config=cfg)
    with pytest.raises(ValueError, match="Unknown"):
        REDQModel(0, config={"phantom": 1})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Actual CUDA required")
def test_trained_full_width_cpu64_gpu64_native32_and_cuda_resume(tmp_path):
    torch.backends.cuda.matmul.allow_tf32 = False
    direct = REDQModel(3, "cuda:0", {**SMALL, "hidden_sizes": [128, 128]})
    split = REDQModel(3, "cuda:0", {**SMALL, "hidden_sizes": [128, 128]})
    train_model(direct, TinyEnv(), 8, 3); train_model(split, TinyEnv(), 6, 3)
    file = tmp_path / "cuda.pt"; save_model(split, file)
    child = subprocess.run([sys.executable, "-c",
        "import sys,os,numpy,torch;from sac_runtime.redq_study_model import load_model,actual_counters,create_inference;"
        "assert os.environ['CUDA_VISIBLE_DEVICES']=='';assert not torch.cuda.is_initialized();"
        "m=load_model(sys.argv[1],device='cpu');c=actual_counters(m);"
        "assert c['environment_steps']==6 and c['gradient_update_rounds']==40 and c['actor_optimizer_steps']==2;"
        "assert c['individual_critic_optimizer_steps']==400;"
        "a=create_inference(m).raw_actions(numpy.zeros(13,numpy.float32));assert a.dtype==numpy.float64 and numpy.isfinite(a).all();"
        "assert not torch.cuda.is_initialized()", str(file)], capture_output=True, text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert child.returncode == 0, child.stdout + child.stderr
    loaded = load_model(file, "cuda:0"); train_model(loaded, TinyEnv(), 8, 3)
    assert parameter_digest(loaded) == parameter_digest(direct)
    assert actual_counters(loaded) == actual_counters(direct)
    obs = np.random.default_rng(71).normal(size=(130, 13)).astype(np.float32)
    cpu, gpu = create_inference(direct), create_inference(direct, "cuda:0")
    math_error = float(abs(cpu.raw_actions(obs) - gpu.raw_actions(obs)).max())
    assert math_error <= 2e-12
    native, canonical = direct.predict(obs)[0], cpu.predict(obs)[0]
    native_error = float(abs(.95 * np.maximum(native, 0) - .95 * np.maximum(canonical, 0)).max())
    assert native_error <= 2e-5
    print("REDQ_NUMERIC_GATE " + json.dumps({"observations": 130, "cpu64_gpu64_max_abs": math_error,
        "native32_vs_cpu64_target_max_abs": native_error, "math64_gate": 2e-12, "native32_gate": 2e-5,
        "trained_synthetic_only": True, "cuda_resume_exact": True}, sort_keys=True))
