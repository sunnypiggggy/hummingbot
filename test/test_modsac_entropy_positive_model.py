"""Independent positive-target mechanism checks; no annual outcome is read.

The controlled test performs one native optimizer update per target from the
same real training replay. The runner alone owns the three 1,024-step smoke
models; an optional, explicit smoke-root test checks their complete state.
"""
from copy import deepcopy
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="Run the real mechanism checks in the V100 research environment")

from sac_runtime import modsac_entropy_model as negative
from sac_runtime import modsac_entropy_positive_model as positive
from sac_runtime import modsac_inference_v2 as inference
from sac_runtime import modsac_usdt_experiment as base


def exact(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left.cpu(), right.cpu())
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(exact(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return isinstance(right, type(left)) and len(left) == len(right) and all(exact(a, b) for a, b in zip(left, right))
    return left == right


@pytest.fixture(scope="module")
def vendor():
    return Path(os.environ.get("MODSAC_VENDOR", "/home/sunny/research/eth_fdusd_modsac_sac_30seeds_20261101/vendor/ElegantRL"))


@pytest.fixture(scope="module")
def dataset():
    return base.load_usdt(os.environ.get("MODSAC_USDT_DATA", "/home/sunny/research/btceth_rl_20261029/data/crypto_rl_btceth_20261029/dataset.pkl.gz"))


@pytest.fixture
def env(dataset):
    return base.make_train_env(dataset)


def test_private_namespaces_keep_all_previous_targets_unchanged(env, vendor):
    original, previous = base.native_module(), negative.native_module()
    old_contract, previous_contract = deepcopy(original.ALGORITHM_CONTRACT), deepcopy(previous.ALGORITHM_CONTRACT)
    modules = [positive.native_module(value) for value in positive.TARGETS]
    assert len({id(original), id(previous), *(id(module) for module in modules)}) == 5
    assert len({module.__name__ for module in modules}) == 3
    for target, module in zip(positive.TARGETS, modules):
        assert positive.native_module(target) is module
        assert module.ALGORITHM_CONTRACT["target_entropy"] == target
        model = positive.create_model(env, 3, vendor=vendor, target_entropy=target)
        assert model.agent.target_entropy == model.parameters["target_entropy"] == target
        assert model.identity["target_entropy"] == target
        assert model.identity["symbol"] == "ETHUSDT" and model.identity["capital_quote"] == 10000
        assert positive.recipe_digest(model) == model.recipe_sha256
    assert original.ALGORITHM_CONTRACT == old_contract
    assert previous.ALGORITHM_CONTRACT == previous_contract
    assert original.ALGORITHM_CONTRACT["target_entropy"] == 0
    assert previous.ALGORITHM_CONTRACT["target_entropy"] == -1
    assert original.create_model(env, 3, vendor=vendor, parameters=base.PARAMETERS).agent.target_entropy == 0
    assert negative.create_model(env, 3, vendor=vendor).agent.target_entropy == -1


@pytest.mark.parametrize("target", positive.TARGETS)
def test_initial_network_optimizers_replay_counters_rng_identical(env, vendor, target):
    original = base.native_module()
    old = original.create_model(env, 3, vendor=vendor, parameters=base.PARAMETERS)
    before_rng = original._rng_state()
    model = positive.create_model(env, 3, vendor=vendor, target_entropy=target)
    assert exact(before_rng, original._rng_state())
    for name in ("act", "cri", "act_target", "cri_target"):
        assert exact(getattr(old.agent, name).state_dict(), getattr(model.agent, name).state_dict())
    for name in ("act_optimizer", "cri_optimizer", "alpha_optim"):
        assert exact(getattr(old.agent, name).state_dict(), getattr(model.agent, name).state_dict())
    assert exact(old.replay.state_dict(), model.replay.state_dict())
    assert original.actual_counters(old) == positive.actual_counters(model)
    assert original.parameter_digest(old) == positive.parameter_digest(model)
    assert {key: value for key, value in model.parameters.items() if key != "target_entropy"} == base.PARAMETERS
    assert model.collector_state is None and model.training_episode_history == []


@pytest.mark.parametrize("target", [0, -1, -.5, .3, float("nan"), float("inf"), True])
def test_unregistered_target_rejected(env, vendor, target):
    with pytest.raises(ValueError):
        positive.create_model(env, 3, vendor=vendor, target_entropy=target)


@pytest.mark.parametrize("changes", [{"learning_rate": .001}, {"gamma": .99}, {"target_entropy": .5}, {"net_dims": [64, 64]}])
def test_shared_parameter_or_target_override_rejected(env, vendor, changes):
    with pytest.raises(ValueError):
        positive.create_model(env, 3, vendor=vendor, target_entropy=.25, parameters=changes)


def _fill_real_replay(model, payload):
    arrays = payload["replay"]["arrays"]
    assert len(arrays[0]) >= 512
    for index in range(512):
        # Stored old smoke transitions are actual causal training observations.
        model.replay.add(arrays[0][index].numpy(), arrays[1][index].numpy(), float(arrays[2][index, 0]),
                         False, (index + 1) % 32 == 0, arrays[5][index].numpy())


def test_controlled_real_batch_gradients_semantics_and_complete_save_load(env, vendor, tmp_path):
    warmup_path = Path(os.environ.get("MODSAC_WARMUP_CHECKPOINT", "/home/sunny/research/eth_usdt_modsac_sac_30seeds_20261101/probe/smoke_attempt1/models/modsac/seed3/checkpoint.pt"))
    warmup = torch.load(warmup_path, map_location="cpu", weights_only=True)
    original = base.native_module()
    control = original.create_model(env, 3, vendor=vendor, parameters=base.PARAMETERS)
    _fill_real_replay(control, warmup)
    current_logprobs, observed = [], {}
    native_logprob, native_backward = control.agent.act.get_action_logprob, control.agent.optimizer_backward

    def observe_logprob(state):
        action, logprob = native_logprob(state)
        current_logprobs.append(logprob.detach().cpu().numpy().copy())
        return action, logprob

    def observe_backward(optimizer, objective):
        if optimizer is control.agent.alpha_optim:
            observed["objective"] = float(objective.detach())
        return native_backward(optimizer, objective)

    def observe_gradient(value):
        observed["gradient"] = float(value)

    control.agent.act.get_action_logprob = observe_logprob
    control.agent.optimizer_backward = observe_backward
    handle = control.agent.alpha_log.register_hook(observe_gradient)
    state = original._rng_state()
    initial_digest = original.parameter_digest(control)
    control.agent.update_objectives(control.replay, 0)
    end_rng = original._rng_state()
    handle.remove()
    rows = []
    for target in positive.TARGETS:
        model = positive.create_model(env, 3, vendor=vendor, target_entropy=target)
        assert positive.parameter_digest(model) == initial_digest
        _fill_real_replay(model, warmup)
        original._restore_rng(state, "cpu")
        model.agent.update_objectives(model.replay, 0)
        assert exact(end_rng, original._rng_state())
        trace = model.agent.last_update_trace
        logprobs = np.asarray(model.agent.entropy_diagnostics["logprob_probes"][0]["current_logprobs_float32"], dtype=np.float32)
        np.testing.assert_array_equal(current_logprobs[1], logprobs)
        assert math.isclose(trace["alpha_gradient_raw"] - observed["gradient"], target, abs_tol=2e-6)
        assert math.isclose(trace["alpha_gradient_raw"], target - float(logprobs.mean()), abs_tol=2e-6)
        # SB3 uses -log_alpha*(logpi + target_SB3); setting target_SB3=-target
        # yields exactly the same scalar gradient, not an equivalent algorithm.
        sb3_gradient = -float((logprobs.astype(np.float64) - target).mean())
        assert math.isclose(trace["alpha_gradient_raw"], sb3_gradient, abs_tol=2e-6)
        assert trace["target_entropy_actual"] == target and trace["alpha_adam_step"] == 1
        assert float(model.agent.alpha_log) < -1  # this controlled batch has positive native gradient
        for name in ("cri", "cri_target"):
            assert exact(getattr(control.agent, name).state_dict(), getattr(model.agent, name).state_dict())
        assert positive.actual_counters(model)["critic_updates"] == 1
        path = tmp_path / f"target{target}.pt"
        saved = positive.save_model(model, path)
        before_rng = original._rng_state()
        loaded = positive.load_model(path, vendor=vendor)
        assert exact(before_rng, original._rng_state())
        assert exact(loaded.resume_rng, before_rng)
        assert positive.parameter_digest(loaded) == saved["network_sha256"]
        assert positive.recipe_digest(loaded) == saved["recipe_sha256"]
        assert loaded.agent.target_entropy == target
        for name in ("act", "cri", "act_target", "cri_target"):
            assert exact(getattr(model.agent, name).state_dict(), getattr(loaded.agent, name).state_dict())
        for name in ("act_optimizer", "cri_optimizer", "alpha_optim"):
            assert getattr(model.agent, name).state_dict()["state"]  # real nonempty Adam state
            assert exact(getattr(model.agent, name).state_dict(), getattr(loaded.agent, name).state_dict())
        assert exact(model.replay.state_dict(), loaded.replay.state_dict())
        assert positive.actual_counters(model) == positive.actual_counters(loaded)
        assert exact(model.agent.entropy_diagnostics, loaded.agent.entropy_diagnostics)
        with pytest.raises(FileExistsError):
            positive.save_model(model, path)
        with pytest.raises(ValueError):
            original.load_model(path, vendor=vendor)
        for other in positive.TARGETS:
            if other != target:
                with pytest.raises(ValueError):
                    positive.native_module(other).load_model(path, vendor=vendor)
        rows.append({"target_entropy": target, "native_alpha_gradient": trace["alpha_gradient_raw"],
                     "control_gradient": observed["gradient"], "gradient_difference": trace["alpha_gradient_raw"] - observed["gradient"],
                     "equivalent_sb3_entropy_target": -target, "alpha_after_optimizer": trace["alpha_log_after_optimizer"],
                     "source_model_initial_sha256": initial_digest, "save_load_complete_adam_replay_rng_equal": True})
    evidence = os.environ.get("MODSAC_POSITIVE_EVIDENCE")
    if evidence:
        destination = Path(evidence); destination.mkdir(parents=True, exist_ok=True)
        with (destination / "paired_alpha_probe.json").open("x", encoding="utf-8") as stream:
            json.dump({"passed": True, "role": "single controlled native gradient per target, not formal training",
                       "warmup_checkpoint_sha256": base.sha(warmup_path), "control_target": 0,
                       "controlled_batches": rows, "same_real_batch_and_rng": True,
                       "private_requests": 0, "real_orders": 0}, stream, indent=2, allow_nan=False)


@pytest.mark.parametrize("target", positive.TARGETS)
def test_cpu64_inference_preserves_source_and_has_identical_initial_actions(env, vendor, target):
    original = base.native_module()
    control = original.create_model(env, 3, vendor=vendor, parameters=base.PARAMETERS)
    model = positive.create_model(env, 3, vendor=vendor, target_entropy=target)
    observation, _ = env.reset(seed=3)
    values = np.asarray([observation], dtype=np.float32)
    before = positive.parameter_digest(model)
    left = inference.create_inference(control, "modsac", "cpu")
    right = inference.create_inference(model, "modsac", "cpu")
    np.testing.assert_array_equal(left.raw_actions(values), right.raw_actions(values))
    assert np.max(np.abs(right.raw_actions(values) - right.raw_actions(values[0]))) <= 2e-12
    assert right.certificate["promoted_roundtrip_exact"] and right.source_unchanged()
    assert positive.parameter_digest(model) == before
    assert positive.actual_counters(model)["env_steps"] == 0


@pytest.mark.parametrize("target", positive.TARGETS)
def test_tampered_actual_target_recipe_or_common_parameter_rejected(env, vendor, target, tmp_path):
    model = positive.create_model(env, 3, vendor=vendor, target_entropy=target)
    path = tmp_path / "checkpoint.pt"
    positive.save_model(model, path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    variants = [("parameters", "gamma", .99), ("parameters", "target_entropy", 0),
                ("identity", "target_entropy", 0), ("entropy_extension", "target_entropy_actual", 0),
                ("contract", "target_entropy", 0), ("entropy_extension", "recipe_sha256", "wrong")]
    for index, (section, field, value) in enumerate(variants):
        changed = deepcopy(payload); changed[section][field] = value
        bad = tmp_path / f"tampered{index}.pt"; torch.save(changed, bad)
        with pytest.raises(ValueError):
            positive.load_model(bad, vendor=vendor)


def test_existing_trained_smoke_complete_resume_and_actions(vendor, tmp_path):
    """Optional explicit post-smoke check; run with -k trained_smoke after runner's one smoke."""
    root_value = os.environ.get("MODSAC_POSITIVE_SMOKE_ROOT")
    if not root_value:
        pytest.skip("Post-smoke state test needs the runner's existing three real smoke checkpoints")
    root = Path(root_value)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "Run this GPU resume check with one explicit UUID-isolated V100"
    paths = sorted(root.glob("models/*/seed3/checkpoint.pt"))
    paths = [path for path in paths if torch.load(path, map_location="cpu", weights_only=True).get("entropy_extension", {}).get("schema") == positive.RECIPE_SCHEMA]
    assert len(paths) == 3
    targets = set()
    for index, path in enumerate(paths):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        target = payload["entropy_extension"]["target_entropy_actual"]; targets.add(target)
        before_rng = positive.native_module(target)._rng_state()
        model = positive.load_model(path, vendor=vendor)
        assert exact(before_rng, positive.native_module(target)._rng_state())
        assert exact(payload["rng"], model.resume_rng)
        assert positive.actual_counters(model)["env_steps"] == 1024
        assert positive.actual_counters(model)["critic_updates"] == 512
        assert model.collector_state and len(model.training_episode_history) == 32
        assert exact(model.collector_state, payload["collector_state"])
        assert exact(model.training_episode_history, payload["training_episodes"])
        assert exact(model.replay.state_dict(), payload["replay"])
        for name, state in payload["optimizers"].items():
            assert state["state"] and exact(getattr(model.agent, name).state_dict(), state)
        # CPU inference loading deliberately does not initialize CUDA; it must
        # preserve the current caller streams and retain the saved GPU RNG in
        # resume_rng. Exact training-state re-save needs the original GPU-kind
        # context: an uninitialized CPU-only process has no current CUDA RNG
        # to snapshot. This does not change or re-train the smoke checkpoint.
        model = positive.load_model(path, vendor=vendor, device="cuda:0", restore_rng=True)
        assert exact(payload["rng"], positive.native_module(target)._rng_state())
        copy_path = tmp_path / f"trained{index}.pt"
        positive.save_model(model, copy_path)
        copy_payload = torch.load(copy_path, map_location="cpu", weights_only=True)
        for field in ("modules", "optimizers", "alpha_log", "counters", "rng", "replay", "collector_state", "training_episodes", "entropy_extension"):
            assert exact(payload[field], copy_payload[field]), field
        loaded = positive.load_model(copy_path, vendor=vendor, device="cuda:0", restore_rng=True)
        assert exact(payload["rng"], positive.native_module(target)._rng_state())
        observations = np.stack([np.asarray(payload["collector_state"]["observation"], dtype=np.float32), payload["replay"]["arrays"][0][0].numpy()])
        np.testing.assert_array_equal(model.predict(observations)[0], loaded.predict(observations)[0])
    assert targets == set(positive.TARGETS)
