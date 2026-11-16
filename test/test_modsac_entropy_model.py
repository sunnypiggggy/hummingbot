"""Focused temperature-ablation checks; Torch execution is required on V100."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="The local Windows environment has no Torch; run the real tests on V100")

from sac_runtime import modsac_entropy_model as entropy
from sac_runtime import modsac_usdt_experiment as base


def exact(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


@pytest.fixture(scope="module")
def vendor():
    return Path(os.environ.get("MODSAC_VENDOR", "/home/sunny/research/eth_fdusd_modsac_sac_30seeds_20261101/vendor/ElegantRL"))


@pytest.fixture(scope="module")
def dataset():
    path = os.environ.get("MODSAC_USDT_DATA", "/home/sunny/research/btceth_rl_20261029/data/crypto_rl_btceth_20261029/dataset.pkl.gz")
    return base.load_usdt(path)


@pytest.fixture
def env(dataset):
    return base.make_train_env(dataset)


def test_actual_target_and_private_namespaces(env, vendor):
    old = base.native_module()
    new = entropy.native_module()
    model = entropy.create_model(env, 3, vendor=vendor)
    assert old is not new
    assert old.ALGORITHM_CONTRACT["target_entropy"] == 0
    assert new.ALGORITHM_CONTRACT["target_entropy"] == model.agent.target_entropy == -1
    assert model.identity["symbol"] == "ETHUSDT" and model.identity["capital_quote"] == 10000
    assert model.identity["target_entropy"] == model.parameters["target_entropy"] == -1
    assert entropy.recipe_digest(model) == model.recipe_sha256


@pytest.mark.parametrize("target", [0, 1, -.5, float("nan")])
def test_wrong_target_is_rejected(env, vendor, target):
    with pytest.raises(ValueError):
        entropy.create_model(env, 3, vendor=vendor, parameters={"target_entropy": target})


def test_initial_network_optimizers_replay_counters_rng_identical(env, vendor):
    oldmodule = base.native_module()
    old = oldmodule.create_model(env, 3, vendor=vendor, device="cpu", parameters=base.PARAMETERS)
    before = oldmodule._rng_state()
    new = entropy.create_model(env, 3, vendor=vendor, device="cpu")
    after = oldmodule._rng_state()
    assert exact(before, after)
    for name in ("act", "cri", "act_target", "cri_target"):
        assert exact(getattr(old.agent, name).state_dict(), getattr(new.agent, name).state_dict())
    for name in ("act_optimizer", "cri_optimizer", "alpha_optim"):
        assert exact(getattr(old.agent, name).state_dict(), getattr(new.agent, name).state_dict())
    assert exact(old.replay.state_dict(), new.replay.state_dict())
    assert oldmodule.actual_counters(old) == entropy.actual_counters(new)
    assert oldmodule.parameter_digest(old) == entropy.parameter_digest(new)
    assert entropy.recipe_digest(old) != entropy.recipe_digest(new)
    assert old.agent.target_entropy == 0 and new.agent.target_entropy == -1


def test_checkpoint_target_recipe_and_exact_state(env, vendor, tmp_path):
    model = entropy.create_model(env, 3, vendor=vendor)
    saved = entropy.save_model(model, tmp_path / "checkpoint.pt")
    before = entropy.native_module()._rng_state()
    loaded = entropy.load_model(tmp_path / "checkpoint.pt", vendor=vendor)
    assert exact(before, entropy.native_module()._rng_state())
    assert loaded.agent.target_entropy == -1
    assert entropy.parameter_digest(loaded) == saved["network_sha256"]
    assert entropy.recipe_digest(loaded) == saved["recipe_sha256"]
    for name in ("act_optimizer", "cri_optimizer", "alpha_optim"):
        assert exact(getattr(model.agent, name).state_dict(), getattr(loaded.agent, name).state_dict())
    with pytest.raises(FileExistsError):
        entropy.save_model(model, tmp_path / "checkpoint.pt")
    with pytest.raises(ValueError):
        base.native_module().load_model(tmp_path / "checkpoint.pt", vendor=vendor)


def test_tampered_recipe_is_rejected(env, vendor, tmp_path):
    model = entropy.create_model(env, 3, vendor=vendor)
    path = tmp_path / "checkpoint.pt"
    entropy.save_model(model, path)
    payload = torch.load(path, weights_only=True)
    payload["parameters"]["gamma"] = .99
    changed = tmp_path / "tampered.pt"
    torch.save(payload, changed)
    with pytest.raises(ValueError):
        entropy.load_model(changed, vendor=vendor)


def test_real_same_batch_native_alpha_gradient_and_direction(env, vendor):
    """One observed native update per variant; never a formal training model."""
    original_path = Path(os.environ.get("MODSAC_WARMUP_CHECKPOINT", "/home/sunny/research/eth_usdt_modsac_sac_30seeds_20261101/probe/smoke_attempt1/models/modsac/seed3/checkpoint.pt"))
    original = torch.load(original_path, map_location="cpu", weights_only=True)
    arrays = original["replay"]["arrays"]
    oldmodule = base.native_module()
    old = oldmodule.create_model(env, 3, vendor=vendor, parameters=base.PARAMETERS)
    new = entropy.create_model(env, 3, vendor=vendor)
    initial_digest = entropy.parameter_digest(new)
    assert initial_digest == oldmodule.parameter_digest(old)
    for model in (old, new):
        for i in range(512):
            model.replay.add(arrays[0][i].numpy(), arrays[1][i].numpy(), float(arrays[2][i, 0]),
                False, (i + 1) % 32 == 0, arrays[5][i].numpy())
    assert exact(old.replay.state_dict(), new.replay.state_dict())
    old_logprobs = []
    original_logprob = old.agent.act.get_action_logprob
    original_backward = old.agent.optimizer_backward
    observed = {}

    def lp(state):
        action, logprob = original_logprob(state)
        old_logprobs.append(logprob.detach().cpu().numpy())
        return action, logprob

    def backward(optimizer, objective):
        if optimizer is old.agent.alpha_optim:
            observed["objective"] = float(objective.detach().item())
            observed["alpha_log_before"] = float(old.agent.alpha_log.detach().item())
        return original_backward(optimizer, objective)

    def grad_hook(gradient):
        observed["gradient_raw"] = float(gradient.item())

    old.agent.act.get_action_logprob = lp
    old.agent.optimizer_backward = backward
    handle = old.agent.alpha_log.register_hook(grad_hook)
    state = oldmodule._rng_state()
    old.agent.update_objectives(old.replay, 0)
    oldmodule._restore_rng(state, "cpu")
    new.agent.update_objectives(new.replay, 0)
    handle.remove()
    trace = new.agent.last_update_trace
    new_lp = np.asarray(new.agent.entropy_diagnostics["logprob_probes"][0]["current_logprobs_float32"], dtype=np.float32)
    np.testing.assert_array_equal(old_logprobs[1], new_lp)
    assert math.isclose(trace["alpha_gradient_raw"] - observed["gradient_raw"], -1, abs_tol=2e-6)
    assert math.isclose(trace["alpha_gradient_raw"], -1 - float(new_lp.mean()), abs_tol=2e-6)
    assert observed["gradient_raw"] > 0 and trace["alpha_gradient_raw"] < 0
    assert float(old.agent.alpha_log.detach().item()) < -1 < trace["alpha_log_after_optimizer"]
    assert trace["target_entropy_actual"] == -1 and trace["alpha_adam_step"] == 1
    assert exact(old.agent.cri.state_dict(), new.agent.cri.state_dict())
    assert exact(old.agent.cri_target.state_dict(), new.agent.cri_target.state_dict())
    assert oldmodule.actual_counters(old)["critic_updates"] == entropy.actual_counters(new)["critic_updates"] == 1
    evidence = os.environ.get("MODSAC_ENTROPY_EVIDENCE")
    if evidence:
        destination = Path(evidence); destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination / "paired_alpha_probe.npz", old_current_logprobs=old_logprobs[1], new_current_logprobs=new_lp)
        receipt = {"passed": True, "initial_modules_optimizers_replay_and_rng_exact": True,
            "initial_network_sha256": initial_digest, "control_target": 0., "candidate_target": -1.,
            "control_alpha_gradient": observed["gradient_raw"], "candidate_alpha_gradient": trace["alpha_gradient_raw"],
            "gradient_difference": trace["alpha_gradient_raw"] - observed["gradient_raw"],
            "control_alpha_log_after": float(old.agent.alpha_log.detach().item()), "candidate_trace": trace,
            "warmup_checkpoint_sha256": base.sha(original_path), "native_gradient_updates_per_variant": 1,
            "role": "Controlled same-real-training-batch mechanism probe; no validation/year/performance model", "private_requests": 0, "real_orders": 0}
        with (destination / "paired_alpha_probe.json").open("x") as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
