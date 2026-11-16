"""SimBa residual architecture port on the original SB3 SAC learning mechanism.

Architecture source: SonyResearch/simba, Apache-2.0, commit below. This is an
explicit architecture ablation, not a reproduction of the author's complete
JAX/RSNorm/AdamW/hyperparameter configuration. Training/validation/test markets
and the single-pair economic ledger are supplied by the study orchestrator.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import time

import cloudpickle
import numpy as np
import torch
from torch import nn
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ContinuousCritic
from stable_baselines3.sac.policies import Actor, SACPolicy

UPSTREAM_COMMIT = "7d0358b1f1fa3404fc5ea0ffedf9dc1424b49a45"
ALGORITHM = "simba_sac"
PARAMETERS = {
    "learning_rate": .0003, "gamma": .995, "batch_size": 128,
    "buffer_size": 100000, "learning_starts": 512, "tau": .005,
    "train_freq": 1, "gradient_steps": 1, "ent_coef": "auto",
    "target_entropy": -1., "target_update_interval": 1,
    "actor_width": 128, "critic_width": 128,
    "actor_blocks": 1, "critic_blocks": 2, "layer_norm_epsilon": 1e-6,
}
RECIPE = {
    "algorithm": ALGORITHM, "variant": "simba_architecture_original_sb3_sac_ablation",
    "upstream_repository": "https://github.com/SonyResearch/simba",
    "upstream_commit": UPSTREAM_COMMIT, "upstream_license": "Apache-2.0",
    "native_architecture": "input orthogonal Dense; pre-LayerNorm 4x ReLU residual blocks; final LayerNorm; orthogonal scalar/action head",
    "preserved": "SB3 SAC stochastic actor distribution, temperature target -1 and initial alpha1, twin-Q losses, Adam, update order/budget, input13 fixed causal scales",
    "adaptations": {"framework": "JAX/Flax architecture equations ported to PyTorch",
                    "critic_width": "128 rather than author's512; actor128 and block counts1/2 retained",
                    "rsnorm": "disabled; original13-feature scaling retained",
                    "optimizer": "original SB3 Adam lr.0003, no weight decay; author uses AdamW lr.0001/decay.01",
                    "temperature": "original SB3 alpha1/target-1 instead of author alpha.01/target-.5",
                    "actor_distribution": "original SB3 log-std clipping retained, not author's tanh rescaling to[-10,2]"},
    "observation_dim": 13, "action_dim": 1, "seed_selection": False,
    "parameters": PARAMETERS,
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


def _he_truncated_(weight):
    # Flax he_normal = variance_scaling(2,fan_in,truncated_normal). Its truncated
    # N(0,1) is corrected by the standard deviation of truncation at +/-2.
    std = math.sqrt(2. / weight.shape[1]) / .87962566103423978
    nn.init.trunc_normal_(weight, mean=0., std=std, a=-2 * std, b=2 * std)


def _linear(input_dim, output_dim, *, orthogonal=False):
    layer = nn.Linear(input_dim, output_dim)
    nn.init.orthogonal_(layer.weight, gain=1.) if orthogonal else _he_truncated_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class SimBaResidual(nn.Module):
    def __init__(self, width, epsilon=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=epsilon)
        self.expand = _linear(width, width * 4)
        self.contract = _linear(width * 4, width)

    def forward(self, x):
        return x + self.contract(torch.relu(self.expand(self.norm(x))))


class SimBaEncoder(nn.Module):
    def __init__(self, input_dim, width, blocks, epsilon=1e-6):
        super().__init__()
        self.project = _linear(input_dim, width, orthogonal=True)
        self.blocks = nn.Sequential(*[SimBaResidual(width, epsilon) for _ in range(blocks)])
        self.final_norm = nn.LayerNorm(width, eps=epsilon)

    def forward(self, x):
        return self.final_norm(self.blocks(self.project(x)))


class SimBaActor(Actor):
    def __init__(self, *args, simba_width=128, simba_blocks=1, simba_epsilon=1e-6, **kwargs):
        kwargs["net_arch"] = []
        super().__init__(*args, **kwargs)
        if self.use_sde or self.features_dim != 13:
            raise ValueError("Only the declared non-SDE13-feature actor is supported")
        self.latent_pi = SimBaEncoder(self.features_dim, simba_width, simba_blocks, simba_epsilon)
        self.mu = _linear(simba_width, 1, orthogonal=True)
        self.log_std = _linear(simba_width, 1, orthogonal=True)


class SimBaCritic(ContinuousCritic):
    def __init__(self, *args, simba_width=128, simba_blocks=2, simba_epsilon=1e-6, **kwargs):
        kwargs["net_arch"] = []
        super().__init__(*args, **kwargs)
        if kwargs["features_dim"] != 13 or self.n_critics != 2:
            raise ValueError("Exactly13 features and two independent Q networks required")
        self.q_networks = []
        for index in range(self.n_critics):
            network = nn.Sequential(SimBaEncoder(14, simba_width, simba_blocks, simba_epsilon),
                                    _linear(simba_width, 1, orthogonal=True))
            setattr(self, f"qf{index}", network)
            self.q_networks.append(network)


class SimBaSACPolicy(SACPolicy):
    def __init__(self, *args, actor_width=128, critic_width=128, actor_blocks=1,
                 critic_blocks=2, layer_norm_epsilon=1e-6, **kwargs):
        self.simba_architecture = dict(actor_width=actor_width, critic_width=critic_width,
            actor_blocks=actor_blocks, critic_blocks=critic_blocks, layer_norm_epsilon=layer_norm_epsilon)
        super().__init__(*args, **kwargs)

    def make_actor(self, features_extractor=None):
        values = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return SimBaActor(**values, simba_width=self.simba_architecture["actor_width"],
            simba_blocks=self.simba_architecture["actor_blocks"],
            simba_epsilon=self.simba_architecture["layer_norm_epsilon"]).to(self.device)

    def make_critic(self, features_extractor=None):
        values = self._update_features_extractor(self.critic_kwargs, features_extractor)
        return SimBaCritic(**values, simba_width=self.simba_architecture["critic_width"],
            simba_blocks=self.simba_architecture["critic_blocks"],
            simba_epsilon=self.simba_architecture["layer_norm_epsilon"]).to(self.device)

    def _get_constructor_parameters(self):
        return dict(super()._get_constructor_parameters(), **self.simba_architecture)


def _rng_state():
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": (state[0], state[1].tolist(), state[2], state[3], state[4]),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def _restore_rng(state):
    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32), value[2], value[3], value[4]))
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] and torch.cuda.is_initialized():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _identity(env):
    raw = env.unwrapped
    if tuple(raw.SYMBOLS) != ("ETHUSDT",) or env.observation_space.shape != (13,) or env.action_space.shape != (1,):
        raise ValueError("This study requires one independent ETHUSDT13/1 environment")
    if not np.array_equal(env.action_space.low, [-1.]) or not np.array_equal(env.action_space.high, [1.]):
        raise ValueError("Normalized[-1,1] action required")
    if float(raw.capital) != 10000. or not np.isclose(raw.cash_floor, .05) or not np.isclose(raw.max_asset_weight, .95):
        raise ValueError("Original independent10000USDT cash/target contract required")
    return {"symbol": "ETHUSDT", "observation_shape": [13], "action_shape": [1],
            "independent_account": True, "multi_model_target_average": False}


def create_model(env, seed, device="cuda:0", config=None):
    parameters = dict(PARAMETERS)
    if config is not None and config != parameters:
        raise ValueError("This predeclared architecture recipe is not a hyperparameter search")
    if type(seed) is not int or not 0 <= seed < 30:
        raise ValueError("Declared integer seed0..29 required")
    identity = _identity(env)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    from scripts.single_pair_rl_models import observed_sb3_replay_class
    architecture = {key: parameters.pop(key) for key in (
        "actor_width", "critic_width", "actor_blocks", "critic_blocks", "layer_norm_epsilon")}
    model = SAC(SimBaSACPolicy, env, seed=seed, device=device, verbose=0,
        policy_kwargs={"net_arch": [128, 128], **architecture},
        replay_buffer_class=observed_sb3_replay_class(),
        replay_buffer_kwargs={"handle_timeout_termination": True}, **parameters)
    model._simba_identity = dict(identity, algorithm=ALGORITHM, seed=seed)
    model._simba_training = None
    model._simba_parameters = dict(PARAMETERS)
    return model


def parameter_digest(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.policy.state_dict().items()):
        array = value.detach().cpu().numpy()
        digest.update((key + str(array.shape) + str(array.dtype)).encode()); digest.update(array.tobytes())
    return digest.hexdigest()


def actual_counters(model):
    def optimizer_steps(optimizer):
        steps = [int(value["step"].item() if torch.is_tensor(value["step"]) else value["step"])
                 for value in optimizer.state.values() if "step" in value]
        if steps and min(steps) != max(steps):
            raise AssertionError("Optimizer parameter step counts disagree")
        return max(steps, default=0)
    replay = getattr(model, "replay_buffer", None)
    return {"environment_steps": int(model.num_timesteps), "gradient_update_rounds": int(model._n_updates),
        "optimizer_steps": {"actor": optimizer_steps(model.actor.optimizer),
            "critic": optimizer_steps(model.critic.optimizer), "entropy": optimizer_steps(model.ent_coef_optimizer)},
        "replay_add_calls": int(getattr(replay, "observed_add_calls", 0)),
        "replay_transitions": int(getattr(replay, "observed_transitions", 0))}


def parameter_counts(model):
    return {name: sum(parameter.numel() for parameter in getattr(model, name).parameters())
            for name in ("actor", "critic", "critic_target", "policy")}


def train_model(model, env, steps=32768, seed=None, progress_path=None):
    if _identity(env) != {k: v for k, v in model._simba_identity.items() if k not in ("algorithm", "seed")}:
        raise ValueError("Training environment identity differs")
    if not env.unwrapped.training or type(steps) is not int or steps <= 0:
        raise ValueError("Positive training-only environment budget required")
    if seed is not None and seed != model._simba_identity["seed"]:
        raise ValueError("Model seed differs")
    if model.num_timesteps or model._simba_training is not None:
        raise ValueError("Never restart or silently continue an already-trained model")
    began = time.monotonic(); probes = []
    class Progress(BaseCallback):
        def _on_training_start(self):
            probes.append(np.asarray(self.model._last_obs[0], dtype=np.float32).tolist())

        def _on_step(self):
            if self.num_timesteps % 512 == 0:
                values = np.asarray(self.locals["new_obs"][0], dtype=np.float32)
                if values.shape != (13,) or not np.isfinite(values).all():
                    raise ValueError("Actual training observation is not finite13D")
                probes.append(values.tolist())
                if progress_path is not None:
                    with Path(progress_path).open("a", encoding="utf-8") as out:
                        out.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(),
                            "actual_steps": int(self.num_timesteps), "elapsed_seconds": time.monotonic() - began,
                            "counters": actual_counters(self.model)}, allow_nan=False) + "\n")
            return True
    model.learn(total_timesteps=steps, callback=Progress(), reset_num_timesteps=True)
    counters = actual_counters(model)
    if counters["environment_steps"] != steps or counters["replay_transitions"] != steps:
        raise AssertionError("Exact training/replay budget was not honored")
    expected = max(0, steps - PARAMETERS["learning_starts"])
    if counters["gradient_update_rounds"] != expected or any(x != expected for x in counters["optimizer_steps"].values()):
        raise AssertionError("Original SAC optimizer update budget differs")
    record = {"algorithm": ALGORITHM, "seed": model._simba_identity["seed"], "actual_steps": steps,
        "completed_at": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - began,
        "counters": counters, "parameters": dict(PARAMETERS), "recipe": copy.deepcopy(RECIPE),
        "parameter_counts": parameter_counts(model),
        "training_episodes": copy.deepcopy(env.unwrapped.training_episode_history),
        "parity_observations": probes, "transition_sha256": model.replay_buffer.transition_digest.hexdigest(),
        "parameter_sha256": parameter_digest(model), "private_requests": 0, "real_orders": 0}
    model._simba_training = record
    return record


def save_model(model, path, include_replay=True):
    """Keep native optimizer evidence plus full replay, collector, env and RNG."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=False)
    if not include_replay:
        raise ValueError("This study retains full training evidence, not bare weights")
    model.save(directory / "model.zip")
    if model._simba_training is None:
        raise ValueError("Save a completed study training attempt, not an untrained model")
    replay = {key: value for key, value in model.replay_buffer.__dict__.items() if key != "transition_digest"}
    if model.replay_buffer.full or model.replay_buffer.observed_transitions > model.replay_buffer.buffer_size:
        raise ValueError("This32768-step study keeps the complete unwrapped replay history")
    state = {"schema": "simba-sb3-full-training-evidence-v1", "recipe": copy.deepcopy(RECIPE),
        "identity": copy.deepcopy(model._simba_identity), "training": copy.deepcopy(model._simba_training),
        "rng": _rng_state(), "replay_state": replay,
        "replay_transition_sha256": model.replay_buffer.transition_digest.hexdigest(),
        "environment_bytes": cloudpickle.dumps(model.get_env()),
        "collector": {name: copy.deepcopy(getattr(model, name, None)) for name in (
            "_last_obs", "_last_episode_starts", "_last_original_obs", "_episode_num",
            "_total_timesteps", "_num_timesteps_at_start", "_current_progress_remaining")},
        "action_space_rng": copy.deepcopy(model.action_space.np_random.bit_generator.state),
        "model_parameter_sha256": parameter_digest(model), "counters": actual_counters(model),
        "training_resume_api_enabled": False,
        "resume_note": "Full optimizer/replay/env/collector/RNG evidence retained; this inference loader never resumes training"}
    buffer = io.BytesIO(); torch.save(state, buffer)
    (directory / "training_state.pt").write_bytes(buffer.getvalue())
    manifest = {"schema": state["schema"], "algorithm": ALGORITHM, "seed": model._simba_identity["seed"],
        "recipe": copy.deepcopy(RECIPE), "files": {name: _sha(directory / name) for name in ("model.zip", "training_state.pt")},
        "parameter_sha256": state["model_parameter_sha256"], "counters": state["counters"],
        "parameter_counts": parameter_counts(model),
        "source_sha256": _sha(__file__), "full_training_state_retained": True,
        "training_resume_api_enabled": False, "private_requests": 0, "real_orders": 0}
    _write_new(directory / "manifest.json", manifest)
    return manifest


def load_model(path, device="cpu", restore_rng=False):
    directory = Path(path)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["recipe"] != RECIPE or manifest["algorithm"] != ALGORITHM or manifest["source_sha256"] != _sha(__file__):
        raise ValueError("Checkpoint recipe/source differs")
    for name, expected in manifest["files"].items():
        if name not in ("model.zip", "training_state.pt") or _sha(directory / name) != expected:
            raise ValueError("Checkpoint bytes differ")
    previous_rng = _rng_state()
    try:
        model = SAC.load(directory / "model.zip", device=device)
        model.policy.set_training_mode(False)
        state = torch.load(directory / "training_state.pt", map_location="cpu", weights_only=False)
        # Only our own SHA-bound research payload; full collector evidence uses
        # cloudpickle bytes and is not executed/deserialized for inference.
        if state["recipe"] != RECIPE:
            raise ValueError("Full evidence recipe differs")
        model._simba_identity = state["identity"]
        model._simba_training = state["training"]
        model._simba_parameters = dict(PARAMETERS)
        model._simba_saved_counters = state["counters"]
        model.replay_buffer.__dict__.update(state["replay_state"])
        model.replay_buffer.device = torch.device(device)
        digest = hashlib.sha256()
        for index in range(model.replay_buffer.observed_transitions):
            for values in (model.replay_buffer.observations[index], model.replay_buffer.actions[index],
                           model.replay_buffer.rewards[index], model.replay_buffer.next_observations[index],
                           model.replay_buffer.dones[index], model.replay_buffer.timeouts[index]):
                digest.update(np.asarray(values, dtype="<f4").tobytes())
        if digest.hexdigest() != state["replay_transition_sha256"]:
            raise ValueError("Saved replay cannot reproduce its original transition digest")
        model.replay_buffer.transition_digest = digest
        model._simba_collector_evidence = state["collector"]
        model._simba_environment_evidence = state["environment_bytes"]
        if parameter_digest(model) != manifest["parameter_sha256"]:
            raise ValueError("Native CPU reload changed model tensors")
        if actual_counters(model) != state["counters"]:
            raise ValueError("Reloaded actual optimizer/replay counters differ")
        if restore_rng:
            _restore_rng(state["rng"])
        return model
    finally:
        if not restore_rng:
            _restore_rng(previous_rng)


def create_inference(model, device="cpu"):
    from sac_runtime.modsac_inference_v2 import create_inference as canonical
    return canonical(model, "sac", device)
