"""Fixed REDQ research adapter, with an independently batched ten-Q ensemble.

Adapted from watchernyu/REDQ, commit 7b5d1bff39291a57325a2836bd397a55728960bb.
Each ensemble slice has its own parameters and Adam moments. Batching the Q
dimension changes neither the shared minibatch nor the ten independent losses;
the twenty updates remain sequential. This is not the paper's default recipe.

MIT License, Copyright (c) 2021 watchernyu
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import struct
import time
import uuid

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

UPSTREAM_COMMIT = "7b5d1bff39291a57325a2836bd397a55728960bb"
ALGORITHM = "redq"
PARAMETERS = {
    "learning_rate": .0003, "gamma": .995, "polyak": .995,
    "batch_size": 128, "buffer_size": 100000, "learning_starts": 512,
    "hidden_sizes": [128, 128], "num_critics": 10, "target_subset_size": 2,
    "replay_ratio": 20, "policy_delay": 20, "target_entropy": -1.,
    "initial_effective_alpha": .2, "initial_log_alpha": 0.,
    "log_std_min": -20., "log_std_max": 2., "tanh_epsilon": 1e-6,
}
RECIPE = {
    "algorithm": ALGORITHM, "label": "REDQ N10/M2/UTD20, shared-study adaptation",
    "source_repository": "https://github.com/watchernyu/REDQ",
    "source_commit": UPSTREAM_COMMIT, "license": "MIT, copyright2021 watchernyu",
    "parameters": PARAMETERS,
    "native_mechanisms": [
        "ten independent scalar ReLU Q networks and ten Polyak targets",
        "fresh uniform-with-replacement minibatch on each of twenty sequential rounds",
        "one shared random two-of-ten target subset without replacement per round",
        "target is subset minimum minus alpha times next-action log probability",
        "critic loss is num_q times overall MSE, one independent Adam update per Q",
        "actor uses mean of all ten current Qs once per twenty critic rounds",
        "actor gradients computed before critic optimizer steps; alpha step precedes Q and actor steps",
        "target updates after Q and actor steps on every gradient round",
        "native tanh correction log(1-action^2+1e-6), clamped log_std[-20,2]",
        "native initial log_alpha0 but effective alpha.2 until first temperature update",
    ],
    "study_adaptations": [
        "hidden128x128 rather than official256x256; batch128 rather than256",
        "gamma.995 rather than.99; buffer100000 rather than1000000; warmup512 rather than5000",
        "exactly512 random actions and first update after transition513; author exploration boundary has an extra random action",
        "target_entropy auto=-action_dim=-1, not the MuJoCo-specific mbpo table",
        "ten Q parameter/moment slices batched together; optimizer mathematics remain independent per slice",
        "owned RandomState for the shared replay/subset stream and owned torch generator; no process-global sampling",
        "one13-observation/1-action environment; true terminals stop bootstrap, time-limit truncations do not",
    ],
    "not_equivalent": ["not official default hyperparameters", "not bitwise-equivalent batched GEMM or PRNG trajectories across devices"],
    "private_requests": 0, "real_orders": 0,
}


def _init(layer):
    if isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight, gain=1.)
        nn.init.zeros_(layer.bias)


class Mlp(nn.Module):
    def __init__(self, inputs, outputs, hidden_sizes):
        super().__init__()
        self.hidden_layers = nn.ModuleList()
        for width in hidden_sizes:
            self.hidden_layers.append(nn.Linear(inputs, width))
            inputs = width
        self.last_fc_layer = nn.Linear(inputs, outputs)
        self.apply(_init)

    def forward(self, x):
        for layer in self.hidden_layers:
            x = F.relu(layer(x))
        return self.last_fc_layer(x)


class Actor(Mlp):
    def __init__(self, config):
        super().__init__(13, 1, config["hidden_sizes"])
        self.last_fc_log_std = nn.Linear(config["hidden_sizes"][-1], 1)
        # The official policy reinitializes the inherited mean network here.
        self.apply(_init)
        self.log_std_min, self.log_std_max = config["log_std_min"], config["log_std_max"]
        self.epsilon = config["tanh_epsilon"]

    def forward(self, observation):
        x = observation
        for layer in self.hidden_layers:
            x = F.relu(layer(x))
        return self.last_fc_layer(x), self.last_fc_log_std(x).clamp(self.log_std_min, self.log_std_max)


def sample_action(actor, observation, generator=None, noise=None):
    mean, log_std = actor(observation)
    std = log_std.exp()
    if noise is None:
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
    latent = mean + std * noise
    action = latent.tanh()
    # Preserve the author's epsilon correction rather than substituting SAC's
    # stable softplus identity, which is a different density near saturation.
    log_prob = (torch.distributions.Normal(mean, std, validate_args=False).log_prob(latent)
                - torch.log(1 - action.square() + actor.epsilon)).sum(-1, keepdim=True)
    return action, log_prob


class EnsembleCritic(nn.Module):
    """Independent MLPs, with ensemble as a batching dimension, never a feature."""
    def __init__(self, networks):
        super().__init__()
        keys = list(networks[0].state_dict())
        self.names = keys
        self.values = nn.ParameterList(nn.Parameter(torch.stack([net.state_dict()[key] for net in networks])) for key in keys)

    def member_state(self, index):
        return {name: value[index].detach().clone() for name, value in zip(self.names, self.values)}

    def forward(self, observation, action, indices=None):
        x = torch.cat((observation, action), dim=-1)
        weights = self.values if indices is None else [value[indices] for value in self.values]
        x = x.unsqueeze(0).expand(weights[0].shape[0], -1, -1)
        for i in range(0, len(weights), 2):
            x = torch.bmm(x, weights[i].transpose(1, 2)) + weights[i + 1][:, None, :]
            if i + 2 < len(weights):
                x = F.relu(x)
        return x.squeeze(-1).transpose(0, 1)


class Replay:
    def __init__(self, capacity, rng):
        self.capacity, self.position, self.size = int(capacity), 0, 0
        self.rng = rng
        self.observation = np.zeros((capacity, 13), np.float32)
        self.next_observation = np.zeros((capacity, 13), np.float32)
        self.action = np.zeros((capacity, 1), np.float32)
        self.reward = np.zeros(capacity, np.float32)
        self.mask = np.zeros(capacity, np.float32)

    def add(self, observation, action, reward, next_observation, terminated):
        i = self.position
        self.observation[i], self.action[i], self.reward[i] = observation, action, reward
        self.next_observation[i], self.mask[i] = next_observation, 0. if terminated else 1.
        self.position, self.size = (i + 1) % self.capacity, min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        if not self.size:
            raise ValueError("Cannot sample empty REDQ replay")
        ids = self.rng.randint(0, self.size, size=batch_size)
        batch = {name: torch.as_tensor(getattr(self, name)[ids], device=device)
                 for name in ("observation", "next_observation", "action", "reward", "mask")}
        return batch, ids

    def state_dict(self):
        return {"capacity": self.capacity, "position": self.position, "size": self.size,
                **{name: getattr(self, name).copy() for name in ("observation", "next_observation", "action", "reward", "mask")}}

    @classmethod
    def from_state(cls, state, rng):
        result = cls(state["capacity"], rng)
        result.position, result.size = state["position"], state["size"]
        for key in ("observation", "next_observation", "action", "reward", "mask"):
            setattr(result, key, state[key].copy())
        return result


def _finite(value, label):
    okay = torch.isfinite(value).all()
    if value.device.type == "cuda" and hasattr(torch, "_assert_async"):
        torch._assert_async(okay, "Nonfinite REDQ " + label)
    elif not okay:
        raise FloatingPointError("Nonfinite REDQ " + label)


class REDQModel:
    def __init__(self, seed, device="cpu", config=None):
        self.config = copy.deepcopy(PARAMETERS)
        if config:
            if set(config) - set(PARAMETERS):
                raise ValueError("Unknown REDQ configuration")
            self.config.update(copy.deepcopy(config))
        cfg = self.config
        if (cfg["num_critics"], cfg["target_subset_size"], cfg["replay_ratio"], cfg["policy_delay"]) != (10, 2, 20, 20):
            raise ValueError("Fixed REDQ N10/M2/UTD20/delay20 required")
        for key in ("batch_size", "buffer_size", "learning_starts"):
            if not isinstance(cfg[key], int) or cfg[key] < 1:
                raise ValueError("Positive integer REDQ configuration required: " + key)
        if not cfg["hidden_sizes"] or any(not isinstance(x, int) or x < 1 for x in cfg["hidden_sizes"]):
            raise ValueError("Positive hidden network widths required")
        if any(not math.isfinite(v) for v in cfg.values() if isinstance(v, float)):
            raise ValueError("Finite REDQ configuration required")
        if not 0 < cfg["gamma"] <= 1 or not 0 < cfg["polyak"] < 1 or cfg["learning_rate"] <= 0 or cfg["initial_effective_alpha"] <= 0:
            raise ValueError("Invalid REDQ discount/optimizer/temperature configuration")
        self.seed, self.device = int(seed), torch.device(device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.actor = Actor(cfg)
            networks, targets = [], []
            for _ in range(cfg["num_critics"]):
                q = Mlp(14, 1, cfg["hidden_sizes"])
                target = Mlp(14, 1, cfg["hidden_sizes"])
                target.load_state_dict(q.state_dict())
                networks.append(q); targets.append(target)
            self.critic = EnsembleCritic(networks).to(self.device)
            self.target_critic = EnsembleCritic(targets).to(self.device).requires_grad_(False)
            self.actor = self.actor.to(self.device)
        self.log_alpha = nn.Parameter(torch.full((1,), cfg["initial_log_alpha"], device=self.device))
        self.alpha = torch.tensor(cfg["initial_effective_alpha"], device=self.device)
        self.optimizers = {
            "critic": torch.optim.Adam(self.critic.parameters(), lr=cfg["learning_rate"], foreach=False),
            "actor": torch.optim.Adam(self.actor.parameters(), lr=cfg["learning_rate"], foreach=False),
            "entropy": torch.optim.Adam([self.log_alpha], lr=cfg["learning_rate"], foreach=False),
        }
        self.numpy_rng = np.random.RandomState(self.seed)
        self.warmup_rng = np.random.default_rng(self.seed)
        self.torch_rng = torch.Generator(device=self.device).manual_seed(self.seed)
        self.replay = Replay(cfg["buffer_size"], self.numpy_rng)
        self.counters = {"environment_steps": 0, "replay_add_calls": 0, "replay_sample_calls": 0,
            "target_subset_draws": 0, "gradient_update_rounds": 0, "target_update_rounds": 0,
            "optimizer_steps": {"critic": 0, "actor": 0, "entropy": 0}}
        self.sampling_digest = bytes(32)
        self.sampling_trace, self.diagnostics, self.training_episodes, self.parity_observations = [], [], [], []
        self.collector_state = None
        self._resume_device_compatible = True
        self._full_replay = True

    def predict(self, observation, deterministic=True):
        obs, single = _observations(observation)
        with torch.no_grad():
            tensor = torch.as_tensor(obs, device=self.device)
            action = self.actor(tensor)[0].tanh() if deterministic else sample_action(self.actor, tensor, self.torch_rng)[0]
        value = action.cpu().numpy().astype(np.float32)
        return (value[0] if single else value), None

    def update(self, batch, *, subset=None, next_noise=None, actor_noise=None, update_actor=True):
        """One sequential official update; actor sees Q parameters before Q.step."""
        cfg = self.config
        obs, nxt, actions, rewards, masks = (batch[k] for k in ("observation", "next_observation", "action", "reward", "mask"))
        if subset is None:
            subset = self.numpy_rng.choice(cfg["num_critics"], cfg["target_subset_size"], replace=False)
        subset = np.asarray(subset, dtype=np.int64)
        if subset.shape != (2,) or len(set(subset.tolist())) != 2 or np.any(subset < 0) or np.any(subset >= 10):
            raise ValueError("REDQ requires two distinct valid target indices")
        self.counters["target_subset_draws"] += 1
        with torch.no_grad():
            next_action, next_logp = sample_action(self.actor, nxt, self.torch_rng, next_noise)
            tq = self.target_critic(nxt, next_action, subset.tolist()).min(1, keepdim=True).values
            target = rewards[:, None] + cfg["gamma"] * masks[:, None] * (tq - self.alpha * next_logp)
        prediction = self.critic(obs, actions)
        critic_loss = F.mse_loss(prediction, target.expand_as(prediction)) * cfg["num_critics"]
        self.optimizers["critic"].zero_grad(set_to_none=True)
        _finite(critic_loss, "critic loss")
        critic_loss.backward()
        result = {"critic_loss": critic_loss.detach(), "subset": subset.copy()}
        if update_actor:
            self.critic.requires_grad_(False)
            try:
                action, logp = sample_action(self.actor, obs, self.torch_rng, actor_noise)
                mean_q = self.critic(obs, action).mean(1, keepdim=True)
                actor_loss = (self.alpha * logp - mean_q).mean()
                self.optimizers["actor"].zero_grad(set_to_none=True)
                _finite(actor_loss, "actor loss")
                actor_loss.backward()
            finally:
                self.critic.requires_grad_(True)
            alpha_loss = -(self.log_alpha * (logp + cfg["target_entropy"]).detach()).mean()
            self.optimizers["entropy"].zero_grad(set_to_none=True)
            _finite(alpha_loss, "entropy loss")
            alpha_loss.backward()
            self.optimizers["entropy"].step()
            self.alpha = self.log_alpha.exp().detach()
            self.counters["optimizer_steps"]["entropy"] += 1
            result.update(actor_loss=actor_loss.detach(), alpha_loss=alpha_loss.detach())
        for optimizer in self.optimizers.values():
            if optimizer is self.optimizers["entropy"] or (optimizer is self.optimizers["actor"] and not update_actor):
                continue
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    if parameter.grad is not None:
                        _finite(parameter.grad, "gradient")
        self.optimizers["critic"].step()
        self.counters["optimizer_steps"]["critic"] += 1
        if update_actor:
            self.optimizers["actor"].step()
            self.counters["optimizer_steps"]["actor"] += 1
        with torch.no_grad():
            for target_parameter, current in zip(self.target_critic.parameters(), self.critic.parameters()):
                target_parameter.copy_(cfg["polyak"] * target_parameter + (1 - cfg["polyak"]) * current)
        self.counters["gradient_update_rounds"] += 1
        self.counters["target_update_rounds"] += 1
        result["alpha"] = self.alpha.detach()
        return result


def _observations(observation):
    obs = np.asarray(observation, dtype=np.float32)
    single = obs.shape == (13,)
    if single:
        obs = obs[None]
    if obs.ndim != 2 or obs.shape[1] != 13 or not np.isfinite(obs).all():
        raise ValueError("Finite original13-dimensional observations required")
    return obs, single


def create_model(env, seed, device, config=None):
    if env.observation_space.shape != (13,) or env.action_space.shape != (1,):
        raise ValueError("Original13-observation/1-action environment required")
    return REDQModel(seed, device, config)


def parameter_digest(model):
    h = hashlib.sha256()
    for label in ("actor", "critic", "target_critic"):
        for key, value in sorted(getattr(model, label).state_dict().items()):
            array = value.detach().cpu().contiguous().numpy()
            h.update((label + ":" + key + str(array.shape) + str(array.dtype)).encode()); h.update(array.tobytes())
    h.update(model.log_alpha.detach().cpu().numpy().tobytes())
    h.update(model.alpha.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def actual_counters(model):
    result = copy.deepcopy(model.counters)
    result.update(replay_size=model.replay.size, replay_position=model.replay.position,
        replay_transitions=model.counters["replay_add_calls"],
        critic_optimizer_steps=model.counters["optimizer_steps"]["critic"],
        actor_optimizer_steps=model.counters["optimizer_steps"]["actor"],
        entropy_optimizer_steps=model.counters["optimizer_steps"]["entropy"],
        individual_critic_optimizer_steps=model.counters["optimizer_steps"]["critic"] * model.config["num_critics"],
        critic_optimizer_steps_per_network=[model.counters["optimizer_steps"]["critic"]] * model.config["num_critics"],
        sampling_sha256=model.sampling_digest.hex(),
        optimizer_current_stage_steps={k: int(max((float(s["step"]) for s in opt.state.values()), default=0))
                                       for k, opt in model.optimizers.items()})
    return result


def train_model(model, env, steps, seed, progress_path=None):
    if seed != model.seed or not model._resume_device_compatible or not model._full_replay:
        raise ValueError("Continuation requires same seed/device-generator family and full replay")
    if int(steps) != steps or int(steps) <= model.counters["environment_steps"]:
        raise ValueError("Strictly larger cumulative integer environment-step target required")
    if model.collector_state is None:
        observation, _ = env.reset(seed=seed)
    else:
        env.__dict__.update(pickle.loads(model.collector_state["environment_dict"]))
        observation = np.array(model.collector_state["observation"], dtype=np.float32)
        if model.collector_state["pending_reset"]:
            observation, _ = env.reset()
    started, last_progress = time.monotonic(), 0
    while model.counters["environment_steps"] < int(steps):
        n = model.counters["environment_steps"]
        action = model.warmup_rng.uniform(-1, 1, size=1).astype(np.float32) if n < model.config["learning_starts"] else model.predict(observation, False)[0]
        next_obs, reward, terminated, truncated, _ = env.step(action)
        model.replay.add(observation, action, reward, next_obs, terminated)
        model.counters["environment_steps"] += 1; model.counters["replay_add_calls"] += 1
        n += 1
        if n <= 65 or n % 512 == 0:
            model.parity_observations.append(np.asarray(observation, dtype=np.float32).copy())
        if n > model.config["learning_starts"]:
            for index in range(model.config["replay_ratio"]):
                batch, ids = model.replay.sample(model.config["batch_size"], model.device)
                model.counters["replay_sample_calls"] += 1
                info = model.update(batch, update_actor=(index + 1) % model.config["policy_delay"] == 0 or index == model.config["replay_ratio"] - 1)
                model.sampling_digest = hashlib.sha256(model.sampling_digest + np.asarray(ids, dtype="<i8").tobytes()
                    + np.asarray(info["subset"], dtype="<i8").tobytes()).digest()
                round_number = model.counters["gradient_update_rounds"]
                if round_number <= 20 or round_number % 1024 == 0:
                    model.sampling_trace.append({"round": round_number, "environment_step": n,
                        "replay_indices": ids.tolist(), "target_subset": info["subset"].tolist(), "sampling_sha256": model.sampling_digest.hex()})
            if n % 512 == 0:
                model.diagnostics.append({"environment_step": n, **{k: float(v) for k, v in info.items() if k != "subset"}})
        observation = next_obs
        pending_reset = bool(terminated or truncated)
        if pending_reset and n < int(steps):
            observation, _ = env.reset(); pending_reset = False
        if progress_path is not None and (n - last_progress >= 512 or n == int(steps)):
            path = Path(progress_path); path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(path.suffix + ".tmp")
            temp.write_text(json.dumps({"environment_steps": n, "elapsed_seconds": time.monotonic() - started,
                "counters": actual_counters(model)}, sort_keys=True) + "\n", encoding="utf-8"); temp.replace(path)
            last_progress = n
    model.training_episodes = copy.deepcopy(getattr(env, "training_episode_history", []))
    model.collector_state = {"observation": np.asarray(observation, dtype=np.float32).copy(),
        "pending_reset": pending_reset, "environment_dict": pickle.dumps(env.__dict__, protocol=5)}
    return {"counters": actual_counters(model), "training_episodes": model.training_episodes,
        "parity_observations": np.asarray(model.parity_observations, dtype=np.float32),
        "sampling_trace": copy.deepcopy(model.sampling_trace), "diagnostics": copy.deepcopy(model.diagnostics),
        "elapsed_seconds": time.monotonic() - started, "recipe": copy.deepcopy(RECIPE)}


def save_model(model, path, include_replay=True):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError("Preserve existing immutable REDQ checkpoint: " + str(path))
    payload = {"schema": "redq-n10-m2-utd20-full-v2", "recipe": copy.deepcopy(RECIPE), "config": copy.deepcopy(model.config),
        "seed": model.seed, "device_family": model.device.type,
        "networks": {name: {k: v.detach().cpu().clone() for k, v in getattr(model, name).state_dict().items()}
                     for name in ("actor", "critic", "target_critic")},
        "log_alpha": model.log_alpha.detach().cpu().clone(), "alpha": model.alpha.detach().cpu().clone(),
        "optimizers": {k: copy.deepcopy(v.state_dict()) for k, v in model.optimizers.items()},
        "numpy_rng_state": model.numpy_rng.get_state(), "warmup_rng_state": copy.deepcopy(model.warmup_rng.bit_generator.state),
        "torch_generator_state": model.torch_rng.get_state().cpu(), "replay": model.replay.state_dict() if include_replay else None,
        "collector_state": copy.deepcopy(model.collector_state), "counters": copy.deepcopy(model.counters),
        "sampling_digest": model.sampling_digest,
        **{k: copy.deepcopy(getattr(model, k)) for k in ("sampling_trace", "diagnostics", "training_episodes", "parity_observations")},
        "parameter_digest": parameter_digest(model), "python_rng_state": random.getstate(),
        "numpy_global_rng_state": np.random.get_state(), "torch_cpu_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_states": torch.cuda.get_rng_state_all() if model.device.type == "cuda" else None}
    payload["checkpoint_state_sha256"] = checkpoint_state_digest(payload)
    _checkpoint_integrity(model, payload)
    temporary = path.with_name(path.name + ".partial." + uuid.uuid4().hex)
    with temporary.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()
    return {"model_file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "full_checkpoint": bool(include_replay and model.collector_state is not None), "parameter_digest": payload["parameter_digest"]}


def checkpoint_state_digest(payload):
    """Bind all typed training state, independent of torch storage IDs/devices."""
    h = hashlib.sha256()
    def body(tag, raw):
        h.update(tag + str(len(raw)).encode() + b":" + raw)
    def visit(value):
        if value is None:
            h.update(b"n")
        elif isinstance(value, bool):
            h.update(b"b1" if value else b"b0")
        elif isinstance(value, int):
            body(b"i", str(value).encode())
        elif isinstance(value, float):
            body(b"f", struct.pack("!d", value))
        elif isinstance(value, str):
            body(b"s", value.encode())
        elif isinstance(value, bytes):
            body(b"y", value)
        elif torch.is_tensor(value):
            array = value.detach().cpu().contiguous().numpy()
            body(b"x", (str(array.dtype) + str(array.shape)).encode()); body(b"v", array.tobytes())
        elif isinstance(value, np.ndarray):
            body(b"a", (str(value.dtype) + str(value.shape)).encode()); body(b"v", value.tobytes(order="C"))
        elif isinstance(value, np.generic):
            visit(value.item())
        elif isinstance(value, dict):
            h.update(b"d" + str(len(value)).encode() + b":")
            for key in sorted(value, key=lambda k: (type(k).__name__, repr(k))):
                visit(key); visit(value[key])
        elif isinstance(value, (list, tuple)):
            h.update((b"l" if isinstance(value, list) else b"t") + str(len(value)).encode() + b":")
            for item in value:
                visit(item)
        else:
            raise ValueError("Unsupported REDQ checkpoint state type: " + type(value).__name__)
    visit({key: value for key, value in payload.items() if key != "checkpoint_state_sha256"})
    return h.hexdigest()


def _checkpoint_integrity(model, payload):
    """Bind every independent Adam state to its declared collector budget."""
    def check(condition, detail):
        if not condition:
            raise ValueError("REDQ checkpoint incomplete/inconsistent: " + detail)

    expected_keys = {"schema", "recipe", "config", "seed", "device_family", "networks", "log_alpha", "alpha",
        "optimizers", "numpy_rng_state", "warmup_rng_state", "torch_generator_state", "replay", "collector_state",
        "counters", "sampling_digest", "sampling_trace", "diagnostics", "training_episodes", "parity_observations",
        "parameter_digest", "python_rng_state", "numpy_global_rng_state", "torch_cpu_rng_state", "torch_cuda_rng_states", "checkpoint_state_sha256"}
    check(set(payload) == expected_keys, "full payload fields")
    check(payload["checkpoint_state_sha256"] == checkpoint_state_digest(payload), "typed full training-state digest")
    check(isinstance(payload["networks"], dict) and set(payload["networks"]) == {"actor", "critic", "target_critic"}, "network coverage")
    for name, values in payload["networks"].items():
        expected = getattr(model, name).state_dict()
        check(isinstance(values, dict) and set(values) == set(expected), name + " network tensor coverage")
        for key, current in expected.items():
            value = values[key]
            check(torch.is_tensor(value) and value.shape == current.shape and value.dtype == current.dtype
                  and torch.isfinite(value).all(), name + " network dtype/shape/finite: " + key)
    check(isinstance(payload["optimizers"], dict) and set(payload["optimizers"]) == set(model.optimizers), "optimizer coverage")
    counters = payload["counters"]
    check(isinstance(counters, dict) and set(counters) == set(model.counters), "counter coverage")
    integer = lambda x: isinstance(x, int) and not isinstance(x, bool) and x >= 0
    check(all(integer(v) for k, v in counters.items() if k != "optimizer_steps"), "integer counters")
    check(isinstance(counters["optimizer_steps"], dict) and set(counters["optimizer_steps"]) == set(model.optimizers), "optimizer counter coverage")
    check(all(integer(v) for v in counters["optimizer_steps"].values()), "integer optimizer counters")
    steps = counters["environment_steps"]
    active = max(0, steps - model.config["learning_starts"])
    rounds = active * model.config["replay_ratio"]
    check(counters["optimizer_steps"] == {"critic": rounds, "actor": active, "entropy": active}, "optimizer counters vs collector budget")
    check(counters["replay_add_calls"] == steps and all(counters[k] == rounds for k in
        ("gradient_update_rounds", "target_update_rounds", "replay_sample_calls", "target_subset_draws")), "collector/update counters")
    for name, optimizer in model.optimizers.items():
        saved = payload["optimizers"][name]
        check(isinstance(saved, dict) and set(saved) == {"state", "param_groups"}, name + " optimizer fields")
        groups = saved["param_groups"]
        expected_group = optimizer.state_dict()["param_groups"][0]
        check(isinstance(groups, list) and len(groups) == 1 and isinstance(groups[0], dict), name + " parameter groups")
        check(set(groups[0]) == set(expected_group), name + " group field coverage")
        check(all(groups[0][k] == expected_group[k] for k in expected_group if k != "params"), name + " optimizer hyperparameters")
        ids = groups[0]["params"]
        parameters = optimizer.param_groups[0]["params"]
        check(isinstance(ids, list) and len(ids) == len(parameters) and len(set(ids)) == len(ids), name + " parameter coverage")
        state = saved["state"]
        count = counters["optimizer_steps"][name]
        check(isinstance(state, dict) and set(state) == (set(ids) if count else set()), name + " Adam state coverage")
        for identity, parameter in zip(ids, parameters):
            if not count:
                continue
            item = state[identity]
            check(isinstance(item, dict) and set(item) == {"step", "exp_avg", "exp_avg_sq"}, name + " Adam moment/step coverage")
            step = item["step"]
            check(isinstance(step, torch.Tensor) and step.numel() == 1 and torch.isfinite(step).all()
                  and float(step) == count, name + " actual Adam step differs from counters")
            for moment in ("exp_avg", "exp_avg_sq"):
                value = item[moment]
                check(isinstance(value, torch.Tensor) and value.shape == parameter.shape and value.dtype == parameter.dtype
                      and torch.isfinite(value).all(), name + " Adam moment tensor " + moment)
                if moment == "exp_avg_sq":
                    check((value >= 0).all(), name + " negative Adam second moment")
    for name in ("log_alpha", "alpha"):
        value = payload[name]
        check(isinstance(value, torch.Tensor) and value.numel() == 1 and value.dtype == torch.float32
              and torch.isfinite(value).all(), name + " scalar tensor")
    check(payload["log_alpha"].shape == (1,), "log_alpha scalar shape")
    alpha = payload["alpha"]
    expected_alpha = payload["log_alpha"].exp() if active else torch.tensor(model.config["initial_effective_alpha"])
    check(alpha.shape == expected_alpha.shape and bool(torch.allclose(alpha, expected_alpha, rtol=3e-7, atol=0)), "effective alpha state")
    if steps:
        collector = payload["collector_state"]
        check(isinstance(collector, dict) and set(collector) == {"observation", "pending_reset", "environment_dict"}, "collector/environment coverage")
        check(isinstance(collector["environment_dict"], bytes) and isinstance(collector["pending_reset"], bool), "collector/environment state")
        observation = collector["observation"]
        check(isinstance(observation, np.ndarray) and observation.shape == (13,) and observation.dtype == np.float32
              and np.isfinite(observation).all(), "collector observation dtype/shape/finite")
        try:
            environment = pickle.loads(collector["environment_dict"])
        except Exception as error:
            raise ValueError("REDQ checkpoint invalid collector environment pickle") from error
        check(isinstance(environment, dict) and environment.get("training_episode_history") == payload["training_episodes"], "collector environment/history coverage")
    else:
        check(payload["collector_state"] is None, "unexpected collector before collection")
    if payload["replay"] is not None:
        replay = payload["replay"]
        check(isinstance(replay, dict) and set(replay) == set(model.replay.state_dict()), "replay coverage")
        check(replay["capacity"] == model.config["buffer_size"] and replay["size"] == min(steps, replay["capacity"])
              and replay["position"] == steps % replay["capacity"], "replay size/position vs collector")
        for name in ("observation", "next_observation", "action", "reward", "mask"):
            value = replay[name]
            check(isinstance(value, np.ndarray) and value.shape == getattr(model.replay, name).shape
                  and value.dtype == np.float32 and np.isfinite(value).all(), "replay tensor " + name)
        check(np.isin(replay["mask"], [0., 1.]).all() and (abs(replay["action"]) <= 1).all(), "replay mask/action bounds")
        if steps:
            check(np.array_equal(payload["collector_state"]["observation"], replay["next_observation"][(replay["position"] - 1) % replay["capacity"]]), "collector observation differs from last replay transition")
    check(isinstance(payload["sampling_digest"], bytes) and len(payload["sampling_digest"]) == 32, "sampling digest coverage")
    check(payload["device_family"] in ("cpu", "cuda"), "unknown generator family")
    for name in ("torch_generator_state", "torch_cpu_rng_state"):
        state = payload[name]
        check(torch.is_tensor(state) and state.dtype == torch.uint8 and state.ndim == 1 and state.numel() > 0, "RNG tensor " + name)
    try:
        torch.Generator(device="cpu").set_state(payload["torch_cpu_rng_state"].cpu())
        if payload["device_family"] == "cpu":
            torch.Generator(device="cpu").set_state(payload["torch_generator_state"].cpu())
        np.random.RandomState(0).set_state(payload["numpy_rng_state"])
        np.random.RandomState(0).set_state(payload["numpy_global_rng_state"])
        warmup = np.random.default_rng(0); warmup.bit_generator.state = payload["warmup_rng_state"]
        random.Random(0).setstate(payload["python_rng_state"])
    except Exception as error:
        raise ValueError("REDQ checkpoint invalid owned/global RNG state") from error
    cuda = payload["torch_cuda_rng_states"]
    if payload["device_family"] == "cuda":
        check(isinstance(cuda, list) and bool(cuda) and all(torch.is_tensor(x) and x.dtype == torch.uint8
              and x.ndim == 1 and x.numel() > 0 for x in cuda), "CUDA global RNG coverage")
    else:
        check(cuda is None, "unexpected CUDA state in CPU checkpoint")
    check(isinstance(payload["training_episodes"], list) and isinstance(payload["diagnostics"], list)
          and isinstance(payload["parity_observations"], list) and isinstance(payload["sampling_trace"], list), "training record types")
    check(sum(row["completed_steps"] for row in payload["training_episodes"]) == steps, "training episode step coverage")


def load_model(path, device="cpu", restore_rng=False):
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("checkpoint_state_sha256") != checkpoint_state_digest(payload):
        raise ValueError("REDQ checkpoint identity/training-state digest changed")
    if payload.get("schema") != "redq-n10-m2-utd20-full-v2" or payload["recipe"] != RECIPE or set(payload["config"]) != set(PARAMETERS):
        raise ValueError("REDQ checkpoint recipe/config identity changed")
    model = REDQModel(payload["seed"], device, payload["config"])
    _checkpoint_integrity(model, payload)
    for name, state in payload["networks"].items():
        getattr(model, name).load_state_dict(state)
    with torch.no_grad():
        model.log_alpha.copy_(payload["log_alpha"].to(model.device)); model.alpha = payload["alpha"].to(model.device)
    for name, state in payload["optimizers"].items():
        model.optimizers[name].load_state_dict(state)
    model.numpy_rng.set_state(payload["numpy_rng_state"])
    model.warmup_rng.bit_generator.state = payload["warmup_rng_state"]
    model._resume_device_compatible = model.device.type == payload["device_family"]
    if model._resume_device_compatible:
        model.torch_rng.set_state(payload["torch_generator_state"])
    model._full_replay = payload["replay"] is not None
    if model._full_replay:
        model.replay = Replay.from_state(payload["replay"], model.numpy_rng)
    for name in ("collector_state", "counters", "sampling_digest", "sampling_trace", "diagnostics", "training_episodes", "parity_observations"):
        setattr(model, name, copy.deepcopy(payload[name]))
    if parameter_digest(model) != payload["parameter_digest"]:
        raise ValueError("REDQ parameter digest changed during save/load")
    if restore_rng:
        random.setstate(payload["python_rng_state"]); np.random.set_state(payload["numpy_global_rng_state"])
        torch.set_rng_state(payload["torch_cpu_rng_state"])
        if model.device.type == "cuda" and payload["torch_cuda_rng_states"] is not None:
            torch.cuda.set_rng_state_all(payload["torch_cuda_rng_states"])
    return model


class Inference:
    def __init__(self, model, device="cpu"):
        self.device = torch.device(device)
        self.source_digest = parameter_digest(model)
        self.actor = copy.deepcopy(model.actor).to(device=self.device, dtype=torch.float64).eval().requires_grad_(False)
        for name, value in model.actor.state_dict().items():
            if not torch.equal(self.actor.state_dict()[name].to(device="cpu", dtype=value.dtype), value.detach().cpu()):
                raise AssertionError("REDQ FP64 promotion changed source weights")
        if parameter_digest(model) != self.source_digest:
            raise AssertionError("REDQ inference construction modified source")

    def raw_actions(self, observation):
        obs, single = _observations(observation)
        with torch.no_grad():
            action = self.actor(torch.as_tensor(obs.astype(np.float64), device=self.device))[0].tanh()
        value = action.cpu().numpy()
        return value[0] if single else value

    def predict(self, observation, deterministic=True):
        if not deterministic:
            raise ValueError("Frozen REDQ inference is deterministic only")
        return self.raw_actions(observation).astype(np.float32), None


def create_inference(model, device="cpu"):
    return Inference(model, device)
