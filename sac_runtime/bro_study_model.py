"""BRO-Fast main-mechanism PyTorch research adaptation; no broker or data API.

Based on naumix/BiggerRegularizedOptimistic @5870a13d4bf4f66eeddfc291a59df6d2009de600
(jaxrl/bro/{actor,critic,temperature,bro_learner}.py and networks). The author's
educational Torch repository is diagnostic only: it omits the optimistic policy
and samples critic-target actions from current rather than next observations.
This port preserves the main repository's dual policies, distributional critics,
temperature/KL dual updates, AdamW, and same-initial-state reset at step15001.
It does not claim bit-identical JAX initialization, PRNG, or training trajectories.

MIT License, Copyright (c) 2024 naumix
Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions: The above copyright notice and this
permission notice shall be included in all copies or substantial portions of
the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO
EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES
OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
import math
from pathlib import Path
import pickle
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

UPSTREAM_COMMIT = "5870a13d4bf4f66eeddfc291a59df6d2009de600"
EDUCATIONAL_TORCH_COMMIT = "535b47b11f36e6c7f0c2304f4d97764c3522f7bd"
PARAMETERS = {
    "learning_rate": .0003, "gamma": .995, "tau": .005,
    "batch_size": 128, "buffer_size": 100000, "learning_starts": 512,
    "replay_ratio": 2, "target_entropy": -.5, "actor_hidden": 256,
    "actor_blocks": 1, "critic_hidden": 512, "critic_blocks": 2,
    "n_quantiles": 100, "layer_norm_eps": 1e-6, "weight_decay": 1e-4,
    "initial_temperature": 1., "initial_optimism": 1., "initial_regularizer": .25,
    "adjustment_learning_rate": .00003, "kl_target": .05,
    "std_multiplier": .75, "pessimism": 0., "reset_steps": [15001],
    "log_std_min": -10., "log_std_max": 2.,
}
RECIPE = {
    "algorithm": "bro_fast", "label": "BRO-Fast: author main mechanisms, PyTorch adaptation",
    "source_repository": "https://github.com/naumix/BiggerRegularizedOptimistic",
    "source_commit": UPSTREAM_COMMIT, "license": "MIT, copyright2024 naumix",
    "parameters": PARAMETERS,
    "native_mechanisms": ["dual exploitation/optimistic policies", "100-quantile twin BroNet critics",
        "quantile Huber TD loss", "actor uses mean twin Q without pessimistic minimum",
        "adaptive optimism and KL regularizer", "AdamW network regularization",
        "same-initial-model full reset at environment step15001, replay and environment retained",
        "optimistic sampling for training and exploitation mean for deterministic evaluation"],
    "study_adaptations": ["JAX/Flax/Optax formulas implemented in PyTorch",
        "shared lr.0003/gamma.995/batch128/buffer100000/warmup512",
        "collect512 steps before the first gradient update at step513; shared old-SAC schedule, unlike author >=start_training loop",
        "one independent13-observation/1-action spot environment per seed",
        "explicit independent model/replay random generators and full checkpoints"],
    "not_equivalent": ["not bitwise JAX PRNG/orthogonal initialization",
        "not the educational Torch simplification", "RR2 fast configuration, not main RR10"],
    "private_requests": 0, "real_orders": 0,
}


def _linear(n, m, gain=math.sqrt(2), bias=True):
    layer = nn.Linear(n, m, bias=bias)
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class BroBlock(nn.Module):
    def __init__(self, hidden, eps):
        super().__init__()
        self.layers = nn.Sequential(_linear(hidden, hidden), nn.LayerNorm(hidden, eps=eps),
                                    nn.ReLU(), _linear(hidden, hidden), nn.LayerNorm(hidden, eps=eps))

    def forward(self, x):
        return x + self.layers(x)


class BroNet(nn.Module):
    def __init__(self, inputs, hidden, blocks, eps, outputs=None):
        super().__init__()
        self.projection = nn.Sequential(_linear(inputs, hidden), nn.LayerNorm(hidden, eps=eps), nn.ReLU())
        self.blocks = nn.Sequential(*(BroBlock(hidden, eps) for _ in range(blocks)))
        self.final = nn.Identity() if outputs is None else _linear(hidden, outputs)

    def forward(self, x):
        return self.final(self.blocks(self.projection(x)))


class ExploitationActor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = BroNet(13, cfg["actor_hidden"], cfg["actor_blocks"], cfg["layer_norm_eps"])
        self.mu = _linear(cfg["actor_hidden"], 1)
        self.log_std = _linear(cfg["actor_hidden"], 1, gain=1.)
        self.log_std_min, self.log_std_max = cfg["log_std_min"], cfg["log_std_max"]

    def forward(self, observation):
        x = self.net(observation)
        mu = self.mu(x)
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * .5 * (1 + self.log_std(x).tanh())
        return mu, log_std.exp()


class OptimisticActor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = BroNet(14, cfg["actor_hidden"], cfg["actor_blocks"], cfg["layer_norm_eps"])
        self.shift = _linear(cfg["actor_hidden"], 1, gain=.01, bias=False)

    def forward(self, observation, mu, std, multiplier):
        shift = self.shift(self.net(torch.cat((observation, mu), dim=-1)))
        return mu + shift, std * multiplier


class TwinQuantileCritic(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        args = (14, cfg["critic_hidden"], cfg["critic_blocks"], cfg["layer_norm_eps"], cfg["n_quantiles"])
        self.q1, self.q2 = BroNet(*args), BroNet(*args)

    def forward(self, observation, action):
        x = torch.cat((observation, action), dim=-1)
        return self.q1(x), self.q2(x)


def adjustment_initial_raw(value):
    return math.atanh((math.log(value) + 10.) / 8.75 - 1.)


def adjustment(raw):
    return torch.exp(-10. + 8.75 * (1. + raw.tanh()))


def squash_sample(mu, std, generator=None, noise=None):
    if noise is None:
        noise = torch.randn(mu.shape, dtype=mu.dtype, device=mu.device, generator=generator)
    latent = mu + std * noise
    action = latent.tanh()
    normal_log_prob = -.5 * (((latent - mu) / std).square() + 2 * std.log() + math.log(2 * math.pi))
    jacobian = 2 * (math.log(2.) - latent - F.softplus(-2 * latent))
    return action, (normal_log_prob - jacobian).sum(-1, keepdim=True)


def gaussian_kl(mu_c, std_c, mu_o, std_o, std_multiplier):
    unscaled = std_o / std_multiplier
    return (torch.log(std_c / unscaled) + (unscaled.square() + (mu_o - mu_c).square()) /
            (2 * std_c.square()) - .5).sum(-1)


def quantile_huber(prediction, target, taus):
    errors = target[:, None, :] - prediction[:, :, None]
    huber = torch.where(errors.abs() <= 1, .5 * errors.square(), errors.abs() - .5)
    return ((taus[:, :, None] - (errors < 0).to(errors.dtype).detach()).abs() * huber).sum(dim=1).mean()


def critic_target(rewards, masks, next_q1, next_q2, next_log_prob, temperature, gamma, pessimism=0.):
    q = (next_q1 + next_q2) / 2 - pessimism * (next_q1 - next_q2).abs() / 2
    return rewards[:, None] + gamma * masks[:, None] * (q - temperature * next_log_prob)


@contextmanager
def fixed_parameters(module):
    flags = [p.requires_grad for p in module.parameters()]
    for p in module.parameters():
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in zip(module.parameters(), flags):
            p.requires_grad_(flag)


class Replay:
    def __init__(self, capacity, seed):
        self.capacity, self.position, self.size = int(capacity), 0, 0
        self.observation = np.zeros((capacity, 13), np.float32)
        self.next_observation = np.zeros((capacity, 13), np.float32)
        self.action = np.zeros((capacity, 1), np.float32)
        self.reward = np.zeros(capacity, np.float32)
        self.mask = np.zeros(capacity, np.float32)
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.position
        self.observation[i], self.action[i], self.reward[i] = obs, action, reward
        self.next_observation[i], self.mask[i] = next_obs, 0. if terminated else 1.
        self.position, self.size = (i + 1) % self.capacity, min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        if not self.size:
            raise ValueError("Cannot sample an empty replay")
        ids = self.rng.integers(0, self.size, size=batch_size)
        return {name: torch.as_tensor(getattr(self, name)[ids], device=device)
                for name in ("observation", "next_observation", "action", "reward", "mask")}

    def state_dict(self):
        return {"capacity": self.capacity, "position": self.position, "size": self.size,
            "rng_state": copy.deepcopy(self.rng.bit_generator.state), **{name: getattr(self, name).copy()
                for name in ("observation", "next_observation", "action", "reward", "mask")}}

    @classmethod
    def from_state(cls, state):
        result = cls(state["capacity"], 0)
        result.position, result.size = state["position"], state["size"]
        result.rng.bit_generator.state = state["rng_state"]
        for name in ("observation", "next_observation", "action", "reward", "mask"):
            setattr(result, name, state[name].copy())
        return result


class BROModel:
    def __init__(self, seed, device="cpu", config=None):
        self.config = copy.deepcopy(PARAMETERS)
        if config:
            unknown = set(config) - set(PARAMETERS)
            if unknown:
                raise ValueError("Unknown BRO configuration: " + str(unknown))
            self.config.update(copy.deepcopy(config))
        if self.config["replay_ratio"] != 2:
            raise ValueError("This study fixes author BRO-Fast RR2")
        for name in ("actor_hidden", "actor_blocks", "critic_hidden", "critic_blocks", "n_quantiles", "batch_size", "buffer_size", "learning_starts"):
            if not isinstance(self.config[name], int) or self.config[name] < 1:
                raise ValueError("Positive integer BRO configuration required: " + name)
        if any(not math.isfinite(value) for value in self.config.values() if isinstance(value, float)):
            raise ValueError("Finite BRO configuration required")
        if not 0 < self.config["gamma"] <= 1 or not 0 < self.config["tau"] <= 1 or self.config["std_multiplier"] <= 0:
            raise ValueError("Valid discount, tau and positive standard deviation multiplier required")
        self.seed, self.device = int(seed), torch.device(device)
        self.replay = Replay(self.config["buffer_size"], self.seed)
        self.warmup_rng = np.random.default_rng(self.seed)
        self.counters = {"environment_steps": 0, "gradient_update_rounds": 0, "replay_add_calls": 0,
            "optimizer_steps": {name: 0 for name in ("critic", "actor", "optimistic_actor", "temperature", "optimism", "regularizer")},
            "resets": 0}
        self.reset_log, self.diagnostics, self.training_episodes, self.parity_observations = [], [], [], []
        self.collector_state = None
        self._resume_device_compatible = True
        self._initialize_networks()

    def _initialize_networks(self):
        # The main JAX reset reuses fixed initial seeds. Isolate initialization
        # from process/global RNG and set model sampling RNG to its initial state.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.actor = ExploitationActor(self.config).to(self.device)
            self.optimistic_actor = OptimisticActor(self.config).to(self.device)
            self.critic = TwinQuantileCritic(self.config).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.torch_rng = torch.Generator(device=self.device).manual_seed(self.seed)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(self.config["initial_temperature"]), device=self.device))
        self.raw_optimism = nn.Parameter(torch.tensor(adjustment_initial_raw(self.config["initial_optimism"]), device=self.device))
        self.raw_regularizer = nn.Parameter(torch.tensor(adjustment_initial_raw(self.config["initial_regularizer"]), device=self.device))
        cfg = self.config
        self.optimizers = {
            "critic": torch.optim.AdamW(self.critic.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]),
            "actor": torch.optim.AdamW(self.actor.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]),
            "optimistic_actor": torch.optim.AdamW(self.optimistic_actor.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]),
            "temperature": torch.optim.Adam([self.log_temperature], lr=cfg["learning_rate"], betas=(.5, .999)),
            "optimism": torch.optim.Adam([self.raw_optimism], lr=cfg["adjustment_learning_rate"], betas=(.5, .999)),
            "regularizer": torch.optim.Adam([self.raw_regularizer], lr=cfg["adjustment_learning_rate"], betas=(.5, .999))}
        self.taus = ((torch.arange(cfg["n_quantiles"], device=self.device, dtype=torch.float32) + .5) /
                     cfg["n_quantiles"])[None, :]

    def reset_networks_if_due(self):
        step = self.counters["environment_steps"]
        if step not in self.config["reset_steps"] or any(row["environment_step"] == step for row in self.reset_log):
            return False
        before = parameter_digest(self)
        self._initialize_networks()
        self.counters["resets"] += 1
        self.reset_log.append({"environment_step": step, "global_gradient_rounds_before": self.counters["gradient_update_rounds"],
            "before_sha256": before, "after_sha256": parameter_digest(self), "replay_size_retained": self.replay.size,
            "all_optimizers_fresh": all(not optimizer.state for optimizer in self.optimizers.values())})
        return True

    def predict(self, observation, deterministic=True):
        obs = np.asarray(observation, dtype=np.float32)
        single = obs.shape == (13,)
        if single:
            obs = obs[None]
        if obs.ndim != 2 or obs.shape[1] != 13 or not np.isfinite(obs).all():
            raise ValueError("Finite13-dimensional observations required")
        with torch.no_grad():
            tensor = torch.as_tensor(obs, device=self.device)
            mu, std = self.actor(tensor)
            if deterministic:
                action = mu.tanh()
            else:
                mu_o, std_o = self.optimistic_actor(tensor, mu, std, self.config["std_multiplier"])
                action, _ = squash_sample(mu_o, std_o, self.torch_rng)
        value = action.cpu().numpy().astype(np.float32)
        return (value[0] if single else value), None

    def _step(self, name, loss):
        optimizer = self.optimizers[name]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        finite = [torch.isfinite(p.grad).all() for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        if not (torch.isfinite(loss) & torch.stack(finite).all()):
            raise FloatingPointError("Nonfinite BRO " + name + " loss/gradient")
        optimizer.step()
        self.counters["optimizer_steps"][name] += 1

    def update(self, batch):
        cfg = self.config
        obs, nxt, acts, rewards, masks = (batch[name] for name in ("observation", "next_observation", "action", "reward", "mask"))
        with torch.no_grad():
            mu, std = self.actor(nxt)
            next_action, next_log_prob = squash_sample(mu, std, self.torch_rng)
            tq1, tq2 = self.target_critic(nxt, next_action)
            target = critic_target(rewards, masks, tq1, tq2, next_log_prob, self.log_temperature.exp(), cfg["gamma"], cfg["pessimism"])
        q1, q2 = self.critic(obs, acts)
        critic_loss = quantile_huber(q1, target, self.taus) + quantile_huber(q2, target, self.taus)
        self._step("critic", critic_loss)
        with torch.no_grad():
            for current, old in zip(self.critic.parameters(), self.target_critic.parameters()):
                old.lerp_(current, cfg["tau"])
        with fixed_parameters(self.critic):
            mu, std = self.actor(obs)
            action, log_prob = squash_sample(mu, std, self.torch_rng)
            q1, q2 = self.critic(obs, action)
            lower_q = (q1 + q2) / 2 - cfg["pessimism"] * (q1 - q2).abs() / 2
            actor_loss = (self.log_temperature.exp().detach() * log_prob - lower_q.mean(-1, keepdim=True)).mean()
            self._step("actor", actor_loss)
            entropy = -log_prob.detach().mean()
            with torch.no_grad():
                mu_c, std_c = self.actor(obs)
            mu_o, std_o = self.optimistic_actor(obs, mu_c, std_c, cfg["std_multiplier"])
            action_o, _ = squash_sample(mu_o, std_o, self.torch_rng)
            q1, q2 = self.critic(obs, action_o)
            kl = gaussian_kl(mu_c, std_c, mu_o, std_o, cfg["std_multiplier"])
            upper_q = (q1 + q2) / 2 + adjustment(self.raw_optimism).detach() * (q1 - q2).abs() / 2
            optimistic_loss = -upper_q.mean() + adjustment(self.raw_regularizer).detach() * kl.mean()
            self._step("optimistic_actor", optimistic_loss)
        empirical_kl = kl.detach().mean()  # one action dimension
        temp_loss = self.log_temperature.exp() * (entropy - cfg["target_entropy"])
        self._step("temperature", temp_loss)
        optimism_loss = (adjustment(self.raw_optimism) - cfg["pessimism"]) * (empirical_kl - cfg["kl_target"])
        self._step("optimism", optimism_loss)
        regularizer_loss = -adjustment(self.raw_regularizer) * (empirical_kl - cfg["kl_target"])
        self._step("regularizer", regularizer_loss)
        self.counters["gradient_update_rounds"] += 1
        result = {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach(),
            "optimistic_loss": optimistic_loss.detach(), "entropy": entropy, "kl": empirical_kl,
            "temperature": self.log_temperature.detach().exp(), "optimism": adjustment(self.raw_optimism).detach(),
            "kl_weight": adjustment(self.raw_regularizer).detach()}
        return result


def create_model(env, seed, device, config=None):
    if env.observation_space.shape != (13,) or env.action_space.shape != (1,):
        raise ValueError("Original13-observation/1-action environment required")
    # No reset here: the first and only seeded reset belongs to train_model.
    return BROModel(seed, device, config)


def parameter_digest(model):
    digest = hashlib.sha256()
    for label in ("actor", "optimistic_actor", "critic", "target_critic"):
        for key, value in sorted(getattr(model, label).state_dict().items()):
            array = value.detach().cpu().contiguous().numpy()
            digest.update((label + ":" + key + str(array.shape) + str(array.dtype)).encode())
            digest.update(array.tobytes())
    for key in ("log_temperature", "raw_optimism", "raw_regularizer"):
        digest.update(getattr(model, key).detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def actual_counters(model):
    result = copy.deepcopy(model.counters)
    result["replay_size"] = model.replay.size
    result["replay_position"] = model.replay.position
    result["optimizer_current_stage_steps"] = {key: int(max((float(state["step"]) for state in optimizer.state.values()), default=0))
                                                for key, optimizer in model.optimizers.items()}
    return result


def train_model(model, env, steps, seed, progress_path=None):
    if seed != model.seed or not model._resume_device_compatible:
        raise ValueError("Training continuation requires the same seed/device-generator family")
    if int(steps) <= model.counters["environment_steps"]:
        raise ValueError("A strictly larger cumulative environment-step target is required")
    if model.collector_state is None:
        observation, _ = env.reset(seed=seed)
    else:
        env.__dict__.update(pickle.loads(model.collector_state["environment_dict"]))
        observation = np.array(model.collector_state["observation"], dtype=np.float32)
        if model.collector_state["pending_reset"]:
            observation, _ = env.reset()
    started, last_progress = time.monotonic(), 0
    while model.counters["environment_steps"] < int(steps):
        if model.counters["environment_steps"] < model.config["learning_starts"]:
            action = model.warmup_rng.uniform(-1, 1, size=1).astype(np.float32)
        else:
            action = model.predict(observation, deterministic=False)[0]
        next_observation, reward, terminated, truncated, _ = env.step(action)
        model.replay.add(observation, action, reward, next_observation, terminated)
        model.counters["environment_steps"] += 1
        model.counters["replay_add_calls"] += 1
        n = model.counters["environment_steps"]
        if n <= 65 or n % 512 == 0:
            model.parity_observations.append(np.asarray(observation, dtype=np.float32).copy())
        if n > model.config["learning_starts"]:
            model.reset_networks_if_due()
            for _ in range(model.config["replay_ratio"]):
                info = model.update(model.replay.sample(model.config["batch_size"], model.device))
            if n % 512 == 0 or n in model.config["reset_steps"]:
                model.diagnostics.append({"environment_step": n, **{key: float(value) for key, value in info.items()}})
        observation = next_observation
        pending_reset = bool(terminated or truncated)
        if pending_reset and n < int(steps):
            observation, _ = env.reset()
            pending_reset = False
        if progress_path is not None and (n - last_progress >= 512 or n == int(steps)):
            path = Path(progress_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(json.dumps({"environment_steps": n, "elapsed_seconds": time.monotonic() - started,
                "counters": actual_counters(model)}, sort_keys=True) + "\n", encoding="utf-8")
            temporary.replace(path)
            last_progress = n
    model.training_episodes = copy.deepcopy(getattr(env, "training_episode_history", []))
    model.collector_state = {"observation": np.asarray(observation, dtype=np.float32).copy(),
        "pending_reset": pending_reset, "environment_dict": pickle.dumps(env.__dict__, protocol=5)}
    return {"counters": actual_counters(model), "training_episodes": model.training_episodes,
        "parity_observations": np.asarray(model.parity_observations, dtype=np.float32),
        "reset_log": copy.deepcopy(model.reset_log), "diagnostics": copy.deepcopy(model.diagnostics),
        "elapsed_seconds": time.monotonic() - started, "recipe": copy.deepcopy(RECIPE)}


def save_model(model, path, include_replay=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError("Preserve the existing immutable BRO checkpoint: " + str(path))
    payload = {"schema": "bro-fast-main-mechanism-torch-full-v1", "recipe": copy.deepcopy(RECIPE),
        "config": copy.deepcopy(model.config), "seed": model.seed, "device_family": model.device.type,
        "networks": {name: {k: v.detach().cpu().clone() for k, v in getattr(model, name).state_dict().items()}
                     for name in ("actor", "optimistic_actor", "critic", "target_critic")},
        "scalars": {name: getattr(model, name).detach().cpu().clone() for name in ("log_temperature", "raw_optimism", "raw_regularizer")},
        "optimizers": {key: copy.deepcopy(value.state_dict()) for key, value in model.optimizers.items()},
        "torch_generator_state": model.torch_rng.get_state().cpu(),
        "warmup_rng_state": copy.deepcopy(model.warmup_rng.bit_generator.state),
        "replay": model.replay.state_dict() if include_replay else None,
        "collector_state": copy.deepcopy(model.collector_state), "training_episodes": copy.deepcopy(model.training_episodes),
        "parity_observations": copy.deepcopy(model.parity_observations), "counters": copy.deepcopy(model.counters),
        "reset_log": copy.deepcopy(model.reset_log), "diagnostics": copy.deepcopy(model.diagnostics),
        "parameter_digest": parameter_digest(model), "python_rng_state": random.getstate(),
        "numpy_global_rng_state": np.random.get_state(), "torch_cpu_rng_state": torch.get_rng_state()}
    torch.save(payload, path)
    return {"model_file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "full_checkpoint": bool(include_replay and model.collector_state is not None),
            "parameter_digest": payload["parameter_digest"]}


def load_model(path, device="cpu", restore_rng=False):
    # Only load this trusted, hash-bound study's own full checkpoint files.
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload["schema"] != "bro-fast-main-mechanism-torch-full-v1":
        raise ValueError("Unknown BRO checkpoint schema")
    if payload["recipe"] != RECIPE or set(payload["config"]) != set(PARAMETERS):
        raise ValueError("BRO checkpoint recipe/config identity changed")
    model = BROModel(payload["seed"], device, payload["config"])
    for name, state in payload["networks"].items():
        getattr(model, name).load_state_dict(state)
    for name, state in payload["scalars"].items():
        with torch.no_grad():
            getattr(model, name).copy_(state.to(model.device))
    for key, state in payload["optimizers"].items():
        model.optimizers[key].load_state_dict(state)
    model._resume_device_compatible = model.device.type == payload["device_family"]
    if model._resume_device_compatible:
        model.torch_rng.set_state(payload["torch_generator_state"])
    model.warmup_rng.bit_generator.state = payload["warmup_rng_state"]
    if payload["replay"] is not None:
        model.replay = Replay.from_state(payload["replay"])
    for name in ("collector_state", "training_episodes", "parity_observations", "counters", "reset_log", "diagnostics"):
        setattr(model, name, copy.deepcopy(payload[name]))
    if parameter_digest(model) != payload["parameter_digest"]:
        raise ValueError("BRO parameter digest changed in save/load")
    if restore_rng:
        random.setstate(payload["python_rng_state"])
        np.random.set_state(payload["numpy_global_rng_state"])
        torch.set_rng_state(payload["torch_cpu_rng_state"])
    return model


class Inference:
    def __init__(self, model, device="cpu"):
        self.device = torch.device(device)
        self.source_digest = parameter_digest(model)
        self.actor = copy.deepcopy(model.actor).to(device=self.device, dtype=torch.float64).eval().requires_grad_(False)
        for name, value in model.actor.state_dict().items():
            if not torch.equal(self.actor.state_dict()[name].to(device="cpu", dtype=value.dtype), value.detach().cpu()):
                raise AssertionError("BRO FP64 promotion changed source weights")
        if parameter_digest(model) != self.source_digest:
            raise AssertionError("BRO inference construction modified source")

    def raw_actions(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        single = obs.shape == (13,)
        if single:
            obs = obs[None]
        if obs.ndim != 2 or obs.shape[1] != 13 or not np.isfinite(obs).all():
            raise ValueError("Finite original13-dimensional FP32 observations required")
        with torch.no_grad():
            action = self.actor(torch.as_tensor(obs.astype(np.float64), device=self.device))[0].tanh()
        result = action.cpu().numpy()
        return result[0] if single else result

    def predict(self, observation, deterministic=True):
        if not deterministic:
            raise ValueError("Study inference is deterministic only")
        return self.raw_actions(observation).astype(np.float32), None


def create_inference(model, device="cpu"):
    return Inference(model, device)
