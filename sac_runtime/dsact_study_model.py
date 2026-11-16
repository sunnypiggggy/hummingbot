"""Independent DSAC-T formula adaptation for the isolated ETHUSDT study.

Reference: Jingliang-Duan/DSAC-v2 @53447f45cee394a01c1fac2a8b2cd6db1a1f6d54.
No license file was found in that upstream tree; this is not represented as
MIT/Apache-licensed upstream code or the paper's unmodified default recipe.
The local implementation keeps expectation replacement, twin distributional
critics and variance-adaptive gradients, including the pinned implementation's
Huber/ratio safeguards, target policy, delayed updates and detached std EMA.
It imports no old learner and has no market, broker, order or deployment API.
"""
from __future__ import annotations

from contextlib import contextmanager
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


UPSTREAM_COMMIT = "53447f45cee394a01c1fac2a8b2cd6db1a1f6d54"
UPSTREAM_URL = "https://github.com/Jingliang-Duan/DSAC-v2"
PINNED_FILES = {
    "dsac_v2.py": "e407804f8fe2e34ecd53f33f7e5ef51f334530f3527dd0ab9d90c571cbee0dde",
    "networks/mlp.py": "a03834337109c23bb680b82a52059d2e51b298b15350dd4051a3f3e47ec834f4",
    "utils/act_distribution_cls.py": "0ac5b173b6e7e88c0983e00e93c0819e5b348e01cb91a47702f121e6e4d65018",
    "utils/common_utils.py": "d2bbc0fc63471e787002fda87386ef1b4df622f3a1e61edda0914f09201b1525",
    "example_train/main.py": "ce9887982461e58b5606418ba10e7aaf16ed09cf213273b06813b0a980ae4afa",
    "example_train/dsacv2_mlp_mujoco_offserial.py": "0531981277c22ca31fe6f6977e739820cee5a79be7243f8e1c0a585c464d0123",
    "training/trainer.py": "5070bc8ff222596b40ec1f99365ef5f3cb04b51bb594b34a6fae981599fe8e61",
    "training/off_sampler.py": "aaab75dc796ecdbfbfc324e16d1905ebba2dd6bc3f779caf42e70fa9ee553ad3",
}
PARAMETERS = {
    "learning_rate": .0003, "gamma": .995, "tau": .005, "tau_b": .005,
    "batch_size": 128, "buffer_size": 100000, "learning_starts": 512,
    "gradient_steps": 1, "policy_delay": 2, "hidden_sizes": [128, 128],
    "log_std_min": -20., "log_std_max": .5, "initial_log_alpha": 1.,
    "target_entropy": -1., "critic_loss_bias": .1, "ratio_min": .1,
    "ratio_max": 10., "huber_delta": 50., "td_bound_std": 3.,
    "distribution_noise_clip": 3., "log_prob_epsilon": 1e-6, "episode_days": 32,
}
RECIPE = {
    "algorithm": "dsact", "label": "DSAC-T: fixed shared-budget independent formula adaptation",
    "upstream_repository": UPSTREAM_URL, "upstream_commit": UPSTREAM_COMMIT,
    "license": "No license file found in pinned upstream; no MIT/Apache grant claimed",
    "source_files_sha256": PINNED_FILES, "parameters": copy.deepcopy(PARAMETERS),
    "native_mechanisms": ["expectation-replacement critic mean target",
        "two independent Gaussian distribution critics; min-mean branch selects its own sampled target; ties select q2",
        "per-critic detached EMA standard deviation and variance-adaptive critic gradient",
        "Huber50 mean and bounded-sample std objectives; bias.1 and ratio clipping[.1,10]",
        "target actor; actor/alpha/all targets updated at zero-based gradient iteration modulo2==0",
        "all gradients use pre-step critics; critic optimizers step before delayed actor/alpha/target steps",
        "GELU hidden activations; shared Gaussian actor heads with logstd[-20,.5]; softplus critic std",
        "log_alpha initialized to1 (alpha=e), target entropy-1, Adam optimizers, tau/tau_b.005",
        "target Gaussian value noise clipped[-3,3]; unused native q-evaluation noise draws retained",
        "native tanh log-probability correction log(1+1e-6-tanh(z)^2)"],
    "study_adaptations": {"network": {"native": [256, 256, 256], "study": [128, 128]},
        "actor_critic_learning_rate": {"native": .0001, "study": .0003},
        "alpha_learning_rate": {"native": .0003, "study": .0003},
        "gamma": {"native": .99, "study": .995},
        "batch_size": {"native": 256, "study": 128},
        "buffer_size": {"native": 1000000, "study": 100000},
        "warmup": {"native": "10000 stochastic initial-policy samples", "study": "512 uniform[-1,1] samples"},
        "update_frequency": {"native": "1 critic round per20 collected samples", "study": "1 per environment step after512"},
        "environment_budget": {"native_main": 250000, "native_mujoco_example": 30010000, "study": 32768},
        "study_update_counts": {"critic_rounds": 32256, "actor_steps": 16128,
                                "alpha_steps": 16128, "target_rounds": 16128},
        "environment": "original SinglePairEnv13, ETHUSDT, 10000USDT, 32-day train episodes; no learner reward rescaling",
        "action": "actor[-1,1]; original environment maps positive action to at most.95 inventory weight",
        "selection": "all30 seeds and final checkpoints retained; no validation/year/model selection inside learner",
        "randomness": "dedicated torch/replay/warmup generators; no claim of bitwise upstream global-RNG trajectory"},
    "private_requests": 0, "real_orders": 0,
}
NETWORKS = ("q1", "q2", "actor", "q1_target", "q2_target", "actor_target")
CHECKPOINT_KEYS = {"schema", "recipe", "config", "seed", "device_family", "networks", "scalars",
                   "optimizers", "replay", "torch_generator_state", "warmup_rng_state", "collector_state",
                   "counters", "training_episodes", "parity_observations", "diagnostics", "parameter_digest",
                   "python_rng_state", "numpy_global_rng_state", "torch_cpu_rng_state", "torch_cuda_rng_state",
                   "checkpoint_state_sha256"}


def verify_upstream(directory):
    root = Path(directory)
    actual = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in PINNED_FILES}
    if actual != PINNED_FILES:
        raise ValueError("Pinned DSAC-T source bytes differ")
    return {"commit": UPSTREAM_COMMIT, "files_sha256": actual, "license": RECIPE["license"]}


def _config(config):
    supplied = dict(config or {})
    if set(supplied) - set(PARAMETERS):
        raise ValueError("Unknown DSAC-T configuration: " + str(sorted(set(supplied) - set(PARAMETERS))))
    cfg = {**copy.deepcopy(PARAMETERS), **copy.deepcopy(supplied)}
    for name in ("batch_size", "buffer_size", "gradient_steps", "policy_delay", "episode_days"):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError("Positive integer DSAC-T parameter required: " + name)
    if type(cfg["learning_starts"]) is not int or cfg["learning_starts"] < 0:
        raise ValueError("Nonnegative integer warmup required")
    if cfg["batch_size"] > cfg["buffer_size"] or cfg["gradient_steps"] != 1 or cfg["policy_delay"] != 2:
        raise ValueError("Bounded replay and fixed one-gradient/delay2 recipe required")
    if not isinstance(cfg["hidden_sizes"], (list, tuple)) or len(cfg["hidden_sizes"]) != 2 or any(type(x) is not int or x < 1 for x in cfg["hidden_sizes"]):
        raise ValueError("Two positive hidden widths required")
    for value in cfg.values():
        if isinstance(value, (float, int)) and not math.isfinite(value):
            raise ValueError("Finite DSAC-T parameters required")
    if not 0 < cfg["gamma"] < 1 or not 0 < cfg["tau"] <= 1 or not 0 < cfg["tau_b"] <= 1 or cfg["learning_rate"] <= 0:
        raise ValueError("Positive rate/tau and discount in(0,1) required")
    if any(cfg[k] <= 0 for k in ("critic_loss_bias", "ratio_min", "ratio_max", "huber_delta", "td_bound_std", "distribution_noise_clip", "log_prob_epsilon")):
        raise ValueError("Positive DSAC-T distribution safeguards required")
    if cfg["ratio_min"] > cfg["ratio_max"] or cfg["log_std_min"] >= cfg["log_std_max"]:
        raise ValueError("Ordered distribution bounds required")
    return cfg


def _mlp(inputs, hidden, outputs):
    layers = []
    widths = [inputs, *hidden, outputs]
    for i, (left, right) in enumerate(zip(widths, widths[1:])):
        layers.extend((nn.Linear(left, right), nn.GELU() if i < len(widths) - 2 else nn.Identity()))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.policy = _mlp(13, cfg["hidden_sizes"], 2)
        self.low, self.high = cfg["log_std_min"], cfg["log_std_max"]

    def forward(self, observation):
        mean, log_std = self.policy(observation).chunk(2, dim=-1)
        return mean, log_std.clamp(self.low, self.high).exp()


class DistributionCritic(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.q = _mlp(14, cfg["hidden_sizes"], 2)

    def forward(self, observation, action):
        mean, raw_std = self.q(torch.cat((observation, action), dim=-1)).chunk(2, dim=-1)
        return mean.squeeze(-1), F.softplus(raw_std.squeeze(-1))


def squash_sample(mean, std, generator=None, *, noise=None, epsilon=1e-6):
    if noise is None:
        noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
    latent = mean + std * noise
    action = latent.tanh()
    normal_logp = -.5 * noise.square() - std.log() - .5 * math.log(2 * math.pi)
    return action, (normal_logp - (1 + epsilon - action.square()).log()).sum(-1)


def evaluate_q(critic, observation, action, generator=None, *, noise=None, noise_clip=3.):
    mean, std = critic(observation, action)
    if noise is None:
        noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
    return mean, std, mean + noise.clamp(-noise_clip, noise_clip) * std


def distribution_targets(reward, mask, current_mean, mean_std, next_mean1, next_sample1,
                         next_mean2, next_sample2, next_logp, alpha, gamma, bound_std=3.):
    """Mean uses expected next value; std uses the same min-mean branch sample."""
    next_mean = torch.minimum(next_mean1, next_mean2)
    next_sample = torch.where(next_mean1 < next_mean2, next_sample1, next_sample2)
    target_mean = reward + gamma * mask * (next_mean - alpha * next_logp)
    target_sample = reward + gamma * mask * (next_sample - alpha * next_logp)
    bound = bound_std * mean_std
    target_bound = current_mean + (target_sample - current_mean).clamp(-bound, bound)
    return target_mean.detach(), target_bound.detach()


def distribution_critic_loss(mean, std, target_mean, target_bound, mean_std,
                             *, bias=.1, ratio_min=.1, ratio_max=10., huber_delta=50.):
    std_fixed = std.clamp(min=0).detach()
    ratio = (mean_std.detach().square() / (std_fixed.square() + bias)).clamp(ratio_min, ratio_max)
    mean_loss = F.huber_loss(mean, target_mean.detach(), reduction="none", delta=huber_delta)
    sampled_loss = F.huber_loss(mean.detach(), target_bound.detach(), reduction="none", delta=huber_delta)
    return (ratio * (mean_loss + std * (std_fixed.square() - sampled_loss) / (std_fixed + bias))).mean()


@contextmanager
def fixed_parameters(*modules):
    parameters = [p for module in modules for p in module.parameters()]
    flags = [p.requires_grad for p in parameters]
    try:
        for p in parameters:
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in zip(parameters, flags):
            p.requires_grad_(flag)


class Replay:
    NAMES = ("observation", "next_observation", "action", "reward", "mask")

    def __init__(self, capacity, seed):
        self.capacity, self.position, self.size = int(capacity), 0, 0
        for name, shape in (("observation", (capacity, 13)), ("next_observation", (capacity, 13)),
                            ("action", (capacity, 1)), ("reward", (capacity,)), ("mask", (capacity,))):
            setattr(self, name, np.zeros(shape, dtype=np.float32))
        self.rng = np.random.default_rng(seed)

    def add(self, observation, action, reward, next_observation, terminated):
        i = self.position
        self.observation[i], self.action[i], self.reward[i] = observation, action, reward
        self.next_observation[i], self.mask[i] = next_observation, 0. if terminated else 1.
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count, device):
        if not self.size:
            raise ValueError("Cannot sample empty DSAC-T replay")
        ids = self.rng.integers(0, self.size, size=count)
        return {name: torch.as_tensor(getattr(self, name)[ids], device=device) for name in self.NAMES}

    def state_dict(self):
        return {"capacity": self.capacity, "position": self.position, "size": self.size,
                "rng": copy.deepcopy(self.rng.bit_generator.state),
                **{name: getattr(self, name).copy() for name in self.NAMES}}

    @classmethod
    def from_state(cls, state):
        result = cls(state["capacity"], 0)
        result.position, result.size = state["position"], state["size"]
        result.rng.bit_generator.state = state["rng"]
        for name in cls.NAMES:
            value = np.asarray(state[name])
            if value.shape != getattr(result, name).shape or value.dtype != np.float32:
                raise ValueError("DSAC-T replay shape/dtype changed")
            setattr(result, name, value.copy())
        if not 0 <= result.size <= result.capacity or not 0 <= result.position < result.capacity:
            raise ValueError("DSAC-T replay position/size changed")
        return result


class DSACTModel:
    def __init__(self, seed, device="cpu", config=None):
        self.config, self.seed, self.device = _config(config), int(seed), torch.device(device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.q1, self.q2 = DistributionCritic(self.config).to(self.device), DistributionCritic(self.config).to(self.device)
            self.actor = Actor(self.config).to(self.device)
        self.q1_target = copy.deepcopy(self.q1).requires_grad_(False)
        self.q2_target = copy.deepcopy(self.q2).requires_grad_(False)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(self.config["initial_log_alpha"], dtype=torch.float32, device=self.device))
        self.mean_std1, self.mean_std2 = None, None
        self.optimizers = {"q1": torch.optim.Adam(self.q1.parameters(), lr=self.config["learning_rate"]),
                           "q2": torch.optim.Adam(self.q2.parameters(), lr=self.config["learning_rate"]),
                           "actor": torch.optim.Adam(self.actor.parameters(), lr=self.config["learning_rate"]),
                           "temperature": torch.optim.Adam([self.log_alpha], lr=self.config["learning_rate"])}
        self.replay = Replay(self.config["buffer_size"], self.seed)
        self.warmup_rng = np.random.default_rng(self.seed)
        self.torch_rng = torch.Generator(device=self.device).manual_seed(self.seed)
        self.counters = {"environment_steps": 0, "gradient_update_rounds": 0, "target_update_rounds": 0,
                         "replay_add_calls": 0, "optimizer_steps": {name: 0 for name in self.optimizers}}
        self.training_episodes, self.parity_observations, self.diagnostics = [], [], []
        self.collector_state, self._resume_device_compatible, self._has_full_replay = None, True, True

    def predict(self, observation, deterministic=True):
        obs, single = _observations(observation)
        with torch.no_grad():
            mean, std = self.actor(torch.as_tensor(obs, device=self.device))
            action = mean.tanh() if deterministic else squash_sample(mean, std, self.torch_rng, epsilon=self.config["log_prob_epsilon"])[0]
        result = action.cpu().numpy().astype(np.float32)
        return (result[0] if single else result), None

    def update(self, batch):
        cfg = self.config
        observation, next_observation, action, reward, mask = (batch[n] for n in Replay.NAMES)
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        # Match the author's ordering: current-policy sample precedes bootstrap.
        mean, std = self.actor(observation)
        policy_action, policy_logp = squash_sample(mean, std, self.torch_rng, epsilon=cfg["log_prob_epsilon"])
        with torch.no_grad():
            next_mean, next_std = self.actor_target(next_observation)
            next_action, next_logp = squash_sample(next_mean, next_std, self.torch_rng, epsilon=cfg["log_prob_epsilon"])
        q1, std1, _ = evaluate_q(self.q1, observation, action, self.torch_rng, noise_clip=cfg["distribution_noise_clip"])
        q2, std2, _ = evaluate_q(self.q2, observation, action, self.torch_rng, noise_clip=cfg["distribution_noise_clip"])
        with torch.no_grad():
            for name, value in (("mean_std1", std1), ("mean_std2", std2)):
                average = value.detach().mean()
                previous = getattr(self, name)
                setattr(self, name, average if previous is None else (1 - cfg["tau_b"]) * previous + cfg["tau_b"] * average)
            tq1, _, sample1 = evaluate_q(self.q1_target, next_observation, next_action, self.torch_rng, noise_clip=cfg["distribution_noise_clip"])
            tq2, _, sample2 = evaluate_q(self.q2_target, next_observation, next_action, self.torch_rng, noise_clip=cfg["distribution_noise_clip"])
            target1 = distribution_targets(reward, mask, q1.detach(), self.mean_std1, tq1, sample1, tq2, sample2,
                                           next_logp, self.log_alpha.exp(), cfg["gamma"], cfg["td_bound_std"])
            target2 = distribution_targets(reward, mask, q2.detach(), self.mean_std2, tq1, sample1, tq2, sample2,
                                           next_logp, self.log_alpha.exp(), cfg["gamma"], cfg["td_bound_std"])
        loss_args = {"bias": cfg["critic_loss_bias"], "ratio_min": cfg["ratio_min"],
                     "ratio_max": cfg["ratio_max"], "huber_delta": cfg["huber_delta"]}
        critic_loss = distribution_critic_loss(q1, std1, *target1, self.mean_std1, **loss_args)
        critic_loss = critic_loss + distribution_critic_loss(q2, std2, *target2, self.mean_std2, **loss_args)
        critic_loss.backward()
        with fixed_parameters(self.q1, self.q2):
            policy_q1, _, _ = evaluate_q(self.q1, observation, policy_action, self.torch_rng, noise_clip=cfg["distribution_noise_clip"])
            policy_q2, _, _ = evaluate_q(self.q2, observation, policy_action, self.torch_rng, noise_clip=cfg["distribution_noise_clip"])
            actor_loss = (self.log_alpha.exp().detach() * policy_logp - torch.minimum(policy_q1, policy_q2)).mean()
            actor_loss.backward()
        temperature_loss = -self.log_alpha * (policy_logp.detach() + cfg["target_entropy"]).mean()
        temperature_loss.backward()
        values = [critic_loss.detach(), actor_loss.detach(), temperature_loss.detach()]
        values.extend(p.grad.detach().isfinite().all() for optimizer in self.optimizers.values()
                      for group in optimizer.param_groups for p in group["params"] if p.grad is not None)
        if not all(bool(torch.isfinite(v).all()) if v.dtype != torch.bool else bool(v) for v in values):
            raise FloatingPointError("Nonfinite DSAC-T loss/gradient")
        iteration = self.counters["gradient_update_rounds"]
        for name in ("q1", "q2"):
            self.optimizers[name].step()
            self.counters["optimizer_steps"][name] += 1
        if iteration % cfg["policy_delay"] == 0:
            for name in ("actor", "temperature"):
                self.optimizers[name].step()
                self.counters["optimizer_steps"][name] += 1
            with torch.no_grad():
                for current_name, target_name in (("q1", "q1_target"), ("q2", "q2_target"), ("actor", "actor_target")):
                    for current, target in zip(getattr(self, current_name).parameters(), getattr(self, target_name).parameters()):
                        target.mul_(1 - cfg["tau"])
                        target.add_(cfg["tau"] * current)
            self.counters["target_update_rounds"] += 1
        self.counters["gradient_update_rounds"] += 1
        return {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach(),
                "temperature_loss": temperature_loss.detach(), "alpha": self.log_alpha.detach().exp(),
                "mean_std1": self.mean_std1, "mean_std2": self.mean_std2}


def _observations(value):
    obs = np.asarray(value, dtype=np.float32)
    single = obs.shape == (13,)
    if single:
        obs = obs[None]
    if obs.ndim != 2 or obs.shape[1] != 13 or not np.isfinite(obs).all():
        raise ValueError("Finite original13-dimensional FP32 observations required")
    return obs, single


def create_model(env, seed, device, config=None):
    if env.observation_space.shape != (13,) or env.action_space.shape != (1,):
        raise ValueError("Original13-observation/1-action environment required")
    if hasattr(env.action_space, "low") and (not np.all(env.action_space.low == -1) or not np.all(env.action_space.high == 1)):
        raise ValueError("Original action space[-1,1] required; .95 is the environment inventory cap")
    return DSACTModel(seed, device, config)  # The collector owns the first reset.


def actual_counters(model):
    result = copy.deepcopy(model.counters)
    result.update(replay_size=model.replay.size, replay_position=model.replay.position,
                  replay_transitions=model.counters["replay_add_calls"],
                  actor_optimizer_steps=model.counters["optimizer_steps"]["actor"],
                  critic_optimizer_steps=model.counters["optimizer_steps"]["q1"],
                  entropy_optimizer_steps=model.counters["optimizer_steps"]["temperature"])
    result["optimizer_current_stage_steps"] = {name: int(max((float(v["step"]) for v in opt.state.values()), default=0))
                                                for name, opt in model.optimizers.items()}
    return result


def parameter_digest(model):
    h = hashlib.sha256()
    for label in NETWORKS:
        for name, value in sorted(getattr(model, label).state_dict().items()):
            array = value.detach().cpu().contiguous().numpy()
            h.update((label + ":" + name + str(array.shape) + str(array.dtype)).encode())
            h.update(array.tobytes())
    for name in ("log_alpha", "mean_std1", "mean_std2"):
        value = getattr(model, name)
        h.update(name.encode())
        h.update(b"None" if value is None else value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def checkpoint_state_digest(payload):
    """Bind all training state, independently of torch storage IDs/device tags."""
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
            body(b"x", (str(array.dtype) + str(array.shape)).encode())
            body(b"v", array.tobytes())
        elif isinstance(value, np.ndarray):
            body(b"a", (str(value.dtype) + str(value.shape)).encode())
            body(b"v", value.tobytes(order="C"))
        elif isinstance(value, np.generic):
            visit(value.item())
        elif isinstance(value, dict):
            h.update(b"d" + str(len(value)).encode() + b":")
            for key in sorted(value, key=lambda k: (type(k).__name__, repr(k))):
                visit(key)
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            h.update((b"l" if isinstance(value, list) else b"t") + str(len(value)).encode() + b":")
            for item in value:
                visit(item)
        else:
            raise ValueError("Unsupported DSAC-T checkpoint state type: " + type(value).__name__)

    visit({key: value for key, value in payload.items() if key != "checkpoint_state_sha256"})
    return h.hexdigest()


def _checkpoint_require(condition, message):
    if not condition:
        raise ValueError("DSAC-T checkpoint " + message)


def _validate_checkpoint(payload, model):
    """Validate real state coverage as well as redundant human-readable counts."""
    check = _checkpoint_require
    check(set(payload) == CHECKPOINT_KEYS, "field coverage changed")
    check(payload["checkpoint_state_sha256"] == checkpoint_state_digest(payload), "training-state digest changed")
    check(set(payload["networks"]) == set(NETWORKS), "network coverage changed")
    for name in NETWORKS:
        expected = getattr(model, name).state_dict()
        actual = payload["networks"][name]
        check(set(actual) == set(expected), "network parameter coverage changed: " + name)
        for key, tensor in actual.items():
            check(torch.is_tensor(tensor) and tensor.shape == expected[key].shape and tensor.dtype == expected[key].dtype
                  and bool(torch.isfinite(tensor).all()), "network tensor changed: " + name + "/" + key)
    counters = payload["counters"]
    check(set(counters) == {"environment_steps", "gradient_update_rounds", "target_update_rounds", "replay_add_calls", "optimizer_steps"},
          "counter coverage changed")
    for key in ("environment_steps", "gradient_update_rounds", "target_update_rounds", "replay_add_calls"):
        check(type(counters[key]) is int and counters[key] >= 0, "invalid counter: " + key)
    n, rounds = counters["environment_steps"], counters["gradient_update_rounds"]
    expected_rounds = max(n - model.config["learning_starts"], 0)
    check(rounds == expected_rounds and counters["replay_add_calls"] == n, "environment/replay/update counts differ")
    actor_rounds = (rounds + 1) // 2
    expected_steps = {"q1": rounds, "q2": rounds, "actor": actor_rounds, "temperature": actor_rounds}
    check(counters["optimizer_steps"] == expected_steps and counters["target_update_rounds"] == actor_rounds,
          "optimizer/target counts differ")
    check(set(payload["scalars"]) == {"log_alpha", "mean_std1", "mean_std2"}, "scalar coverage changed")
    for name, value in payload["scalars"].items():
        if name != "log_alpha" and rounds == 0:
            check(value is None, "uninitialized EMA state changed")
        else:
            check(torch.is_tensor(value) and value.shape == torch.Size([]) and value.dtype == torch.float32
                  and bool(torch.isfinite(value).all()), "invalid scalar: " + name)
            if name != "log_alpha":
                check(float(value) >= 0, "negative EMA standard deviation")
    check(set(payload["optimizers"]) == set(model.optimizers), "optimizer coverage changed")
    for name, optimizer in model.optimizers.items():
        actual = payload["optimizers"][name]
        check(set(actual) == {"state", "param_groups"} and len(actual["param_groups"]) == 1,
              "optimizer group coverage changed: " + name)
        group, default = actual["param_groups"][0], optimizer.state_dict()["param_groups"][0]
        check(set(group) == set(default) and all(group[k] == default[k] for k in default),
              "optimizer configuration/parameter coverage changed: " + name)
        ids = group["params"]
        check(len(ids) == len(set(ids)), "duplicate optimizer parameter IDs")
        state = actual["state"]
        check(set(state) == (set(ids) if expected_steps[name] else set()), "Adam state coverage changed: " + name)
        for index, parameter in zip(ids, optimizer.param_groups[0]["params"]):
            if not expected_steps[name]:
                continue
            entry = state[index]
            check(set(entry) == {"step", "exp_avg", "exp_avg_sq"}, "Adam moment coverage changed: " + name)
            step = entry["step"]
            check(torch.is_tensor(step) and step.numel() == 1 and bool(torch.isfinite(step).all())
                  and float(step) == expected_steps[name], "actual Adam step differs: " + name)
            for moment in ("exp_avg", "exp_avg_sq"):
                value = entry[moment]
                check(torch.is_tensor(value) and value.shape == parameter.shape and value.dtype == parameter.dtype
                      and bool(torch.isfinite(value).all()), "Adam moment shape/dtype/finite check failed: " + name)
                if moment == "exp_avg_sq":
                    check(bool((value >= 0).all()), "negative Adam second moment")
    replay = payload["replay"]
    if replay is not None:
        check(set(replay) == {"capacity", "position", "size", "rng", *Replay.NAMES}, "replay field coverage changed")
        check(all(type(replay[k]) is int for k in ("capacity", "position", "size")), "invalid replay metadata types")
        check(replay["capacity"] == model.config["buffer_size"] and replay["size"] == min(n, replay["capacity"])
              and replay["position"] == n % replay["capacity"], "replay capacity/size/position differs")
        Replay.from_state(replay)  # Includes shape/dtype and the owned replay RNG.
        for name in Replay.NAMES:
            check(bool(np.isfinite(replay[name]).all()), "nonfinite replay array")
        check(bool(np.isin(replay["mask"], [0., 1.]).all()), "invalid replay bootstrap mask")
        check(bool((np.abs(replay["action"]) <= 1).all()), "replay action outside original bounds")
    check(payload["device_family"] in ("cpu", "cuda"), "unknown generator device family")
    for name in ("torch_generator_state", "torch_cpu_rng_state"):
        state = payload[name]
        check(torch.is_tensor(state) and state.dtype == torch.uint8 and state.ndim == 1 and state.numel() > 0,
              "invalid RNG state: " + name)
    try:
        torch.Generator(device="cpu").set_state(payload["torch_cpu_rng_state"].cpu())
        if payload["device_family"] == "cpu":
            torch.Generator(device="cpu").set_state(payload["torch_generator_state"].cpu())
        warmup = np.random.default_rng(0)
        warmup.bit_generator.state = payload["warmup_rng_state"]
        np.random.RandomState(0).set_state(payload["numpy_global_rng_state"])
        random.Random(0).setstate(payload["python_rng_state"])
    except (ValueError, TypeError, RuntimeError, IndexError) as error:
        raise ValueError("DSAC-T checkpoint invalid RNG payload") from error
    cuda_rng = payload["torch_cuda_rng_state"]
    if payload["device_family"] == "cuda":
        check(torch.is_tensor(cuda_rng) and cuda_rng.dtype == torch.uint8 and cuda_rng.ndim == 1 and cuda_rng.numel() > 0,
              "missing CUDA global RNG state")
    else:
        check(cuda_rng is None, "unexpected CUDA state in a CPU checkpoint")
    collector = payload["collector_state"]
    if n == 0:
        check(collector is None, "unexpected collector state before collection")
    else:
        check(isinstance(collector, dict) and set(collector) == {"observation", "pending_reset", "environment_dict"},
              "collector state coverage changed")
        obs = collector["observation"]
        check(isinstance(obs, np.ndarray) and obs.shape == (13,) and obs.dtype == np.float32 and bool(np.isfinite(obs).all())
              and type(collector["pending_reset"]) is bool and isinstance(collector["environment_dict"], bytes)
              and bool(collector["environment_dict"]), "invalid collector observation/environment state")
        try:
            environment = pickle.loads(collector["environment_dict"])
        except Exception as error:
            raise ValueError("DSAC-T checkpoint invalid environment pickle") from error
        check(isinstance(environment, dict) and environment.get("training_episode_history") == payload["training_episodes"],
              "serialized environment/history differs")
        if replay is not None:
            check(np.array_equal(obs, replay["next_observation"][(replay["position"] - 1) % replay["capacity"]]),
                  "collector observation differs from last replay transition")
    check(isinstance(payload["training_episodes"], list) and isinstance(payload["diagnostics"], list)
          and isinstance(payload["parity_observations"], list), "training record types changed")
    check(sum(row["completed_steps"] for row in payload["training_episodes"]) == n, "training history coverage changed")


def train_model(model, env, steps, seed, progress_path=None):
    if seed != model.seed or not model._resume_device_compatible or not model._has_full_replay:
        raise ValueError("Continuation requires the same seed/device-generator family and full replay")
    if type(steps) is not int or steps <= model.counters["environment_steps"]:
        raise ValueError("A larger cumulative integer environment-step target is required")
    if model.collector_state is None:
        observation, _ = env.reset(seed=seed)
    else:
        env.__dict__.clear()
        env.__dict__.update(pickle.loads(model.collector_state["environment_dict"]))
        observation = model.collector_state["observation"].copy()
        if model.collector_state["pending_reset"]:
            observation, _ = env.reset()
    started, last_progress = time.monotonic(), 0
    while model.counters["environment_steps"] < steps:
        n = model.counters["environment_steps"]
        action = model.warmup_rng.uniform(-1, 1, size=1).astype(np.float32) if n < model.config["learning_starts"] else model.predict(observation, False)[0]
        next_observation, reward, terminated, truncated, _ = env.step(action)
        if not np.isfinite(reward) or not np.isfinite(next_observation).all():
            raise FloatingPointError("Nonfinite DSAC-T environment transition")
        model.replay.add(observation, action, reward, next_observation, terminated)
        model.counters["environment_steps"] += 1
        model.counters["replay_add_calls"] += 1
        n += 1
        if n <= 65 or n % 512 == 0:
            model.parity_observations.append(np.asarray(observation, dtype=np.float32).copy())
        if n > model.config["learning_starts"]:
            diagnostics = model.update(model.replay.sample(model.config["batch_size"], model.device))
            if n % 512 == 0:
                model.diagnostics.append({"environment_step": n, **{k: float(v) for k, v in diagnostics.items()}})
        observation = np.asarray(next_observation, dtype=np.float32)
        pending_reset = bool(terminated or truncated)
        if pending_reset and n < steps:
            observation, _ = env.reset()
            pending_reset = False
        if progress_path is not None and (n - last_progress >= 512 or n == steps):
            path = Path(progress_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps({"environment_steps": n, "elapsed_seconds": time.monotonic() - started,
                                            "counters": actual_counters(model)}, sort_keys=True) + "\n", encoding="utf-8")
            temporary.replace(path)
            last_progress = n
    model.training_episodes = copy.deepcopy(getattr(env, "training_episode_history", []))
    model.collector_state = {"observation": np.asarray(observation, dtype=np.float32).copy(),
                             "pending_reset": pending_reset, "environment_dict": pickle.dumps(env.__dict__, protocol=5)}
    return {"counters": actual_counters(model), "training_episodes": copy.deepcopy(model.training_episodes),
            "parity_observations": np.asarray(model.parity_observations, dtype=np.float32),
            "diagnostics": copy.deepcopy(model.diagnostics), "elapsed_seconds": time.monotonic() - started,
            "recipe": copy.deepcopy(RECIPE)}


def save_model(model, path, include_replay=True):
    path = Path(path)
    if path.exists():
        raise FileExistsError("Preserve the existing immutable DSAC-T checkpoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "dsact-shared-budget-full-v2", "recipe": copy.deepcopy(RECIPE),
               "config": copy.deepcopy(model.config), "seed": model.seed, "device_family": model.device.type,
               "networks": {name: {k: v.detach().cpu().clone() for k, v in getattr(model, name).state_dict().items()} for name in NETWORKS},
               "scalars": {name: None if getattr(model, name) is None else getattr(model, name).detach().cpu().clone()
                           for name in ("log_alpha", "mean_std1", "mean_std2")},
               "optimizers": {name: copy.deepcopy(opt.state_dict()) for name, opt in model.optimizers.items()},
               "replay": model.replay.state_dict() if include_replay else None,
               "torch_generator_state": model.torch_rng.get_state().cpu().clone(),
               "warmup_rng_state": copy.deepcopy(model.warmup_rng.bit_generator.state),
               "collector_state": copy.deepcopy(model.collector_state), "counters": copy.deepcopy(model.counters),
               "training_episodes": copy.deepcopy(model.training_episodes), "parity_observations": copy.deepcopy(model.parity_observations),
               "diagnostics": copy.deepcopy(model.diagnostics), "parameter_digest": parameter_digest(model),
               "python_rng_state": random.getstate(), "numpy_global_rng_state": np.random.get_state(),
               "torch_cpu_rng_state": torch.get_rng_state().clone(),
               "torch_cuda_rng_state": torch.cuda.get_rng_state(model.device).cpu() if model.device.type == "cuda" else None}
    payload["checkpoint_state_sha256"] = checkpoint_state_digest(payload)
    _validate_checkpoint(payload, model)
    temporary = path.with_name(path.name + ".partial." + uuid.uuid4().hex)
    with temporary.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()
    return {"model_file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "full_checkpoint": bool(include_replay and model.collector_state is not None),
            "parameter_digest": payload["parameter_digest"]}


def load_model(path, device="cpu", restore_rng=False):
    # Only the study's trusted hash-bound checkpoints may be unpickled.
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    _checkpoint_require(isinstance(payload, dict) and set(payload) == CHECKPOINT_KEYS, "field coverage changed")
    _checkpoint_require(payload["checkpoint_state_sha256"] == checkpoint_state_digest(payload), "training-state digest changed")
    if payload["schema"] != "dsact-shared-budget-full-v2" or payload["recipe"] != RECIPE or set(payload["config"]) != set(PARAMETERS):
        raise ValueError("DSAC-T checkpoint schema/recipe/config changed")
    model = DSACTModel(payload["seed"], device, payload["config"])
    _validate_checkpoint(payload, model)
    if set(payload["networks"]) != set(NETWORKS) or set(payload["optimizers"]) != set(model.optimizers):
        raise ValueError("DSAC-T checkpoint network/optimizer coverage changed")
    for name, values in payload["networks"].items():
        getattr(model, name).load_state_dict(values)
    with torch.no_grad():
        model.log_alpha.copy_(payload["scalars"]["log_alpha"].to(model.device))
    for name in ("mean_std1", "mean_std2"):
        value = payload["scalars"][name]
        setattr(model, name, None if value is None else value.to(model.device))
    for name, values in payload["optimizers"].items():
        model.optimizers[name].load_state_dict(values)
    model._resume_device_compatible = model.device.type == payload["device_family"]
    if model._resume_device_compatible:
        model.torch_rng.set_state(payload["torch_generator_state"])
    model.warmup_rng.bit_generator.state = payload["warmup_rng_state"]
    model._has_full_replay = payload["replay"] is not None
    if model._has_full_replay:
        model.replay = Replay.from_state(payload["replay"])
    for name in ("collector_state", "counters", "training_episodes", "parity_observations", "diagnostics"):
        setattr(model, name, copy.deepcopy(payload[name]))
    if parameter_digest(model) != payload["parameter_digest"]:
        raise ValueError("DSAC-T parameter/EMA digest changed in save/load")
    if restore_rng:
        random.setstate(payload["python_rng_state"])
        np.random.set_state(payload["numpy_global_rng_state"])
        torch.set_rng_state(payload["torch_cpu_rng_state"])
        if model.device.type == "cuda" and payload["torch_cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(payload["torch_cuda_rng_state"], model.device)
    return model


class Inference:
    def __init__(self, model, device="cpu"):
        self.device, self.source_digest = torch.device(device), parameter_digest(model)
        self.actor = copy.deepcopy(model.actor).to(device=self.device, dtype=torch.float64).eval().requires_grad_(False)
        for name, value in model.actor.state_dict().items():
            if not torch.equal(self.actor.state_dict()[name].to(device="cpu", dtype=value.dtype), value.detach().cpu()):
                raise AssertionError("DSAC-T FP64 promotion changed source weights")
        if parameter_digest(model) != self.source_digest:
            raise AssertionError("DSAC-T inference construction modified source")

    def raw_actions(self, observation):
        obs, single = _observations(observation)
        with torch.no_grad():
            mean, _ = self.actor(torch.as_tensor(obs.astype(np.float64), device=self.device))
            action = mean.tanh().cpu().numpy()
        return action[0] if single else action

    def predict(self, observation, deterministic=True):
        if not deterministic:
            raise ValueError("Study inference is deterministic only")
        return self.raw_actions(observation).astype(np.float32), None


def create_inference(model, device="cpu"):
    return Inference(model, device)
