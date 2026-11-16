"""Pinned author's TD7 for the isolated ETH stability study.

The learning bodies are loaded byte-for-byte from sfujim/TD7 (MIT). This module
adapts only the Gymnasium collector, common budget parameters, explicit device,
complete checkpoint serialization and a separate deterministic FP64 actor copy.
No market download, model selection, exchange access, or deployment lives here.
"""
from __future__ import annotations

import builtins
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import types

import numpy as np


UPSTREAM_COMMIT = "c1c280de1513f474488061b4cf39642b75dd84bd"
UPSTREAM_URL = "https://github.com/sfujim/TD7"
PINNED_FILES = {
    "TD7.py": "8640638587850cf4083091ad2e345e554a3a11e3f23febec568dc22c9a477257",
    "buffer.py": "df4fcd479e619db95a45f33de80312e32e0935a3883a64c0b5a2e52caa4f94de",
    "main.py": "77eaa30403ed1533b161152c50ecd6994db1d138680505d1c09642c35371763f",
    "README.md": "045315086eb1be2028025bb54f6e536868aacb96f9069f3a33bc663402074a04",
    "LICENSE": "b6519cf68102759bbb0cd4877f53f7ee1c595b0c7f37b88718c06c3e8dbc2748",
}
DEFAULT_VENDOR = Path(__file__).resolve().parents[1] / "results/backtests/eth_simba_td7_bro_30seeds_20261112/vendor/td7"
PARAMETERS = {
    "learning_rate": 0.0003, "gamma": 0.995, "batch_size": 128,
    "buffer_size": 100000, "learning_starts": 512, "episode_days": 32,
    "target_update_rate": 250, "exploration_noise": 0.1,
    "target_policy_noise": 0.2, "noise_clip": 0.5, "policy_freq": 2,
    "lap_alpha": 0.4, "min_priority": 1.0,
    "zs_dim": 256, "encoder_hidden_dim": 256,
    "critic_hidden_dim": 256, "actor_hidden_dim": 256,
    "max_eps_when_checkpointing": 20, "steps_before_checkpointing": 750000,
    "reset_weight": 0.9, "offline": False,
}
RECIPE = {
    "algorithm": "td7", "upstream_commit": UPSTREAM_COMMIT, "license": "MIT",
    "parameters": PARAMETERS,
    "shared_adaptations": {"discount": {"author": 0.99, "study": 0.995},
        "batch_size": {"author": 256, "study": 128},
        "buffer_size": {"author": 1000000, "study": 100000},
        "initial_random_steps": {"author": 25000, "study": 512},
        "episode": "frozen32-day training calendar, bootstrap across Gymnasium truncation"},
    "native_mechanisms": ["SALE state/action encoders and AvgL1Norm",
        "LAP prioritized replay", "clipped target smoothing", "twin Q LAP Huber",
        "hard target copies every250 gradient steps", "delayed actor every2 critic steps",
        "training-episode-only checkpoint comparison and batch training at episode ends"],
    "checkpoint_selection": "final32768-step actor plus fixed_encoder; use_checkpoint=False in validation/year",
    "checkpoint_threshold_semantics": "750000 switches checkpoint evaluation window1->20; checkpoint replacement can occur before750000",
    "deterministic_training_kernels": True,
    "validation_or_year_used_by_learner": False,
    "actor_activations": "ReLU; native state first-layer AvgL1Norm and tanh output",
    "encoder_critic_activations": "native ELU",
    "private_requests": 0, "real_orders": 0,
}
NETWORKS = ("actor", "actor_target", "critic", "critic_target", "encoder", "fixed_encoder",
            "fixed_encoder_target", "checkpoint_actor", "checkpoint_encoder")
OPTIMIZERS = ("actor_optimizer", "critic_optimizer", "encoder_optimizer")
SCALARS = ("training_steps", "eps_since_update", "timesteps_since_update", "max_eps_before_update",
           "min_return", "best_min_return", "max", "min", "max_target", "min_target")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_vendor(vendor):
    vendor = Path(vendor).resolve()
    actual = {name: sha(vendor / name) for name in PINNED_FILES}
    if actual != PINNED_FILES:
        raise ValueError("Pinned TD7 source or MIT license differs")
    return {"path": str(vendor), "commit": UPSTREAM_COMMIT, "files_sha256": actual}


class _CudaView:
    def __init__(self, torch, device):
        self._torch, self._device = torch, device

    def is_available(self):
        # Only the author's constructor queries this. A CPU load must not
        # initialize or allocate on an available GPU before moving back to CPU.
        return self._device != "cpu"

    def __getattr__(self, key):
        return getattr(self._torch.cuda, key)


class _TorchView:
    def __init__(self, torch, device):
        self._torch = torch
        self.cuda = _CudaView(torch, device)

    def __getattr__(self, key):
        return getattr(self._torch, key)


def load_upstream(vendor, device="cpu"):
    """Private imports; do not replace a process-global module called buffer."""
    import torch
    vendor = Path(vendor).resolve()
    verify_vendor(vendor)
    tag = hashlib.sha256((str(vendor) + "|" + str(device)).encode()).hexdigest()[:16]
    prefix = "_eth_td7_" + UPSTREAM_COMMIT[:12] + "_" + tag
    if prefix + ".TD7" in sys.modules:
        return sys.modules[prefix + ".TD7"]
    package = types.ModuleType(prefix)
    package.__path__ = [str(vendor)]
    sys.modules[prefix] = package
    buffer_spec = importlib.util.spec_from_file_location(prefix + ".buffer", vendor / "buffer.py")
    buffer_module = importlib.util.module_from_spec(buffer_spec)
    sys.modules[buffer_spec.name] = buffer_module
    buffer_spec.loader.exec_module(buffer_module)
    original_import = builtins.__import__

    def scoped_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "buffer" and level == 0:
            return buffer_module
        return original_import(name, globals, locals, fromlist, level)

    spec = importlib.util.spec_from_file_location(prefix + ".TD7", vendor / "TD7.py")
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = {**vars(builtins), "__import__": scoped_import}
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.torch = _TorchView(torch, str(device))
    return module


def _config(config):
    supplied = dict(config or {})
    vendor = Path(supplied.pop("vendor_dir", DEFAULT_VENDOR)).resolve()
    unknown = set(supplied) - set(PARAMETERS)
    if unknown:
        raise ValueError("Unknown TD7 configuration fields: " + str(sorted(unknown)))
    result = {**PARAMETERS, **supplied}
    for key in ("batch_size", "buffer_size", "learning_starts", "episode_days", "target_update_rate",
                "policy_freq", "zs_dim", "encoder_hidden_dim", "critic_hidden_dim", "actor_hidden_dim",
                "max_eps_when_checkpointing", "steps_before_checkpointing"):
        if type(result[key]) is not int or result[key] < (0 if key == "learning_starts" else 1):
            raise ValueError("Invalid integer TD7 parameter: " + key)
    if result["batch_size"] > result["buffer_size"] or result["offline"] is not False:
        raise ValueError("Bounded online replay required")
    for key, value in result.items():
        if isinstance(value, (float, int)) and not math.isfinite(float(value)):
            raise ValueError("Finite TD7 parameters required")
    if not 0 < result["gamma"] < 1 or result["learning_rate"] <= 0:
        raise ValueError("Positive learning rate and discount in(0,1) required")
    return result, vendor


def _rng_state(device="cpu"):
    import torch
    state = np.random.get_state()
    result = {"python": random.getstate(), "numpy": {"name": state[0], "keys": state[1].tolist(),
        "pos": state[2], "has_gauss": state[3], "cached_gaussian": state[4]},
        "torch_cpu": torch.get_rng_state().clone(), "torch_cuda": None}
    if str(device).startswith("cuda"):
        result["torch_cuda"] = torch.cuda.get_rng_state(device).cpu().clone()
    return result


def _restore_rng(state, device="cpu"):
    import torch
    random.setstate(state["python"])
    r = state["numpy"]
    np.random.set_state((r["name"], np.asarray(r["keys"], dtype=np.uint32), r["pos"], r["has_gauss"], r["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if str(device).startswith("cuda") and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state(state["torch_cuda"].cpu(), device=device)


def _hp(upstream, params):
    return upstream.Hyperparameters(batch_size=params["batch_size"], buffer_size=params["buffer_size"],
        discount=params["gamma"], target_update_rate=params["target_update_rate"],
        exploration_noise=params["exploration_noise"], target_policy_noise=params["target_policy_noise"],
        noise_clip=params["noise_clip"], policy_freq=params["policy_freq"], alpha=params["lap_alpha"],
        min_priority=params["min_priority"], max_eps_when_checkpointing=params["max_eps_when_checkpointing"],
        steps_before_checkpointing=params["steps_before_checkpointing"], reset_weight=params["reset_weight"],
        zs_dim=params["zs_dim"], enc_hdim=params["encoder_hidden_dim"], critic_hdim=params["critic_hidden_dim"],
        actor_hdim=params["actor_hidden_dim"], encoder_lr=params["learning_rate"],
        critic_lr=params["learning_rate"], actor_lr=params["learning_rate"])


def _observations(observations):
    value = np.asarray(observations, dtype=np.float32)
    single = value.shape == (13,)
    if single:
        value = value[None, :]
    if value.ndim != 2 or value.shape[1] != 13 or not len(value) or not np.isfinite(value).all():
        raise ValueError("Finite13-dimensional FP32 observations required")
    return np.ascontiguousarray(value), single


class TD7StudyModel:
    def __init__(self, params, vendor, seed, device="cpu", *, seed_rng=True):
        import torch
        if type(seed) is not int or not 0 <= seed < 30:
            raise ValueError("Declared seed0..29 required")
        if str(device) not in ("cpu", "cuda", "cuda:0"):
            raise ValueError("Use CPU or one UUID-isolated GPU")
        self.device = "cuda:0" if str(device) == "cuda" else str(device)
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("Requested GPU is unavailable")
        if seed_rng:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if self.device.startswith("cuda"):
                torch.cuda.manual_seed_all(seed)
        self.seed, self.params, self.vendor = seed, copy.deepcopy(params), str(Path(vendor).resolve())
        self.algorithm = "td7"
        self.upstream = load_upstream(vendor, self.device)
        self.agent = self.upstream.Agent(13, 1, 1.0, offline=False, hp=_hp(self.upstream, self.params))
        self.counts = {"environment_steps": 0, "replay_add_calls": 0, "replay_transitions": 0,
            "encoder_optimizer_steps": 0, "critic_optimizer_steps": 0, "actor_optimizer_steps": 0,
            "checkpoint_evaluated_episodes": 0, "checkpoint_replacements": 0, "batch_training_chunks": 0}
        self.checkpoint_history, self.training_episodes, self.parity_observations = [], [], []
        self.collector_state = None
        for key, label in (("actor_optimizer", "actor"), ("critic_optimizer", "critic"), ("encoder_optimizer", "encoder")):
            optimizer = getattr(self.agent, key)
            original_step = optimizer.step

            def counted_step(*args, _step=original_step, _label=label, **kwargs):
                result = _step(*args, **kwargs)
                self.counts[_label + "_optimizer_steps"] += 1
                return result

            optimizer.step = counted_step

    def predict(self, observations, deterministic=True):
        import torch
        values, single = _observations(observations)
        with torch.no_grad():
            state = torch.as_tensor(values, dtype=torch.float32, device=self.agent.device)
            answer = self.agent.actor(state, self.agent.fixed_encoder.zs(state))
            if not deterministic:
                answer = answer + torch.randn_like(answer) * self.agent.hp.exploration_noise
            answer = answer.clamp(-1, 1).cpu().numpy().astype(np.float32)
        return (answer[0] if single else answer), None


def create_model(env, seed, device="cpu", config=None):
    if env is not None:
        if (env.observation_space.shape != (13,) or env.action_space.shape != (1,)
                or not np.array_equal(env.action_space.low, [-1]) or not np.array_equal(env.action_space.high, [1])):
            raise ValueError("Original observation13/action1 normalized environment required")
        # Shape inspection deliberately never calls env.reset().
        env.action_space.seed(seed)
    params, vendor = _config(config)
    return TD7StudyModel(params, vendor, seed, device)


def actual_counters(model):
    a = model.agent
    result = {**model.counts, "gradient_update_rounds": int(a.training_steps),
        "optimizer_steps": {"encoder": model.counts["encoder_optimizer_steps"],
            "critic": model.counts["critic_optimizer_steps"], "actor": model.counts["actor_optimizer_steps"]},
        "target_hard_copy_rounds": int(a.training_steps // a.hp.target_update_rate),
        "replay_size": int(a.replay_buffer.size), "replay_pointer": int(a.replay_buffer.ptr),
        "deferred_gradient_updates": int(a.timesteps_since_update)}
    if not (result["gradient_update_rounds"] == result["optimizer_steps"]["encoder"] == result["optimizer_steps"]["critic"]
            and result["optimizer_steps"]["actor"] == result["gradient_update_rounds"] // a.hp.policy_freq):
        raise AssertionError("Native TD7 optimizer calls do not match actual counts")
    return result


def parameter_digest(model):
    digest = hashlib.sha256()
    for network in NETWORKS:
        for key, tensor in sorted(getattr(model.agent, network).state_dict().items()):
            array = tensor.detach().cpu().numpy()
            digest.update((network + "/" + key + str(array.shape) + str(array.dtype)).encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def _progress(path, row):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(row, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def train_model(model, env, steps, seed, progress_path=None):
    """Native train-only checkpoint collection, with exact daily-step budget.

    Full resume is supported at completed episode boundaries only. The caller
    owns the unchanged market dataset and source contract. No validation or
    annual data is accessed by this adapter.
    """
    if seed != model.seed or type(steps) is not int or steps <= 0:
        raise ValueError("Positive integer environment budget and same seed required")
    raw = env.unwrapped
    if int(raw.episode_days) != model.params["episode_days"]:
        raise ValueError("Frozen episode length changed")
    prior_steps = model.counts["environment_steps"]
    if prior_steps:
        saved = model.collector_state
        if not saved or not saved["episode_done"] or saved["episode_steps"] != 0:
            raise ValueError("Only a complete episode-boundary collector can resume")
        raw.np_random.bit_generator.state = copy.deepcopy(saved["environment_rng_state"])
        env.action_space.np_random.bit_generator.state = copy.deepcopy(saved["action_space_rng_state"])
        observation, _ = env.reset()
    else:
        observation, _ = env.reset(seed=seed)
    started = time.monotonic()
    episode_steps, episode_return = 0, 0.0
    episode_first_global = prior_steps
    probe_points = set(np.linspace(prior_steps, prior_steps + steps, 65, dtype=np.int64).tolist())
    if prior_steps in probe_points:
        model.parity_observations.append(np.asarray(observation, dtype=np.float32).tolist())
    for local_step in range(steps):
        values, _ = _observations(observation)
        old_global = model.counts["environment_steps"]
        selected = (env.action_space.sample() if old_global < model.params["learning_starts"]
                    else model.predict(values[0], deterministic=False)[0])
        selected = np.asarray(selected, dtype=np.float32)
        next_observation, reward, terminated, truncated, info = env.step(selected)
        next_values, _ = _observations(next_observation)
        if not math.isfinite(float(reward)):
            raise FloatingPointError("Nonfinite genuine training reward")
        model.agent.replay_buffer.add(values[0], selected, next_values[0], float(reward), float(bool(terminated)))
        for name in ("environment_steps", "replay_add_calls", "replay_transitions"):
            model.counts[name] += 1
        episode_steps += 1
        episode_return += float(reward)
        observation = next_values[0]
        global_step = model.counts["environment_steps"]
        if global_step in probe_points:
            model.parity_observations.append(observation.tolist())
        episode_done = bool(terminated or truncated)
        if episode_done:
            if global_step > model.params["learning_starts"]:
                pending_before = model.agent.timesteps_since_update
                replacement = (min(model.agent.min_return, episode_return) >= model.agent.best_min_return
                               and model.agent.eps_since_update + 1 == model.agent.max_eps_before_update)
                before = model.agent.training_steps
                model.agent.maybe_train_and_checkpoint(episode_steps, episode_return)
                delta = model.agent.training_steps - before
                model.counts["checkpoint_evaluated_episodes"] += 1
                model.counts["checkpoint_replacements"] += int(replacement)
                model.counts["batch_training_chunks"] += int(delta > 0)
                model.checkpoint_history.append({"environment_steps": global_step,
                    "training_episode_return": episode_return, "checkpoint_replaced": replacement,
                    "gradient_updates": delta, "pending_steps_before": pending_before,
                    "gradient_steps_total": model.agent.training_steps,
                    "checkpoint_window_episodes": model.agent.max_eps_before_update,
                    "training_only": True, "validation_or_evaluation_read": False})
            history = getattr(raw, "training_episode_history", [])
            entry = copy.deepcopy(history[-1]) if history else {}
            entry.update(environment_start_step=episode_first_global, environment_end_step=global_step,
                         actual_steps=episode_steps, episode_reward=episode_return,
                         terminated=bool(terminated), truncated=bool(truncated))
            model.training_episodes.append(entry)
            episode_steps, episode_return = 0, 0.0
            episode_first_global = global_step
            if local_step + 1 < steps:
                observation, _ = env.reset()
        model.collector_state = {"observation": np.asarray(observation, dtype=np.float32).tolist(),
            "episode_done": episode_done, "episode_steps": episode_steps,
            "episode_return": episode_return, "environment_rng_state": copy.deepcopy(raw.np_random.bit_generator.state),
            "action_space_rng_state": copy.deepcopy(env.action_space.np_random.bit_generator.state),
            "global_environment_steps": global_step,
            "completed_episodes": len(model.training_episodes),
            "resume_requires_same_frozen_environment_and_dataset": True}
        if global_step % 1024 == 0 or local_step + 1 == steps:
            _progress(progress_path, {"at_utc": datetime.now(timezone.utc).isoformat(), "algorithm": "td7",
                "seed": seed, "status": "training", "elapsed_seconds": time.monotonic() - started,
                "counters": actual_counters(model)})
    if episode_steps or model.agent.timesteps_since_update:
        raise ValueError("Budget must end on a native complete training/checkpoint boundary; no silent partial flush")
    result = {"counters": actual_counters(model), "training_episodes": copy.deepcopy(model.training_episodes),
        "parity_observations": copy.deepcopy(model.parity_observations),
        "train_only_checkpoint_history": copy.deepcopy(model.checkpoint_history),
        "formal_policy": "final actor plus fixed_encoder, use_checkpoint=False",
        "elapsed_seconds": time.monotonic() - started, "training_source_commit": UPSTREAM_COMMIT}
    _progress(progress_path, {"at_utc": datetime.now(timezone.utc).isoformat(), "algorithm": "td7",
        "seed": seed, "status": "trained", "counters": result["counters"]})
    return result


def _cpu(value):
    import torch
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu(item) for item in value)
    return copy.deepcopy(value)


def save_model(model, path, include_replay=True):
    import torch
    path = Path(path)
    if path.exists():
        raise FileExistsError("Never overwrite an existing TD7 checkpoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    replay = model.agent.replay_buffer
    size = replay.size
    for name in NETWORKS:
        if any(not torch.isfinite(tensor).all() for tensor in getattr(model.agent, name).state_dict().values()
               if tensor.is_floating_point()):
            raise FloatingPointError("Nonfinite TD7 network state cannot be checkpointed")
    payload = {"schema": "eth-td7-complete-v1", "upstream": verify_vendor(model.vendor),
        "params": copy.deepcopy(model.params), "seed": model.seed, "training_device": model.device,
        "networks": {name: _cpu(getattr(model.agent, name).state_dict()) for name in NETWORKS},
        "optimizers": {name: _cpu(getattr(model.agent, name).state_dict()) for name in OPTIMIZERS},
        "scalars": {name: getattr(model.agent, name) for name in SCALARS},
        "actual_counts": copy.deepcopy(model.counts), "actual_counters": actual_counters(model),
        "parameter_digest": parameter_digest(model), "rng": _rng_state(model.device),
        "collector_state": copy.deepcopy(model.collector_state),
        "training_episodes": copy.deepcopy(model.training_episodes),
        "parity_observations": copy.deepcopy(model.parity_observations),
        "checkpoint_history": copy.deepcopy(model.checkpoint_history),
        "adapter_source_sha256": sha(__file__),
        "runtime": {"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")},
        "collector_resume_scope": "completed episode boundaries only; same frozen market environment required",
        "formal_policy": "final actor plus fixed_encoder; use_checkpoint=False",
        "complete_replay": bool(include_replay), "replay": None}
    if include_replay:
        payload["replay"] = {"max_size": replay.max_size, "size": size, "ptr": replay.ptr,
            "batch_size": replay.batch_size, "normalize_actions": replay.normalize_actions,
            "prioritized": replay.prioritized, "max_priority": float(replay.max_priority),
            "arrays": {name: torch.from_numpy(np.array(getattr(replay, name)[:size], copy=True))
                for name in ("state", "action", "next_state", "reward", "not_done")},
            "priority": replay.priority[:size].detach().cpu().clone(),
            "last_sample_indices": torch.as_tensor(getattr(replay, "ind", []), dtype=torch.int64).cpu()}
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return {"path": str(path), "sha256": sha(path), "complete_replay": bool(include_replay),
            "parameter_digest": payload["parameter_digest"], "counters": payload["actual_counters"]}


def load_model(path, device="cpu", vendor_dir=None, restore_rng=False):
    import torch
    before = _rng_state("cpu")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("schema") != "eth-td7-complete-v1" or payload["upstream"]["commit"] != UPSTREAM_COMMIT:
            raise ValueError("Wrong TD7 full-checkpoint identity")
        vendor = Path(vendor_dir or payload["upstream"]["path"])
        if not vendor.exists():
            vendor = DEFAULT_VENDOR
        params, vendor = _config({**payload["params"], "vendor_dir": vendor})
        model = TD7StudyModel(params, vendor, payload["seed"], device, seed_rng=False)
        for name in NETWORKS:
            getattr(model.agent, name).load_state_dict(payload["networks"][name], strict=True)
        for name in OPTIMIZERS:
            getattr(model.agent, name).load_state_dict(payload["optimizers"][name])
        for name in SCALARS:
            setattr(model.agent, name, payload["scalars"][name])
        model.counts = copy.deepcopy(payload["actual_counts"])
        model.collector_state = copy.deepcopy(payload["collector_state"])
        model.training_episodes = copy.deepcopy(payload["training_episodes"])
        model.parity_observations = copy.deepcopy(payload["parity_observations"])
        model.checkpoint_history = copy.deepcopy(payload["checkpoint_history"])
        saved = payload["replay"]
        if saved is not None:
            replay = model.agent.replay_buffer
            replay.size, replay.ptr = saved["size"], saved["ptr"]
            for name, values in saved["arrays"].items():
                getattr(replay, name)[:replay.size] = values.cpu().numpy()
            replay.priority[:replay.size] = saved["priority"].to(replay.device)
            replay.max_priority = saved["max_priority"]
            replay.ind = saved["last_sample_indices"].numpy()
        if parameter_digest(model) != payload["parameter_digest"] or actual_counters(model) != payload["actual_counters"]:
            raise ValueError("TD7 checkpoint roundtrip changed weights or actual counters")
        if restore_rng:
            if not payload["complete_replay"]:
                raise ValueError("A weights-only checkpoint cannot restore training")
            torch.use_deterministic_algorithms(payload["runtime"]["deterministic_algorithms"])
            _restore_rng(payload["rng"], model.device)
        return model
    finally:
        if not restore_rng:
            _restore_rng(before, "cpu")


class TD7FP64Policy:
    def __init__(self, model, device="cpu"):
        import torch
        self.algorithm = "td7"
        self._raw_model = model
        before = parameter_digest(model)
        self.actor = copy.deepcopy(model.agent.actor).to(device=device, dtype=torch.float64).eval().requires_grad_(False)
        self.encoder = copy.deepcopy(model.agent.fixed_encoder).to(device=device, dtype=torch.float64).eval().requires_grad_(False)
        for original, promoted in ((model.agent.actor, self.actor), (model.agent.fixed_encoder, self.encoder)):
            for key, tensor in original.state_dict().items():
                if not torch.equal(tensor.cpu(), promoted.state_dict()[key].to(device="cpu", dtype=tensor.dtype)):
                    raise AssertionError("Lossy TD7 parameter promotion")
        self.device = str(device)
        if parameter_digest(model) != before:
            raise AssertionError("Inference copy changed original TD7 parameters")
        self.certificate = {"contract": "original FP32 observation->FP64 actor+fixed_encoder->FP32 action",
            "source_parameter_digest": before, "original_weights_unchanged": True,
            "promoted_roundtrip_exact": True, "use_checkpoint": False, "device": str(device)}

    def predict(self, observations, deterministic=True):
        import torch
        if not deterministic:
            raise ValueError("The evaluation policy is deterministic only")
        values, single = _observations(observations)
        with torch.no_grad():
            state = torch.as_tensor(values, device=self.device, dtype=torch.float64)
            answer = self.actor(state, self.encoder.zs(state)).clamp(-1, 1).cpu().numpy().astype(np.float32)
        return (answer[0] if single else answer), None

    def raw_actions(self, observations):
        import torch
        values, single = _observations(observations)
        with torch.no_grad():
            state = torch.as_tensor(values, device=self.device, dtype=torch.float64)
            answer = self.actor(state, self.encoder.zs(state)).clamp(-1, 1).cpu().numpy()
        return answer[0] if single else answer


def create_inference(model, device="cpu"):
    return TD7FP64Policy(model, device)
