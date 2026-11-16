"""Isolated, pinned ElegantRL ModSAC with one explicit EMA repair.

The upstream critic/actor/temperature objectives are inherited unchanged. The
only algorithm repair updates critic_value after a successful critic step and
before upstream's reliable-lambda gate. Optimizer instrumentation preserves the
upstream zero_grad/backward/clip/step sequence and rejects nonfinite gradients.
No exchange, portfolio, data download, or experiment selection lives here.
"""
from __future__ import annotations

import copy
import gzip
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

UPSTREAM_COMMIT = "24228304867bdc80165de435a598ef90b1893598"
GATE_WINDOW = 512
PINNED_FILES = {
    "elegantrl/agents/AgentSAC.py": "a078b80abbf647a5bcf4f4687f9618af9511077f4987d6ead59594f6e0b52114",
    "elegantrl/agents/AgentBase.py": "cac4245ee3fd1c741644fb8e974489dbd92af5315cef8e29628f435675847651",
    "elegantrl/train/config.py": "47adb84938446ccb953f893abf24aba4626786ffc6ba28d76031a007897d44bf",
    "elegantrl/train/replay_buffer.py": "de110a646810b8cf8ac9136298810b5e87c6e73adf9aaeb14ee38e29535a44bd",
    "LICENSE": "0c6b3fda3363677b473fafb4a65e319cfaabdc617d43c865962d413cda663173",
}
DEFAULT_PARAMETERS = dict(learning_rate=.0003, gamma=.995, net_dims=[128, 128], batch_size=128,
    buffer_size=100000, learning_starts=512, tau=.005, critic_tau=.995)
ALGORITHM_CONTRACT = {
    "algorithm": "ElegantRL AgentModSAC with critic_value EMA repair",
    "upstream_commit": UPSTREAM_COMMIT,
    "repair": "After successful critic optimizer step: value=tau*previous+(1-tau)*actual_critic_objective; upstream then computes lambda and actor gate.",
    "gate_window_critic_updates": GATE_WINDOW,
    "update_t": "zero-based global critic update index modulo512; upstream resets actor-window count at update_t0",
    "loss_basis": "Actual nonnegative MSE critic objective; PER and cumulative-return auxiliary objective disabled",
    "critic_heads": 8, "shared_critic_encoder": True, "actor": "upstream ActorFixSAC",
    "replay_scalar_sample_shape": "reward/undone/unmask are batch vectors[N], matching pinned upstream ReplayBuffer.sample; stored real next observations retained",
    "target_entropy": 0., "target_entropy_source": "upstream -log(action_dim), action_dim1",
    "differences_from_sb3": "8 shared-encoder Q heads vs twin Q; ActorFixSAC; target entropy0 vs SB3 default-1; gradient clipping3; intermittent actor updates",
    "private_requests": 0, "real_orders": 0,
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ema_step(previous, loss, tau):
    previous, loss, tau = float(previous), float(loss), float(tau)
    if not all(math.isfinite(x) for x in (previous, loss, tau)) or min(previous, loss) < 0 or not 0 < tau < 1:
        raise ValueError("Finite nonnegative critic objective and EMA state; old-weight tau in(0,1) required")
    return tau * previous + (1 - tau) * loss


def actor_gate(value, actor_count, update_t):
    if type(actor_count) is not int or actor_count < 0 or type(update_t) is not int or not 0 <= update_t < GATE_WINDOW:
        raise ValueError("Declared512-critic gate-window counters required")
    lam = math.exp(-float(value) ** 2)
    threshold = 1 / (2 - lam)
    return actor_count / (update_t + 1) < threshold, lam, threshold


def verify_vendor(vendor):
    vendor = Path(vendor).resolve()
    actual = {name: sha(vendor / name) for name in PINNED_FILES}
    if actual != PINNED_FILES:
        raise ValueError("Pinned ElegantRL source or license differs")
    return {"directory": str(vendor), "commit": UPSTREAM_COMMIT, "files_sha256": actual,
        "loader": "Private package aliases load AgentSAC/Base/config/replay only; optional upstream runner and evaluator are not imported."}


def _load_upstream(vendor):
    vendor = Path(vendor).resolve()
    verify_vendor(vendor)
    prefix = "_fdusd_modsac_" + UPSTREAM_COMMIT[:12] + "_" + hashlib.sha256(str(vendor).encode()).hexdigest()[:8]
    name = prefix + ".agents.AgentSAC"
    if name in sys.modules:
        return sys.modules[name], sys.modules[prefix + ".train.config"]
    for suffix, relative in (("", "elegantrl"), (".agents", "elegantrl/agents"), (".train", "elegantrl/train")):
        module = types.ModuleType(prefix + suffix)
        module.__path__ = [str(vendor / relative)]
        sys.modules[prefix + suffix] = module
    def load(suffix, relative):
        spec = importlib.util.spec_from_file_location(prefix + suffix, vendor / relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    config = load(".train.config", "elegantrl/train/config.py")
    replay = load(".train.replay_buffer", "elegantrl/train/replay_buffer.py")
    sys.modules[prefix + ".train"].Config = config.Config
    sys.modules[prefix + ".train"].ReplayBuffer = replay.ReplayBuffer
    load(".agents.AgentBase", "elegantrl/agents/AgentBase.py")
    return load(".agents.AgentSAC", "elegantrl/agents/AgentSAC.py"), config


def _optimizer_steps(optimizer):
    return sorted({int(v["step"].item()) for v in optimizer.state.values() if "step" in v})


def _repaired_class(upstream):
    import torch
    class EMARepairedModSAC(upstream.AgentModSAC):
        """Inherit actual pinned ModSAC losses; repair EMA in its optimizer hook."""
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.critic_steps = self.actor_steps = self.entropy_steps = 0
            self.gradient_nonzero_steps = {"critic": 0, "actor": 0, "entropy": 0}
            self._context = None
            self.last_update_trace = None

        def optimizer_backward(self, optimizer, objective):
            tag = ("critic" if optimizer is self.cri_optimizer else "actor" if optimizer is self.act_optimizer
                else "entropy" if optimizer is self.alpha_optim else None)
            if tag is None or self._context is None:
                raise ValueError("Observed upstream optimizer context required")
            loss = float(objective.detach().item())
            if not math.isfinite(loss) or tag == "critic" and loss < 0:
                raise FloatingPointError("Nonfinite optimizer objective or negative critic objective")
            # Exact upstream Base sequence; capture its already-computed norm.
            optimizer.zero_grad()
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], max_norm=self.clip_grad_norm)
            norm_value = float(norm.detach().item())
            if not math.isfinite(norm_value):
                raise FloatingPointError("Nonfinite gradients; no optimizer step admitted")
            optimizer.step()
            self._context[tag + "_grad_norm"] = norm_value
            self._context[tag + "_grad_finite"] = True
            self.gradient_nonzero_steps[tag] += int(norm_value > 0)
            if tag == "critic":
                before = self.critic_value
                self.critic_value = ema_step(before, loss, self.critic_tau)
                self._context.update(critic_loss=loss, ema_before=before, ema_after=self.critic_value)
                self.critic_steps += 1
            elif tag == "actor":
                self.actor_steps += 1
            else:
                self.entropy_steps += 1

        def update_objectives(self, buffer, update_t):
            if type(update_t) is not int or update_t != self.critic_steps % GATE_WINDOW:
                raise ValueError("update_t must match actual critic index modulo frozen512 window")
            index = self.critic_steps
            before = 0 if update_t == 0 else self.update_a
            old_a, old_alpha = self.actor_steps, self.entropy_steps
            row = {"global_critic_update_index": index, "window_index": index // GATE_WINDOW, "update_t": update_t,
                "actor_count_window_before": before, "tau": float(self.critic_tau),
                "declared_loss_basis": ALGORITHM_CONTRACT["loss_basis"], "actor_grad_norm": None,
                "actor_grad_finite": None}
            self._context = row
            try:
                result = super().update_objectives(buffer, update_t)
            finally:
                self._context = None
            expected, lam, threshold = actor_gate(self.critic_value, before, update_t)
            actual = self.actor_steps - old_a
            if self.critic_steps != index + 1 or self.entropy_steps != old_alpha + 1 or actual != int(expected):
                raise AssertionError("Actual optimizer steps disagree with inherited adaptive gate")
            if self.update_a != before + actual:
                raise AssertionError("Upstream actor-window count disagrees with actual updates")
            row.update(reliable_lambda=lam, actor_ratio_before=before / (update_t + 1), threshold_ratio=threshold,
                actor_updated=bool(actual), actor_count_window_after=self.update_a,
                critic_optimizer_steps_total=self.critic_steps, actor_optimizer_steps_total=self.actor_steps,
                alpha_optimizer_steps_total=self.entropy_steps)
            self.last_update_trace = row
            return result
    return EMARepairedModSAC


class ExactReplay:
    """Uniform replay: explicit real next state; truncation preserves bootstrap."""
    def __init__(self, capacity, state_dim=13, action_dim=1, device="cpu"):
        import torch
        self.capacity, self.state_dim, self.action_dim = int(capacity), int(state_dim), int(action_dim)
        self.device = torch.device(device)
        self.arrays = [torch.empty((self.capacity, width), dtype=torch.float32, device=self.device)
            for width in (state_dim, action_dim, 1, 1, 1, state_dim)]
        self.cur_size = self.p = self.writes = self.samples_drawn = self.timeouts = self.terminals = 0
        self.transition_sha256 = bytes(32).hex()

    def add(self, state, action, reward, terminated, truncated, next_state):
        import torch
        values = (state, action, [reward], [float(not terminated)], [1.], next_state)
        raw = []
        for dest, value in zip(self.arrays, values):
            arr = np.asarray(value, dtype="<f4")
            if arr.shape != tuple(dest.shape[1:]) or not np.isfinite(arr).all():
                raise ValueError("Finite aligned actual replay transition required")
            dest[self.p] = torch.as_tensor(arr, device=self.device)
            raw.append(arr.tobytes())
        self.transition_sha256 = hashlib.sha256(bytes.fromhex(self.transition_sha256) + b"".join(raw)).hexdigest()
        self.p = (self.p + 1) % self.capacity
        self.cur_size = min(self.capacity, self.cur_size + 1)
        self.writes += 1
        self.timeouts += int(truncated and not terminated)
        self.terminals += int(terminated)

    def sample(self, batch_size):
        import torch
        if self.cur_size < batch_size:
            raise ValueError("Replay warmup incomplete")
        ids = torch.randint(self.cur_size, (batch_size,), device=self.device)
        self.samples_drawn += batch_size
        # Native AgentSAC labels are vectors[N]. Nx1 here would broadcast its
        # target into NxN, changing the objective and breaking Q-head alignment.
        return tuple(array[ids, 0] if i in (2, 3, 4) else array[ids] for i, array in enumerate(self.arrays))

    def state_dict(self):
        return {"capacity": self.capacity, "state_dim": self.state_dim, "action_dim": self.action_dim,
            "cur_size": self.cur_size, "p": self.p, "writes": self.writes, "samples_drawn": self.samples_drawn,
            "timeouts": self.timeouts, "terminals": self.terminals, "transition_sha256": self.transition_sha256,
            "arrays": [array[:self.cur_size].detach().cpu().clone() for array in self.arrays]}

    def load_state_dict(self, state):
        if (state["capacity"], state["state_dim"], state["action_dim"]) != (self.capacity, self.state_dim, self.action_dim):
            raise ValueError("Checkpoint replay shape/capacity changed")
        for name in ("cur_size", "p", "writes", "samples_drawn", "timeouts", "terminals", "transition_sha256"):
            setattr(self, name, state[name])
        for dest, source in zip(self.arrays, state["arrays"]):
            dest[:self.cur_size].copy_(source.to(self.device))


def _identity(env):
    if (getattr(env, "symbol", None) != "ETHFDUSD" or env.observation_space.shape != (13,) or
            env.action_space.shape != (1,) or float(env.capital) != 200 or getattr(env, "protective_stop", True)):
        raise ValueError("Independent ETHFDUSD200,13obs/1action,no10% protection environment required")
    return {"symbol": "ETHFDUSD", "capital_quote": 200, "observation_shape": [13], "action_shape": [1],
        "protective_stop": False, "training_start": str(env.start), "training_end": str(env.end),
        "costs": dict(env.costs)}


class ModSACModel:
    def predict(self, obs, deterministic=True):
        import torch
        if deterministic is not True:
            raise ValueError("Evaluation uses deterministic upstream actor only")
        values = np.asarray(obs, dtype=np.float32)
        single = values.shape == (13,)
        if single:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != 13 or not np.isfinite(values).all():
            raise ValueError("Finite 13-input inference observations required")
        with torch.no_grad():
            result = self.agent.act(torch.as_tensor(values, device=self.agent.device)).cpu().numpy()
        if not np.isfinite(result).all() or (np.abs(result) > 1).any():
            raise FloatingPointError("Invalid deterministic actor output")
        return (result[0] if single else result), None


def _seed(seed, device):
    import torch
    if type(seed) is not int or seed < 0:
        raise ValueError("Predeclared nonnegative integer seed required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or str(device) not in ("cuda", "cuda:0"):
            raise ValueError("Exactly one UUID-isolated GPU per worker required")
        torch.cuda.manual_seed_all(seed)


def _construct(vendor, parameters, device, seed, identity):
    import torch
    parameters = copy.deepcopy(parameters)
    if set(parameters) - set(DEFAULT_PARAMETERS):
        raise ValueError("Unknown ModSAC parameter; no silently enabled auxiliary algorithm")
    parameters = copy.deepcopy(DEFAULT_PARAMETERS) | parameters
    ema_step(1., 1., parameters["critic_tau"])
    _seed(seed, device)
    upstream, config = _load_upstream(vendor)
    cls = _repaired_class(upstream)
    args = config.Config(agent_class=upstream.AgentModSAC)
    for key in ("learning_rate", "gamma", "batch_size", "buffer_size", "critic_tau"):
        setattr(args, key, parameters[key])
    args.soft_update_tau = parameters["tau"]
    args.if_discrete, args.if_off_policy, args.if_use_per = False, True, False
    args.num_envs, args.max_step, args.repeat_times = 1, 32, 1.
    args.reward_scale, args.state_value_tau, args.lambda_fit_cum_r = 1., 0., 0.
    args.num_ensembles = 8
    args.target_entropy = -np.log(1)
    args.clip_grad_norm = 3.
    model = ModSACModel()
    model.vendor = str(Path(vendor).resolve())
    model.parameters, model.seed, model.identity = parameters, seed, identity
    model.agent = cls(net_dims=parameters["net_dims"], state_dim=13, action_dim=1,
        gpu_id=0 if str(device).startswith("cuda") else -1, args=args)
    if model.agent.target_entropy != 0 or model.agent.num_ensembles != 8 or model.agent.if_use_per or model.agent.lambda_fit_cum_r:
        raise AssertionError("Pinned ModSAC baseline semantics changed")
    model.replay = ExactReplay(parameters["buffer_size"], device=model.agent.device)
    model.num_timesteps = model.truncations = model.terminals = 0
    model.collector_state = None
    model.training_episode_history = []
    model.trace_path = None
    return model


def create_model(env, seed, *, vendor, device="cpu", parameters=None, trace_path=None):
    model = _construct(vendor, parameters or {}, device, seed, _identity(env))
    model.trace_path = str(trace_path) if trace_path is not None else None
    return model


def make_agent(vendor, parameters=None, state_dim=13, action_dim=1, device="cpu", trace_path=None):
    if (state_dim, action_dim) != (13, 1):
        raise ValueError("This isolated research adapter is13obs/1action only")
    model = _construct(vendor, parameters or {}, device, 0, {})
    model.trace_path = str(trace_path) if trace_path else None
    return model.agent


def parameter_digest(model):
    digest = hashlib.sha256()
    for name in ("act", "cri", "act_target", "cri_target"):
        for key, tensor in sorted(getattr(model.agent, name).state_dict().items()):
            array = tensor.detach().cpu().numpy()
            digest.update((name + ":" + key + str(array.shape) + str(array.dtype)).encode())
            digest.update(array.tobytes())
    digest.update(model.agent.alpha_log.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def actual_counters(model):
    agent = model.agent
    return {"env_steps": model.num_timesteps, "environment_steps": model.num_timesteps, "critic_updates": agent.critic_steps, "actor_updates": agent.actor_steps,
        "entropy_updates": agent.entropy_steps, "actor_skips": agent.critic_steps - agent.actor_steps,
        "replay_size": model.replay.cur_size, "replay_writes": model.replay.writes, "replay_samples": model.replay.samples_drawn,
        "truncations": model.truncations, "terminals": model.terminals, "critic_value": agent.critic_value,
        "actor_window_count": agent.update_a, "gradient_nonzero_steps": dict(agent.gradient_nonzero_steps),
        "critic_adam_steps": _optimizer_steps(agent.cri_optimizer), "actor_adam_steps": _optimizer_steps(agent.act_optimizer),
        "entropy_adam_steps": _optimizer_steps(agent.alpha_optim)}


_STATIC_ENV = {"_frames", "_arrays", "_index", "_hour_lookup", "_features", "_feature_valid", "_market_valid", "_eligible_starts", "training_window_metadata"}


def _snapshot_env(env):
    import cloudpickle
    return cloudpickle.dumps({key: value for key, value in env.__dict__.items() if key not in _STATIC_ENV})


def train_model(model, env, steps=32768, seed=None, progress_path=None):
    """One real next-state transition and <=one critic update per environment day."""
    import cloudpickle
    import torch
    if _identity(env) != model.identity or not env.training or seed not in (None, model.seed):
        raise ValueError("Training environment/seed changed")
    if type(steps) is not int or steps <= model.num_timesteps or model.parameters["learning_starts"] < model.parameters["batch_size"]:
        raise ValueError("Positive remaining total budget and sufficient declared warmup required")
    initial_step = model.num_timesteps
    started = time.perf_counter()
    if initial_step and model.collector_state is None:
        raise ValueError("Inference-only checkpoint cannot resume training without replay/collector state")
    if hasattr(model, "resume_rng"):
        _restore_rng(model.resume_rng, model.agent.device)
        del model.resume_rng
    if model.collector_state is None:
        obs, _ = env.reset(seed=model.seed)
        env.action_space.seed(model.seed)
        needs_reset = False
    else:
        env.__dict__.update(cloudpickle.loads(model.collector_state["environment_blob"]))
        obs = np.asarray(model.collector_state["observation"], dtype=np.float32)
        needs_reset = model.collector_state["needs_reset"]
    stream = None
    if model.trace_path is not None:
        path = Path(model.trace_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and initial_step == 0:
            raise FileExistsError("Preserve existing optimizer trace")
        stream = gzip.open(path, "at", encoding="utf-8") if path.suffix == ".gz" else path.open("a", encoding="utf-8")
    try:
        while model.num_timesteps < steps:
            if needs_reset:
                obs, _ = env.reset()
                needs_reset = False
            if model.num_timesteps < model.parameters["learning_starts"]:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = model.agent.act.get_action(torch.as_tensor(obs, device=model.agent.device).unsqueeze(0))[0].cpu().numpy()
            next_obs, reward, terminated, truncated, _ = env.step(action)
            model.replay.add(obs, action, float(reward), bool(terminated), bool(truncated), next_obs)
            model.num_timesteps += 1
            model.truncations += int(truncated and not terminated)
            model.terminals += int(terminated)
            obs = np.asarray(next_obs, dtype=np.float32)
            needs_reset = bool(terminated or truncated)
            if model.num_timesteps > model.parameters["learning_starts"]:
                model.agent.update_objectives(model.replay, model.agent.critic_steps % GATE_WINDOW)
                row = dict(model.agent.last_update_trace, env_step=model.num_timesteps)
                if stream is not None:
                    stream.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
                    if model.agent.critic_steps % GATE_WINDOW == 0:
                        stream.flush()
            if progress_path is not None and (model.num_timesteps % 1024 == 0 or model.num_timesteps == steps):
                Path(progress_path).write_text(json.dumps({"steps": model.num_timesteps, "budget": steps,
                    "elapsed_seconds": time.perf_counter() - started, "counters": actual_counters(model)}, allow_nan=False), encoding="utf-8")
    finally:
        if stream is not None:
            stream.close()
        model.collector_state = {"observation": obs.tolist(), "needs_reset": needs_reset, "environment_blob": _snapshot_env(env)}
        model.training_episode_history = copy.deepcopy(env.training_episode_history)
    counters = actual_counters(model)
    if counters["critic_updates"] != steps - model.parameters["learning_starts"] or counters["entropy_updates"] != counters["critic_updates"]:
        raise AssertionError("Actual critic/entropy training budget differs")
    if counters["critic_adam_steps"] != [counters["critic_updates"]] or counters["actor_adam_steps"] != [counters["actor_updates"]] or counters["entropy_adam_steps"] != [counters["entropy_updates"]]:
        raise AssertionError("Adam state counters differ from observed actual steps")
    indexes = np.linspace(0, model.replay.cur_size - 1, min(65, model.replay.cur_size), dtype=int)
    probes = model.replay.arrays[0][indexes].detach().cpu().numpy().copy()
    return {"counters": counters, "training_episodes": model.training_episode_history, "parity_observations": probes.tolist(),
        "elapsed_seconds": time.perf_counter() - started, "steps_added": steps - initial_step,
        "parameter_sha256": parameter_digest(model), "replay_transition_sha256": model.replay.transition_sha256,
        "algorithm_contract": ALGORITHM_CONTRACT, "parameters": copy.deepcopy(model.parameters),
        "trace_path": model.trace_path, "trace_sha256": sha(model.trace_path) if model.trace_path else None}


def _rng_state():
    import torch
    n = np.random.get_state()
    return {"python": random.getstate(), "numpy": (n[0], n[1].tolist(), n[2], n[3], n[4]),
        "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def _restore_rng(state, device):
    import torch
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch_cpu"])
    # A CPU construction also calls torch.manual_seed, which can seed an
    # already initialized CUDA context. Preserve those streams during parity
    # loads even when the newly loaded model itself is on CPU.
    if state["torch_cuda"] and torch.cuda.is_initialized():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_model(model, path, *, include_replay=True):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError("Preserve existing model checkpoint")
    agent = model.agent
    payload = {"schema": "pinned-modsac-ema-repair-v1", "upstream": verify_vendor(model.vendor), "contract": ALGORITHM_CONTRACT,
        "parameters": model.parameters, "seed": model.seed, "identity": model.identity,
        "experiment_identity": copy.deepcopy(getattr(model, "experiment_identity", None)),
        "modules": {name: getattr(agent, name).state_dict() for name in ("act", "cri", "act_target", "cri_target")},
        "optimizers": {name: getattr(agent, name).state_dict() for name in ("act_optimizer", "cri_optimizer", "alpha_optim")},
        "alpha_log": agent.alpha_log.detach().cpu(), "counters": actual_counters(model), "rng": _rng_state(),
        "replay": model.replay.state_dict() if include_replay else None, "collector_state": model.collector_state if include_replay else None,
        "training_episodes": model.training_episode_history, "parameter_sha256": parameter_digest(model),
        "gradient_nonzero_steps": agent.gradient_nonzero_steps, "last_update_trace": agent.last_update_trace,
        "exact_resume_available": bool(include_replay)}
    with path.open("xb") as stream:
        torch.save(payload, stream)
    return {"model_sha256": sha(path), "parameter_sha256": payload["parameter_sha256"], "counters": payload["counters"],
        "exact_resume_available": payload["exact_resume_available"]}


def load_model(path, *, vendor, device="cpu", restore_rng=False):
    import torch
    # Only our own reviewed research payload; model modules are plain state dicts.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["schema"] != "pinned-modsac-ema-repair-v1" or payload["contract"] != ALGORITHM_CONTRACT or payload["upstream"]["files_sha256"] != verify_vendor(vendor)["files_sha256"]:
        raise ValueError("Checkpoint algorithm/source contract differs")
    previous_rng = _rng_state()
    model = _construct(vendor, payload["parameters"], device, payload["seed"], payload["identity"])
    model.experiment_identity = payload.get("experiment_identity")
    for name, state in payload["modules"].items():
        getattr(model.agent, name).load_state_dict(state, strict=True)
    for name, state in payload["optimizers"].items():
        getattr(model.agent, name).load_state_dict(state)
    with torch.no_grad():
        model.agent.alpha_log.copy_(payload["alpha_log"].to(model.agent.device))
    c = payload["counters"]
    model.num_timesteps, model.truncations, model.terminals = c["env_steps"], c["truncations"], c["terminals"]
    model.agent.critic_steps, model.agent.actor_steps, model.agent.entropy_steps = c["critic_updates"], c["actor_updates"], c["entropy_updates"]
    model.agent.critic_value, model.agent.update_a = c["critic_value"], c["actor_window_count"]
    model.agent.gradient_nonzero_steps = payload["gradient_nonzero_steps"]
    model.agent.last_update_trace = payload["last_update_trace"]
    if payload["replay"] is not None:
        model.replay.load_state_dict(payload["replay"])
    model.collector_state = payload["collector_state"]
    model.training_episode_history = payload["training_episodes"]
    model.resume_rng = payload["rng"]
    model.trace_path = None
    if parameter_digest(model) != payload["parameter_sha256"]:
        raise AssertionError("Reloaded native network parameters differ")
    _restore_rng(payload["rng"] if restore_rng else previous_rng, device)
    model.agent.act.eval()
    model.agent.cri.eval()
    return model
