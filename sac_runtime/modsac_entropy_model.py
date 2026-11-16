"""Isolated target-entropy -1 ablation of the immutable repaired ModSAC.

Only the native scalar target and its provenance change. The inherited
ElegantRL temperature objective is NOT converted to the SB3 sign convention.
Diagnostic hooks observe existing operations without drawing random numbers.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

from sac_runtime import modsac_usdt_experiment as base

ROOT = Path(__file__).resolve().parents[1]
FROZEN_MODEL_SHA = "0b8439e9cbfbd18330a13a769033b9bcf4e56416955aeb63ced861221c60f62a"
FROZEN_USDT_ADAPTER_SHA = "0d9c5fe9261291ae32045297d03361ecb65d16c05a400b7c55524e383c02eb14"
TARGET_ENTROPY = -1.
RECIPE_SCHEMA = "native-elegantrl-modsac-entropy-minus1-v1"
DEFAULT_PARAMETERS = deepcopy(base.PARAMETERS) | {"target_entropy": TARGET_ENTROPY}


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def recipe_digest(model_or_parameters):
    if hasattr(model_or_parameters, "agent"):
        values = deepcopy(model_or_parameters.parameters)
        actual = float(model_or_parameters.agent.target_entropy)
        if "target_entropy" in values and values["target_entropy"] != actual:
            raise ValueError("Declared target differs from the actual native agent")
        values["target_entropy"] = actual
    else:
        values = deepcopy(DEFAULT_PARAMETERS) | dict(model_or_parameters)
    if set(values) != set(DEFAULT_PARAMETERS):
        raise ValueError("Every shared parameter and the explicit target are required")
    return _canonical({"schema": RECIPE_SCHEMA, "parameters": values,
        "alpha_objective": "mean(alpha_log*(target_entropy-logprob).detach())"})


def _identity(env):
    return base._usdt_identity(env) | {"target_entropy": TARGET_ENTROPY, "algorithm_variant": RECIPE_SCHEMA}


def _number(value):
    return float(value.detach().item())


def _install_observers(model):
    """Observe native alpha sampling/backward/clip/Adam/clamp, in that order."""
    import torch
    agent = model.agent
    if hasattr(agent, "entropy_diagnostics"):
        raise ValueError("Entropy observers must be installed exactly once")
    agent.entropy_diagnostics = {"updates_observed": 0, "upper_clamp_touches": 0,
        "lower_clamp_touches": 0, "clamp_changes": 0, "logprob_probes": []}
    agent._entropy_final_probe_index = None
    agent._entropy_context = None
    action_logprob = agent.act.get_action_logprob
    optimizer_backward = agent.optimizer_backward
    update_objectives = agent.update_objectives

    def observed_action_logprob(state, *args, **kwargs):
        action, logprob = action_logprob(state, *args, **kwargs)
        context = agent._entropy_context
        if context is not None:
            context["calls"] += 1
            if context["calls"] == 1 and torch.is_grad_enabled():
                raise AssertionError("The native first call must be the no-grad next-state target")
            if context["calls"] == 2:
                if not torch.is_grad_enabled() or logprob.shape != (agent.batch_size,):
                    raise AssertionError("The native second call must be current-state policy logprob")
                context["current_logprob"] = logprob.detach()
        return action, logprob

    def gradient_hook(gradient):
        context = agent._entropy_context
        if context is not None:
            context["alpha_gradient_raw"] = _number(gradient)
        return None

    def adam_pre_hook(optimizer, args, kwargs):
        context = agent._entropy_context
        if context is not None:
            context["alpha_gradient_after_clip"] = _number(agent.alpha_log.grad)
            state = optimizer.state.get(agent.alpha_log, {})
            context["alpha_adam_step_before"] = int(state["step"].item()) if "step" in state else 0

    def adam_post_hook(optimizer, args, kwargs):
        context = agent._entropy_context
        if context is not None:
            context["alpha_log_after_optimizer"] = _number(agent.alpha_log)
            context["alpha_used_by_actor_before_clamp"] = _number(agent.alpha_log.exp())
            context["alpha_adam_step"] = int(optimizer.state[agent.alpha_log]["step"].item())

    def observed_backward(optimizer, objective):
        context = agent._entropy_context
        if optimizer is agent.alpha_optim:
            if context is None or context["calls"] != 2 or "current_logprob" not in context:
                raise AssertionError("The actual current-state sample must precede alpha loss")
            lp = context["current_logprob"]
            context.update(target_entropy_actual=float(agent.target_entropy),
                alpha_log_before=_number(agent.alpha_log), alpha_logprob_mean=_number(lp.mean()),
                alpha_logprob_abs_mean=_number(lp.abs().mean()),
                alpha_coefficient_mean=_number((agent.target_entropy - lp).mean()),
                alpha_objective=_number(objective))
        return optimizer_backward(optimizer, objective)

    def observed_update(buffer, update_t):
        index = agent.critic_steps
        context = {"calls": 0, "alpha_log_at_critic_start": _number(agent.alpha_log)}
        agent._entropy_context = context
        try:
            result = update_objectives(buffer, update_t)
            if context["calls"] != 2:
                raise AssertionError("The frozen native sample-call order changed")
            after = _number(agent.alpha_log)
            before_clamp = context["alpha_log_after_optimizer"]
            fields = {key: value for key, value in context.items() if key not in ("calls", "current_logprob")}
            fields.update(alpha_log_after_clamp=after, alpha_after_clamp=_number(agent.alpha_log.exp()),
                alpha_after_clamp_analytic_float64=math.exp(after),
                alpha_clamp_changed=before_clamp != after,
                alpha_upper_clamp_touched=before_clamp >= 2., alpha_lower_clamp_touched=before_clamp <= -16.,
                alpha_clamp_source="Unmodified pinned AgentModSAC.update_objectives: clamp(-16,2)")
            if not all(math.isfinite(value) for value in fields.values() if type(value) in (float, int)):
                raise FloatingPointError("Nonfinite native temperature diagnostic")
            agent.last_update_trace.update(fields)
            diagnostic = agent.entropy_diagnostics
            diagnostic["updates_observed"] += 1
            diagnostic["upper_clamp_touches"] += int(fields["alpha_upper_clamp_touched"])
            diagnostic["lower_clamp_touches"] += int(fields["alpha_lower_clamp_touched"])
            diagnostic["clamp_changes"] += int(fields["alpha_clamp_changed"])
            diagnostic["alpha_log_final"], diagnostic["alpha_final"] = after, fields["alpha_after_clamp"]
            if index in (0, agent._entropy_final_probe_index):
                diagnostic["logprob_probes"].append(dict(fields, global_critic_update_index=index,
                    current_logprobs_float32=context["current_logprob"].cpu().tolist()))
            return result
        finally:
            agent._entropy_context = None

    agent.act.get_action_logprob = observed_action_logprob
    agent.optimizer_backward = observed_backward
    agent.update_objectives = observed_update
    # These hooks return no replacement tensor/arguments and never change RNG.
    agent._entropy_hook_handles = [agent.alpha_log.register_hook(gradient_hook),
        agent.alpha_optim.register_step_pre_hook(adam_pre_hook), agent.alpha_optim.register_step_post_hook(adam_post_hook)]


def native_module():
    path = ROOT / "sac_runtime/modsac_model.py"
    if base.sha(path) != FROZEN_MODEL_SHA or base.sha(base.__file__) != FROZEN_USDT_ADAPTER_SHA:
        raise ValueError("Immutable learner or original USDT adapter changed")
    name = "_ethusdt_modsac_entropy_minus1_" + FROZEN_MODEL_SHA[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        original_construct = module._construct
        module._identity = _identity
        module.ALGORITHM_CONTRACT = deepcopy(module.ALGORITHM_CONTRACT) | {
            "target_entropy": TARGET_ENTROPY, "algorithm_variant": RECIPE_SCHEMA,
            "target_entropy_source": "User-fixed native scalar ablation0 to-1; the original alpha objective is unchanged",
            "alpha_objective": "mean(alpha_log*(target_entropy-logprob).detach())",
            "entropy_sign_caveat": "Native gradient=T-E[logpi]; SB3 gradient=-E[logpi]-T. Numeric-1 does not give equal semantic entropy targets.",
            "differences_from_sb3": "8 shared Q heads/GELU ActorFixSAC/clip3/intermittent actor updates retained. Both scalar targets are-1, but native and SB3 alpha-loss signs give different entropy semantics.",
            "only_learning_change_from_mod0": "agent.target_entropy0 to-1; all other native losses, tensors, RNG and update rules retained"}

        def construct(vendor, parameters, device, seed, identity):
            requested = deepcopy(parameters)
            target = requested.pop("target_entropy", TARGET_ENTROPY)
            if (target != TARGET_ENTROPY or identity.get("target_entropy") != TARGET_ENTROPY
                    or identity.get("algorithm_variant") != RECIPE_SCHEMA
                    or (deepcopy(base.PARAMETERS) | requested) != base.PARAMETERS):
                raise ValueError("Only the explicitly identified target-entropy-1 experiment is admitted")
            model = original_construct(vendor, requested, device, seed, identity)
            if model.agent.target_entropy != 0:
                raise AssertionError("The immutable constructor baseline changed")
            model.agent.target_entropy = TARGET_ENTROPY
            model.parameters["target_entropy"] = TARGET_ENTROPY
            _install_observers(model)
            return model

        module._construct = construct
    return sys.modules[name]


def create_model(env, seed, *, vendor, device="cpu", parameters=None, trace_path=None):
    values = deepcopy(DEFAULT_PARAMETERS) | (parameters or {})
    if values != DEFAULT_PARAMETERS:
        raise ValueError("The fixed entropy ablation recipe is required")
    model = native_module().create_model(env, seed, vendor=vendor, device=device, parameters=values, trace_path=trace_path)
    model.recipe_sha256 = recipe_digest(model)
    return model


def train_model(model, env, steps=32768, seed=None, progress_path=None):
    if (model.agent.target_entropy != TARGET_ENTROPY or recipe_digest(model) != model.recipe_sha256
            or model.identity.get("target_entropy") != TARGET_ENTROPY
            or model.identity.get("algorithm_variant") != RECIPE_SCHEMA):
        raise ValueError("Actual target/recipe changed before learning")
    model.agent._entropy_final_probe_index = steps - model.parameters["learning_starts"] - 1
    record = native_module().train_model(model, env, steps, seed, progress_path)
    record.update(target_entropy_actual=float(model.agent.target_entropy), recipe_sha256=recipe_digest(model),
        network_sha256=parameter_digest(model), entropy_diagnostics=deepcopy(model.agent.entropy_diagnostics))
    return record


def parameter_digest(model):
    return native_module().parameter_digest(model)


network_digest = parameter_digest


def actual_counters(model):
    return native_module().actual_counters(model)


def verify_vendor(vendor):
    return native_module().verify_vendor(vendor)


def save_model(model, path, *, include_replay=True):
    import torch
    if (model.agent.target_entropy != TARGET_ENTROPY or recipe_digest(model) != model.recipe_sha256
            or model.identity.get("target_entropy") != TARGET_ENTROPY
            or model.identity.get("algorithm_variant") != RECIPE_SCHEMA):
        raise ValueError("Cannot save a mislabeled temperature policy")
    path = Path(path)
    if path.exists():
        raise FileExistsError("Preserve immutable checkpoints")
    temporary = path.with_name(path.name + f".native-stage-{os.getpid()}-{time.time_ns()}")
    native_module().save_model(model, temporary, include_replay=include_replay)
    payload = torch.load(temporary, map_location="cpu", weights_only=True)
    payload["entropy_extension"] = {"schema": RECIPE_SCHEMA, "target_entropy_actual": TARGET_ENTROPY,
        "recipe_sha256": recipe_digest(model), "network_sha256": parameter_digest(model),
        "diagnostics": deepcopy(model.agent.entropy_diagnostics)}
    with path.open("xb") as stream:
        torch.save(payload, stream)
    temporary.unlink()
    return {"model_sha256": base.sha(path), "parameter_sha256": parameter_digest(model),
        "network_sha256": parameter_digest(model), "recipe_sha256": recipe_digest(model),
        "target_entropy_actual": TARGET_ENTROPY, "counters": actual_counters(model),
        "exact_resume_available": bool(include_replay)}


def load_model(path, *, vendor, device="cpu", restore_rng=False):
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=True)
    extension = payload.get("entropy_extension", {})
    if (extension.get("schema") != RECIPE_SCHEMA or extension.get("target_entropy_actual") != TARGET_ENTROPY
            or payload["parameters"].get("target_entropy") != TARGET_ENTROPY
            or payload["identity"].get("target_entropy") != TARGET_ENTROPY
            or payload["identity"].get("algorithm_variant") != RECIPE_SCHEMA
            or extension.get("recipe_sha256") != recipe_digest(payload["parameters"])):
        raise ValueError("Checkpoint lacks the actual target-1 recipe identity")
    model = native_module().load_model(path, vendor=vendor, device=device, restore_rng=restore_rng)
    model.recipe_sha256 = extension["recipe_sha256"]
    model.agent.entropy_diagnostics = deepcopy(extension["diagnostics"])
    if (model.agent.target_entropy != TARGET_ENTROPY or recipe_digest(model) != model.recipe_sha256
            or parameter_digest(model) != extension["network_sha256"]):
        raise AssertionError("Reloaded entropy parameter/recipe or source tensors changed")
    return model


ALGORITHM_CONTRACT = deepcopy(native_module().ALGORITHM_CONTRACT)
