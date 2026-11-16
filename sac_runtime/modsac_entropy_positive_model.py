"""Isolated native ModSAC positive-target experiments; immutable old learners.

Each supported target has its own module namespace, actual agent scalar,
checkpoint identity and recipe. The native alpha objective is unchanged.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

from sac_runtime import modsac_usdt_experiment as base
from sac_runtime.modsac_entropy_model import _install_observers

ROOT = Path(__file__).resolve().parents[1]
FROZEN_MODEL_SHA = "0b8439e9cbfbd18330a13a769033b9bcf4e56416955aeb63ced861221c60f62a"
FROZEN_USDT_ADAPTER_SHA = "0d9c5fe9261291ae32045297d03361ecb65d16c05a400b7c55524e383c02eb14"
TARGETS = (.25, .5, 1.)
RECIPE_SCHEMA = "native-elegantrl-modsac-positive-entropy-v1"


def checked_target(value):
    if type(value) not in (float, int) or value not in TARGETS:
        raise ValueError("Only predeclared native targets +.25,+.5,+1 are admitted")
    return float(value)


def recipe_digest(model_or_parameters):
    if hasattr(model_or_parameters, "agent"):
        values = deepcopy(model_or_parameters.parameters)
        actual = checked_target(model_or_parameters.agent.target_entropy)
        if values.get("target_entropy") != actual:
            raise ValueError("Declared target differs from the actual native agent")
    else:
        values = deepcopy(model_or_parameters)
        checked_target(values.get("target_entropy"))
    target = values.pop("target_entropy")
    if values != base.PARAMETERS:
        raise ValueError("All shared learning parameters must remain unchanged")
    return hashlib.sha256(json.dumps({"schema": RECIPE_SCHEMA,
        "parameters": values | {"target_entropy": target},
        "alpha_objective": "mean(alpha_log*(target_entropy-logprob).detach())"},
        sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def native_module(target_entropy):
    target = checked_target(target_entropy)
    path = ROOT / "sac_runtime/modsac_model.py"
    if base.sha(path) != FROZEN_MODEL_SHA or base.sha(base.__file__) != FROZEN_USDT_ADAPTER_SHA:
        raise ValueError("Immutable learner or original USDT adapter changed")
    name = "_ethusdt_modsac_positive_" + str(target).replace('.', 'p') + '_' + FROZEN_MODEL_SHA[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        original_construct = module._construct
        module._identity = lambda env: base._usdt_identity(env) | {
            "target_entropy": target, "algorithm_variant": RECIPE_SCHEMA}
        module.ALGORITHM_CONTRACT = deepcopy(module.ALGORITHM_CONTRACT) | {
            "target_entropy": target, "algorithm_variant": RECIPE_SCHEMA,
            "target_entropy_source": "Predeclared native scalar +.25/+.5/+1; native objective unchanged",
            "alpha_objective": "mean(alpha_log*(target_entropy-logprob).detach())",
            "entropy_sign_caveat": "Native target T implies H=-T; +1 aligns only the entropy constraint with SB3 -1",
            "only_learning_change_from_mod0": "Native target scalar; losses, RNG, update gate, clamps and shared parameters unchanged"}

        def construct(vendor, parameters, device, seed, identity):
            requested = deepcopy(parameters)
            if (requested.pop("target_entropy", None) != target or identity.get("target_entropy") != target
                    or identity.get("algorithm_variant") != RECIPE_SCHEMA or requested != base.PARAMETERS):
                raise ValueError("Target-specific identity and unchanged common recipe required")
            model = original_construct(vendor, requested, device, seed, identity)
            if model.agent.target_entropy != 0:
                raise AssertionError("The immutable constructor baseline changed")
            model.agent.target_entropy = target
            model.parameters["target_entropy"] = target
            _install_observers(model)
            return model

        module._construct = construct
    return sys.modules[name]


def _module_for(model):
    target = checked_target(model.agent.target_entropy)
    if (model.identity.get("target_entropy") != target or model.identity.get("algorithm_variant") != RECIPE_SCHEMA
            or recipe_digest(model) != model.recipe_sha256):
        raise ValueError("Actual target, identity or frozen recipe changed")
    return native_module(target)


def create_model(env, seed, *, vendor, target_entropy, device="cpu", parameters=None, trace_path=None):
    target = checked_target(target_entropy)
    values = deepcopy(base.PARAMETERS) | {"target_entropy": target} | (parameters or {})
    if values != (deepcopy(base.PARAMETERS) | {"target_entropy": target}):
        raise ValueError("Only the selected target scalar may differ")
    model = native_module(target).create_model(env, seed, vendor=vendor, device=device, parameters=values, trace_path=trace_path)
    model.recipe_sha256 = recipe_digest(model)
    return model


def train_model(model, env, steps=32768, seed=None, progress_path=None):
    module = _module_for(model)
    model.agent._entropy_final_probe_index = steps - model.parameters["learning_starts"] - 1
    record = module.train_model(model, env, steps, seed, progress_path)
    record.update(target_entropy_actual=float(model.agent.target_entropy), recipe_sha256=recipe_digest(model),
        network_sha256=module.parameter_digest(model), entropy_diagnostics=deepcopy(model.agent.entropy_diagnostics))
    return record


def parameter_digest(model):
    return native_module(checked_target(model.agent.target_entropy)).parameter_digest(model)


network_digest = parameter_digest


def actual_counters(model):
    return native_module(checked_target(model.agent.target_entropy)).actual_counters(model)


def verify_vendor(vendor):
    return native_module(TARGETS[0]).verify_vendor(vendor)


def save_model(model, path, *, include_replay=True):
    import torch
    module = _module_for(model)
    path = Path(path)
    if path.exists():
        raise FileExistsError("Preserve immutable checkpoints")
    temporary = path.with_name(path.name + f".native-stage-{os.getpid()}-{time.time_ns()}")
    module.save_model(model, temporary, include_replay=include_replay)
    payload = torch.load(temporary, map_location="cpu", weights_only=True)
    payload["entropy_extension"] = {"schema": RECIPE_SCHEMA, "target_entropy_actual": model.agent.target_entropy,
        "recipe_sha256": recipe_digest(model), "network_sha256": parameter_digest(model),
        "diagnostics": deepcopy(model.agent.entropy_diagnostics)}
    with path.open("xb") as stream:
        torch.save(payload, stream)
    temporary.unlink()
    return {"model_sha256": base.sha(path), "network_sha256": parameter_digest(model),
        "recipe_sha256": recipe_digest(model), "target_entropy_actual": model.agent.target_entropy,
        "counters": actual_counters(model), "exact_resume_available": bool(include_replay)}


def load_model(path, *, vendor, device="cpu", restore_rng=False):
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=True)
    extension = payload.get("entropy_extension", {})
    target = checked_target(extension.get("target_entropy_actual"))
    if (extension.get("schema") != RECIPE_SCHEMA or payload["parameters"].get("target_entropy") != target
            or payload["identity"].get("target_entropy") != target
            or payload["identity"].get("algorithm_variant") != RECIPE_SCHEMA
            or extension.get("recipe_sha256") != recipe_digest(payload["parameters"])):
        raise ValueError("Checkpoint lacks its target-specific recipe identity")
    model = native_module(target).load_model(path, vendor=vendor, device=device, restore_rng=restore_rng)
    model.recipe_sha256 = extension["recipe_sha256"]
    model.agent.entropy_diagnostics = deepcopy(extension["diagnostics"])
    if parameter_digest(model) != extension["network_sha256"]:
        raise AssertionError("Reload changed source tensors")
    _module_for(model)
    return model
