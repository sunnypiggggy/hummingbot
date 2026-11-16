"""Uniform FP64 deterministic inference from immutable native FP32 checkpoints.

This module does not train, alter source tensors, change features, or repair a
checkpoint. It deep-copies the original actor, exactly promotes stored FP32
values, and computes the same deterministic mathematical policy in FP64.
Environmental observations and returned API actions remain FP32.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math

import numpy as np

NATIVE32_TOLERANCE = 2e-6
FLOAT64_TOLERANCE = 2e-12
INFERENCE_CONTRACT = {
    "version": "fixed-checkpoint-fp64-deterministic-inference-v2",
    "algorithms": ["sac", "modsac"],
    "source_checkpoint_dtype": "float32; original tensors and files remain immutable",
    "input": "First establish original13-dimensional float32 observation; promote those exact FP32 values to FP64",
    "calculation": "Deep-copy original actor, promote all floating state to FP64, no weight fitting or parameter adjustment",
    "modsac_path": "Original pinned ActorFixSAC.forward including native GELU; no added normalization",
    "sac_path": "Fixed nonimage FlattenExtractor -> original latent_pi -> original mu -> tanh; bypass preprocessing that forcibly casts Box observations to float32",
    "output": "Deterministic normalized action cast to float32, same1-action API",
    "source_roundtrip": "Every promoted state tensor cast back to its original dtype equals the source exactly",
    "native_gpu32_daily_action_tolerance": NATIVE32_TOLERANCE,
    "float64_cross_device_and_batch_tolerance": FLOAT64_TOLERANCE,
    "uniform_for_all_algorithms_and_seeds": True,
    "training_parameters_changed": False,
    "private_requests": 0, "real_orders": 0,
}
CONTRACT = INFERENCE_CONTRACT


def source_actor(model, algorithm):
    if algorithm == "modsac":
        actor = model.agent.act
        if actor.__class__.__name__ != "ActorFixSAC":
            raise ValueError("Only the pinned native ActorFixSAC is admitted")
    elif algorithm == "sac":
        actor = model.actor
        from stable_baselines3.common.torch_layers import FlattenExtractor
        if type(actor.features_extractor) is not FlattenExtractor or actor.use_sde:
            raise ValueError("Only fixed non-SDE FlattenExtractor SAC actor is admitted")
        if actor.observation_space.shape != (13,) or actor.action_space.shape != (1,):
            raise ValueError("Fixed13obs/1action Box policy required")
        if not (np.array_equal(actor.action_space.low, [-1.]) and np.array_equal(actor.action_space.high, [1.])):
            raise ValueError("Only normalized[-1,1] action space is admitted")
    else:
        raise ValueError("Unknown source algorithm")
    return actor


def tensor_digest(actor):
    digest = hashlib.sha256()
    for key, tensor in sorted(actor.state_dict().items()):
        array = tensor.detach().cpu().numpy()
        digest.update((key + str(array.shape) + str(array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _observation32(observation):
    values = np.asarray(observation, dtype=np.float32)
    single = values.shape == (13,)
    if single:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != 13 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Finite13-dimensional FP32 environment observations required")
    return np.ascontiguousarray(values), single


class FP64Policy:
    def __init__(self, model, algorithm, device="cpu"):
        import torch
        self._raw_model = model
        self.algorithm = algorithm
        self.source_actor = source_actor(model, algorithm)
        self.source_digest = tensor_digest(self.source_actor)
        originals = self.source_actor.state_dict()
        for name, tensor in originals.items():
            if tensor.is_floating_point() and (tensor.dtype != torch.float32 or not torch.isfinite(tensor).all()):
                raise ValueError("Finite original FP32 source state required: " + name)
        self.inference_actor = deepcopy(self.source_actor).to(device=device, dtype=torch.float64)
        self.inference_actor.eval().requires_grad_(False)
        promoted = self.inference_actor.state_dict()
        if set(promoted) != set(originals):
            raise AssertionError("Promotion changed policy state keys")
        for key in originals:
            if not torch.equal(promoted[key].to(device="cpu", dtype=originals[key].dtype), originals[key].detach().cpu()):
                raise AssertionError("Lossy source weight promotion: " + key)
        if tensor_digest(self.source_actor) != self.source_digest:
            raise AssertionError("Constructing inference copy changed original actor")
        self.device = torch.device(device)
        self.certificate = {"contract": INFERENCE_CONTRACT, "algorithm": algorithm,
            "source_actor_sha256": self.source_digest, "promoted_actor_sha256": tensor_digest(self.inference_actor),
            "promoted_roundtrip_exact": True, "original_actor_unchanged": True,
            "source_tensor_count": len(originals), "device": str(self.device)}

    def __getattr__(self, name):
        # Auditors and native checkpoint code observe the untouched source
        # learner/optimizers; only predict is replaced by the FP64 math path.
        raw = self.__dict__.get("_raw_model")
        if raw is None:
            raise AttributeError(name)
        return getattr(raw, name)

    def raw_actions(self, observation):
        """Return pre-API FP64 actions for independent numerical checks."""
        import torch
        values, single = _observation32(observation)
        state = torch.as_tensor(values, device=self.device, dtype=torch.float64)
        with torch.no_grad():
            if self.algorithm == "modsac":
                result = self.inference_actor(state)
            else:
                # Exact fixed-policy mathematical path. Calling Actor.forward
                # would route through preprocess_obs(...).float(), losing FP64.
                features = self.inference_actor.features_extractor(state)
                result = self.inference_actor.mu(self.inference_actor.latent_pi(features)).tanh()
        result = result.detach().cpu().numpy()
        if result.shape != (len(values), 1) or result.dtype != np.float64 or not np.isfinite(result).all() or (np.abs(result) > 1).any():
            raise FloatingPointError("Invalid high-precision deterministic action")
        return result[0] if single else result

    def predict(self, observation, deterministic=True):
        if deterministic is not True:
            raise ValueError("Inference v2 is deterministic only")
        return self.raw_actions(observation).astype(np.float32), None

    def source_unchanged(self):
        return tensor_digest(self.source_actor) == self.source_digest


def create_inference(model, algorithm, device="cpu"):
    return FP64Policy(model, algorithm, device)


def validate_parity(model, algorithm, observations, gpu="cuda:0", source_model_sha256=None):
    """Validate actual native GPU32 daily calls before admitting CPU64 inference.

    Caller supplies the original checkpoint loaded natively on the requested
    GPU. This checks single-observation prediction, not a relaxed batch proxy.
    """
    import torch
    if isinstance(model, FP64Policy):
        raise ValueError("Native GPU32 parity reference cannot itself be the inference-v2 wrapper")
    values, _ = _observation32(observations)
    actor = source_actor(model, algorithm)
    if {str(t.device) for t in actor.parameters()} != {str(torch.device(gpu))}:
        raise ValueError("Parity reference must be the native source actor loaded on the requested GPU")
    before = tensor_digest(actor)
    cpu64 = create_inference(model, algorithm, "cpu")
    gpu64 = create_inference(model, algorithm, gpu)
    native_single = np.stack([np.asarray(model.predict(row, deterministic=True)[0], dtype=np.float32) for row in values])
    cpu_single = np.stack([cpu64.raw_actions(row) for row in values])
    gpu_single = np.stack([gpu64.raw_actions(row) for row in values])
    cpu_batch, gpu_batch = cpu64.raw_actions(values), gpu64.raw_actions(values)
    native_error = float(np.max(np.abs(native_single.astype(np.float64) - cpu_single.astype(np.float32).astype(np.float64))))
    cross_error = float(np.max(np.abs(cpu_single - gpu_single)))
    cpu_batch_error = float(np.max(np.abs(cpu_single - cpu_batch)))
    gpu_batch_error = float(np.max(np.abs(gpu_single - gpu_batch)))
    unchanged = tensor_digest(actor) == before and cpu64.source_unchanged() and gpu64.source_unchanged()
    receipt = {"passed": bool(native_error <= NATIVE32_TOLERANCE and max(cross_error, cpu_batch_error, gpu_batch_error) <= FLOAT64_TOLERANCE and unchanged),
        "algorithm": algorithm, "observations": len(values), "original_gpu32_daily_to_cpu64_output_max_error": native_error,
        "cpu64_gpu64_raw_max_error": cross_error, "cpu64_single_batch_raw_max_error": cpu_batch_error,
        "gpu64_single_batch_raw_max_error": gpu_batch_error, "source_actor_sha256_before": before,
        "source_actor_sha256_after": tensor_digest(actor), "source_actor_unchanged": unchanged,
        "cpu64_certificate": cpu64.certificate, "gpu64_certificate": gpu64.certificate,
        "source_model_sha256": source_model_sha256,
        "contract": INFERENCE_CONTRACT, "private_requests": 0, "real_orders": 0}
    evidence = {"observations_float32": values, "original_gpu32_daily_actions": native_single,
        "cpu64_daily_actions_raw": cpu_single, "gpu64_daily_actions_raw": gpu_single,
        "cpu64_batch_actions_raw": cpu_batch, "gpu64_batch_actions_raw": gpu_batch,
        "cpu64_daily_api_actions_float32": cpu_single.astype(np.float32)}
    return receipt, evidence
