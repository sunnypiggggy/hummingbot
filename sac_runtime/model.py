"""Causal FDUSD observations and trusted, identity-bound native SAC loading."""
from __future__ import annotations

from pathlib import Path
import hashlib
import inspect
import json
import re

import numpy as np
import pandas as pd

from .contracts import FEATURE_VERSION, RECIPE, SYMBOL, dec


def sha256_file(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def market_features(hourly, decision_time):
    """Ten market features available at an exact UTC midnight; never fill gaps."""
    day = pd.Timestamp(decision_time)
    if day.tzinfo is None:
        raise ValueError("Timezone-aware decision time required")
    day = day.tz_convert("UTC")
    if day != day.normalize():
        raise ValueError("Daily decision must be UTC midnight")
    if (not isinstance(hourly, pd.DataFrame) or not isinstance(hourly.index, pd.DatetimeIndex)
            or hourly.index.tz is None or hourly.index.has_duplicates or not hourly.index.is_monotonic_increasing):
        raise ValueError("Ordered unique timezone-aware hourly observations required")
    required = ("open", "high", "low", "close", "volume")
    if not set(required) <= set(hourly.columns):
        raise ValueError("Full OHLCV required")
    history = hourly.loc[:, required].copy()
    history.index = history.index.tz_convert("UTC")
    history = history.loc[(history.index >= day - pd.Timedelta(days=200)) & (history.index < day)]
    expected = pd.date_range(day - pd.Timedelta(days=200), day, freq="h", inclusive="left")
    if not history.index.equals(expected):
        raise ValueError("Complete 200-day hourly warmup required; no interpolation")
    values = history.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any():
        raise ValueError("Invalid hourly market observation")
    close = history["close"].iloc[23::24].reset_index(drop=True)
    volume = history["volume"].to_numpy().reshape(200, 24).sum(axis=1)
    ret = close.pct_change(fill_method=None)
    last = close.iloc[-1]
    result = np.array([
        ret.iloc[-1] / .1, (last / close.iloc[-8] - 1) / .3,
        (last / close.iloc[-31] - 1) / .5, last / close.iloc[-91] - 1,
        (last / close.iloc[-181] - 1) / 2,
        (last / close.iloc[-20:].mean() - 1) / .2,
        (last / close.iloc[-60:].mean() - 1) / .35,
        (last / close.mean() - 1) / .5,
        ret.iloc[-30:].std(ddof=1) / .1,
        (volume[-1] / volume[-30:].mean() - 1) / 2,
    ], dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Undefined feature (including zero-volume baseline)")
    return np.clip(result, -10, 10)


def daily_features(hourly, decision_time, *, cash, eth, high_water):
    market = market_features(hourly, decision_time)
    day = pd.Timestamp(decision_time).tz_convert("UTC")
    price = float(hourly.loc[day - pd.Timedelta(hours=1), "close"])
    cash, eth, high_water = float(cash), float(eth), float(high_water)
    nav = cash + eth * price
    if min(cash, eth) < 0 or nav <= 0 or high_water <= 0:
        raise ValueError("Invalid independent-account state")
    observation = np.r_[market, eth * price / nav, cash / nav, max(0., 1 - nav / high_water)]
    if not np.isfinite(observation).all():
        raise ValueError("Nonfinite observation")
    return np.clip(observation, -10, 10).astype(np.float32)


def feature_code_sha256():
    source = inspect.getsource(market_features) + "\n" + inspect.getsource(daily_features)
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _local_file(parent, relative):
    value = Path(relative)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError("Artifact files must be relative and inside the model bundle")
    target = (parent / value).resolve()
    if not target.is_relative_to(parent.resolve()):
        raise ValueError("Model path escapes bundle")
    return target


def validate_manifest(path, *, verify_files=True, require_primary=True, require_runtime_binding=True):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    fixed = {"schema": "eth-fdusd-sac-model-v1", "symbol": SYMBOL, "quote": "FDUSD",
             "trained_symbol": SYMBOL, "source_dataset_symbol": SYMBOL,
             "feature_inputs": [SYMBOL], "algorithm": "sac", "observation_dim": 13,
             "action_dim": 1, "feature_version": FEATURE_VERSION, "deterministic": True,
             "independent_account": True, "timesteps": 32768}
    if any(data.get(key) != expected for key, expected in fixed.items()):
        raise ValueError("Model identity differs from the approved ETH-FDUSD contract")
    if type(data.get("seed")) is not int or data["seed"] not in range(5):
        raise ValueError("Only predeclared seeds 0..4 allowed")
    if require_primary and (data["seed"] != 0 or data.get("primary_candidate") is not True):
        raise ValueError("Only the predeclared recent seed-0 artifact can be a runtime candidate")
    if require_runtime_binding and data.get("runtime_feature_code_sha256") != feature_code_sha256():
        raise ValueError("Manifest is not bound to the actually loaded causal feature implementation")
    supplied_recipe = dict(data.get("hyperparameters", {}))
    supplied_recipe.setdefault("policy", "MlpPolicy")
    supplied_policy = dict(supplied_recipe.get("policy_kwargs", {}))
    # SB3 writes its unchanged default back into the supplied kwargs in place.
    # Accept that explicit False, never an enabled state-dependent exploration.
    if "use_sde" in supplied_policy:
        if supplied_policy.pop("use_sde") is not False:
            raise ValueError("State-dependent exploration is not approved")
    supplied_recipe["policy_kwargs"] = supplied_policy
    if (supplied_recipe != RECIPE or dec(data.get("capital_quote", -1)) != 200
            or data.get("training_costs") != {"fee": .001, "slippage": .0002}):
        raise ValueError("Unapproved model recipe or account definition")
    for key in ("model_sha256", "dataset_sha256", "feature_source_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", str(data.get(key, ""))):
            raise ValueError("Missing artifact/source hash: " + key)
    times = []
    for key in ("training_start", "training_end", "validation_start", "validation_end", "evaluation_start", "evaluation_end"):
        timestamp = pd.Timestamp(data[key])
        if timestamp.tzinfo is None or timestamp != timestamp.tz_convert("UTC").normalize():
            raise ValueError("UTC midnight model interval required")
        times.append(timestamp.tz_convert("UTC"))
    if not (times[0] < times[1] <= times[2] < times[3] <= times[4] < times[5]):
        raise ValueError("Training, validation and evaluation intervals overlap")
    model_file = _local_file(path.parent, data["model_file"])
    if verify_files and sha256_file(model_file) != data["model_sha256"]:
        raise ValueError("Model bytes differ from approved hash")
    if verify_files and data.get("feature_source_file"):
        source = _local_file(path.parent, data["feature_source_file"])
        if sha256_file(source) != data["feature_source_sha256"]:
            raise ValueError("Feature source bytes differ from frozen manifest")
    return data


class NativePolicy:
    def __init__(self, manifest_path):
        self.manifest_path = Path(manifest_path)
        self.manifest = validate_manifest(manifest_path)
        # Native pickle-bearing SB3 files are only loaded after their local,
        # operator-provided immutable hash and FDUSD identity are checked.
        import torch
        from stable_baselines3 import SAC
        torch.set_num_threads(1)
        self.model = SAC.load(str(_local_file(self.manifest_path.parent, self.manifest["model_file"])), device="cpu")
        identity = getattr(self.model, "sac_runtime_identity", None)
        expected = {key: self.manifest[key] for key in ("symbol", "feature_version", "dataset_sha256", "training_end", "seed")}
        if identity != expected:
            raise ValueError("Native model lacks matching training identity; USDT relabeling rejected")
        if self.model.observation_space.shape != (13,) or self.model.action_space.shape != (1,):
            raise ValueError("Native model spaces differ")
        if self.model.learning_rate != .0003 or self.model.gamma != .995:
            raise ValueError("Native model algorithm parameters differ")
        if (self.model.use_sde or self.model.policy.net_arch != [128, 128]
                or self.model.batch_size != 128 or self.model.tau != .005):
            raise ValueError("Native actor architecture or update recipe differs")

    def predict(self, observation):
        observation = np.asarray(observation, dtype=np.float32)
        if observation.shape != (13,) or not np.isfinite(observation).all():
            raise ValueError("Exactly 13 finite observations required")
        action, _ = self.model.predict(observation, deterministic=True)
        action = np.asarray(action, dtype=float)
        if action.shape != (1,) or not np.isfinite(action).all() or abs(action[0]) > 1 + 1e-6:
            raise ValueError("Invalid SAC action")
        return float(np.clip(action[0], -1, 1))
