"""Point-in-time V22 research labels and weekly training, separate from signed releases."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

import retrain_xgboost_long_risk_gate_250d_v19 as frozen


TRAINING_PROTOCOL = "v22-research-asof-v1"
TARGET = "long_event_72h"
HORIZON_HOURS = 72
LEAD_HOURS = 24
ONSET_OBSERVATION_HOURS = HORIZON_HOURS + frozen.ONSET_PERSISTENCE_HOURS - 1
LABEL_OBSERVATION_HOURS = ONSET_OBSERVATION_HOURS + LEAD_HOURS
EARLY_STOP_DAYS = 14


def research_target_frame(panel: pd.DataFrame, target: str, pair: str) -> pd.DataFrame:
    """Build targets from a contiguous hourly panel and its 72-hour regime label.

    signal_ts is the latest completed hourly close. The entire 24h lead window
    is observable once the last candidate's 12th regime label matures. Slicing
    a full-history panel to a cutoff is safe even if its raw labels were built
    before slicing.
    """
    if target != TARGET:
        raise ValueError(f"{TRAINING_PROTOCOL} supports only {TARGET}")
    item = panel.loc[panel.pair.eq(pair)].sort_values("signal_ts").reset_index(drop=True).copy()
    ts = item.signal_ts
    if item.empty or ts.isna().any() or not ts.diff().iloc[1:].eq(frozen.HOUR).all():
        raise ValueError(f"{pair}: expected a contiguous, unique hourly label panel")
    observed_through = int(ts.iloc[-1])
    regime = item.target_long_72h.where(ts + HORIZON_HOURS * frozen.HOUR <= observed_through)
    known = regime.notna()
    if not regime[known].isin([0, 1]).all():
        raise ValueError(f"{pair}: invalid 72h regime label")
    if known.any():
        first, last = regime.first_valid_index(), regime.last_valid_index()
        if not known.loc[first:last].all():
            raise ValueError(f"{pair}: missing 72h regime label inside the observed series")
        first_onset_ts = int(ts.loc[first]) + frozen.ONSET_HISTORY_HOURS * frozen.HOUR
        last_onset_ts = int(ts.loc[last]) - (frozen.ONSET_PERSISTENCE_HOURS - 1) * frozen.HOUR
        onset_known = ts.between(first_onset_ts, last_onset_ts)
        target_known = ts.between(first_onset_ts, last_onset_ts - LEAD_HOURS * frozen.HOUR)
    else:
        onset_known = target_known = pd.Series(False, index=item.index)

    onset = frozen.accepted_event_onsets(regime)
    labels, uniqueness = frozen.event_targets_from_onsets(onset, item.index, HORIZON_HOURS, LEAD_HOURS)
    item["onset"] = pd.Series(onset, dtype="boolean").where(onset_known)
    item["onset_ready_ts"] = ts + ONSET_OBSERVATION_HOURS * frozen.HOUR
    item["target"] = labels.where(target_known)
    item["event_uniqueness"] = uniqueness.where(target_known)
    item["label_ready_ts"] = ts + LABEL_OBSERVATION_HOURS * frozen.HOUR
    item["training_protocol"] = TRAINING_PROTOCOL
    return item


@dataclass(frozen=True)
class WeeklyPartitions:
    mature: pd.DataFrame
    development: pd.DataFrame
    early_train: pd.DataFrame
    early_stop: pd.DataFrame
    calibration: pd.DataFrame


def split_research_week(frame: pd.DataFrame, cutoff: int, *, calibration_days: int = 14) -> WeeklyPartitions:
    """Purge label observations at both internal boundaries in calendar time."""
    if calibration_days not in (14, 28):
        raise ValueError("calibration_days must be 14 or 28")
    if "training_protocol" not in frame or not frame.training_protocol.eq(TRAINING_PROTOCOL).all():
        raise ValueError(f"construct labels with {TRAINING_PROTOCOL} before splitting")
    if (not frame.index.is_unique or frame.pair.nunique() != 1 or frame.signal_ts.duplicated().any()
            or not frame.label_ready_ts.eq(frame.signal_ts + LABEL_OBSERVATION_HOURS * frozen.HOUR).all()):
        raise ValueError("invalid research frame or label observation times")
    calibration_start = int(cutoff) - calibration_days * frozen.DAY
    early_start = calibration_start - EARLY_STOP_DAYS * frozen.DAY
    mature = frame.loc[frame.target.notna() & frame.label_ready_ts.le(cutoff)]
    development = mature.loc[mature.label_ready_ts.lt(calibration_start)]
    early_train = development.loc[development.label_ready_ts.lt(early_start)]
    early_stop = development.loc[development.signal_ts.ge(early_start)]
    calibration = mature.loc[mature.signal_ts.ge(calibration_start)]
    if any(part.empty for part in (early_train, early_stop, calibration)):
        raise ValueError(f"insufficient history for purged training at {cutoff}")
    return WeeklyPartitions(mature, development, early_train, early_stop, calibration)


def fit_research_week(
    frame: pd.DataFrame, cutoff: int, config: Mapping[str, Any], features: Sequence[str],
    *, calibration_days: int = 14, xgb_threads: int | None = None,
) -> tuple[XGBClassifier, pd.DataFrame, dict[str, Any]]:
    """Return a researcher-only model, held-out calibration scores, and boundary audit."""
    parts = split_research_week(frame, cutoff, calibration_days=calibration_days)
    if xgb_threads is not None and xgb_threads <= 0:
        raise ValueError("xgb_threads must be positive")
    model, scores, audit = frozen.fit_partitioned_week(
        parts.mature, parts.development, parts.early_train, parts.early_stop, parts.calibration,
        cutoff, config, features, xgb_threads=xgb_threads,
    )
    scores["label_ready_ts"] = parts.calibration.label_ready_ts
    audit.update(
        training_protocol=TRAINING_PROTOCOL, label_observation_hours=LABEL_OBSERVATION_HOURS,
        calibration_days=calibration_days, early_stop_days=EARLY_STOP_DAYS,
        early_train_last_label_ready_ts=int(parts.early_train.label_ready_ts.max()),
        early_stop_first_ts=int(parts.early_stop.signal_ts.min()),
        development_last_label_ready_ts=int(parts.development.label_ready_ts.max()),
        calibration_last_label_ready_ts=int(parts.calibration.label_ready_ts.max()),
    )
    return model, scores, audit
