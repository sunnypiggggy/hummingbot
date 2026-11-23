"""Measure signed v22 onset hits preserved under the research-only OR gates."""

from __future__ import annotations

import argparse
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_v23_channel as economy
from optimize_xgboost_grid_risk_gate_v7 import _future_fraction_below
from v22_asof_training import LEAD_HOURS, ONSET_OBSERVATION_HOURS, HORIZON_HOURS, research_target_frame
from xgboost_long_risk_gate_v22_features import _wilder

H = 3600
ROOT = economy.base.ROOT
V23 = economy.STUDY
SIGNAL_INPUT = ROOT / "results/backtests/btc_price_protection_20261122/inputs"
ARCHIVE = ROOT / "results/backtests/v22_threshold_research/predictions"
REPORT = ROOT / "results/ops/v22_month_diagnosis_20261122"
SOURCES = ("economics", "economics_regime", "economics_joint_stress", "economics_fusion")
PERIODS = ("development", "holdout", "november")


def build_labels(market, pair):
    """Same source formula as v7 relabel_panel, on actual 1-hour bars at their close timestamp."""
    close = market.close
    previous = close.shift()
    tr = pd.concat(
        [market.high - market.low, (market.high - previous).abs(), (market.low - previous).abs()], axis=1
    ).max(axis=1)
    threshold = np.maximum(0.03, 3.0 * _wilder(tr, 14) / close)
    ret = close.shift(-72) / close - 1.0
    below = _future_fraction_below(close, 72)
    raw = ((ret <= -threshold) & (below >= 2.0 / 3)).astype(float).where(ret.notna() & threshold.notna())
    panel = pd.DataFrame({"pair": pair, "signal_ts": market.signal_ts, "target_long_72h": raw})
    return research_target_frame(panel, "long_event_72h", pair).set_index("signal_ts")


def audit_labels(pair, truth):
    obs = pd.read_csv(REPORT / f"{pair.replace('-','')}_outcomes.csv").set_index("signal_ts")
    for local, other in (
        ("onset", "confirmed_onset"),
        ("target", "mature_lead_label"),
        ("target_long_72h", "base_regime"),
    ):
        expected = obs[other].dropna()
        np.testing.assert_array_equal(truth.loc[expected.index, local].astype(int), expected.astype(int))
    original = pd.read_csv(ARCHIVE / "ground_truth_onsets.csv")
    original = original[original.pair.eq(pair)].signal_ts
    last = json.loads((ARCHIVE / "training_audit.json").read_text())["last_observed_close"]
    lo = economy.START - 24 * H
    hi = last - ONSET_OBSERVATION_HOURS * H
    positions = truth.loc[truth.onset.fillna(False)].index
    np.testing.assert_array_equal(
        positions[(positions >= lo) & (positions <= hi)], original[original.between(lo, hi)]
    )


def verified_native():
    source = SIGNAL_INPUT / "hourly.csv.gz"
    metadata = json.loads((SIGNAL_INPUT / "input_manifest.json").read_text())
    digest = economy.base.sha(source)
    if digest != metadata["sha256"]["hourly.csv.gz"]:
        raise ValueError("The signed gate input changed")
    native = (
        pd.read_csv(source, float_precision="round_trip").query("arm=='A'").set_index(["pair", "signal_ts"])
    )
    raw = gzip.decompress((ROOT / metadata["source_gate_prefix_path"]).read_bytes())
    if hashlib.sha256(raw).hexdigest() != metadata["native_gate_prefix_sha256"]:
        raise ValueError("OCI native probability history digest mismatch")
    oci = pd.read_csv(BytesIO(raw), float_precision="round_trip").set_index(["pair", "signal_ts"])
    observed = pd.read_csv(REPORT / "observed_signals.csv", float_precision="round_trip")
    observed = observed[observed.window_role.eq("primary")].set_index(["pair", "signal_ts"])
    for ref in (oci, observed):
        for col in ("probability", "threshold", "risk_off"):
            np.testing.assert_array_equal(native.loc[ref.index, col], ref[col])
    return native, digest


def metrics(truth, active, baseline, name):
    start, end = economy.WINDOWS[name]
    if not np.isin(np.arange(start - 24 * H, end, H), active.index).all():
        raise ValueError("Gate coverage is incomplete")
    # The last candle closing exactly at the boundary belongs to the completed
    # data prefix. Signals themselves are [start,end). Pre-existing protection
    # in the 24h preceding an event is honored just as in continuous execution.
    in_window = (truth.index >= start) & (truth.index < end)
    mature = truth.loc[in_window & truth.label_ready_ts.le(end) & truth.target.notna()]
    onsets = truth.index[in_window & truth.onset_ready_ts.le(end) & truth.onset.fillna(False)]

    def hit(gate, onset, strict):
        return bool(gate.loc[onset - LEAD_HOURS * H : onset - (H if strict else 0)].any())

    caught = [t for t in onsets if hit(active, t, False)]
    early = [t for t in onsets if hit(active, t, True)]
    reference = [t for t in onsets if hit(baseline, t, False)]
    advance = [t for t in onsets if hit(baseline, t, True)]
    on = active.loc[mature.index]
    old = baseline.loc[mature.index]
    target = mature.target.eq(1)
    return dict(
        period=name,
        period_start=start,
        period_end_exclusive=end,
        hours_in_period=int((end - start) // H),
        onset_future_hours=ONSET_OBSERVATION_HOURS,
        hour_label_future_hours=ONSET_OBSERVATION_HOURS + LEAD_HOURS,
        mature_hours=len(mature),
        mature_positive_lead_hours=int(target.sum()),
        mature_events=len(onsets),
        events_hit=len(caught),
        native_gate_hits=len(reference),
        native_gate_hits_lost=len(set(reference) - set(caught)),
        additional_events_hit=len(set(caught) - set(reference)),
        strictly_before_onset_hits=len(early),
        strictly_before_native_hits=len(advance),
        strictly_before_native_lost=len(set(advance) - set(early)),
        mature_protected_hours=int(on.sum()),
        mature_non_event_protected_hours=int((on & ~target).sum()),
        added_non_event_protected_hours=int((on & ~old & ~target).sum()),
        added_positive_lead_protected_hours=int((on & ~old & target).sum()),
        mature_onset_times="|".join(map(str, onsets)),
        hit_onset_times="|".join(map(str, caught)),
    )


def run(study=V23, require_fusion=True):
    native, source_sha = verified_native()
    by_pair = {}
    for pair in native.index.get_level_values("pair").unique():
        bars = pd.read_csv(
            study / "training/market" / f"{pair.replace('-','')}_1h.csv.gz", float_precision="round_trip"
        )
        target = build_labels(bars, pair)
        audit_labels(pair, target)
        by_pair[pair] = target
    rows = []

    def record(pair, round_id, gid, gate, base):
        for period in PERIODS:
            info = metrics(by_pair[pair], gate, base, period)
            if round_id != "probability" and (
                info["native_gate_hits_lost"] or info["strictly_before_native_lost"]
            ):
                raise ValueError("Research extension removed a signed gate hit")
            rows.append(dict(pair=pair, source=round_id, gate_id=gid, **info))

    for pair in by_pair:
        original = native.loc[pair]
        gate = original.risk_off
        p = original.probability.ge(original.threshold)
        record(pair, "native", "v22_risk_off", gate, gate)
        record(pair, "probability", "v22_probability_ge", p, gate)
    for source in SOURCES:
        path = study / source / "signals.csv.gz"
        if not path.is_file() and source == "economics_fusion" and not require_fusion:
            continue
        evidence = json.loads((path.parent / "replay_inputs.json").read_text())
        if evidence["source_inputs"]["hourly.csv.gz"] != source_sha:
            raise ValueError(f"{source} consumed a different signed history")
        fields = ["pair", "signal_ts", "gate_id", "native_risk_off", "applied_v23", "combined_risk_off"]
        gates = pd.read_csv(path, usecols=fields)
        for gid, group in gates.groupby("gate_id"):
            for pair in by_pair:
                raw = native.loc[pair].risk_off
                actual = group[group.pair.eq(pair)].set_index("signal_ts").sort_index()
                if actual.empty and pair == "ETH-FDUSD":
                    active = raw  # Some USD cross-confirmation paths emit BTC rows only.
                else:
                    if not actual.index.is_unique:
                        raise ValueError("Duplicate hourly experiment decision")
                    np.testing.assert_array_equal(raw.loc[actual.index], actual.native_risk_off)
                    np.testing.assert_array_equal(
                        actual.combined_risk_off, actual.native_risk_off | actual.applied_v23
                    )
                    if pair == "ETH-FDUSD" and actual.applied_v23.any():
                        raise ValueError("An experimental ETH economic action was enabled")
                    active = actual.combined_risk_off
                record(pair, source, gid, active, raw)
    result = pd.DataFrame(rows)
    prob = result[result.source.eq("probability")].set_index(["pair", "period"])
    result["unchanged_v22_probability_threshold_hits"] = [
        prob.at[(pair, period), "events_hit"] for pair, period in zip(result.pair, result.period)
    ]
    result.to_csv(study / "v22_event_retention.csv", index=False)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allow-pending-fusion", action="store_true")
    args = p.parse_args()
    print(run(require_fusion=not args.allow_pending_fusion).groupby(["source", "pair"]).size().to_string())
