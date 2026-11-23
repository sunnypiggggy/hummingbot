"""Replay every archived weekly cutoff against completed 5m candles and audit research labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from compare_independent_gate_ml_stops import load_candles
from optimize_xgboost_grid_risk_gate_v7 import relabel_panel
import v22_asof_training as research
import xgboost_long_risk_gate_v22 as v22
import xgboost_long_risk_gate_v22_features as model_features


def run_audit(archive: Path, study: Path | None = None) -> dict:
    inputs = (study or archive) / "inputs"
    manifest = json.loads((inputs / "market_data_manifest.json").read_text())
    source_hashes = {}
    for pair in research.frozen.PAIRS:
        path = inputs / f"binance_{pair}_5m.csv"
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = next(row["sha256"] for row in manifest["evidence"] if row["pair"] == pair)
        if actual_hash != expected:
            raise ValueError(f"{pair}: source candle hash mismatch")
        source_hashes[path.name] = actual_hash
    candles, quality = load_candles(inputs)
    if quality[["missing_5m_rows", "invalid_ohlcv_rows"]].to_numpy().any():
        raise ValueError("archived candles failed completeness checks")

    # The raw regime constructor needs only the asset, hourly close timestamp,
    # and trailing ATR. All future price columns are generated from each prefix.
    parts = []
    for pair, bars in model_features.hourly_bars(candles).items():
        opened = bars.index.astype("int64") // 10**9
        atr = model_features.add_momentum_features(bars).atr_pct
        parts.append(pd.DataFrame(dict(pair=pair, bar_open_ts=opened, signal_ts=opened+3600, atr_pct=atr.to_numpy())))
    features = pd.concat(parts, ignore_index=True)
    full_panel = relabel_panel(features, candles)
    full_frames = {pair: research.research_target_frame(full_panel, research.TARGET, pair)
                   for pair in candles}
    usable = v22.build_inference_panel(candles)
    usable_ts = {pair: part.signal_ts for pair, part in usable.groupby("pair")}
    warmup = {}
    for pair, full in full_frames.items():
        raw = full_panel.loc[full_panel.pair.eq(pair)].copy()
        missing_atr = raw.atr_pct.isna()
        raw.loc[missing_atr, "target_long_72h"] = float("nan")
        masked = research.research_target_frame(raw, research.TARGET, pair)
        available = full.signal_ts.isin(usable_ts[pair])
        consistent = all(full.loc[available, key].equals(masked.loc[available, key])
                         for key in ("onset", "target", "event_uniqueness"))
        warmup[pair] = dict(raw_atr_unavailable_hours=int(missing_atr.sum()),
                            first_complete_model_feature_ts=int(usable_ts[pair].min()),
                            incomplete_atr_affects_model_rows=not consistent)
        if not consistent:
            raise ValueError(f"{pair}: incomplete ATR changes labels on model-eligible rows")
    if study is None:
        weekly_path = archive / "weekly_model_audit.json"
        weeks = pd.read_json(weekly_path)
    else:
        weekly_path = study / "predictions" / "training_audit.json"
        trained = json.loads(weekly_path.read_text())
        if any(source_hashes[f"binance_{pair}_5m.csv"] != trained["inputs_sha256"][pair] for pair in candles):
            raise ValueError("research training used different input data")
        weeks = pd.DataFrame(trained["weeks"]).rename(columns={"reference_schedule_source": "provenance"})
        exported = pd.read_csv(study / "predictions" / "ground_truth_onsets.csv")
        for pair, full in full_frames.items():
            actual = full.loc[full.onset.eq(True), "signal_ts"].tolist()
            if actual != exported.loc[exported.pair.eq(pair), "signal_ts"].tolist():
                raise ValueError(f"{pair}: reconstructed events differ from the research artifact")
    rows = []
    for cutoff, members in weeks.groupby("train_cutoff", sort=True):
        prefix = {pair: frame.loc[frame.timestamp < cutoff] for pair, frame in candles.items()}
        if any(frame.timestamp.max() != cutoff - 300 for frame in prefix.values()):
            raise ValueError(f"cutoff {cutoff} has incomplete input candles")
        prefix_features = features.loc[features.signal_ts <= cutoff]
        prefix_panel = relabel_panel(prefix_features, prefix)
        for member in members.itertuples(index=False):
            short = research.research_target_frame(prefix_panel, research.TARGET, member.pair)
            full = full_frames[member.pair].set_index("signal_ts")
            row = dict(pair=member.pair, fold=int(member.fold), provenance=member.provenance,
                       train_cutoff=int(cutoff))
            for field, ready in (("target", "label_ready_ts"), ("event_uniqueness", "label_ready_ts"),
                                 ("onset", "onset_ready_ts")):
                settled = short.loc[short[ready] <= cutoff].set_index("signal_ts")[field]
                expected = full.loc[settled.index, field]
                present = settled.notna() & expected.notna()
                differs = (settled.isna() != expected.isna()) | (present & settled.ne(expected).fillna(False))
                row[f"{field}_mature_rows"] = int(settled.notna().sum())
                row[f"{field}_mismatches"] = int(differs.sum())
                row[f"{field}_premature_rows"] = int(short.loc[short[ready] > cutoff, field].notna().sum())
            for days in (14, 28):
                parts = research.split_research_week(short.loc[short.signal_ts.isin(usable_ts[member.pair])],
                                                     cutoff, calibration_days=days)
                row[f"calibration_{days}d_rows"] = len(parts.calibration)
                row[f"calibration_{days}d_boundary_pass"] = bool(
                    parts.early_train.label_ready_ts.max() < parts.early_stop.signal_ts.min()
                    and parts.development.label_ready_ts.max() < parts.calibration.signal_ts.min()
                    and parts.calibration.label_ready_ts.max() <= cutoff
                )
                if study is not None and days == 28:
                    counts = {"mature_rows": len(parts.mature), "early_train_rows": len(parts.early_train),
                              "early_stop_rows": len(parts.early_stop), "development_rows": len(parts.development),
                              "calibration_rows": len(parts.calibration)}
                    if any(getattr(member, name) != n for name, n in counts.items()):
                        raise ValueError("research fit partition sizes differ from the cutoff replay")
            rows.append(row)
    mismatches = sum(value for row in rows for key, value in row.items()
                     if key.endswith(("_mismatches", "_premature_rows")))
    passed = mismatches == 0 and all(row["calibration_14d_boundary_pass"] and row["calibration_28d_boundary_pass"]
                                     for row in rows)
    return dict(
        training_protocol=research.TRAINING_PROTOCOL, source_inputs=inputs.as_posix(), warmup=warmup,
        source_sha256=source_hashes, weekly_audit_sha256=hashlib.sha256(weekly_path.read_bytes()).hexdigest(),
        method="Full-history labels versus labels independently rebuilt from candle prefixes ending at each cutoff. "
               "Only past-derived ATR and completed-hour timestamps are shared. Counts are pair/week observations.",
        weekly_cutoffs=int(weeks.train_cutoff.nunique()), pair_weeks=len(rows),
        target_mature_comparisons=sum(row["target_mature_rows"] for row in rows),
        onset_mature_comparisons=sum(row["onset_mature_rows"] for row in rows),
        mismatches_or_premature_values=mismatches, passed=passed, weeks=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("results/backtests/v22_365d_20261017"))
    parser.add_argument("--study", type=Path, help="Also verify the actual research schedule, fit counts and exported onsets")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit(args.archive, args.study)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "weeks"}, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
