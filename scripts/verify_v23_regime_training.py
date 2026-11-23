"""Independent CPU/artifact and direct forward-window verification for the second v23 hypothesis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import train_v23_channel as common


def recompute_labels(market):
    c, h = market.close.to_numpy(), market.high.to_numpy()
    result = np.full(len(c), np.nan)
    for t in range(720, len(c) - 168):
        previous_top = h[t - 719 : t + 1].max()
        sigma = np.std(np.diff(np.log(c[t - 720 : t + 1])), ddof=0)
        following = c[t + 1 : t + 169]
        level = 0.97 * previous_top
        result[t] = (
            np.log(previous_top / c[t]) >= max(0.05, 2 * sigma * np.sqrt(24))
            and np.count_nonzero(following < level) >= 120
            and np.mean(following[-24:]) < level
        )
    return result


def verify(out, markets):
    manifest = json.loads((out / "training_manifest.json").read_text())
    for key, file in (
        ("protocol_sha256", "protocol.json"),
        ("folds_sha256", "folds.json"),
        ("predictions_sha256", "predictions.csv.gz"),
        ("source_manifest_sha256", "source_manifest.json"),
    ):
        if common.sha(out / file) != manifest[key]:
            raise ValueError("Manifest digest mismatch")
    saved = pd.read_csv(out / "predictions.csv.gz", float_precision="round_trip")
    folds = json.loads((out / "folds.json").read_text())
    protocol = json.loads((out / "protocol.json").read_text())
    quantiles = protocol["quantiles"]
    total = {}
    for pair in protocol["pairs"]:
        slug = pair.replace("-", "")
        m = pd.read_csv(markets / f"{slug}_1h.csv.gz", float_precision="round_trip")
        raw = out / "labels" / f"{slug}.csv.gz"
        labels = pd.read_csv(raw, float_precision="round_trip")
        wanted = recompute_labels(m)
        np.testing.assert_array_equal(labels.signal_ts, m.signal_ts)
        np.testing.assert_array_equal(labels[protocol["family"]], wanted)
        features = pd.read_csv(out / "features" / f"{slug}.csv.gz", float_precision="round_trip").set_index(
            "signal_ts"
        )
        X = features[protocol["feature_names"]].to_numpy(dtype=np.float32)
        times = features.index.to_numpy()
        scores = saved[saved.pair.eq(pair)].set_index("signal_ts")
        max_score = max_cut = 0.0
        decisions_changed = 0
        checks = []
        for fold in [r for r in folds if r["pair"] == pair]:
            path = out / fold["model"]
            if common.sha(path) != fold["model_sha256"]:
                raise ValueError("Native model digest mismatch")
            start, end = fold["forecast_start"], fold["forecast_end_exclusive"]
            cal = (times >= start - 56 * 86400) & (times + 168 * 3600 < start)
            forecast = (times >= start) & (times < end)
            mod = xgb.Booster()
            mod.load_model(path)
            mod.set_param(dict(device="cpu", nthread=2))

            def prediction(mask):
                d = xgb.DMatrix(X[mask], feature_names=protocol["feature_names"], nthread=2)
                return mod.predict(d).astype(np.float64)

            assigned = scores.loc[times[forecast]]
            s = prediction(forecast)
            max_score = max(max_score, float(np.max(np.abs(s - assigned.score))))
            calib = prediction(cal)
            for key, q in quantiles.items():
                threshold = float(np.quantile(calib, q, method="higher"))
                max_cut = max(max_cut, float(abs(threshold - fold[key])))
                decisions_changed += int(
                    np.count_nonzero(
                        (s > threshold) != (assigned.score.to_numpy() > assigned[key].to_numpy())
                    )
                )
            checks.append(fold["fold"])
        if max(max_score, max_cut) > 2e-6:
            raise ValueError(f"CPU prediction differs from fitted evidence: {pair}")
        total[pair] = {
            "direct_labels_compared": len(wanted),
            "mature_labels": int(np.isfinite(wanted).sum()),
            "score_rows": len(scores),
            "folds_verified": len(checks),
            "maximum_absolute_CPU_probability_difference": max_score,
            "maximum_absolute_CPU_quantile_difference": max_cut,
            "strict_threshold_decision_differences_over_four_quantiles": decisions_changed,
        }
    return {
        "cpu_xgboost": xgb.__version__,
        "training_xgboost": folds[0]["xgboost_version"],
        "training_predictions_sha256": manifest["predictions_sha256"],
        "pairs": total,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=common.OUT.parent / "regime_training")
    parser.add_argument("--markets", type=Path, default=common.OUT / "market")
    args = parser.parse_args()
    report = verify(args.output, args.markets)
    common.write_json(args.output / "independent_training_verification.json", report)
    print(json.dumps(report, indent=2))
