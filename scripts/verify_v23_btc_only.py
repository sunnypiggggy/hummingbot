"""Recheck BTC-only labels, frozen weights, and score decisions on a separate backend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import train_v23_btc_only as study


def direct_labels(btc):
    closes, highs = btc.close.to_numpy(), btc.high.to_numpy()
    changes = np.diff(np.log(closes))
    labels = np.full((len(closes), 2), np.nan)
    for i in range(720, len(closes) - study.HORIZON):
        t, peak = closes[i], max(highs[i-719:i+1])
        sigma = changes[i-720:i].std()
        if np.log(peak / t) < max(.05, 2 * sigma * np.sqrt(24)):
            labels[i] = 0
            continue
        future = closes[i+1:i+169]
        tail = future[-24:].mean()
        old_peak = .97 * peak
        loss_limit = t * np.exp(-max(.02, .65 * sigma * np.sqrt(168)))
        labels[i] = ((future < old_peak).sum() >= 120 and tail < old_peak,
                     (future < t).sum() >= 120 and tail <= loss_limit)
    return pd.DataFrame(labels, index=btc.index, columns=list(study.TARGETS))


def verify(market_path, trained):
    sha = study.time_contract.sha
    manifest = json.loads((trained / "manifest.json").read_text())
    for key, name in (("protocol_sha256", "protocol.json"), ("predictions_sha256", "predictions.csv.gz"),
                      ("folds_sha256", "folds.json")):
        if manifest[key] != sha(trained / name):
            raise ValueError(f"Unexpected release fingerprint for {name}")
    btc = study.verified_source(market_path)
    labels = direct_labels(btc)
    pd.testing.assert_frame_equal(labels, study.labels(btc))
    x = study.btc_features(btc)
    ts = x.index.to_numpy()
    y = labels.loc[x.index]
    records = json.loads((trained / "folds.json").read_text())
    forecasts = pd.read_csv(trained / "predictions.csv.gz", float_precision="round_trip")
    max_score_error, max_threshold_error = 0., 0.
    decisions = dict.fromkeys(study.QUANTILES, 0)
    reloads = 0
    for record in records:
        model = trained / record["model"]
        if record["pair"] != study.PAIR or record["model_sha256"] != sha(model):
            raise ValueError("Model or market identity mismatch")
        start, stop = record["forecast_start"], record["forecast_end_exclusive"]
        family = record["family"]
        fits, calibration = study.time_contract.split_times(ts, start, study.HORIZON)
        result = (ts >= start) & (ts < stop)
        for key, mask in (("fit", fits), ("cal", calibration)):
            sample = record[key]
            latest = int(ts[mask][-1]) + study.HOUR*study.HORIZON
            partition_end = record["cal"]["first"] if key == "fit" else start
            if (latest != sample["last_mature"] or latest >= partition_end
                    or sample["matrix_sha256"] != study.time_contract.data_hash(ts[mask], x.loc[mask], y[family].loc[mask])):
                raise ValueError(f"Unverified label maturity or training data in {record['fold']}")
        b = xgb.Booster()
        b.load_model(model)
        b.set_param({"device": "cpu", "nthread": 2})
        if b.feature_names != study.FEATURES:
            raise ValueError("This weight has unexpected inputs or feature order")
        cal = b.predict(xgb.DMatrix(x.loc[calibration], feature_names=study.FEATURES, nthread=2))
        score = b.predict(xgb.DMatrix(x.loc[result], feature_names=study.FEATURES, nthread=2))
        archived = forecasts.loc[forecasts.family.eq(family) & forecasts.fold.eq(record["fold"])]
        np.testing.assert_array_equal(archived.signal_ts, ts[result])
        np.testing.assert_allclose(score, archived.score, rtol=0, atol=2e-6)
        max_score_error = max(max_score_error, float(np.max(np.abs(score-archived.score))))
        for name, q in study.QUANTILES.items():
            frozen = record[name]
            actual = float(np.quantile(cal, q, method="higher"))
            max_threshold_error = max(max_threshold_error, abs(frozen-actual))
            decisions[name] += int(np.count_nonzero((score > frozen) != archived.score.gt(frozen)))
        reloads += len(score)
    return dict(
        training_market=study.PAIR, data_file=market_path.name, eth_inputs=0, models_reloaded=len(records),
        validated_features=len(study.FEATURES), cpu_xgboost=xgb.__version__,
        latency_checks=len(records)*2, forward_labels_compared=len(labels)*len(study.TARGETS),
        predictions_reloaded=reloads, max_cpu_abs_score_error=max_score_error,
        max_cpu_abs_threshold_error=max_threshold_error, frozen_threshold_classifications_changed=decisions,
        last_november_calibration_maturity=max(r["cal"]["last_mature"] for r in records
                                               if r["forecast_start"] == study.time_contract.FREEZE),
        manifest_sha256=sha(trained / "manifest.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--market", type=Path, default=study.SOURCE)
    ap.add_argument("--training", type=Path, default=study.OUT)
    args = ap.parse_args()
    validated = verify(args.market, args.training)
    study.time_contract.write_json(args.training / "independent_audit.json", validated)
    print(json.dumps(validated, indent=2))
