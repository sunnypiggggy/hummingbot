"""Second v23 research hypothesis: a seven-day failure to recover a fixed 30-day high."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import train_v23_channel as base


OUT = base.OUT.parent / "regime_training"
FAMILY = "underwater168h"
HORIZON = 168
EXTRA = [
    "hours_since_30d_peak",
    "consecutive_hours_below_sma200",
    "drawdown_rank_365d",
    "down_volume_share_168h",
]
FEATURES = [*base.FEATURES, *EXTRA]
QS = {"q90": 0.9, "q975": 0.975, "q99": 0.99, "q995": 0.995}
PROTOCOL = {
    "version": "v23-second-hypothesis-fixed-peak-recovery-20261122",
    "family": FAMILY,
    "research_context": "Hypothesis was formulated after reviewing the first research round; November is a retrospective stress period.",
    "family_horizons": {FAMILY: HORIZON},
    "first_prediction": base.FIRST,
    "end_exclusive": base.END,
    "november_freeze": base.FREEZE,
    "pairs": base.PAIRS,
    "trailing_fit_days": 365,
    "calibration_days": 56,
    "rounds": 160,
    "model_params": base.MODEL_PARAMS,
    "feature_names": FEATURES,
    "quantiles": QS,
    "quantile_method": "higher",
    "label_rule": "H=max(last 720 closed hourly highs through t inclusive). Require log(H/close_t)>=max(0.05,2*std_720_hourly_log_return(ddof=0)*sqrt(24)); future (t,t+168h] must have >=120 closes strictly below 0.97H and the arithmetic mean of the final 24 closes strictly below that same 0.97H. Otherwise 0; any missing future => NA.",
    "feature_rule": "Reuse existing 168h/720h distance to high. Count hours since the most recent 720h peak and consecutive closed hours below SMA200. Percentile-rank current positive log drawdown against trailing 8760 hours (minimum 2160 valid, mean tie rank including current). 168h down-volume is sum of volume where close<prior close divided by all volume.",
    "split_rule": "Unchanged 52 chronological folds, 168h label maturity strictly before next stage. No labels maturing on or after Nov 1 Taipei are used for November.",
}


def regime_features(market, previous):
    close = market.close
    high = market.high.rolling(720).max()
    age = pd.Series(np.nan, index=market.index)
    if len(market) >= 720:
        windows = np.lib.stride_tricks.sliding_window_view(market.high.to_numpy(), 720)
        age.iloc[719:] = np.argmax(windows[:, ::-1], axis=1)
    below = close < close.rolling(200).mean()
    extras = pd.DataFrame(index=market.index)
    extras[EXTRA[0]] = age
    extras[EXTRA[1]] = below.astype(int).groupby((~below).cumsum()).cumsum()
    depth = np.log(high / close)
    extras[EXTRA[2]] = depth.rolling(365 * 24, min_periods=90 * 24).rank(pct=True, method="average")
    down_vol = market.volume.where(close.lt(close.shift(1)), 0.0)
    extras[EXTRA[3]] = down_vol.rolling(168).sum() / market.volume.rolling(168).sum().replace(0, np.nan)
    return previous.join(extras)[FEATURES].dropna()


def labels(market):
    """Anchor both future tests to the known high at t, including if the high is retaken briefly."""
    high = market.high.rolling(720).max()
    vol = np.log(market.close).diff().rolling(720).std(ddof=0)
    first = np.log(high / market.close).ge(np.maximum(0.05, 2 * vol * np.sqrt(24)))
    close = market.close.to_numpy()
    out = pd.Series(np.nan, index=market.index, name=FAMILY)
    n = len(market) - HORIZON
    if n > 0:
        future = np.lib.stride_tricks.sliding_window_view(close[1:], HORIZON)
        barrier = 0.97 * high.iloc[:n].to_numpy()
        occupied = (future < barrier[:, None]).sum(axis=1) >= 120
        low_end = future[:, -24:].mean(axis=1) < barrier
        known = vol.iloc[:n].notna().to_numpy() & np.isfinite(future).all(axis=1)
        val = first.iloc[:n].to_numpy() & occupied & low_end
        out.iloc[:n] = np.where(known, val, np.nan)
    return out


def prepare(out, old):
    base.write_json(out / "protocol.json", PROTOCOL)
    original = json.loads((old / "source_manifest.json").read_text())["files"]
    reserved = next(base.fold_windows())[1] - (56 + 365) * base.DAY
    files = {}
    for pair in base.PAIRS:
        slug = pair.replace("-", "")
        market_path = f"market/{slug}_1h.csv.gz"
        feature_path = f"features/{slug}.csv.gz"
        for rel in (market_path, feature_path):
            if base.sha(old / rel) != original[rel]:
                raise ValueError("Original market or features changed")
        market = pd.read_csv(old / market_path, float_precision="round_trip").set_index("signal_ts")
        saved = pd.read_csv(old / feature_path, float_precision="round_trip").set_index("signal_ts")
        x = regime_features(market, saved)
        y = labels(market)
        if x.index.min() > reserved or not np.array_equal(
            x.index, np.arange(x.index.min(), base.END + base.HOUR, base.HOUR)
        ):
            raise ValueError("Training prehistory or causal feature coverage is incomplete")
        outcomes = f"labels/{slug}.csv.gz"
        base.save_csv(out / feature_path, x.reset_index())
        base.save_csv(out / outcomes, y.reset_index())
        for rel in (feature_path, outcomes):
            files[rel] = base.sha(out / rel)
    base.write_json(
        out / "source_manifest.json",
        dict(
            files=files,
            original_files=original,
            original_source_manifest_sha256=base.sha(old / "source_manifest.json"),
            experiment_context=PROTOCOL["research_context"],
        ),
    )


def read_data(out, pair):
    slug = pair.replace("-", "")
    m = json.loads((out / "source_manifest.json").read_text())["files"]
    frames = []
    for folder in ("features", "labels"):
        rel = f"{folder}/{slug}.csv.gz"
        if base.sha(out / rel) != m[rel]:
            raise ValueError(f"Input hash mismatch: {rel}")
        frames.append(pd.read_csv(out / rel, float_precision="round_trip").set_index("signal_ts"))
    x, y = frames
    return (
        x.index.to_numpy(),
        np.ascontiguousarray(x[FEATURES], dtype="float32"),
        y[FAMILY].reindex(x.index).to_numpy(),
    )


def train(out, pair, device, threads):
    import xgboost as xgb

    times, x, y = read_data(out, pair)
    slug = pair.replace("-", "")
    folds = []
    predictions = []
    for fold, start, end in base.fold_windows():
        fit, cal = base.split_times(times, start, HORIZON)
        forecast = (times >= start) & (times < end)
        if not (
            np.isfinite(y[fit | cal]).all()
            and len(np.unique(y[fit])) == 2
            and np.array_equal(times[forecast], np.arange(start, end, base.HOUR))
        ):
            raise ValueError(f"Incomplete labels or predictions in {fold}")

        def matrix(mask, with_labels=False):
            return xgb.DMatrix(
                x[mask], label=y[mask] if with_labels else None, feature_names=FEATURES, nthread=threads
            )

        model = xgb.train(
            dict(base.MODEL_PARAMS, device=device, nthread=threads),
            matrix(fit, True),
            num_boost_round=PROTOCOL["rounds"],
        )
        actual = json.loads(model.save_config())["learner"]["generic_param"]["device"]
        if actual != device:
            raise ValueError(f"Unexpected device: {actual}")
        mx_cal, mx_prediction = matrix(cal), matrix(forecast)
        calibration = model.predict(mx_cal)
        scores = model.predict(mx_prediction)
        quantiles = dict(
            zip(QS, np.quantile(calibration, list(QS.values()), method="higher").astype(float).tolist())
        )
        path = out / "artifacts" / slug / FAMILY / f"{fold}.ubj"
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(path)
        loaded = xgb.Booster()
        loaded.load_model(path)
        loaded.set_param(dict(device=device, nthread=threads))
        np.testing.assert_array_equal(loaded.predict(mx_cal), calibration)
        np.testing.assert_array_equal(loaded.predict(mx_prediction), scores)
        predictions.append(
            pd.DataFrame(
                dict(
                    pair=pair, signal_ts=times[forecast], family=FAMILY, score=scores, **quantiles, fold=fold
                )
            )
        )
        record = dict(
            pair=pair,
            family=FAMILY,
            fold=fold,
            fit_cutoff=start,
            forecast_start=start,
            forecast_end_exclusive=end,
            horizon_hours=HORIZON,
            model=path.relative_to(out).as_posix(),
            model_sha256=base.sha(path),
            device=device,
            xgboost_version=xgb.__version__,
            forecast_rows=int(forecast.sum()),
            reload_max_abs=0.0,
            **quantiles,
        )
        for name, mask in (("fit", fit), ("cal", cal)):
            used = times[mask]
            record[name] = dict(
                rows=len(used),
                positives=int(y[mask].sum()),
                first=int(used[0]),
                last=int(used[-1]),
                max_mature=int(used[-1]) + HORIZON * base.HOUR,
                sha256=base.data_hash(used, x[mask], y[mask]),
            )
        folds.append(record)
    base.save_csv(out / f"{slug}_predictions.csv.gz", pd.concat(predictions, ignore_index=True))
    base.write_json(out / f"{slug}_folds.json", folds)


def finalize(out):
    folds = []
    frames = []
    for pair in base.PAIRS:
        slug = pair.replace("-", "")
        frames.append(pd.read_csv(out / f"{slug}_predictions.csv.gz", float_precision="round_trip"))
        folds.extend(json.loads((out / f"{slug}_folds.json").read_text()))
    df = pd.concat(frames).sort_values(["pair", "signal_ts"])
    for pair, g in df.groupby("pair"):
        if not np.array_equal(g.signal_ts, np.arange(base.FIRST, base.END, base.HOUR)):
            raise ValueError("Missing hourly forecast")
    for f in folds:
        if base.sha(out / f["model"]) != f["model_sha256"] or not (
            f["fit"]["max_mature"] < f["cal"]["first"] and f["cal"]["max_mature"] < f["forecast_start"]
        ):
            raise ValueError("Model identity or temporal ordering failed")
    base.save_csv(out / "predictions.csv.gz", df)
    base.write_json(out / "folds.json", folds)
    base.write_json(
        out / "training_manifest.json",
        dict(
            fitted_models=len(folds),
            rows=len(df),
            protocol_sha256=base.sha(out / "protocol.json"),
            predictions_sha256=base.sha(out / "predictions.csv.gz"),
            folds_sha256=base.sha(out / "folds.json"),
            source_manifest_sha256=base.sha(out / "source_manifest.json"),
            script_sha256=base.sha(Path(__file__)),
            base_script_sha256=base.sha(Path(base.__file__)),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["seal", "prepare", "train", "finalize"])
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--source", type=Path, default=base.OUT)
    parser.add_argument("--pair", choices=base.PAIRS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=10)
    args = parser.parse_args()
    if args.action == "seal":
        base.write_json(args.output / "protocol.json", PROTOCOL)
    elif args.action == "prepare":
        prepare(args.output, args.source)
    elif args.action == "train":
        train(args.output, args.pair, args.device, args.threads)
    else:
        finalize(args.output)
