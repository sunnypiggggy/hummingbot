"""Train the isolated v23 BTC weak-market extension."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

import train_v23_btc_only as btc
import train_v23_channel as clock


OUT = clock.ROOT / "results/backtests/v23_btc_persistence_20261122"
OCTOBER = clock.utc("2026-10-01T00:00+08:00")
NOVEMBER = clock.FREEZE
HORIZONS = {"weak72": 72, "weak120": 120}
FEATURES = btc.FEATURES + ["distance_ema96", "ema96_slope_24h", "ema168_slope_24h",
                           "distance_ema336", "rebound_from_168h_low", "under_ema168_share_48h"]
QUANTILES = {"q70": .70, "q85": .85, "q90": .90, "q95": .95}
PROFILES = {
    "narrow": {"entry": "q95", "recovery_hours": 30},
    "balanced": {"entry": "q90", "recovery_hours": 36},
    "extended": {"entry": "q85", "recovery_hours": 48},
}
PROTOCOL = {
    "version": "v23-btc-persistence-1",
    "pair": btc.PAIR,
    "market_sha256": btc.SOURCE_SHA256,
    "feature_names": FEATURES,
    "horizons": HORIZONS,
    "label": (
        "At least two thirds of the next H closes and their final 12-hour average are "
        "below EMA168(t). At least 12 of the H closes are below close(t) by "
        "max(1%, trailing 168-hour log-return volatility times sqrt(24))."
    ),
    "model_params": clock.MODEL_PARAMS,
    "rounds": 160,
    "quantiles": QUANTILES,
    "quantile_method": "higher",
    "profiles": PROFILES,
    "entry_hours": 3,
    "entry": "Close below EMA168 and (EMA48 falling over 24h or close down at least 2% over 24h), with score >= entry quantile.",
    "recovery": "Close at or above EMA96, EMA96 rising over 24h, and score <= q70 in each of the specified completed hours.",
    "latency_seconds": 300,
    "split": "365 days fit, 56 days out-of-fit score calibration; labels mature strictly before the next stage.",
    "first": clock.FIRST,
    "freeze_october": OCTOBER,
    "freeze_november": NOVEMBER,
    "end_exclusive": clock.END,
    "exit": "The existing separate BTC-only 4h-confirmed Grid liquidation remains available. The weak-market extension only pauses new buys in Grid and DCA.",
    "rank": (
        "Lock a single shared BTC parameter set using 1 April through 1 July. "
        "Prefer net non-inferior and smaller drawdown for both portfolios at both costs; "
        "otherwise use the smallest maximum percentage deficit, with deterministic ties. "
        "Test the locked profile on July–October, before November and the two known November legs. "
        "Publish all parameter outcomes. October gaps and November legs are retrospective diagnostics."
    ),
    "scope": "Research replay. No native v22, signed-week, ETH-model, or live changes.",
}


def averages(close):
    return {n: close.ewm(span=n, adjust=False, min_periods=n).mean() for n in (48, 96, 168, 336)}


def features(market):
    price = market.close
    ema = averages(price)
    frame = btc.btc_features(market).assign(
        distance_ema96=np.log(price / ema[96]),
        ema96_slope_24h=np.log(ema[96]).diff(24),
        ema168_slope_24h=np.log(ema[168]).diff(24),
        distance_ema336=np.log(price / ema[336]),
        rebound_from_168h_low=np.log(price / market.low.rolling(168).min()),
        under_ema168_share_48h=price.lt(ema[168]).rolling(48).mean(),
    )
    return frame[FEATURES].dropna()


def outcomes(market, horizon):
    price = market.close.to_numpy()
    anchor = averages(market.close)[168].to_numpy()[:-horizon]
    vol = np.log(market.close).diff().rolling(168).std(ddof=0).to_numpy()[:-horizon]
    bounds = price[:-horizon] * np.exp(-np.maximum(-np.log(.99), vol * np.sqrt(24)))
    next_prices = np.lib.stride_tricks.sliding_window_view(price[1:], horizon)
    low = ((next_prices < anchor[:, None]).sum(axis=1) * 3 >= 2 * horizon)
    weak = low & (next_prices[:, -12:].mean(axis=1) < anchor)
    weak &= (next_prices <= bounds[:, None]).sum(axis=1) >= 12
    labels = pd.Series(np.nan, index=market.index, dtype=float)
    labels.iloc[:-horizon] = np.where(np.isfinite(anchor) & np.isfinite(vol), weak, np.nan)
    return labels


def folds():
    for name, start, stop in clock.fold_windows():
        if start < OCTOBER:
            yield name, start, min(stop, OCTOBER)
    yield "october_asof", OCTOBER, NOVEMBER
    yield "november_asof", NOVEMBER, clock.END


def model_data(market, family):
    frame = features(market)
    stamp = frame.index.to_numpy(dtype=np.int64)
    values = np.ascontiguousarray(frame, dtype=np.float32)
    labels = outcomes(market, HORIZONS[family]).loc[frame.index].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Invalid BTC-only model features")
    return stamp, values, labels


def windows(stamp, labels, family, start, stop):
    horizon = HORIZONS[family]
    fit, cal = clock.split_times(stamp, start, horizon)
    future = (stamp >= start) & (stamp < stop)
    if (fit.sum() != 365 * 24 - horizon or cal.sum() != 56 * 24 - horizon
            or not np.isfinite(labels[fit | cal]).all() or len(np.unique(labels[fit])) != 2
            or not np.array_equal(stamp[future], np.arange(start, stop, clock.HOUR))):
        raise ValueError(f"Invalid partition: {family} {start}")
    return fit, cal, future


def partition(stamp, values, labels, mask, family):
    return dict(count=int(mask.sum()), positives=int(labels[mask].sum()),
                first=int(stamp[mask][0]), last_mature=int(stamp[mask][-1]) + HORIZONS[family] * clock.HOUR,
                matrix_sha256=clock.data_hash(stamp[mask], values[mask], labels[mask]))


def thresholds(calibration):
    return dict(zip(QUANTILES, np.quantile(calibration, list(QUANTILES.values()), method="higher").tolist()))


def fit(out, source, family, device, threads):
    import xgboost as xgb

    if json.loads((out / "protocol.json").read_text(encoding="utf-8")) != PROTOCOL:
        raise ValueError("Model protocol changed")
    stamp, values, labels = model_data(btc.verified_source(source), family)
    model_dir = out / "model" / family
    model_dir.mkdir(parents=True)
    records, predictions = [], []
    for name, start, stop in folds():
        training, calibration, forecast = windows(stamp, labels, family, start, stop)
        fit_matrix = xgb.DMatrix(values[training], label=labels[training], feature_names=FEATURES, nthread=threads)
        model = xgb.train(dict(clock.MODEL_PARAMS, nthread=threads, device=device),
                          fit_matrix, num_boost_round=PROTOCOL["rounds"])
        actual = json.loads(model.save_config())["learner"]["generic_param"]["device"]
        if actual != device:
            raise ValueError(f"Expected training device {device}, got {actual}")
        score = model.inplace_predict(values[forecast])
        levels = thresholds(model.inplace_predict(values[calibration]))
        path = model_dir / f"{name}.ubj"
        model.save_model(path)
        records.append(dict(
            family=family, fold=name, start=start, end=stop, model=path.relative_to(out).as_posix(),
            sha256=clock.sha(path), xgboost=xgb.__version__, device=actual, **levels,
            fit=partition(stamp, values, labels, training, family),
            calibration=partition(stamp, values, labels, calibration, family),
        ))
        predictions.append(pd.DataFrame(dict(
            pair=btc.PAIR, family=family, fold=name, signal_ts=stamp[forecast], score=score, **levels,
        )))
    clock.save_csv(out / f"{family}_predictions.csv.gz", pd.concat(predictions, ignore_index=True))
    clock.write_json(out / f"{family}_folds.json", records)


def verify_family(job):
    import xgboost as xgb

    out, source, family = job
    market = btc.verified_source(source)
    stamp, values, labels = model_data(market, family)
    frame = pd.read_csv(out / f"{family}_predictions.csv.gz", float_precision="round_trip")
    if (not np.array_equal(frame.signal_ts, np.arange(clock.FIRST, clock.END, clock.HOUR))
            or set(frame.pair) != {btc.PAIR} or set(frame.family) != {family}):
        raise ValueError("Forecast identity or time coverage failed")
    records = json.loads((out / f"{family}_folds.json").read_text(encoding="utf-8"))
    for record, (name, start, stop) in zip(records, folds(), strict=True):
        if (record["fold"], record["start"], record["end"]) != (name, start, stop):
            raise ValueError("Model calendar differs")
        path = out / record["model"]
        if record["family"] != family or clock.sha(path) != record["sha256"]:
            raise ValueError("Model identity failed")
        fit_mask, cal_mask, forecast = windows(stamp, labels, family, start, stop)
        check = frame.loc[frame.signal_ts.between(start, stop, inclusive="left")]
        if (not np.array_equal(check.signal_ts, stamp[forecast]) or not check.fold.eq(name).all()
                or record["fit"] != partition(stamp, values, labels, fit_mask, family)
                or record["calibration"] != partition(stamp, values, labels, cal_mask, family)
                or not record["fit"]["last_mature"] < record["calibration"]["first"]
                or not record["calibration"]["last_mature"] < start):
            raise ValueError("Label-maturity or fold audit failed")
        model = xgb.Booster(params={"device": record["device"], "nthread": 2}, model_file=path)
        if model.feature_names != FEATURES:
            raise ValueError("Feature schema differs in reloaded model")
        np.testing.assert_array_equal(model.inplace_predict(values[forecast]), check.score)
        for key, level in thresholds(model.inplace_predict(values[cal_mask])).items():
            np.testing.assert_array_equal(level, record[key])
            np.testing.assert_array_equal(check[key], record[key])
    for cutoff in (clock.FIRST, OCTOBER, NOVEMBER):
        available = features(market.loc[:cutoff]).loc[cutoff].to_numpy(dtype=np.float32)
        np.testing.assert_array_equal(available, values[stamp == cutoff][0])
    return frame, records


def finalize(out, source):
    jobs = [(out, source, family) for family in HORIZONS]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        checked = list(pool.map(verify_family, jobs))
    predictions = pd.concat([frame for frame, _ in checked], ignore_index=True)
    records = [fold for _, family_log in checked for fold in family_log]
    clock.save_csv(out / "predictions.csv.gz", predictions)
    clock.write_json(out / "folds.json", records)
    clock.write_json(out / "manifest.json", dict(
        market_sha256=btc.SOURCE_SHA256, fit_count=len(records), independently_reloaded=len(predictions),
        training_device_counts={name: sum(r["device"] == name for r in records)
                                for name in sorted({r["device"] for r in records})},
        files={name: clock.sha(out / name) for name in ("protocol.json", "predictions.csv.gz", "folds.json")},
        trainer_sha256=clock.sha(Path(__file__)), feature_base_sha256=clock.sha(Path(btc.__file__)),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["seal", "fit", "finalize"])
    parser.add_argument("--output", type=Path, default=OUT / "training")
    parser.add_argument("--source", type=Path, default=btc.SOURCE)
    parser.add_argument("--family", choices=HORIZONS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.task == "seal":
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "protocol.json").open("x", encoding="utf-8") as file:
            json.dump(PROTOCOL, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
    elif args.task == "fit":
        if args.family is None:
            parser.error("--family is required for fit")
        fit(args.output, args.source, args.family, args.device, args.threads)
    else:
        finalize(args.output, args.source)
