"""Train BTC-only v23 research scores from completed BTC-FDUSD candles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import train_v23_channel as time_contract
from v23_channel_geometry import channel_geometry


PAIR = "BTC-FDUSD"
OUT = time_contract.ROOT / "results/backtests/v23_btc_only_20261122/training"
SOURCE = time_contract.OUT / "market/BTCFDUSD_1h.csv.gz"
SOURCE_SHA256 = "292906c74a6599b2da3537787064cf5bc68aedb3ae0431ad3ecf0da4c5a05401"
HOUR, END = time_contract.HOUR, time_contract.END
TARGETS = ("unrecovered", "continuing")
HORIZON = 168
QUANTILES = {"q95": .95, "q975": .975, "q99": .99, "q995": .995}
FEATURES = (
    [f"return_{n}h" for n in (1, 6, 24, 72, 168, 336, 720)]
    + [f"drawdown_{n}h" for n in (24, 168, 336, 720)]
    + [f"trend_efficiency_{n}h" for n in (72, 168, 336)]
    + ["volatility_24h", "vol_ratio_24h_168h", "volume_ratio_24h_168h",
       "channel_slope_168h", "channel_r2_168h", "channel_residual_168h",
       "distance_ema48", "ema48_slope_12h", "distance_ema200", "hours_below_ema200",
       "rebound_from_72h_low", "hours_since_30d_peak", "drawdown_rank_365d", "down_volume_share_168h"]
)
PROTOCOL = {
    "version": "v23-btc-only-1", "pair": PAIR, "market_sha256": SOURCE_SHA256,
    "scope": "Independent BTC market inputs for training, forecast, entry and recovery. The November event was already known and motivated the redesign.",
    "targets": {
        "unrecovered": "Present log drawdown from the last 720 closed-hour highs >= max(.05, 2*std720 hourly log returns*sqrt(24)); at least 120 of the next 168 closes and the final 24-close mean remain below .97 times that fixed high.",
        "continuing": "Same present drawdown filter; at least 120 of the next 168 closes remain below the current close and the final 24-close mean is <= current close times exp(-max(.02, .65*std720 hourly log returns*sqrt(168))).",
    },
    "feature_names": FEATURES, "horizon_hours": HORIZON, "rounds": 160,
    "model_params": time_contract.MODEL_PARAMS, "quantiles": QUANTILES, "quantile_method": "higher",
    "split": "52 chronological folds, 365-day fit, separate 56-day score calibration, labels mature strictly before the next stage. Freeze at Nov 1 00:00 Taipei through Nov 22 17:00.",
    "first_prediction": time_contract.FIRST, "november_freeze": time_contract.FREEZE, "end_exclusive": END,
}


def load_hourly(path):
    data = pd.read_csv(path, float_precision="round_trip").set_index("signal_ts", verify_integrity=True)
    if list(data.columns) != ["open", "high", "low", "close", "volume"] or len(data) < 2:
        raise ValueError("Expected one BTC hourly OHLCV series")
    ts = data.index.to_numpy()
    if not (np.issubdtype(ts.dtype, np.integer) and ts[0] % HOUR == 0 and np.all(np.diff(ts) == HOUR)):
        raise ValueError("BTC hourly candles are not consecutive")
    if (not np.isfinite(data.to_numpy()).all() or (data.volume < 0).any() or (data.low <= 0).any()
            or (data.low > data[["open", "close"]].min(axis=1)).any()
            or (data.high < data[["open", "close"]].max(axis=1)).any()):
        raise ValueError("Invalid BTC candle")
    return data


def btc_features(btc):
    close, high, low, volume = btc.close, btc.high, btc.low, btc.volume
    log = np.log(close)
    change = log.diff()
    data = pd.DataFrame(index=btc.index)
    for n in (1, 6, 24, 72, 168, 336, 720):
        data[f"return_{n}h"] = log.diff(n)
    for n in (24, 168, 336, 720):
        data[f"drawdown_{n}h"] = np.log(close / high.rolling(n).max())
    for n in (72, 168, 336):
        data[f"trend_efficiency_{n}h"] = log.diff(n) / change.abs().rolling(n).sum().clip(lower=1e-12)
    vol = change.rolling(168).std(ddof=0)
    data["volatility_24h"] = change.rolling(24).std(ddof=0)
    data["vol_ratio_24h_168h"] = data.volatility_24h / vol.clip(lower=1e-12)
    data["volume_ratio_24h_168h"] = volume.rolling(24).mean() / volume.rolling(168).mean().clip(lower=1e-12)
    channel = channel_geometry(close)
    data["channel_slope_168h"] = channel.slope_1h
    data["channel_r2_168h"] = channel.r2
    data["channel_residual_168h"] = log - channel.mid_at_close
    ema48 = close.ewm(span=48, adjust=False, min_periods=48).mean()
    ema200 = close.ewm(span=200, adjust=False, min_periods=200).mean()
    data["distance_ema48"] = np.log(close / ema48)
    data["ema48_slope_12h"] = np.log(ema48).diff(12)
    data["distance_ema200"] = np.log(close / ema200)
    below = close.lt(ema200)
    data["hours_below_ema200"] = below.astype(int).groupby((~below).cumsum()).cumsum()
    data["rebound_from_72h_low"] = np.log(close / low.rolling(72).min())
    age = pd.Series(np.nan, index=btc.index)
    if len(btc) >= 720:
        highs = np.lib.stride_tricks.sliding_window_view(high.to_numpy(), 720)
        age.iloc[719:] = np.argmax(highs[:, ::-1], axis=1)
    data["hours_since_30d_peak"] = age
    depth = -data.drawdown_720h
    data["drawdown_rank_365d"] = depth.rolling(365 * 24, min_periods=90 * 24).rank(pct=True, method="average")
    down_volume = volume.where(change.lt(0), 0.0).rolling(168).sum()
    data["down_volume_share_168h"] = down_volume / volume.rolling(168).sum().clip(lower=1e-12)
    return data[FEATURES].dropna()


def labels(btc):
    close = btc.close.to_numpy()
    high = btc.high.rolling(720).max().to_numpy()
    vol = np.log(btc.close).diff().rolling(720).std(ddof=0).to_numpy()
    output = pd.DataFrame(np.nan, index=btc.index, columns=list(TARGETS))
    n = len(btc) - HORIZON
    if n <= 0:
        return output
    current, high, vol = close[:n], high[:n], vol[:n]
    deep = np.log(high / current) >= np.maximum(.05, 2 * vol * np.sqrt(24))
    future = np.lib.stride_tricks.sliding_window_view(close[1:], HORIZON)
    end = future[:, -24:].mean(axis=1)
    reference = .97 * high
    deeper = current * np.exp(-np.maximum(.02, .65 * vol * np.sqrt(HORIZON)))
    neither_recovers = ((future < reference[:, None]).sum(axis=1) >= 120) & (end < reference)
    continues_lower = ((future < current[:, None]).sum(axis=1) >= 120) & (end <= deeper)
    output.iloc[:n] = np.where(np.isfinite(vol[:, None]), deep[:, None] & np.stack(
        [neither_recovers, continues_lower], axis=1), np.nan)
    return output


def verified_source(path):
    if time_contract.sha(path) != SOURCE_SHA256:
        raise ValueError("BTC historical source differs from the fixed market archive")
    market = load_hourly(path)
    if market.index[0] != time_contract.MARKET_START + HOUR or market.index[-1] != END:
        raise ValueError("BTC market archive has different bounds")
    return market


def fit(out, source, target, device, threads):
    import xgboost as xgb

    protocol = json.loads((out / "protocol.json").read_text(encoding="utf8"))
    if protocol != PROTOCOL:
        raise ValueError("Training protocol differs from the predeclared study")
    market = verified_source(source)
    frame = btc_features(market)
    ts = frame.index.to_numpy(dtype="int64")
    values = np.ascontiguousarray(frame, dtype="float32")
    y = labels(market)[target].loc[frame.index].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Missing BTC-only features")
    paths = out / "model" / target
    paths.mkdir(parents=True, exist_ok=False)
    forecasts, records = [], []
    for fold, start, stop in time_contract.fold_windows():
        fit_mask, cal_mask = time_contract.split_times(ts, start, HORIZON)
        forecast_mask = (ts >= start) & (ts < stop)
        if (ts[fit_mask].size != 365*24 - HORIZON
                or ts[cal_mask].size != 56*24 - HORIZON
                or not np.isfinite(y[fit_mask | cal_mask]).all() or len(np.unique(y[fit_mask])) != 2
                or not np.array_equal(ts[forecast_mask], np.arange(start, stop, HOUR))):
            raise ValueError(f"Incomplete BTC training, calibration or forecast at {fold}")

        def matrix(mask, labels_needed=False):
            return xgb.DMatrix(values[mask], label=y[mask] if labels_needed else None,
                               feature_names=FEATURES, nthread=threads)

        fitted = xgb.train(dict(time_contract.MODEL_PARAMS, device=device, nthread=threads),
                           matrix(fit_mask, True), num_boost_round=PROTOCOL["rounds"])
        actual = json.loads(fitted.save_config())["learner"]["generic_param"]["device"]
        if actual != device:
            raise ValueError(f"Expected training device {device}, got {actual}")
        cal, future = matrix(cal_mask), matrix(forecast_mask)
        calibration, scores = fitted.predict(cal), fitted.predict(future)
        threshold = dict(zip(QUANTILES, np.quantile(calibration, list(QUANTILES.values()), method="higher").tolist()))
        model = paths / f"{fold}.ubj"
        fitted.save_model(model)
        loaded = xgb.Booster()
        loaded.load_model(model)
        loaded.set_param(dict(device=device, nthread=threads))
        if loaded.feature_names != FEATURES:
            raise ValueError("Model feature order changed on reload")
        np.testing.assert_array_equal(loaded.predict(cal), calibration)
        np.testing.assert_array_equal(loaded.predict(future), scores)
        forecasts.append(pd.DataFrame(dict(pair=PAIR, family=target, fold=fold,
                                           signal_ts=ts[forecast_mask], score=scores, **threshold)))
        record = dict(pair=PAIR, family=target, fold=fold, forecast_start=start, forecast_end_exclusive=stop,
                      model=model.relative_to(out).as_posix(), model_sha256=time_contract.sha(model),
                      device=device, xgboost=xgb.__version__, **threshold)
        for key, mask in (("fit", fit_mask), ("cal", cal_mask)):
            record[key] = dict(count=int(mask.sum()), positives=int(y[mask].sum()),
                               first=int(ts[mask][0]), last_mature=int(ts[mask][-1])+HOUR*HORIZON,
                               matrix_sha256=time_contract.data_hash(ts[mask], values[mask], y[mask]))
        records.append(record)
    time_contract.save_csv(out / f"{target}_predictions.csv.gz", pd.concat(forecasts, ignore_index=True))
    time_contract.write_json(out / f"{target}_folds.json", records)


def finalize(out):
    records = [record for target in TARGETS for record in json.loads((out / f"{target}_folds.json").read_text())]
    predictions = pd.concat([pd.read_csv(out / f"{target}_predictions.csv.gz", float_precision="round_trip")
                             for target in TARGETS], ignore_index=True)
    expected = list(time_contract.fold_windows())
    for target in TARGETS:
        rows = predictions.loc[predictions.family.eq(target)]
        if not np.array_equal(rows.signal_ts, np.arange(time_contract.FIRST, END, HOUR)):
            raise ValueError(f"Forecast continuity failed for {target}")
        folds = [r for r in records if r["family"] == target]
        if [(r["fold"], r["forecast_start"], r["forecast_end_exclusive"]) for r in folds] != expected:
            raise ValueError("Forecast fold calendar mismatch")
        for r in folds:
            if not (r["fit"]["last_mature"] < r["cal"]["first"] and r["cal"]["last_mature"] < r["forecast_start"]
                    and time_contract.sha(out / r["model"]) == r["model_sha256"]):
                raise ValueError("Failed weights or label-maturity verification")
    time_contract.save_csv(out / "predictions.csv.gz", predictions)
    time_contract.write_json(out / "folds.json", records)
    time_contract.write_json(out / "manifest.json", dict(
        pair=PAIR, fit_count=len(records), score_count=len(predictions), only_market=SOURCE_SHA256,
        protocol_sha256=time_contract.sha(out / "protocol.json"), folds_sha256=time_contract.sha(out / "folds.json"),
        predictions_sha256=time_contract.sha(out / "predictions.csv.gz"),
        trainer_sha256=time_contract.sha(Path(__file__)),
        time_contract_sha256=time_contract.sha(Path(time_contract.__file__)),
        geometry_sha256=time_contract.sha(Path(__file__).with_name("v23_channel_geometry.py"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["seal", "fit", "finalize"])
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--target", choices=TARGETS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.task == "seal":
        path = args.output / "protocol.json"
        if path.exists() and json.loads(path.read_text(encoding="utf8")) != PROTOCOL:
            raise ValueError("Existing protocol has a different identity")
        time_contract.write_json(path, PROTOCOL)
    elif args.task == "fit":
        if args.target is None:
            parser.error("--target is required for fit")
        fit(args.output, args.source, args.target, args.device, args.threads)
    else:
        finalize(args.output)
