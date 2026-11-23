"""Fit the predeclared, causal v23 spot trend continuation research models."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

HOUR = 3600
DAY = 24 * HOUR
PAIRS = ("BTC-FDUSD", "ETH-FDUSD")
HORIZONS = (72, 120)
FAMILIES = {"72h": 72, "120h": 120, "geometry": 48}
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/backtests/v23_channel_20261122/training"
HIST = ROOT / "results/backtests/v22_threshold_research/inputs"
ECON = ROOT / "results/backtests/btc_price_protection_20261122/inputs"


def utc(value):
    return int(pd.Timestamp(value).timestamp())


MARKET_START = utc("2024-01-01T00:00Z")
FIRST = utc("2025-11-10T00:00Z")
FREEZE = utc("2026-11-01T00:00+08:00")
END = utc("2026-11-22T17:00+08:00")
FEATURES = (
    [f"return_{n}h" for n in (1, 6, 24, 72, 168, 336, 720)]
    + [f"drawdown_{n}h" for n in (24, 168, 336, 720)]
    + [f"trend_efficiency_{n}h" for n in (72, 168, 336, 720)]
    + [
        "realized_volatility_24h",
        "volatility_ratio_24h_168h",
        "range_ratio_24h_168h",
        "volume_ratio_24h_168h",
        "relative_return_24h",
        "relative_return_168h",
        "relative_return_720h",
        "correlation_168h",
        "channel_slope_168h",
        "channel_r2_168h",
        "channel_log_residual_168h",
    ]
)
MODEL_PARAMS = dict(
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    max_depth=3,
    eta=0.05,
    min_child_weight=12,
    subsample=1.0,
    colsample_bytree=1.0,
    reg_lambda=5.0,
    max_bin=128,
    seed=233,
)
PROTOCOL = dict(
    version="v23-continuation-20261122-frozen",
    market_start=MARKET_START,
    first_prediction=FIRST,
    end_exclusive=END,
    november_freeze=FREEZE,
    family_horizons=FAMILIES,
    pairs=PAIRS,
    trailing_fit_days=365,
    calibration_days=56,
    model_params=MODEL_PARAMS,
    rounds=160,
    quantiles=[0.90, 0.95, 0.98],
    quantile_method="higher",
    feature_names=FEATURES,
    label_rule="r(t,t+H) <= -max(0.012, 0.7 * realized_vol_168(t)*sqrt(H)) and fraction of next H closes below close(t) >= 0.65",
    geometry_rule="Independently fixed 168h descending channel and 48h future below its midline; see versioned source v23_channel_geometry.py",
    splits="Each Monday 00Z and Nov 1 00 Taipei; mature label strictly before next block. November fixed.",
    feature_timing="signal_ts denotes observable closed hour. All covariates end at t; decisions at t+300s.",
    status="Research only; no tuning from November outcomes.",
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def save_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        index=False,
        float_format="%.17g",
        lineterminator="\n",
        compression={"method": "gzip", "mtime": 0},
    )


def market_history(pair, old_manifest, economic_manifest):
    """Public hourly prehistory joins exactly to complete hours from the hashed execution research candles."""
    import requests

    name = pair.replace("-", "")
    item = next(r for r in old_manifest["evidence"] if r["pair"] == pair)
    left = HIST / item["path"]
    right = ECON / f"{name}_5m.csv.gz"
    if sha(left) != item["sha256"] or sha(right) != economic_manifest["sha256"][right.name]:
        raise ValueError(f"{pair}: pinned market input hash mismatch")
    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    seed = pd.read_csv(left, usecols=cols)
    tail = pd.read_csv(right, usecols=cols, float_precision="round_trip")
    bars = pd.concat([seed[seed.timestamp < tail.timestamp.min()], tail], ignore_index=True)
    if np.any(np.diff(bars.timestamp) != 300):
        raise ValueError(f"{pair}: 5m history has a time gap")
    grouped = bars.groupby(bars.timestamp // HOUR * HOUR)
    completed = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    )
    if not grouped.size().eq(12).all():
        raise ValueError(f"{pair}: partial union hour")
    cursor = MARKET_START
    stop = int(completed.index.min())
    older = []
    with requests.Session() as session:
        while cursor < stop:
            query = dict(
                symbol=name, interval="1h", limit=1000, startTime=cursor * 1000, endTime=stop * 1000 - 1
            )
            for attempt in range(4):
                try:
                    res = session.get("https://api.binance.com/api/v3/klines", params=query, timeout=(8, 35))
                    res.raise_for_status()
                    raw = res.json()
                    break
                except requests.RequestException:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
            if not raw or raw[0][0] != cursor * 1000:
                raise ValueError(f"{pair}: missing public hour at {cursor}")
            for r in raw:
                if int(r[6]) + 1 != int(r[0]) + HOUR * 1000:
                    raise ValueError(f"{pair}: malformed public hour")
                older.append([int(r[0]) // 1000, *map(float, r[1:6])])
            cursor = older[-1][0] + HOUR
    early = pd.DataFrame(older, columns=cols).set_index("timestamp")
    result = pd.concat([early, completed])
    if not np.array_equal(result.index, np.arange(MARKET_START, END, HOUR)):
        raise ValueError(f"{pair}: missing public history or incomplete end")
    result.index = result.index + HOUR
    result.index.name = "signal_ts"
    return result.reset_index()


def features(own, peer):
    from v23_channel_geometry import channel_geometry

    if not own.index.equals(peer.index):
        raise ValueError("cross-asset features need matching hourly timestamps")
    log = np.log(own.close)
    other = np.log(peer.close)
    ret = log.diff()
    feat = pd.DataFrame(index=own.index)
    for n in (1, 6, 24, 72, 168, 336, 720):
        feat[f"return_{n}h"] = log.diff(n)
    for n in (24, 168, 336, 720):
        feat[f"drawdown_{n}h"] = np.log(own.close / own.high.rolling(n).max())
    for n in (72, 168, 336, 720):
        feat[f"trend_efficiency_{n}h"] = log.diff(n) / ret.abs().rolling(n).sum().clip(lower=1e-12)
    vol = ret.rolling(168).std(ddof=0)
    feat["realized_volatility_24h"] = ret.rolling(24).std(ddof=0)
    feat["volatility_ratio_24h_168h"] = feat.realized_volatility_24h / vol.clip(lower=1e-12)
    for src, key in [(np.log(own.high / own.low), "range"), (own.volume, "volume")]:
        feat[f"{key}_ratio_24h_168h"] = src.rolling(24).mean() / src.rolling(168).mean().clip(lower=1e-12)
    for n in (24, 168, 720):
        feat[f"relative_return_{n}h"] = log.diff(n) - other.diff(n)
    feat["correlation_168h"] = ret.rolling(168).corr(other.diff())
    channel = channel_geometry(own.close)
    feat["channel_slope_168h"] = channel.slope_1h
    feat["channel_r2_168h"] = channel.r2
    feat["channel_log_residual_168h"] = log - channel.mid_at_close
    return feat[FEATURES].dropna(), vol


def labels(close, vol, horizon):
    log = np.log(close)
    at_end = log.shift(-horizon)
    underwater = sum(log.shift(-k).lt(log).astype(int) for k in range(1, horizon + 1))
    required = np.maximum(0.012, 0.7 * vol * np.sqrt(horizon))
    outcomes = ((at_end - log).le(-required) & underwater.ge(0.65 * horizon)).astype(float)
    return outcomes.where(at_end.notna() & vol.notna())


def fold_windows():
    t = FIRST
    while t < END:
        stop = min(t + 7 * DAY, FREEZE) if t < FREEZE else END
        yield f"w{pd.Timestamp(t,unit='s',tz='UTC'):%Y%m%dT%H%M}", t, stop
        t = stop


def split_times(ts, cutoff, horizon):
    cal_start = cutoff - 56 * DAY
    fit_start = cal_start - 365 * DAY
    mature = ts + horizon * HOUR
    fit = (ts >= fit_start) & (mature < cal_start)
    cal = (ts >= cal_start) & (mature < cutoff)
    return fit, cal


def prepare(out):
    from concurrent.futures import ThreadPoolExecutor

    write_json(out / "protocol.json", PROTOCOL)
    old = json.loads((HIST / "market_data_manifest.json").read_text())
    econ = json.loads((ECON / "input_manifest.json").read_text())
    if (out / "source_manifest.json").is_file():
        verified = json.loads((out / "source_manifest.json").read_text())
        market = {}
        for pair in PAIRS:
            rel = f"market/{pair.replace('-','')}_1h.csv.gz"
            if sha(out / rel) != verified["files"][rel]:
                raise ValueError("Existing hourly input is modified")
            market[pair] = pd.read_csv(out / rel, float_precision="round_trip")
    else:
        with ThreadPoolExecutor(2) as pool:
            market = dict(zip(PAIRS, pool.map(lambda p: market_history(p, old, econ), PAIRS)))
    for pair, frame in market.items():
        slug = pair.replace("-", "")
        save_csv(out / "market" / f"{slug}_1h.csv.gz", frame)
        other = next(p for p in PAIRS if p != pair)
        x, _ = features(frame.set_index("signal_ts"), market[other].set_index("signal_ts"))
        if not np.array_equal(x.index, np.arange(x.index.min(), END + HOUR, HOUR)):
            raise ValueError("A missing hourly feature breaks the historical chain")
        save_csv(out / "features" / f"{slug}.csv.gz", x.reset_index())
    files = list((out / "market").glob("*.gz")) + list((out / "features").glob("*.gz"))
    write_json(
        out / "source_manifest.json",
        {
            "files": {p.relative_to(out).as_posix(): sha(p) for p in files},
            "source_5m_seed_sha256": sha(HIST / "market_data_manifest.json"),
            "source_economic_sha256": sha(ECON / "input_manifest.json"),
            "prehistory_source": "Binance spot public klines, 1h closed UTC bars, 2024-01-01 to 2025-07-11",
            "feature_cutoff": "Only own and peer bars closed at signal_ts are included.",
        },
    )


def data_hash(ts, matrix, outcomes):
    digest = hashlib.sha256()
    for a, dtype in ((ts, "<i8"), (matrix, "<f4"), (outcomes, "<f4")):
        digest.update(np.ascontiguousarray(a, dtype=dtype).tobytes())
    return digest.hexdigest()


def train_pair(out, pair, device, threads):
    import xgboost as xgb
    from v23_channel_geometry import geometry_targets

    slug = pair.replace("-", "")
    expected = json.loads((out / "source_manifest.json").read_text())["files"]
    for rel, digest in expected.items():
        if sha(out / rel) != digest:
            raise ValueError(f"Research input hash mismatch: {rel}")
    feat = pd.read_csv(out / "features" / f"{slug}.csv.gz", float_precision="round_trip").set_index(
        "signal_ts"
    )
    market = pd.read_csv(out / "market" / f"{slug}_1h.csv.gz", float_precision="round_trip").set_index(
        "signal_ts"
    )
    close = market.close
    vol = np.log(close).diff().rolling(168).std(ddof=0)
    x = np.ascontiguousarray(feat[FEATURES], dtype=np.float32)
    ts = feat.index.to_numpy(dtype=np.int64)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite training features")
    geometry = geometry_targets(close)
    if not geometry.index.equals(close.index):
        raise ValueError("Unexpected geometry target index")
    params = dict(MODEL_PARAMS, device=device, nthread=threads)
    series = {
        family: (geometry if family == "geometry" else labels(close, vol, horizon)).reindex(feat.index)
        for family, horizon in FAMILIES.items()
    }
    results, audit = [], []
    for fold, cutoff, stop in fold_windows():
        for family, horizon in FAMILIES.items():
            y = series[family].to_numpy()
            train, cal = split_times(ts, cutoff, horizon)
            valid_label = np.isfinite(y)
            train &= valid_label
            cal &= valid_label
            validation = (ts >= cutoff) & (ts < stop)
            if not np.array_equal(ts[validation], np.arange(cutoff, stop, HOUR)):
                raise ValueError("Forecast feature coverage incomplete")
            if len(np.unique(y[train])) != 2 or not cal.any():
                raise ValueError(f"{pair} {family} {fold}: insufficient fit or calibration data")

            def matrix(mask, with_y=False):
                return xgb.DMatrix(
                    x[mask], label=y[mask] if with_y else None, feature_names=FEATURES, nthread=threads
                )

            development = matrix(train, True)
            model = xgb.train(params, development, num_boost_round=PROTOCOL["rounds"])
            config = json.loads(model.save_config())["learner"]
            actual_device = config["generic_param"]["device"]
            if actual_device != device:
                raise RuntimeError(f"requested {device} but actually fitted {actual_device}")
            calibration = matrix(cal)
            inference = matrix(validation)
            cal_scores = model.predict(calibration)
            scores = model.predict(inference)
            thresholds = np.quantile(cal_scores, PROTOCOL["quantiles"], method="higher").astype(float)
            path = out / "artifacts" / slug / family / f"{fold}.ubj"
            path.parent.mkdir(parents=True, exist_ok=True)
            model.save_model(path)
            loaded = xgb.Booster(params={"device": device, "nthread": threads})
            loaded.load_model(path)
            loaded.set_param({"device": device, "nthread": threads})
            restored = loaded.predict(inference)
            np.testing.assert_array_equal(restored, scores)
            np.testing.assert_array_equal(loaded.predict(calibration), cal_scores)
            quantiles = dict(zip(("q90", "q95", "q98"), thresholds.tolist()))
            record = dict(
                pair=pair,
                family=family,
                fold=fold,
                fit_cutoff=cutoff,
                forecast_start=cutoff,
                forecast_end_exclusive=stop,
                horizon_hours=horizon,
                model=path.relative_to(out).as_posix(),
                model_sha256=sha(path),
                device=actual_device,
                xgboost_version=xgb.__version__,
                feature_sha256=expected[f"features/{slug}.csv.gz"],
                forecast_rows=len(scores),
                reload_max_abs=float(np.max(np.abs(scores - restored))),
                **quantiles,
            )
            for key, mask in (("fit", train), ("cal", cal)):
                times = ts[mask]
                record[key] = dict(
                    rows=len(times),
                    positives=int(y[mask].sum()),
                    first=int(times[0]),
                    last=int(times[-1]),
                    max_mature=int(times[-1]) + horizon * HOUR,
                    sha256=data_hash(times, x[mask], y[mask]),
                )
            audit.append(record)
            results.append(
                pd.DataFrame(
                    {
                        "pair": pair,
                        "signal_ts": ts[validation],
                        "family": family,
                        "score": restored,
                        **quantiles,
                        "fold": fold,
                    }
                )
            )
        print(f"{pair} {fold} complete", flush=True)
    save_csv(out / f"{slug}_predictions.csv.gz", pd.concat(results, ignore_index=True))
    write_json(out / f"{slug}_folds.json", audit)


def finalize(out):
    results = []
    folds = []
    for pair in PAIRS:
        slug = pair.replace("-", "")
        results.append(pd.read_csv(out / f"{slug}_predictions.csv.gz", float_precision="round_trip"))
        folds.extend(json.loads((out / f"{slug}_folds.json").read_text()))
    predictions = pd.concat(results, ignore_index=True).sort_values(["pair", "family", "signal_ts"])
    for _, g in predictions.groupby(["pair", "family"]):
        if not np.array_equal(g.signal_ts, np.arange(FIRST, END, HOUR)):
            raise ValueError("Gap in published out-of-sample predictions")
    if not predictions.groupby(["pair", "family"]).ngroups == len(PAIRS) * len(FAMILIES):
        raise ValueError("Missing forecast family")
    for f in folds:
        if sha(out / f["model"]) != f["model_sha256"] or not (
            f["fit"]["max_mature"] < f["cal"]["first"] and f["cal"]["max_mature"] < f["forecast_start"]
        ):
            raise ValueError(f"Model or temporal integrity failed: {f['fold']}")
    save_csv(out / "predictions.csv.gz", predictions)
    write_json(out / "folds.json", folds)
    write_json(
        out / "training_manifest.json",
        {
            "protocol_sha256": sha(out / "protocol.json"),
            "source_manifest_sha256": sha(out / "source_manifest.json"),
            "folds_sha256": sha(out / "folds.json"),
            "predictions_sha256": sha(out / "predictions.csv.gz"),
            "rows": len(predictions),
            "fitted_models": len(folds),
            "source_code_sha256": sha(Path(__file__)),
            "geometry_code_sha256": sha(Path(__file__).with_name("v23_channel_geometry.py")),
            "device_by_pair": {p: sorted({f["device"] for f in folds if f["pair"] == p}) for p in PAIRS},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train", "finalize"])
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--pair", choices=PAIRS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    elif args.action == "train":
        train_pair(args.output, args.pair, args.device, args.threads)
    else:
        finalize(args.output)
