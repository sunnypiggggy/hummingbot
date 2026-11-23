"""Independently audit chronological model evidence and simulated spot-account outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


HOUR = 3600
DAY = 24 * HOUR
BAR = 300
ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/backtests/v23_channel_20261122"
BASELINE = ROOT / "results/backtests/btc_price_protection_20261122"
PAIRS = ("BTC-FDUSD", "ETH-FDUSD")
HORIZONS = {"72h": 72, "120h": 120, "geometry": 48}
STRATEGIES = {"grid": (420.0, 20.0), "dca": (380.0, 0.0)}


def tt(s):
    return int(pd.Timestamp(s, tz="Asia/Taipei").timestamp())


FIRST = tt("2025-11-10 08:00")
START = tt("2025-11-27 17:00")
JUL = tt("2026-07-01 17:00")
OCT = tt("2026-10-23 17:00")
FREEZE = tt("2026-11-01 00:00")
END = tt("2026-11-22 17:00")
WINDOWS = {
    "development": (START, JUL),
    "holdout": (JUL, OCT),
    "pre_incident": (START, OCT),
    "pre_nov": (START, FREEZE),
    "november": (FREEZE, END),
}
DROPS = {
    "nov12": (tt("2026-11-12 10:00"), tt("2026-11-15 10:00")),
    "nov18": (tt("2026-11-18 14:00"), tt("2026-11-21 14:00")),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frame(path):
    return pd.read_csv(path, float_precision="round_trip")


def file_sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def hourly_index(df):
    ts = df.index.to_numpy()
    require(
        len(ts) > 0 and np.issubdtype(ts.dtype, np.integer) and (ts % HOUR == 0).all() and (np.diff(ts) == HOUR).all(),
        "hourly gap, duplicate or alignment",
    )


def label_outcomes(close, family):
    """Directly evaluate each trailing/future window with complete hourly price evidence."""
    hourly_index(close)
    log_price = np.log(close.to_numpy(dtype=float))
    require(np.isfinite(log_price).all(), "invalid close")
    result = pd.Series(np.nan, index=close.index)
    horizon = HORIZONS[family]
    if len(log_price) < 169 + horizon:
        return result
    windows = np.lib.stride_tricks.sliding_window_view(log_price, 169 + horizon)
    history, current, future = windows[:, :169], windows[:, 168], windows[:, 169:]
    vol = np.diff(history, axis=1).std(axis=1)
    if family == "geometry":
        past = history[:, -168:]
        centered = past - past.mean(axis=1, keepdims=True)
        x = np.arange(168) - 83.5
        slope = (centered @ x) / (x @ x)
        tss = (centered * centered).sum(axis=1)
        r2 = np.divide(slope**2 * (x @ x), tss, out=np.zeros_like(tss), where=tss > 1e-15)
        mid = past.mean(axis=1) + 83.5 * slope
        downward = (167 * slope <= -np.maximum(np.log(1.025), 0.65 * vol * np.sqrt(168))) & (r2 >= 0.25)
        labels = downward & ((future < mid[:, None]).sum(axis=1) >= 32)
        labels &= future[:, -12:].mean(axis=1) <= mid + 24 * slope
    else:
        barrier = np.maximum(0.012, 0.7 * vol * np.sqrt(horizon))
        labels = future[:, -1] - current <= -barrier
        labels &= (future < current[:, None]).sum(axis=1) >= 0.65 * horizon
    result.iloc[168 : len(result) - horizon] = labels.astype(float)
    return result


def feature_row(prices, peer):
    """Use a single time prefix, with direct finite windows independent of the training pipeline."""
    c = np.log(prices.close.to_numpy())
    p = np.log(peer.close.to_numpy())
    r, other = np.diff(c), np.diff(p)
    features = {f"return_{n}h": c[-1] - c[-1 - n] for n in (1, 6, 24, 72, 168, 336, 720)}
    for n in (24, 168, 336, 720):
        features[f"drawdown_{n}h"] = c[-1] - np.log(prices.high.iloc[-n:].max())
    for n in (72, 168, 336, 720):
        features[f"trend_efficiency_{n}h"] = (c[-1] - c[-n - 1]) / max(np.abs(r[-n:]).sum(), 1e-12)
    features["realized_volatility_24h"] = r[-24:].std()
    features["volatility_ratio_24h_168h"] = r[-24:].std() / max(r[-168:].std(), 1e-12)
    for name, arr in (("range", np.log(prices.high / prices.low)), ("volume", prices.volume)):
        features[f"{name}_ratio_24h_168h"] = arr.iloc[-24:].mean() / max(arr.iloc[-168:].mean(), 1e-12)
    for n in (24, 168, 720):
        features[f"relative_return_{n}h"] = (c[-1] - c[-n - 1]) - (p[-1] - p[-n - 1])
    features["correlation_168h"] = np.corrcoef(r[-168:], other[-168:])[0, 1]
    centered = c[-168:] - np.mean(c[-168:])
    time = np.arange(168) - 83.5
    slope = np.dot(centered, time) / np.dot(time, time)
    variation = np.dot(centered, centered)
    features["channel_slope_168h"] = slope
    features["channel_r2_168h"] = slope**2 * np.dot(time, time) / variation if variation > 1e-15 else 0.0
    features["channel_log_residual_168h"] = c[-1] - (c[-168:].mean() + 83.5 * slope)
    return features


def split_labels(y, cutoff, horizon):
    ready = y.index + horizon * HOUR
    cal_start = cutoff - 56 * DAY
    fit = y[(y.index >= cal_start - 365 * DAY) & (ready < cal_start)]
    cal = y[(y.index >= cal_start) & (ready < cutoff)]
    require(len(fit) > 0 and len(cal) > 0 and fit.notna().all() and cal.notna().all(), "unsettled training label")
    return fit, cal


def episode_coverage(hourly, start, end):
    hourly_index(hourly)
    require(hourly.dtype == bool, "gate is not boolean")
    opens = np.arange(start, end, BAR)
    source = (opens - BAR) // HOUR * HOUR
    require(
        hourly.index.isin([source[0], source[-1]]).sum() == len(set([source[0], source[-1]])),
        "incident missing hourly state",
    )
    active = hourly.loc[source].to_numpy()
    first = int(opens[active][0]) if active.any() else None
    return {
        "first_effective": first,
        "active_hours": active.sum().item() * BAR / HOUR,
        "captured": bool(first is not None and first <= start + DAY and active.sum() * BAR >= 36 * HOUR),
    }


def marks(data, reserve, start, end):
    ts = data["ts"]
    i, j = ts.searchsorted([start, end])
    require(i < j < len(ts) and ts[i] == start and ts[j] == end, "evaluation boundary missing")
    sl = slice(i, j + 1)
    eq = reserve + data["BTC_equity"][sl] + data["ETH_equity"][sl]
    exposure = data["BTC_base"][i + 1 : j + 1] * data["BTC_price"][i + 1 : j + 1]
    require(
        np.isfinite(eq).all() and eq.min() > 0 and np.isfinite(exposure).all() and np.all(exposure >= -1e-9),
        "invalid portfolio or exposure",
    )
    return dict(
        net_pnl=float(eq[-1] - eq[0]),
        max_drawdown_pct=float(100 * (1 - eq / np.maximum.accumulate(eq)).max()),
        btc_exposure_mean_quote=float(exposure.mean()),
    )


def fold_schedule():
    start = FIRST
    while start < END:
        stop = min(start + 7 * DAY, FREEZE) if start < FREEZE else END
        yield start, stop
        start = stop


def check_partition(meta, x, y, horizon):
    times = y.index.to_numpy()
    arrays = [times.astype("<i8"), x.loc[times].to_numpy(dtype="<f4"), y.to_numpy(dtype="<f4")]
    actual = hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)).hexdigest()
    facts = dict(
        first=int(times[0]),
        last=int(times[-1]),
        max_mature=int(times[-1]) + horizon * HOUR,
        rows=len(times),
        positives=int(y.sum()),
        sha256=actual,
    )
    require(all(meta[k] == v for k, v in facts.items()), "fit/calibration observations, labels or matrix hash differ")


def audit_training(root, device="cpu", *, regime=False, original_training=None):
    import xgboost as xgb

    families = {"underwater168h": 168} if regime else HORIZONS
    quantiles = (
        {"q90": 0.9, "q975": 0.975, "q99": 0.99, "q995": 0.995} if regime else {"q90": 0.9, "q95": 0.95, "q98": 0.98}
    )
    if regime:
        from audit_v23_regime import regime_features_at, underwater_target

    meta = json_file(root / "training_manifest.json")
    for name, key in (("source_manifest", "source_manifest"), ("protocol", "protocol"), ("folds", "folds")):
        require(file_sha(root / f"{name}.json") == meta[f"{key}_sha256"], f"{name} changed")
    require(file_sha(root / "predictions.csv.gz") == meta["predictions_sha256"], "prediction file changed")
    sources = json_file(root / "source_manifest.json")["files"]
    for rel, expected in sources.items():
        require(file_sha(root / rel) == expected, f"research source changed: {rel}")
    protocol = json_file(root / "protocol.json")
    require(
        protocol["november_freeze"] == FREEZE
        and protocol["first_prediction"] == FIRST
        and protocol["end_exclusive"] == END
        and protocol["family_horizons"] == families
        and protocol["quantiles"] == (quantiles if regime else list(quantiles.values()))
        and protocol["quantile_method"] == "higher",
        "unexpected training protocol",
    )
    predictions = frame(root / "predictions.csv.gz")
    rec = pd.DataFrame(json_file(root / "folds.json")).set_index(
        ["pair", "family", "forecast_start"], verify_integrity=True
    )
    expected = set(product(PAIRS, families, (start for start, _ in fold_schedule())))
    require(set(rec.index) == expected and len(rec) == meta["fitted_models"], "missing/extra fold")
    require(
        len(predictions) == len(PAIRS) * len(families) * (END - FIRST) // HOUR == meta["rows"], "prediction coverage"
    )
    market_dir = (original_training or root.parent / "training") if regime else root
    if regime:
        inputs = json_file(root / "source_manifest.json")
        require(
            file_sha(market_dir / "source_manifest.json") == inputs["original_source_manifest_sha256"],
            "original price snapshot changed",
        )
        for name, digest in inputs["original_files"].items():
            require(file_sha(market_dir / name) == digest, "original market or features changed")
    market = {
        p: frame(market_dir / "market" / (p.replace("-", "") + "_1h.csv.gz")).set_index("signal_ts") for p in PAIRS
    }
    max_error, max_quantile_error, checked_rows, exact_predictions = 0.0, 0.0, 0, 0
    threshold_cross_differences = dict.fromkeys(quantiles, 0)
    source_devices = set()
    tail_labels = {}
    for pair in PAIRS:
        own = market[pair]
        hourly_index(own)
        peer = market[next(p for p in PAIRS if p != pair)]
        require(own.index.equals(peer.index) and own.index[-1] == END, "incompatible UTC market clocks")
        x = frame(root / "features" / (pair.replace("-", "") + ".csv.gz")).set_index("signal_ts")
        hourly_index(x)
        require(list(x.columns) == protocol["feature_names"] and x.index[-1] == END, "feature layout")
        probes = sorted(set(x.index[::337]) | {start for start, _ in fold_schedule()})
        for t in probes:
            computed = feature_row(own.loc[t - 720 * HOUR : t], peer.loc[t - 720 * HOUR : t])
            if regime:
                computed.update(regime_features_at(own.loc[:t]))
            require(set(computed) == set(x.columns), "unexpected feature, cannot prove causality")
            np.testing.assert_allclose(x.loc[t], [computed[k] for k in x.columns], rtol=1e-8, atol=1e-9)
        for family, horizon in families.items():
            if regime:
                uncut = underwater_target(own)
                stored = frame(root / "labels" / (pair.replace("-", "") + ".csv.gz")).set_index("signal_ts")[family]
                pd.testing.assert_series_equal(uncut, stored, check_names=False, check_exact=True)
                y = uncut.reindex(x.index)
            else:
                y = label_outcomes(own.close, family).reindex(x.index)
            require(y.tail(horizon).isna().all(), "immature label at study end")
            pred = predictions[(predictions.pair == pair) & (predictions.family == family)].set_index("signal_ts")
            require(np.array_equal(pred.index, np.arange(FIRST, END, HOUR)), "missing, duplicate or late forecast")
            tail_labels[f"{pair}/{family}"] = {}
            for cutoff, stop in fold_schedule():
                r = rec.loc[(pair, family, cutoff)]
                block = pred.loc[cutoff : stop - HOUR]
                fold = "w" + pd.Timestamp(cutoff, unit="s", tz="UTC").strftime("%Y%m%dT%H%M")
                require(
                    r.fit_cutoff == cutoff
                    and r.forecast_end_exclusive == stop
                    and r.fold == fold
                    and r.horizon_hours == horizon
                    and (block.fold == fold).all()
                    and r.forecast_rows == len(block),
                    "fold used outside its prediction period",
                )
                fit, cal = split_labels(y, cutoff, horizon)
                for kind, labels in (("fit", fit), ("cal", cal)):
                    check_partition(r[kind], x, labels, horizon)
                if cutoff == FREEZE:
                    tail_labels[f"{pair}/{family}"] = {
                        "fit_positive": int(fit.sum()),
                        "fit_total": len(fit),
                        "cal_positive": int(cal.sum()),
                        "cal_total": len(cal),
                        "fit_positive_runs": int((fit.eq(1) & fit.shift().ne(1)).sum()),
                    }
                path = root / "artifacts" / pair.replace("-", "") / family / f"{fold}.ubj"
                require(
                    root / r.model == path and file_sha(path) == r.model_sha256 and r.reload_max_abs == 0,
                    "persisted model identity/reload mismatch",
                )
                booster = xgb.Booster(params={"nthread": 1})
                booster.load_model(path)
                booster.set_param({"device": device, "nthread": 1})

                def predict(idx):
                    batch = xgb.DMatrix(x.loc[idx].to_numpy(dtype="float32"), feature_names=list(x.columns), nthread=1)
                    return booster.predict(batch).astype(float)

                scores = predict(block.index)
                targets = block.score.to_numpy()
                error = np.abs(scores - targets)
                levels = np.quantile(predict(cal.index), list(quantiles.values()), method="higher")
                published = np.array([r[k] for k in quantiles])
                actual_device = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
                require(actual_device == device, "requested independent predictor device is unavailable")
                source_devices.add(r.device)
                for k, q, trained in zip(quantiles, levels, published):
                    compare = np.greater if regime else np.greater_equal
                    threshold_cross_differences[k] += int(
                        np.count_nonzero(compare(scores, q) != compare(targets, trained))
                    )
                require(
                    np.isfinite(scores).all()
                    and np.isfinite(targets).all()
                    and (error <= 2e-6).all()
                    and np.all(np.abs(levels - published) <= 2e-6),
                    "independent UBJ reload differed",
                )
                require((block[list(quantiles)].to_numpy() == published).all(), "forecast calibration is not frozen")
                max_error = max(max_error, float(error.max()))
                max_quantile_error = max(max_quantile_error, float(np.abs(levels - published).max()))
                exact_predictions += int((error == 0).sum())
                checked_rows += len(block)
    return {
        "folds_verified": len(rec),
        "forecast_rows_reloaded": checked_rows,
        "forecast_rows_bit_equal": exact_predictions,
        "reload_device": device,
        "reload_xgboost": xgb.__version__,
        "trained_devices": sorted(source_devices),
        "independent_predict_max_abs_error": max_error,
        "calibration_quantiles_max_abs_error": max_quantile_error,
        "cross_backend_threshold_comparisons_different": threshold_cross_differences,
        "reload_abs_tolerance": 2e-6,
        "independent_label_and_matrix_sha256_checks": 2 * len(rec),
        "feature_check": "Recomputed each feature from hourly prices truncated at every weekly boundary and every 337th eligible hour.",
        "november_frozen_label_counts": tail_labels,
        "training_manifest_sha256": file_sha(root / "training_manifest.json"),
    }


def gate_ids():
    return [
        (f"{f}_{q}_{m}", f, q, m)
        for f in HORIZONS
        for q in ("q90", "q95", "q98")
        for m in (("plain",) if f == "geometry" else ("plain", "channel", "cross_asset"))
    ]


def independent_switch(scores, eligible, q, method):
    """Use explicit entry/recovery counters with a fresh count at each trained fold."""
    hot, cold, entered, prev = 0, 0, None, None
    states = []
    for t, fold, score, high, low, permit in zip(
        scores.index, scores.fold, scores.score, scores[q], scores.q90, eligible
    ):
        if fold != prev:
            hot = cold = 0
        prev = fold
        if entered is None:
            hot = hot + 1 if score >= high and (method != "channel" or permit) else 0
            if hot >= 2 and permit:
                entered, hot, cold = t, 0, 0
        else:
            cold = cold + 1 if score < low else 0
            if cold >= 6 and t >= entered + DAY:
                entered, hot, cold = None, 0, 0
        states.append(entered is not None)
    return pd.Series(states, index=scores.index)


def audit_gates(study, baseline):
    pred = frame(study / "training/predictions.csv.gz")
    signals = frame(study / "economics/signals.csv.gz")
    native = frame(baseline / "inputs/hourly.csv.gz")
    native = native.loc[native.arm.eq("A")].set_index(["pair", "signal_ts"]).risk_off
    market = frame(study / "training/market/BTCFDUSD_1h.csv.gz").set_index("signal_ts")
    ema = market.close.ewm(span=168, adjust=False, min_periods=168).mean()
    below = market.close < ema
    channel = below & (ema < ema.shift(24)) & (below.rolling(72).sum() >= 48)
    state_by_gate = {}
    count = 0
    for gate, f, q, m in gate_ids():
        for p in PAIRS if m == "plain" else PAIRS[:1]:
            scores = pred[(pred.pair == p) & (pred.family == f)].set_index("signal_ts")
            eligible = np.ones(len(scores), dtype=bool)
            if m == "channel":
                eligible = channel.loc[scores.index].to_numpy()
            if m == "cross_asset":
                eligible = native.loc["ETH-FDUSD"].reindex(scores.index).eq(True).to_numpy()
            expected = independent_switch(scores, eligible, q, m)
            signed = scores.index.intersection(native.loc[p].index)
            sig = signals.loc[(signals.pair == p) & (signals.gate_id == gate)].set_index("signal_ts")
            hourly_index(sig)
            np.testing.assert_array_equal(sig.index, signed)
            for key in ("score", "fold", "q90", "q95", "q98"):
                np.testing.assert_array_equal(sig[key], scores.loc[signed, key])
            np.testing.assert_array_equal(sig.first_eligible_ts, signed + BAR)
            if "confirmation_eligible" in sig:
                np.testing.assert_array_equal(
                    sig.confirmation_eligible, pd.Series(eligible, index=scores.index).loc[signed]
                )
            np.testing.assert_array_equal(sig.v23_active, expected.loc[signed])
            np.testing.assert_array_equal(sig.native_risk_off, native.loc[p].loc[signed])
            active = expected.loc[signed] & (p == PAIRS[0])
            np.testing.assert_array_equal(sig.applied_v23, active)
            np.testing.assert_array_equal(sig.combined_risk_off, active | native.loc[p].loc[signed])
            count += len(sig)
            if p == PAIRS[0]:
                state_by_gate[gate] = sig.assign(incremental=active & ~sig.native_risk_off)
    require(count == len(signals), "unknown or duplicated scored gate")
    return state_by_gate, count


def candidate_scores(development, configs=None, *, sensitivity=("q90",)):
    """Selection has no post-July rows, incident flags or retrospective ranking inputs."""
    require(set(development.period) == {"development"}, "selection received a later outcome")
    indexed = development.set_index(["strategy", "gate_id", "action", "cost"], verify_integrity=True)
    rows = []
    for gate, _, q, _ in gate_ids() if configs is None else configs:
        for a, b in product(("pause", "exit"), repeat=2):
            scores = {}
            for cost in (2, 4):
                normal, gains, draws, used = [], [], [], []
                for s, action in (("grid", a), ("dca", b)):
                    r = indexed.loc[(s, gate, action, cost)]
                    ref = indexed.loc[(s, "native", "none", cost)]
                    pnl = r.net_pnl - ref.net_pnl
                    dd = ref.max_drawdown_pct - r.max_drawdown_pct
                    normal.append(pnl >= -1e-9 and dd >= -1e-9)
                    gains.append(100 * pnl / STRATEGIES[s][0])
                    draws.append(dd)
                    used.append(r.incremental)
                scores[cost] = (all(normal), min(gains), min(draws), all(used))
            ok, gain, dd, used = scores[2]
            stress, gain_stress, _, _ = scores[4]
            rows.append(
                dict(
                    candidate_id=f"{gate}__grid_{a}__dca_{b}",
                    gate=gate,
                    grid=a,
                    dca=b,
                    primary=q not in sensitivity,
                    eligible=bool(used and ok),
                    gain=gain,
                    dd=dd,
                    stress=stress,
                    margin=min(0.0, gain, dd),
                    gain_stress=gain_stress,
                )
            )
    return sorted(
        rows,
        key=lambda r: (
            not r["eligible"],
            -r["margin"],
            -r["gain"],
            -r["dd"],
            not r["stress"],
            -r["gain_stress"],
            r["candidate_id"],
        ),
    )


def audit_books(study, baseline, gates, *, subdir="economics", actions=("pause", "exit")):
    out = study / subdir
    published = frame(out / "metrics.csv").set_index(
        ["strategy", "gate_id", "action", "slippage_bps", "period"], verify_integrity=True
    )
    t = np.arange(START, END + BAR, BAR)
    limits = {**WINDOWS, **DROPS}
    rows, leg_sales = [], {}
    for strategy, cost in product(STRATEGIES, (2, 4)):
        reserve = STRATEGIES[strategy][1]
        for gate, action in [("native", "none"), *product(gates, actions)]:
            folder = (
                baseline / "books" / f"{strategy}_A_{cost}bps"
                if gate == "native"
                else out / "books" / f"{strategy}_{gate}_{action}_{cost}bps"
            )
            with np.load(folder / "balances.npz", allow_pickle=False) as book:
                own = dict(book)
            np.testing.assert_array_equal(own["ts"], t)
            fills = frame(folder / "fills.csv.gz")
            require(
                fills.side.isin(["BUY", "SELL"]).all() and fills.kind.isin(["MAKER", "TAKER"]).all(),
                "unknown fill type",
            )
            np.testing.assert_array_equal(fills.bar_open, fills.ts - BAR * fills.kind.eq("MAKER").astype(int))
            fills_btc = fills[fills.pair.str.startswith("BTC-")]
            for asset in ("BTC", "ETH"):
                jobs = fills[fills.pair.str.startswith(asset + "-")]
                by_bar = (jobs.quantity * np.where(jobs.side.eq("BUY"), 1.0, -1.0)).groupby(jobs.bar_open).sum()
                require(by_bar.index.isin(t[:-1]).all(), "trade outside evaluation range")
                # Delta of booked owner base on each bar must match that bar's aggregate real simulated fills.
                np.testing.assert_allclose(
                    np.diff(own[asset + "_base"]), by_bar.reindex(t[:-1], fill_value=0), rtol=0, atol=1e-9
                )
                cash = own[asset + "_equity"] - own[asset + "_base"] * own[asset + "_price"]
                signed_quote = jobs.price * jobs.quantity * np.where(jobs.side.eq("SELL"), 1.0, -1.0) - jobs.fee
                cash_by_bar = signed_quote.groupby(jobs.bar_open).sum().reindex(t[:-1], fill_value=0)
                np.testing.assert_allclose(np.diff(cash), cash_by_bar, rtol=0, atol=1e-8)
            for period, (start, end) in limits.items():
                m = marks(own, reserve, start, end)
                row = dict(strategy=strategy, gate_id=gate, action=action, cost=cost, period=period, **m)
                reported_period = {"nov12": "nov12_drop", "nov18": "nov18_drop"}.get(period, period)
                reported = published.loc[(strategy, gate, action, cost, reported_period)]
                np.testing.assert_allclose([reported[k] for k in m], list(m.values()), rtol=0, atol=1e-9)
                selected = fills_btc[fills_btc.bar_open.between(start, end, inclusive="left")]
                if gate != "native":
                    inc = gates[gate].incremental
                    opens = np.arange(start, end, BAR)
                    incremental_hours = float(inc.loc[(opens - BAR) // HOUR * HOUR].sum()) * BAR / HOUR
                    np.testing.assert_allclose(incremental_hours, reported.incremental_hours, rtol=0, atol=1e-10)
                    row["incremental"] = incremental_hours > 0
                    applied = gates[gate].applied_v23
                    src = (selected.bar_open.to_numpy() - BAR) // HOUR * HOUR
                    model = selected.reason.eq("BTC_PRICE_PROTECTION")
                    require(not (model & selected.side.ne("SELL")).any(), "model exit with wrong side")
                    require(
                        not (model.to_numpy() & ~applied.loc[src].to_numpy()).any(), "exit precedes effective model"
                    )
                    require(
                        not (selected.side.eq("BUY").to_numpy() & applied.loc[src].to_numpy()).any(),
                        "model protection allowed a new BTC buy",
                    )
                    if period in DROPS and cost == 2:
                        direct = selected.loc[model]
                        first = None if direct.empty else int(direct.bar_open.min())
                        leg_sales[(strategy, gate, action, period)] = dict(
                            model_exit_fill_count=len(direct),
                            model_sold_btc=float(direct.quantity.sum()),
                            first_model_exit_fill=first,
                            owned_btc_before_first_exit=(
                                None if first is None else float(own["BTC_base"][(first - START) // BAR])
                            ),
                            actual_mean_btc_value=m["btc_exposure_mean_quote"],
                        )
                else:
                    row["incremental"] = False
                rows.append(row)
    return pd.DataFrame(rows), leg_sales


def audit_economics(study, baseline, *, variant="channel"):
    folders = {
        "channel": "economics",
        "regime": "economics_regime",
        "joint": "economics_joint_stress",
        "fusion": "economics_fusion",
    }
    out = study / folders[variant]
    published = json_file(out / "selection_lock.json")
    require(
        published["information_cutoff"] == pd.Timestamp(JUL, unit="s", tz="UTC").tz_convert("Asia/Taipei").isoformat()
        and published["selection_period"] == "development"
        and published["protocol_sha256"] == file_sha(out / "protocol.json"),
        "selection period or registered protocol differs",
    )
    if variant != "channel":
        from audit_v23_regime import regime_gates, configs, fusion_gates

        gates, count = (
            fusion_gates(study, baseline)
            if variant == "fusion"
            else regime_gates(study, baseline, joint=variant == "joint")
        )
        universe = configs(variant=variant)
    else:
        gates, count = audit_gates(study, baseline)
        universe = gate_ids()
    rows, sales = audit_books(study, baseline, gates, subdir=out.name)
    ranking = candidate_scores(
        rows.loc[rows.period == "development"], universe, sensitivity=("q90",) if variant == "channel" else ()
    )
    primary = [r for r in ranking if r["primary"]]
    feasible = [r for r in primary if r["eligible"]]
    locked = feasible[0]["candidate_id"] if feasible else None
    require(
        len(primary) == published["primary_count"] == {"channel": 56, "regime": 24, "joint": 4, "fusion": 4}[variant]
        and len(ranking) - len(primary) == published["sensitivity_count"] == (28 if variant == "channel" else 0)
        and len(feasible) == published["eligible_primary_count"]
        and locked == published["locked_candidate"]
        and primary[0]["candidate_id"] == published["closest_primary_development"],
        "development-only lock differs",
    )
    indexed = rows.set_index(["strategy", "gate_id", "action", "cost", "period"], verify_integrity=True)
    assessment = frame(out / "candidate_assessment.csv").set_index("candidate_id", verify_integrity=True)
    require(set(assessment.index) == {r["candidate_id"] for r in ranking}, "candidate universe incomplete")
    capture = {}
    for gid, sig in gates.items():
        capture[gid] = {
            leg: {
                k: episode_coverage(sig[k], a, b)
                for k in ("applied_v23", "incremental", "combined_risk_off", "native_risk_off")
            }
            for leg, (a, b) in DROPS.items()
        }
    economic_success = []
    for r in ranking:
        a = assessment.loc[r["candidate_id"]]
        verified = {}
        for cost, prefix in ((2, ""), (4, "stress_")):
            noninferior = True
            smaller = True
            for strategy in STRATEGIES:
                for period in WINDOWS:
                    row = indexed.loc[(strategy, r["gate"], r[strategy], cost, period)]
                    ref = indexed.loc[(strategy, "native", "none", cost, period)]
                    noninferior &= (
                        row.net_pnl >= ref.net_pnl - 1e-9 and row.max_drawdown_pct <= ref.max_drawdown_pct + 1e-9
                    )
                    if period == "november":
                        smaller &= ref.btc_exposure_mean_quote - row.btc_exposure_mean_quote > 1e-9
            for gate_field in ("applied_v23", "incremental", "combined_risk_off"):
                captured = all(capture[r["gate"]][leg][gate_field]["captured"] for leg in DROPS)
                require(bool(a[prefix + "capture_both_" + gate_field]) == captured, "incident coverage differs")
            used = bool(indexed.loc[("grid", r["gate"], r["grid"], cost, "development")].incremental)
            passed = bool(used and noninferior and smaller and captured)
            require(bool(a[prefix + "all_requirements"]) == passed, "candidate pass status differs")
            verified[cost] = passed
        require(
            bool(a.locked) == (r["candidate_id"] == locked)
            and bool(a.retrospective) != bool(a.locked)
            and bool(a.robust_complete) == (verified[2] and verified[4]),
            "retrospective/locked status differs",
        )
        if verified[2]:
            economic_success.append(r["candidate_id"])
    indicative = feasible[0] if feasible else primary[0]
    gid = indicative["gate"]
    return {
        "signals_verified": count,
        "books_reconciled": 4 + len(gates) * 8,
        "fills_checked": "Per-bar owner inventory and cash changes match signed filled quantity, execution price and fees.",
        "development_choices": {
            "primary": len(primary),
            "sensitivity_only": len(ranking) - len(primary),
            "eligible": len(feasible),
            "locked": locked,
            "information_cutoff_unix": JUL,
        },
        "locked_meets_research_requirements": bool(locked is not None and locked in economic_success),
        "all_retrospective_meeting_2bps": [g for g in economic_success if g != locked],
        "case_study_candidate": indicative["candidate_id"],
        "case_study_candidate_status": "locked" if feasible else "closest development candidate, diagnostic",
        "incident_case_study": {
            leg: {
                "hourly_gate": capture[gid][leg],
                "fill_and_owner_exposure": {s: sales[(s, gid, indicative[s], leg)] for s in STRATEGIES},
                "native_mean_btc_value": {
                    s: float(indexed.loc[(s, "native", "none", 2, leg)].btc_exposure_mean_quote) for s in STRATEGIES
                },
            }
            for leg in DROPS
        },
        "selection_lock_sha256": file_sha(out / "selection_lock.json"),
        "interpretation": "Recorded 5-minute fills are simulated. November intervals informed the hypothesis; their capture is retrospective.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--stage", choices=["all", "training", "economics"], default="all")
    parser.add_argument(
        "--reload-device", default="cpu", help="XGBoost inference device for independent native-model reload"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"stage": args.stage}
    if args.stage in ("all", "training"):
        result["training"] = audit_training(args.study / "training", args.reload_device)
    if args.stage in ("all", "economics"):
        result["economics"] = audit_economics(args.study, args.baseline)
    output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
