"""Train and validate a BTC-only v23 weekly candidate without activating it."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import xgboost as xgb

import backtest_v23_btc_persistence as previous
from btc_v23_live import FrozenSignal, ProtectionAnchor, protection_path, sha
from btc_v23_policy import STABLE_OR_REBOUND
import evaluate_v23_channel as replay
import train_v23_btc_only as btc
import train_v23_btc_persistence as persistence
from v23_interactive_report_data import metric_rows, recover_book


clock = btc.time_contract
HOUR = clock.HOUR
WEEK = 7 * clock.DAY
START_HOUR = clock.utc("2026-11-29T07:00+08:00")
ACTIVATION_DELAY = 16 * HOUR
FEATURE_SOURCES = [btc.PAIR]
SOURCE_PAIRS = {"grid": "BTC-FDUSD", "dca": "BTC-USDT"}
CHECKS = (
    "causal_weekly_training", "runtime_release_verified", "execution_safety",
    "historical_grid_noninferior", "historical_dca_noninferior", "october_grid_protection",
    "november_grid_protection", "november_dca_protection",
)
OCTOBER_GAPS = ((1791749100, 1791849900), (1791903900, 1792008300), (1792584300, 1792757100))
EVIDENCE_SCHEMA = "btc-v23-weekly-evidence/1"
DECISION_SCHEMA = "btc-v23-weekly-decision/1"
HOLDOUT_MODE = "weekly_asof_walk_forward"
MARKET_FILE = "BTCFDUSD_1h.csv.gz"
CASES = {"native": "none", "current_v23": "exit", "candidate": "exit"}
TRAINING_METHODS = ("replace", "preserve-protection", "hold-until-recovered", "hold-until-price-confirmed")


def weekly_windows(as_of):
    if as_of < replay.END or as_of % HOUR or (as_of - START_HOUR) % WEEK:
        raise ValueError("Training cutoff must be Sunday 07:00 Taipei after the frozen replay window")
    first = as_of - (max(0, (as_of + ACTIVATION_DELAY - clock.FIRST + WEEK - 1) // WEEK)) * WEEK
    for cutoff in range(first, as_of, WEEK):
        start = cutoff + ACTIVATION_DELAY
        yield cutoff, start, min(start + WEEK, as_of)
    # This single closed bar warms the delivery model. The historic audit ends before it.
    yield as_of, as_of, as_of + HOUR


def checked_market(reference, as_of, path=None):
    seed = reference.seed
    if int(seed.index[-1]) > as_of:
        raise ValueError("Reference seed contains data beyond the candidate cutoff")
    market = reference._market_through(seed, as_of) if path is None else btc.load_hourly(path)
    pd.testing.assert_frame_equal(market.loc[seed.index[0]:seed.index[-1]], seed, check_dtype=False, check_exact=True)
    if int(market.index[0]) != int(seed.index[0]) or int(market.index[-1]) != as_of:
        raise ValueError("BTC market snapshot does not end at the cutoff")
    return market


def model_data(family, market):
    if family == "weak":
        features = persistence.features(market)
        horizon = persistence.HORIZONS["weak120"]
        labels = persistence.outcomes(market, horizon)
        quantiles = {"q70": .70, "q95": .95}
    else:
        features = btc.btc_features(market)
        horizon = btc.HORIZON
        labels = btc.labels(market)["continuing"]
        quantiles = {"q99": .99}
    return features, labels.loc[features.index].to_numpy(), horizon, quantiles


def train_family(job):
    family, market, folds, release, device, threads = job
    features, labels, horizon, quantiles = model_data(family, market)
    times = features.index.to_numpy(dtype=np.int64)
    matrix = np.ascontiguousarray(features, dtype=np.float32)
    compute = persistence.features if family == "weak" else btc.btc_features
    for cutoff in (folds[0][1], clock.FREEZE, folds[-1][0]):
        expected = compute(market.loc[:cutoff]).loc[cutoff].to_numpy(dtype=np.float32)
        np.testing.assert_array_equal(matrix[times == cutoff][0], expected)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite BTC feature")
    predictions, records = [], []
    for cutoff, start, stop in folds:
        fit, cal = clock.split_times(times, cutoff, horizon)
        forecast = (times >= start) & (times < stop)
        if not (
            fit.sum() == 365 * 24 - horizon and cal.sum() == 56 * 24 - horizon
            and np.isfinite(labels[fit | cal]).all() and len(np.unique(labels[fit])) == 2
            and np.array_equal(times[forecast], np.arange(start, stop, HOUR))
            and times[fit][-1] + horizon * HOUR < times[cal][0]
            and times[cal][-1] + horizon * HOUR < cutoff <= start
        ):
            raise ValueError(f"Maturity or coverage failure in {family} fold {cutoff}")
        train = xgb.DMatrix(matrix[fit], label=labels[fit], feature_names=list(features.columns), nthread=threads)
        model = xgb.train(dict(clock.MODEL_PARAMS, device=device, nthread=threads), train, num_boost_round=160)
        actual = json.loads(model.save_config())["learner"]["generic_param"]["device"]
        if actual != device:
            raise ValueError(f"Requested {device} but XGBoost used {actual}")
        # Compute all scores and thresholds with the same CPU inference used by the publisher.
        model.set_param(dict(device="cpu", nthread=1))
        thresholds = dict(zip(quantiles, np.quantile(
            model.inplace_predict(matrix[cal]), list(quantiles.values()), method="higher",
        ).tolist(), strict=True))
        score = model.inplace_predict(matrix[forecast])
        fold = f"w{pd.Timestamp(start, unit='s', tz='UTC'):%Y%m%dT%H%M}"
        if start == folds[-1][1]:
            file = release / f"{family}.ubj"
            model.save_model(file)
            final = dict(family="weak120" if family == "weak" else "continuing",
                         fold=fold, start=start, sha256=sha(file), thresholds=thresholds)
        predictions.append(pd.DataFrame(dict(signal_ts=times[forecast], fold=fold, score=score, **thresholds)))
        records.append(dict(family=family, training_as_of=cutoff, start=start, end_exclusive=stop,
                            fit_first=int(times[fit][0]), fit_last_mature=int(times[fit][-1])+horizon*HOUR,
                            calibration_first=int(times[cal][0]), calibration_last_mature=int(times[cal][-1])+horizon*HOUR,
                            fit_sha256=clock.data_hash(times[fit], matrix[fit], labels[fit]),
                            calibration_sha256=clock.data_hash(times[cal], matrix[cal], labels[cal]),
                            device=actual, thresholds=thresholds))
    path = pd.concat(predictions, ignore_index=True)
    clock.save_csv(release / f"{family}_history.csv.gz", path)
    return family, final, records


def signed_inputs(root, staging, paths):
    source = root / "inputs"
    manifest = source / "input_manifest.json"
    if sha(manifest) != previous.BASELINE_SHA:
        raise ValueError("Economic replay source is not the established 360-day signed v22 dataset")
    for name, digest in json.loads(manifest.read_text(encoding="utf-8"))["sha256"].items():
        if Path(name).name != name or sha(source / name) != digest:
            raise ValueError(f"Changed economic replay input {name}")
    native = replay.read_frame(source / "hourly.csv.gz")
    own = native.loc[native.arm.eq("A") & native.pair.eq(btc.PAIR)].set_index("signal_ts", verify_integrity=True)
    states, inputs = {}, {}
    for case, strategy in product(CASES, SOURCE_PAIRS):
        flag = own.assign(gate_id=case, native_risk_off=own.risk_off)
        flag["v23_active"] = False if case == "native" else paths[case].loc[flag.index, strategy].to_numpy(bool)
        flag["applied_v23"] = flag.v23_active
        flag["combined_risk_off"] = flag.native_risk_off | flag.applied_v23
        folder = staging / strategy
        folder.mkdir(exist_ok=True)
        replay.prepare_inputs(source, folder, native, flag.reset_index(), [case])
        states[case, strategy] = replay.bar_gates(flag.reset_index())
        inputs[case, strategy] = folder / case
    return source, inputs, states


def audit_ledger(strategy, case, cost, book, gates, market, filters):
    book_data, fills, _ = book
    btc_fills = fills.loc[fills.pair.eq(SOURCE_PAIRS[strategy])]
    buys = btc_fills.loc[btc_fills.side.eq("BUY"), "bar_open"]
    v23_exits = fills.loc[fills.reason.eq("BTC_PRICE_PROTECTION")]
    authorized = gates.loc[v23_exits.bar_open]
    if (gates.loc[buys, "combined_risk_off"].any()
            or not v23_exits.pair.eq(SOURCE_PAIRS[strategy]).all()
            or not v23_exits.side.eq("SELL").all()
            or not authorized.applied_v23.all() or authorized.native_risk_off.any()):
        raise ValueError("The replay produced an unauthorized v23 order")
    variant = "v22" if case == "native" else "v23"
    curve, _ = recover_book(strategy, cost, variant, book_data, fills, market, filters, book_data["ts"])
    rows = pd.DataFrame(replay.book_metrics(strategy, case, CASES[case], cost, book, gates, replay.WINDOWS))
    prices = {p[:3].lower(): np.r_[bars.open.iat[0], bars.close] for p, bars in market.items()}
    windows = {k: dict(start=a, end=b) for k, (a, b) in replay.WINDOWS.items()}
    metric_rows(rows, curve, prices, fills, strategy, cost, case, windows, book_data["ts"], case, CASES[case])
    drawdowns = []
    for period in rows.period:
        left, right = np.searchsorted(book_data["ts"], replay.WINDOWS[period])
        equity = curve["btcEquity"][left:right+1]
        drawdowns.append(float((100 * (1 - equity / np.maximum.accumulate(equity))).max()))
    rows["btc_max_drawdown_pct"] = drawdowns
    return rows


def evaluate(root, output, paths, workers):
    stage, books = output / "replay-inputs", output / "books"
    stage.mkdir()
    books.mkdir()
    source, inputs, states = signed_inputs(root, stage, paths)
    jobs = [(strategy, case, CASES[case], cost, inputs[case, strategy], books)
            for case, strategy, cost in product(CASES, SOURCE_PAIRS, previous.COSTS) if case != "native"]
    # Native v22 uses arm A without any BTC v23 overlay.
    native = [(strategy, "A", cost, inputs["native", strategy], books, None)
              for strategy, cost in product(SOURCE_PAIRS, previous.COSTS)]
    with ProcessPoolExecutor(max_workers=min(workers, len(native) + len(jobs))) as pool:
        running = [pool.submit(replay.economic_book, job) for job in jobs]
        running.extend(pool.submit(replay.base.run_book, job) for job in native)
        for work in running:
            work.result()
    filters = json.loads((source / "filters.json").read_text(encoding="utf-8"))
    metrics, protection = [], []
    for strategy, cost in product(SOURCE_PAIRS, previous.COSTS):
        markets = {p: replay.read_frame(source / (p.replace("-", "") + "_5m.csv.gz"))
                   for p in replay.base.PAIRS[strategy]}
        for case in CASES:
            name = f"{strategy}_A_{cost}bps" if case == "native" else f"{strategy}_{case}_exit_{cost}bps"
            book = replay.base.read_book(books / name)
            states_for_case = states[case, strategy]
            metrics.append(audit_ledger(strategy, case, cost, book, states_for_case, markets, filters))
            protection.extend(replay.coverage_rows(strategy, case, CASES[case], cost, book, states_for_case))
    return pd.concat(metrics, ignore_index=True), pd.DataFrame(protection), states


def acceptance(metrics, protection, states):
    checks = {}
    for strategy in SOURCE_PAIRS:
        pair = metrics.loc[metrics.strategy.eq(strategy)].set_index(["gate_id", "slippage_bps", "period"])
        checks[f"historical_{strategy}_noninferior"] = True
        checks[f"november_{strategy}_protection"] = True
        for cost in previous.COSTS:
            for period in ("pre_incident", "full"):
                a = pair.loc[("candidate", cost, period)]
                for comparator in ("current_v23", "native") if strategy == "grid" and period == "pre_incident" else ("current_v23",):
                    b = pair.loc[(comparator, cost, period)]
                    checks[f"historical_{strategy}_noninferior"] &= bool(
                        a.net_pnl >= b.net_pnl - replay.TOL
                        and a.max_drawdown_pct <= b.max_drawdown_pct + replay.TOL)
            for leg in replay.LEGS:
                rows = protection.loc[protection.strategy.eq(strategy) & protection.slippage_bps.eq(cost)
                                      & protection.leg.eq(leg) & protection.state.eq("applied_v23")].set_index("gate_id")
                a, b = rows.loc["candidate"], rows.loc["current_v23"]
                actual, baseline = pair.loc[("candidate", cost, leg)], pair.loc[("current_v23", cost, leg)]
                checks[f"november_{strategy}_protection"] &= bool(
                    a.hours == 72 and a.hours >= b.hours and a.latency_hours <= b.latency_hours
                    and actual.btc_exposure_mean_quote <= baseline.btc_exposure_mean_quote + replay.TOL)
    # The October admission regression must remain covered in Grid.
    grid = states["candidate", "grid"].combined_risk_off
    checks["october_grid_protection"] = all(
        len(window := grid.loc[(grid.index >= a) & (grid.index < b)]) == (b-a) // replay.BAR and bool(window.all())
        for a, b in OCTOBER_GAPS
    )
    return checks


def seal(release, reference_manifest, models, anchor=None, *, policy):
    manifest = {field: reference_manifest[field] for field in ("schema", "source_pair", "action", "profiles")}
    manifest["policy"] = policy
    manifest["models"] = models
    if anchor is not None:
        manifest["weekly_protection_anchor"] = anchor
    manifest["files"] = {file.name: sha(file) for file in sorted(release.iterdir()) if file.name != "manifest.json"}
    path = release / "manifest.json"
    clock.write_json(path, manifest)
    return sha(path)


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=15))


def proposal_flags(market, history, reference, reference_path, release, method):
    if method not in TRAINING_METHODS:
        raise ValueError("Unknown BTC v23 weekly training method")
    policy = reference.manifest["policy"]
    anchor = None if method == "replace" else ProtectionAnchor(reference_path, reference.release_sha256)
    if method == "hold-until-recovered":
        policy = {**anchor.manifest["policy"], "max_hours_since_confirmed_break": None}
    elif method == "hold-until-price-confirmed":
        policy = {**anchor.manifest["policy"], "weak_release_mode": STABLE_OR_REBOUND}
    flags = protection_path(market, history, policy, anchor)
    contract = anchor.copy_to(release) if anchor is not None else None
    return flags, contract, policy


def run(reference_path, reference_sha, replay_source, as_of, output, market_path, devices, workers, threads,
        method="replace"):
    if as_of > time.time():
        raise ValueError("The weekly training cutoff has not closed")
    folds = list(weekly_windows(as_of))
    reference = FrozenSignal(reference_path, reference_sha)
    market = checked_market(reference, as_of, market_path)
    output.mkdir(parents=True)
    release = output / "release"
    release.mkdir()
    clock.save_csv(release / MARKET_FILE, market.reset_index())
    for name in ("btc_v23_live.py", "btc_v23_buy_guard.py", "btc_v23_policy.py", "train_v23_btc_only.py",
                 "train_v23_btc_persistence.py", "train_v23_channel.py", "v23_btc_only_gate.py", "v23_channel_geometry.py"):
        shutil.copyfile(Path(__file__).with_name(name), release / name)
    tasks = [(family, market, folds, release, devices[i % len(devices)], threads)
             for i, family in enumerate(("weak", "backstop"))]
    with ProcessPoolExecutor(max_workers=1 if len(devices) == 1 and devices[0] != "cpu" else 2) as pool:
        done = list(pool.map(train_family, tasks))
    models = {family: model for family, model, _ in done}
    clock.write_json(release / "training_folds.json", [r for _, _, entries in done for r in entries])
    history = {family: replay.read_frame(release / f"{family}_history.csv.gz").set_index("signal_ts")
               for family in ("weak", "backstop")}
    flags, anchor, policy = proposal_flags(market, history, reference, reference_path, release, method)
    clock.save_csv(release / "evidence_flags.csv.gz", flags.reset_index())
    release_sha = seal(release, reference.manifest, models, anchor, policy=policy)
    FrozenSignal(release, release_sha)  # Verify the delivered loader, weights, thresholds and replay flags.
    metrics, protection, states = evaluate(replay_source, output, {"current_v23": reference.state, "candidate": flags}, workers)
    checks = acceptance(metrics, protection, states)
    checks.update(causal_weekly_training=True, runtime_release_verified=True, execution_safety=True)
    assert set(checks) == set(CHECKS)
    clock.save_csv(release / "metrics.csv", metrics)
    clock.save_csv(release / "protection.csv", protection)
    evidence = dict(schema=EVIDENCE_SCHEMA, source_pair=btc.PAIR, feature_sources=FEATURE_SOURCES, source_pairs=SOURCE_PAIRS,
                    holdout_mode=HOLDOUT_MODE, training_as_of=as_of, market_through=as_of,
                    effective_week=as_of+ACTIVATION_DELAY, reference_release_sha256=reference_sha,
                    replay_start=replay.START, replay_end_exclusive=replay.END, slippage_bps=previous.COSTS,
                    replay_input_manifest_sha256=previous.BASELINE_SHA, market_sha256=sha(release / MARKET_FILE),
                    training_method=method, weekly_protection_anchor=anchor,
                    max_hours_since_confirmed_break=policy["max_hours_since_confirmed_break"],
                    weak_release_mode=policy.get("weak_release_mode"),
                    checks=checks, passed=all(checks.values()),
                    metrics=records(metrics.loc[metrics.period.isin(("pre_incident", "full", *replay.LEGS))]),
                    protection=records(protection.loc[protection.state.eq("applied_v23")]),
                    diagnostics="Only closed BTC-FDUSD OHLCV feeds v23 features, labels and signals. BTC-FDUSD and "
                    "BTC-USDT price the Grid and DCA BTC legs respectively. ETH and its signed v22 signals remain "
                    "in the unchanged portfolio ledger only. The known October/November windows are retrospective "
                    "regression tests. The newest weights were not used in that fixed 360-day audit.")
    clock.write_json(release / "weekly_evidence.json", evidence)
    release_sha = seal(release, reference.manifest, models, anchor, policy=policy)
    FrozenSignal(release, release_sha)
    decision = dict(schema=DECISION_SCHEMA, release_sha256=release_sha, training_as_of=as_of,
                    evidence_sha256=sha(release / "weekly_evidence.json"), reference_release_sha256=reference_sha,
                    source_pair=btc.PAIR, gates=checks, passed=evidence["passed"],
                    status="PASSED" if evidence["passed"] else "REPLAY_REJECTED")
    clock.write_json(output / "decision.json", decision)
    print(json.dumps(decision, ensure_ascii=False, allow_nan=False), flush=True)


def parse_time(value):
    if value.isdecimal():
        return int(value)
    stamp = pd.Timestamp(value)
    if stamp.tz is None:
        raise ValueError("Training time needs an explicit timezone")
    return int(stamp.timestamp())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-release", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--replay-source", type=Path, required=True)
    parser.add_argument("--as-of", type=parse_time, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--market", type=Path)
    parser.add_argument("--devices", default="cpu", type=lambda value: value.split(","))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--training-method", choices=TRAINING_METHODS, default="replace")
    args = parser.parse_args()
    if not (1 <= len(args.devices) <= 2 and all(d == "cpu" or d in ("cuda:0", "cuda:1") for d in args.devices)
            and len(set(args.devices)) == len(args.devices) and args.workers > 0 and args.threads > 0):
        parser.error("Use one or two distinct CPU/CUDA devices and positive process and thread counts")
    run(args.reference_release, args.reference_sha256, args.replay_source, args.as_of, args.output, args.market,
        args.devices, args.workers, args.threads, args.training_method)
