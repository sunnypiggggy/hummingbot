"""Replay the fixed BTC-only research protocol on the original Grid and DCA books."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import audit_v23_channel as audit
import evaluate_v23_channel as econ
import evaluate_v23_regime as regime
import train_v23_btc_only as training
import v23_btc_only_gate as gate


STUDY = training.OUT.parent
PROTOCOL_SHA256 = "3c4c46a31dc325ef0ec6376140df145c5aea63b3b86671592827b8d0c7299c38"
SOURCE_MANIFEST_SHA256 = "d210d5bbc0f566d83e8a53b14721b97c05ac38adc169349e9033baa277c3c892"


def make_signals(predictions, btc, protocol):
    if set(predictions.pair) != {training.PAIR} or set(predictions.family) != set(training.TARGETS):
        raise ValueError("Expected only the two BTC model outputs")
    condition = gate.price_conditions(btc)
    expected = np.arange(training.time_contract.FIRST, training.END, training.HOUR)
    parts = []
    for ident, target, quantile, recovery in econ.gate_configs(protocol):
        rows = predictions.loc[predictions.family.eq(target)].sort_values("signal_ts").copy()
        if not np.array_equal(rows.signal_ts, expected):
            raise ValueError(f"BTC forecast gap for {target}")
        rows["entry_quantile"], rows["recovery"], rows["gate_id"] = quantile, recovery, ident
        rows["v23_active"] = gate.score_to_state(rows, condition, quantile, recovery)
        rows["first_eligible_ts"] = rows.signal_ts + gate.ACTION_DELAY
        parts.append(rows)
    return pd.concat(parts, ignore_index=True)


def replay_signals(standalone, native):
    signed = native.loc[native.arm.eq("A") & native.pair.eq(training.PAIR)].set_index("signal_ts", verify_integrity=True)
    expected = np.arange(econ.START - training.HOUR, econ.END, training.HOUR)
    if not np.isin(expected, signed.index).all() or not signed.risk_off.isin([True, False]).all():
        raise ValueError("Missing native BTC states for portfolio replay")
    result = standalone.loc[standalone.signal_ts.isin(signed.index)].copy()
    result["native_risk_off"] = result.signal_ts.map(signed.risk_off).astype(bool)
    result["applied_v23"] = result.v23_active
    result["combined_risk_off"] = result.native_risk_off | result.applied_v23
    return result


def verify_market_join(source, btc):
    intraday = econ.read_frame(source / "inputs/BTCFDUSD_5m.csv.gz")
    if not np.array_equal(intraday.timestamp, np.arange(econ.START, econ.END, econ.BAR)):
        raise ValueError("Incomplete BTC replay bars")
    closes = (intraday.timestamp // training.HOUR + 1) * training.HOUR
    hourly = intraday.groupby(closes).agg(open=("open", "first"), high=("high", "max"),
                                           low=("low", "min"), close=("close", "last"))
    np.testing.assert_allclose(hourly, btc.loc[hourly.index, hourly.columns], rtol=1e-14)


def run(source, market, forecasts, out, protocol_file, workers, resume):
    if econ.base.sha(protocol_file) != PROTOCOL_SHA256:
        raise ValueError("Economic protocol changed after predeclaration")
    protocol = json.loads(protocol_file.read_text(encoding="utf8"))
    if econ.base.sha(source / "inputs/input_manifest.json") != SOURCE_MANIFEST_SHA256:
        raise ValueError("Baseline input archive has a different identity")
    model_manifest = forecasts.with_name("manifest.json")
    manifest = json.loads(model_manifest.read_text(encoding="utf8"))
    if (manifest["pair"] != training.PAIR or manifest["predictions_sha256"] != econ.base.sha(forecasts)
            or manifest["only_market"] != training.SOURCE_SHA256):
        raise ValueError("BTC scores do not match the trained release")
    btc = training.verified_source(market)
    verify_market_join(source, btc)
    out.mkdir(parents=True, exist_ok=True)
    scripts = [Path(__file__), Path(gate.__file__), Path(econ.__file__), Path(regime.__file__),
               Path(econ.base.__file__), Path(econ.base.grid.__file__)]
    scripts += [scripts[0].with_name(name) for name in ("replay_v22_365d.py", "v22_rolling_replay.py")]
    identities = dict(
        protocol_sha256=PROTOCOL_SHA256, training_sha256=econ.base.sha(model_manifest),
        btc_hourly_sha256=training.SOURCE_SHA256, predictions_sha256=manifest["predictions_sha256"],
        execution_inputs={p.name: econ.base.sha(p) for p in (source / "inputs").iterdir() if p.is_file()},
        scripts={p.name: econ.base.sha(p) for p in scripts},
        native_books={str(f.relative_to(source)): econ.base.sha(f)
                      for s, bps in itertools.product(econ.base.PAIRS, (2, 4))
                      for f in sorted((source / "books" / f"{s}_A_{bps}bps").iterdir()) if f.is_file()})
    inputs_manifest = out / "replay_inputs.json"
    books = out / "books"
    if resume:
        if json.loads(inputs_manifest.read_text(encoding="utf8")) != identities:
            raise ValueError("Cannot resume with different research inputs")
    elif books.exists() and any(books.iterdir()):
        raise FileExistsError("Existing BTC-only books require --resume")
    econ.base.write_json(inputs_manifest, identities)
    if (out / "protocol.json").resolve() != protocol_file.resolve():
        (out / "protocol.json").write_bytes(protocol_file.read_bytes())
    forecasts_df = econ.read_frame(forecasts)
    standalone = make_signals(forecasts_df, btc, protocol)
    econ.write_frame(standalone, out / "btc_only_signals.csv.gz")
    native = econ.read_frame(source / "inputs/hourly.csv.gz")
    signals = replay_signals(standalone, native)
    econ.write_frame(signals, out / "signals.csv.gz")
    ids = [ident for ident, *_ in econ.gate_configs(protocol)]
    bars = {ident: econ.bar_gates(signals.loc[signals.gate_id.eq(ident)]) for ident in ids}
    base = bars[ids[0]].copy()
    base["applied_v23"] = base["incremental"] = False
    base["combined_risk_off"] = base.native_risk_off
    bars["native"] = base
    books.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        staging = Path(temp)
        econ.prepare_inputs(source / "inputs", staging, native, signals, ids)
        tasks = [(s, ident, action, cost, staging / ident, books)
                 for s, ident, action, cost in itertools.product(econ.base.PAIRS, ids, econ.ACTIONS, (2, 4))
                 if not (resume and (books / f"{s}_{ident}_{action}_{cost}bps" / "balances.npz").exists())]
        if tasks:
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                for i, name in enumerate(pool.map(econ.economic_book, tasks), 1):
                    print(f"{i}/{len(tasks)} {name}", flush=True)
    development, _ = econ.compute_metrics(source, out, ids, bars, ["development"], False)
    ranked, locked = econ.lock_development(development, protocol)
    locked["protocol_sha256"] = PROTOCOL_SHA256
    econ.base.write_json(out / "selection_lock.json", locked)
    econ.write_frame(ranked, out / "selection_candidates.csv")
    metrics, coverage = econ.compute_metrics(source, out, ids, bars, econ.WINDOWS, True)
    assessment = econ.evaluate_candidates(metrics, coverage, ranked, locked)
    for prefix in ("", "stress_"):
        key = prefix + "all_requirements"
        assessment[key] &= assessment[prefix+"capture_both_incremental"]
    assessment["robust_complete"] = assessment.all_requirements & assessment.stress_all_requirements
    assessment["stress_reversal"] = assessment.all_requirements & ~assessment.stress_all_requirements
    econ.write_frame(metrics, out / "metrics.csv")
    econ.write_frame(coverage, out / "coverage.csv")
    econ.write_frame(assessment, out / "candidate_assessment.csv")
    exposures, sales = regime.realized_inventory_effects(source, out, bars, ids)
    econ.write_frame(exposures, out / "exposure_deltas.csv")
    econ.write_frame(sales, out / "episodes.csv")
    # Rebuild holdings and cash from receipts and verify all published metrics independently.
    hourly_gates = {ident: signals.loc[signals.gate_id.eq(ident)].set_index("signal_ts")
                    .assign(incremental=lambda df: df.applied_v23 & ~df.native_risk_off) for ident in ids}
    checked, _ = audit.audit_books(out.parent, source, hourly_gates, subdir=out.name)
    scoped = assessment.loc[assessment.locked]
    decision = dict(
        **locked, experimental_books=len(ids)*8, baseline_books=4, reconciled_period_rows=len(checked),
        locked_all_requirements_2bps=bool(scoped.all_requirements.any()),
        locked_all_requirements_both_costs=bool(scoped.robust_complete.any()),
        retrospective_2bps=assessment.loc[assessment.retrospective & assessment.all_requirements, "candidate_id"].tolist(),
        retrospective_both_costs=assessment.loc[assessment.retrospective & assessment.robust_complete, "candidate_id"].tolist())
    econ.base.write_json(out / "decision.json", decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=econ.base.DEFAULT)
    parser.add_argument("--market", type=Path, default=training.SOURCE)
    parser.add_argument("--forecasts", type=Path, default=training.OUT / "predictions.csv.gz")
    parser.add_argument("--output", type=Path, default=STUDY / "economics")
    parser.add_argument("--protocol", type=Path, default=STUDY / "economics/protocol.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.source, args.market, args.forecasts, args.output, args.protocol, args.workers, args.resume)
