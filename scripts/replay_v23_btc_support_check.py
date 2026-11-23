"""Follow-up replay of a BTC-only break below recent support."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json

import pandas as pd

import evaluate_v23_btc_only as study
from evaluate_v23_btc_only import audit, econ, gate, regime, training


def signals(btc, forecasts, protocol):
    conditions = gate.price_conditions(btc)
    breakdown = btc.close.lt(btc.low.shift(1).rolling(20).min())
    ranks = training.btc_features(btc).drawdown_rank_365d.reindex(btc.index)

    parts = []
    for ident, variant, quantile, recovery in econ.gate_configs(protocol):
        confirm = breakdown if variant == "break20" else breakdown & ranks.ge(.975)
        filtered = conditions.assign(weak=conditions.weak & confirm)
        rows = forecasts.loc[forecasts.family.eq("continuing")].sort_values("signal_ts").copy()
        rows["gate_id"] = ident
        rows["v23_active"] = gate.score_to_state(rows, filtered, quantile, recovery)
        rows["first_eligible_ts"] = rows.signal_ts + gate.ACTION_DELAY
        parts.append(rows)
    return pd.concat(parts, ignore_index=True)


def run(out, source, market, forecasts, expected_protocol):
    protocol_file = out / "protocol.json"
    if econ.base.sha(protocol_file) != expected_protocol:
        raise ValueError("Follow-up protocol sha256 is not the sealed digest")
    protocol = json.loads(protocol_file.read_text(encoding="utf8"))
    if sorted(protocol["universe"]) != ["break20", "unusual_break20"] or protocol["primary"] != ["q99"]:
        raise ValueError("Unexpected support-check rules")
    if econ.base.sha(source / "inputs/input_manifest.json") != study.SOURCE_MANIFEST_SHA256:
        raise ValueError("Unverified native replay identity")
    manifest = json.loads(forecasts.with_name("manifest.json").read_text())
    if econ.base.sha(forecasts) != manifest["predictions_sha256"]:
        raise ValueError("Changed BTC-only weights or predictions")
    btc = training.verified_source(market)
    study.verify_market_join(source, btc)
    own = signals(btc, econ.read_frame(forecasts), protocol)
    native = econ.read_frame(source / "inputs/hourly.csv.gz")
    effective = study.replay_signals(own, native)
    econ.write_frame(own, out / "btc_only_signals.csv.gz")
    econ.write_frame(effective, out / "signals.csv.gz")
    ids = [row[0] for row in econ.gate_configs(protocol)]
    bars = {ident: econ.bar_gates(effective.loc[effective.gate_id.eq(ident)]) for ident in ids}
    baseline = bars[ids[0]].copy()
    baseline["applied_v23"] = baseline["incremental"] = False
    baseline["combined_risk_off"] = baseline.native_risk_off
    bars["native"] = baseline
    books = out / "books"
    books.mkdir()
    with TemporaryDirectory(dir=out) as temp:
        staging = Path(temp)
        econ.prepare_inputs(source / "inputs", staging, native, effective, ids)
        jobs = [(s, g, a, c, staging / g, books)
                for s, g, a, c in product(econ.base.PAIRS, ids, econ.ACTIONS, (2, 4))]
        with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
            for name in pool.map(econ.economic_book, jobs):
                print(name, flush=True)
    development, _ = econ.compute_metrics(source, out, ids, bars, ["development"], False)
    ranking, lock = econ.lock_development(development, protocol)
    lock["protocol_sha256"] = expected_protocol
    econ.base.write_json(out / "selection_lock.json", lock)
    metrics, coverage = econ.compute_metrics(source, out, ids, bars, econ.WINDOWS, True)
    assessment = econ.evaluate_candidates(metrics, coverage, ranking, lock)
    for prefix in ("", "stress_"):
        assessment[prefix+"all_requirements"] &= assessment[prefix+"capture_both_incremental"]
    assessment["robust_complete"] = assessment.all_requirements & assessment.stress_all_requirements
    assessment["stress_reversal"] = assessment.all_requirements & ~assessment.stress_all_requirements
    exposures, episodes = regime.realized_inventory_effects(source, out, bars, ids)
    for name, table in [("metrics", metrics), ("coverage", coverage), ("candidate_assessment", assessment),
                        ("exposure_deltas", exposures), ("episodes", episodes)]:
        econ.write_frame(table, out / f"{name}.csv")
    hourly = {ident: effective.loc[effective.gate_id.eq(ident)].set_index("signal_ts")
              .assign(incremental=lambda frame: frame.applied_v23 & ~frame.native_risk_off) for ident in ids}
    checked, _ = audit.audit_books(out.parent, source, hourly, subdir=out.name)
    econ.base.write_json(out / "decision.json", dict(
        **lock, books=len(jobs), reconciled_rows=len(checked), predictions_sha256=manifest["predictions_sha256"],
        source_inputs_sha256=study.SOURCE_MANIFEST_SHA256, followup_script_sha256=econ.base.sha(Path(__file__)),
        passing_2bps=assessment.loc[assessment.all_requirements, "candidate_id"].tolist(),
        passing_both_costs=assessment.loc[assessment.robust_complete, "candidate_id"].tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=study.STUDY / "support_check")
    parser.add_argument("--source", type=Path, default=econ.base.DEFAULT)
    parser.add_argument("--market", type=Path, default=training.SOURCE)
    parser.add_argument("--forecasts", type=Path, default=training.OUT / "predictions.csv.gz")
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    run(args.output, args.source, args.market, args.forecasts, args.protocol_sha256)
