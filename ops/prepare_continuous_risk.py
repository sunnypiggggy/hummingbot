"""Read-only continuous-risk preparation and observed-history comparison.

Default is dry-run and prints only a summary. Inputs may be explicit external
JSON and SQLite read sources. Report snapshots alone never establish a trusted
economic opening or an approved bootstrap. --approve consumes a separately
reviewed explicit approval JSON and writes new LOCAL artifacts only; it never
installs a state, changes production, starts a service or sends a request.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_ROOT = Path("/home/ubuntu/extra_drive/hummingbot")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.continuous_risk_budget import (  # noqa: E402
    HISTORY_SCHEMA, RiskEvidenceError, bootstrap_continuous_risk, build_continuous_bundle,
    canonical_sha256, policy_for, prepare_continuous_candidate,
)


def require(condition, reason):
    if not condition:
        raise RiskEvidenceError(reason)


def source_json(path):
    path = Path(path)
    require(path.is_file(), "explicit_json_source_missing")
    raw = path.read_bytes()
    require(len(raw) <= 64 * 1024 * 1024, "json_source_too_large")
    data = json.loads(raw)
    return data, {"path": str(path.resolve()), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def ro_connection(path):
    path = Path(path)
    require(path.is_file(), "readonly_database_missing")
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    connection.execute("BEGIN")
    return connection


def _finite_equity(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        value = Decimal(str(value))
        return value if value.is_finite() and value >= 0 else None
    except (ValueError, TypeError, ArithmeticError):
        return None


def profit_coverage(path, *, policy, pair, start, end):
    """Read authoritative scalar columns, not compacted legacy payload JSON."""
    with closing(ro_connection(path)) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(profit_snapshot)")}
        require({"strategy", "pair", "observed_at", "mtm_quote", "equity", "drawdown_pct"} <= columns,
                "profit_snapshot_schema_mismatch")
        rows = [dict(row) for row in db.execute(
            "SELECT strategy,pair,observed_at,mtm_quote,equity,drawdown_pct FROM profit_snapshot "
            "WHERE strategy=? AND observed_at>=? AND observed_at<? ORDER BY observed_at,pair",
            (policy["strategy"], start, end))]
    expected = [pair] if policy["scope"] == "pair" else [
        "BTC-" + policy["quote_asset"], "ETH-" + policy["quote_asset"]]
    require(all(p in {"BTC-" + policy["quote_asset"], "ETH-" + policy["quote_asset"]} for p in expected),
            "pair_currency_mismatch")
    rows = [row for row in rows if row["pair"] in expected]
    groups = defaultdict(list)
    for row in rows:
        groups[row["observed_at"]].append(row)
    samples, gaps = [], []
    for observed_at, values in sorted(groups.items()):
        by_pair = {row["pair"]: row for row in values}
        if len(values) != len(expected) or set(by_pair) != set(expected):
            gaps.append({"kind": "incomplete_portfolio_sample", "observed_at": observed_at})
            continue
        equities = [_finite_equity(by_pair[p]["equity"]) for p in expected]
        if any(value is None for value in equities):
            gaps.append({"kind": "null_or_invalid_equity", "observed_at": observed_at})
            continue
        total = sum(equities, Decimal(0)) + Decimal(policy["portfolio_reserve_quote"])
        samples.append({"observed_at": observed_at, "equity": format(total, "f")})
    deltas = [b["observed_at"]-a["observed_at"] for a, b in zip(samples, samples[1:])]
    # A gap may be intentional historical downsampling; never label it covered.
    gaps.extend({"kind": "sampling_gap_or_downsampling", "start": a["observed_at"], "end": b["observed_at"]}
                for a, b in zip(samples, samples[1:]) if b["observed_at"]-a["observed_at"] > 180)
    if not samples or samples[0]["observed_at"] > start + 180:
        gaps.append({"kind": "window_start_not_covered"})
    if not samples or samples[-1]["observed_at"] < end - 180:
        gaps.append({"kind": "window_end_not_covered"})
    return {"source": str(Path(path).resolve()), "strategy": policy["strategy"], "scope": policy["scope"],
            "pairs": expected, "quote_asset": policy["quote_asset"], "start": start, "end": end,
            "row_count": len(rows), "valid_sample_count": len(samples),
            "null_or_invalid_equity_count": sum(_finite_equity(row["equity"]) is None for row in rows),
            "first_observed_at": samples[0]["observed_at"] if samples else None,
            "last_observed_at": samples[-1]["observed_at"] if samples else None,
            "max_interval_seconds": max(deltas) if deltas else None, "gaps": gaps,
            "samples_sha256": canonical_sha256(samples), "samples": samples,
            "economic_reconciliation_verified": False, "cashflows_verified": False,
            "report_nonnull_does_not_prove_market_freshness": True,
            "portfolio_reserve_added_once": policy["portfolio_reserve_quote"]}


def risk_coverage(path, *, strategy, start, end):
    with closing(ro_connection(path)) as db:
        required = {"meta", "snapshots", "issues"}
        actual = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        require(required <= actual, "risk_history_schema_mismatch")
        epoch = db.execute("SELECT value FROM meta WHERE key='epoch'").fetchone()
        coverage = [dict(row) for row in db.execute(
            "SELECT pair,MIN(observed) AS first_observed,MAX(observed) AS last_observed,COUNT(*) AS samples,"
            "SUM(CASE WHEN source_time IS NULL OR source_time<=0 OR observed-source_time NOT BETWEEN 0 AND 180 "
            "THEN 1 ELSE 0 END) AS unavailable_source_samples "
            "FROM snapshots WHERE strategy=? AND observed>=? AND observed<? GROUP BY pair",
            (strategy, start, end))]
        issues = [dict(row) for row in db.execute("SELECT * FROM issues ORDER BY source,kind")]
    return {"source": str(Path(path).resolve()), "archive_epoch": epoch[0] if epoch else None,
            "archive_covers_window_start": bool(epoch and epoch[0] <= start), "coverage": coverage,
            "issues": issues, "not_an_equity_or_fill_history": True}


def observed_window_comparison(samples, policy):
    """An explicitly unverified window comparison, never a bootstrap or NAV anchor."""
    peak = first = None
    max_drawdown = max_drop = Decimal(0)
    crossings = []
    for row in samples:
        equity = _finite_equity(row.get("equity"))
        if equity is None:
            continue
        first = equity if first is None else first
        peak = equity if peak is None else max(peak, equity)
        drawdown = Decimal(0) if peak <= 0 else (peak-equity)/peak*100
        drop = max(first-equity, Decimal(0))
        max_drawdown, max_drop = max(max_drawdown, drawdown), max(max_drop, drop)
        if drawdown >= Decimal(policy["max_drawdown_pct"]) or drop >= Decimal(policy["max_loss_quote"]):
            crossings.append({"observed_at": row["observed_at"], "observed_drawdown_pct": format(drawdown, "f"),
                              "drop_from_first_observed_equity_quote": format(drop, "f")})
    return {"kind": "unverified_observed_window_comparison", "continuous_risk_status": "DATA_UNAVAILABLE",
            "max_observed_drawdown_pct": format(max_drawdown, "f") if first is not None else None,
            "max_drop_from_first_observed_equity_quote": format(max_drop, "f") if first is not None else None,
            "candidate_threshold_crossings": crossings, "is_approved_budget_state": False,
            "limitations": ["unknown_pre_window_high_water_and_losses", "external_cashflows_not_verified",
                            "report_source_freshness_and_economics_not_verified", "historical_gaps_not_filled",
                            "not_a_counterfactual_or_promise_of_avoided_loss"]}


def prepare(*, strategy, scope, owner, pair=None, source_history=None, profit_db=None, risk_db=None,
            start, end, approval_path=None, now=None):
    require(all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (start, end))
            and 0 <= start < end, "invalid_history_window")
    policy = policy_for(strategy, scope)
    require(scope == "portfolio" or pair is not None, "pair_required")
    sources = []
    if source_history:
        history, evidence = source_json(source_history);sources.append(evidence)
    else:
        history = {"schema": HISTORY_SCHEMA, "owner": owner, "quote_asset": policy["quote_asset"],
                   "policy_sha256": canonical_sha256(policy), "complete": False, "cashflows_complete": False,
                   "gaps": [{"kind": "no_verified_historical_opening"}], "source_evidence": [], "observations": []}
    candidate = prepare_continuous_candidate(history, policy=policy, owner=owner, quote_asset=policy["quote_asset"])
    profit = profit_coverage(profit_db, policy=policy, pair=pair, start=start, end=end) if profit_db else None
    risk = risk_coverage(risk_db, strategy=strategy, start=start, end=end) if risk_db else None
    approved = None
    if approval_path:
        approval, evidence = source_json(approval_path);sources.append(evidence)
        approved = bootstrap_continuous_risk(candidate, approval, now=time.time() if now is None else now)
    return {"schema": "continuous-risk-preparation-v1", "dry_run": approval_path is None,
            "production_writes": False, "network_requests": 0, "service_actions": [],
            "sources": sources, "candidate": candidate, "profit_coverage": profit, "risk_coverage": risk,
            "observed_window_comparison": observed_window_comparison(profit["samples"], policy) if profit else None,
            "approved_state_candidate": approved, "production_activation_authorized": False,
            "approval_semantics": "explicit_operator_review_record_and_content_hashes_not_a_cryptographic_signature"}


def _write_local_documents(directory, documents):
    directory = Path(directory)
    require(not directory.is_symlink(), "output_symlink_rejected")
    resolved = directory.resolve()
    require(not resolved.is_relative_to(REPO_ROOT.resolve())
            and not resolved.is_relative_to(PRODUCTION_ROOT.resolve()), "output_must_be_outside_repository_and_production")
    require(directory.parent.is_dir(), "private_output_parent_missing")
    directory.mkdir(mode=0o700, exist_ok=False)
    for name, value in documents.items():
        data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        fd = os.open(directory/name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as output:
            output.write(data);output.flush();os.fsync(output.fileno())
    return str(directory.resolve())


def write_local_artifacts(directory, result):
    documents = {"preparation.private.json": result, "candidate.private.json": result["candidate"]}
    if result["approved_state_candidate"] is not None:
        documents["approved-state-candidate.private.json"] = result["approved_state_candidate"]
    return _write_local_documents(directory, documents)


def write_local_bundle(directory, bundle):
    raw = (json.dumps(bundle, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    pin = hashlib.sha256(raw).hexdigest()
    manifest = {"schema": "continuous-risk-local-bundle-artifact-v1", "strategy": bundle["strategy"],
                "bundle_sha256": bundle["bundle_sha256"], "bootstrap_file_sha256": pin,
                "production_writes": False, "production_activation_authorized": False}
    path = _write_local_documents(directory, {"approved-state-bundle.private.json": bundle,
                                             "bundle-artifact.json": manifest})
    return {**manifest, "output_dir": path}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=("grid", "dca"), required=True)
    parser.add_argument("--scope", choices=("pair", "portfolio"))
    parser.add_argument("--owner")
    parser.add_argument("--pair")
    parser.add_argument("--source-history", type=Path)
    parser.add_argument("--profit-db", type=Path)
    parser.add_argument("--risk-db", type=Path)
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument("--days", type=float, default=28)
    parser.add_argument("--approve", type=Path, help="Separately reviewed explicit approval JSON; local candidate only.")
    parser.add_argument("--bundle-states", type=Path, help="JSON {states,owners} of three approved states under one manual review.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--private-json", action="store_true")
    args = parser.parse_args()
    if args.bundle_states:
        require(args.output_dir is not None and args.approve is None and args.source_history is None,
                "bundle_requires_local_output_and_separate_approved_states")
        inputs, _ = source_json(args.bundle_states)
        bundle = build_continuous_bundle(inputs.get("states"), strategy=args.strategy, owners=inputs.get("owners"))
        print(json.dumps(write_local_bundle(args.output_dir, bundle), sort_keys=True))
        return 0
    require(args.scope is not None and args.owner is not None, "scope_and_owner_required")
    require(args.approve is None or args.output_dir is not None, "approval_requires_new_local_private_output_directory")
    end = time.time() if args.end is None else args.end
    result = prepare(strategy=args.strategy, scope=args.scope, owner=args.owner, pair=args.pair,
        source_history=args.source_history, profit_db=args.profit_db, risk_db=args.risk_db,
        start=end-args.days*86400, end=end, approval_path=args.approve)
    output = write_local_artifacts(args.output_dir, result) if args.output_dir else None
    summary = {k: result[k] for k in ("schema", "dry_run", "production_writes", "network_requests", "production_activation_authorized")}
    summary.update(candidate_sha256=result["candidate"]["candidate_sha256"],
        ready_for_review=result["candidate"]["ready_for_review"], issues=result["candidate"]["issues"],
        approved_local_candidate=result["approved_state_candidate"] is not None, output_dir=output,
        observed_sample_count=result["profit_coverage"]["valid_sample_count"] if result["profit_coverage"] else None)
    print(json.dumps(result if args.private_json else summary, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"schema": "continuous-risk-preparation-v1", "completed": False,
            "error_type": type(exc).__name__, "reason": str(exc) if isinstance(exc, RiskEvidenceError) else "preparation_failed",
            "production_writes": False, "network_requests": 0, "production_activation_authorized": False}))
        raise SystemExit(1)
