from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ops.prepare_continuous_risk import (
    REPO_ROOT, prepare,
    risk_coverage, ro_connection, write_local_artifacts, write_local_bundle,
)
from scripts.continuous_risk_budget import RiskEvidenceError, build_continuous_bundle, load_continuous_bundle
from test.test_continuous_risk_budget import bundle_states, candidate_and_approval, history


class ContinuousRiskReplayTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.profit = self.root / "telegram_outbox.sqlite"
        with closing(sqlite3.connect(self.profit)) as db, db:
            db.execute("CREATE TABLE profit_snapshot(strategy,pair,observed_at,mtm_quote,equity,drawdown_pct,payload_json)")
            db.executemany("INSERT INTO profit_snapshot VALUES(?,?,?,?,?,?,?)", [
                ("grid", "BTC-FDUSD", 100, 0, 200, 0, '{"schema":"compacted"}'),
                ("grid", "ETH-FDUSD", 100, 0, 200, 0, '{}'),
                ("grid", "BTC-FDUSD", 160, -2, 198, 1, '{}'),
                ("grid", "ETH-FDUSD", 160, -1, 199, .5, '{}'),
                ("grid", "BTC-FDUSD", 220, -6, 194, 3, '{}'),
                ("grid", "ETH-FDUSD", 220, -3, 197, 1.5, '{}'),
                ("grid", "BTC-FDUSD", 300, None, None, None, '{}'),
                ("grid", "BTC-FDUSD", 4000, -8, 192, 4, '{}'),
                ("dca", "BTC-USDT", 100, 0, 190, 0, '{}'),
            ])
        self.risk = self.root / "risk_history.sqlite"
        with closing(sqlite3.connect(self.risk)) as db, db:
            db.executescript("CREATE TABLE meta(key,value);CREATE TABLE snapshots(strategy,pair,observed,source_time,payload);"
                             "CREATE TABLE issues(source,kind,first_seen,last_seen,count);")
            db.execute("INSERT INTO meta VALUES('epoch',110)")
            db.executemany("INSERT INTO snapshots VALUES(?,?,?,?,?)", [
                ("grid", "BTC-FDUSD", 120, 119, b"unused"),
                ("grid", "BTC-FDUSD", 180, 0, b"unused"),
            ])

    def prepare(self, **updates):
        kwargs = dict(strategy="grid", scope="pair", owner="grid:btc", pair="BTC-FDUSD",
                      profit_db=self.profit, risk_db=self.risk, start=100, end=4100)
        kwargs.update(updates)
        return prepare(**kwargs)

    def test_report_only_history_never_becomes_an_anchor(self):
        r = self.prepare()
        self.assertTrue(r["dry_run"])
        self.assertFalse(r["candidate"]["ready_for_review"])
        self.assertIsNone(r["candidate"]["projected_state"])
        self.assertIsNone(r["approved_state_candidate"])
        self.assertFalse(r["production_activation_authorized"])
        self.assertEqual(r["observed_window_comparison"]["continuous_risk_status"], "DATA_UNAVAILABLE")

    def test_saved_scalar_history_reports_crossings_but_not_avoided_loss(self):
        r = self.prepare()
        comparison = r["observed_window_comparison"]
        self.assertEqual(comparison["max_observed_drawdown_pct"], "4.00")
        self.assertTrue(comparison["candidate_threshold_crossings"])
        self.assertFalse(comparison["is_approved_budget_state"])
        self.assertIn("not_a_counterfactual_or_promise_of_avoided_loss", comparison["limitations"])

    def test_nulls_and_downsampling_are_explicit_gaps(self):
        coverage = self.prepare()["profit_coverage"]
        self.assertEqual(coverage["null_or_invalid_equity_count"], 1)
        kinds = {row["kind"] for row in coverage["gaps"]}
        self.assertIn("null_or_invalid_equity", kinds)
        self.assertIn("sampling_gap_or_downsampling", kinds)
        self.assertEqual(coverage["valid_sample_count"], 4)
        self.assertFalse(coverage["economic_reconciliation_verified"])

    def test_portfolio_adds_grid_reserve_once_and_never_fills_missing_pair_with_zero(self):
        r = self.prepare(scope="portfolio", pair=None)
        coverage = r["profit_coverage"]
        self.assertEqual(coverage["samples"][0]["equity"], "420")
        self.assertEqual(coverage["samples"][1]["equity"], "417")
        self.assertEqual(coverage["valid_sample_count"], 3)
        self.assertIn("incomplete_portfolio_sample", {g["kind"] for g in coverage["gaps"]})

    def test_quote_markets_are_never_combined(self):
        r = self.prepare()
        self.assertEqual(r["profit_coverage"]["pairs"], ["BTC-FDUSD"])
        r = self.prepare(strategy="dca", pair="BTC-USDT", owner="dca:btc")
        self.assertEqual(r["profit_coverage"]["samples"][0]["equity"], "190")
        with self.assertRaises(RiskEvidenceError):self.prepare(pair="BTC-USDT")

    def test_archive_epoch_and_stale_sources_are_not_hidden(self):
        r = risk_coverage(self.risk, strategy="grid", start=100, end=300)
        self.assertFalse(r["archive_covers_window_start"])
        self.assertEqual(r["coverage"][0]["unavailable_source_samples"], 1)

    def test_database_connections_are_read_only_and_missing_db_is_not_created(self):
        with closing(ro_connection(self.profit)) as db:
            with self.assertRaises(sqlite3.OperationalError):db.execute("DELETE FROM profit_snapshot")
        missing = self.root/"missing.sqlite"
        with self.assertRaises(RiskEvidenceError):ro_connection(missing)
        self.assertFalse(missing.exists())

    def test_dryrun_does_not_change_inputs_and_performs_no_network_calls(self):
        before = {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.profit,self.risk)}
        with patch("socket.socket.connect", side_effect=AssertionError("network_forbidden")):
            r = self.prepare()
        self.assertEqual({p:hashlib.sha256(p.read_bytes()).hexdigest() for p in before},before)
        self.assertEqual(r["network_requests"],0)
        self.assertFalse(r["production_writes"])

    def test_approval_only_generates_local_candidate_and_keeps_historical_latch(self):
        source = history(owner="grid:btc", historical_max_loss_quote="8", prior_budget_breached=True)
        _, approval = candidate_and_approval(source, owner="grid:btc")
        h = self.root/"history.json";a = self.root/"approval.json"
        h.write_text(json.dumps(source));a.write_text(json.dumps(approval))
        r = self.prepare(source_history=h, approval_path=a, now=1000)
        self.assertTrue(r["approved_state_candidate"]["latched"])
        self.assertEqual(r["approved_state_candidate"]["historical_max_loss_quote"],"8")
        self.assertFalse(r["production_activation_authorized"])
        output = self.root/"new-private-evidence"
        write_local_artifacts(output,r)
        self.assertTrue((output/"approved-state-candidate.private.json").is_file())
        with self.assertRaises(FileExistsError):write_local_artifacts(output,r)

    def test_output_inside_repository_or_production_is_rejected_before_creation(self):
        r = self.prepare()
        with self.assertRaises(RiskEvidenceError):write_local_artifacts(REPO_ROOT/"must-not-exist-risk-output",r)
        self.assertFalse((REPO_ROOT/"must-not-exist-risk-output").exists())
        with self.assertRaises(RiskEvidenceError):
            write_local_artifacts(Path("/home/ubuntu/extra_drive/hummingbot/private-risk"),r)

    def test_cli_default_is_dryrun_without_output_files(self):
        command = [sys.executable,"-B",str(REPO_ROOT/"ops/prepare_continuous_risk.py"),
                   "--strategy","grid","--scope","pair","--owner","grid:btc","--pair","BTC-FDUSD",
                   "--profit-db",str(self.profit),"--end","4100","--days",str(4000/86400)]
        before = set(self.root.iterdir())
        r = subprocess.run(command,capture_output=True,text=True,timeout=10)
        self.assertEqual(r.returncode,0,r.stderr)
        summary = json.loads(r.stdout)
        self.assertTrue(summary["dry_run"])
        self.assertFalse(summary["ready_for_review"])
        self.assertIsNone(summary["output_dir"])
        self.assertEqual(set(self.root.iterdir()),before)

    def test_invalid_windows_are_rejected(self):
        for start,end in ((100,100),(100,99),(float("nan"),100),(0,float("inf"))):
            with self.subTest(start=start,end=end):
                with self.assertRaises(RiskEvidenceError):self.prepare(start=start,end=end)

    def test_local_bundle_artifact_pin_is_actual_file_bytes(self):
        states, owners = bundle_states()
        bundle = build_continuous_bundle(states,strategy="grid",owners=owners)
        output = self.root/"bundle-private"
        receipt = write_local_bundle(output,bundle)
        raw = (output/"approved-state-bundle.private.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),receipt["bootstrap_file_sha256"])
        self.assertEqual(load_continuous_bundle(raw,receipt["bootstrap_file_sha256"],strategy="grid",owners=owners),states)

    def test_bundle_cli_never_installs_state_or_changes_source(self):
        states, owners = bundle_states()
        source = self.root/"approved-inputs.json";source.write_text(json.dumps({"states":states,"owners":owners}))
        before = source.read_bytes();output = self.root/"cli-bundle-private"
        command = [sys.executable,"-B",str(REPO_ROOT/"ops/prepare_continuous_risk.py"),"--strategy","grid",
                   "--bundle-states",str(source),"--output-dir",str(output)]
        r = subprocess.run(command,capture_output=True,text=True,timeout=10)
        self.assertEqual(r.returncode,0,r.stderr)
        receipt = json.loads(r.stdout)
        self.assertFalse(receipt["production_writes"])
        self.assertFalse(receipt["production_activation_authorized"])
        self.assertEqual(source.read_bytes(),before)


if __name__ == "__main__":
    unittest.main()
