from copy import deepcopy
from decimal import Decimal
import json
import hashlib
import unittest

from scripts.continuous_risk_budget import (
    RiskEvidenceError, bootstrap_continuous_risk, build_continuous_bundle, canonical_sha256,
    evaluate_continuous_risk, policy_for, prepare_continuous_candidate,
    load_continuous_bundle, validate_continuous_state,
)


SHA = "a" * 64
OWNER = "grid:grid-live-fdusd-400:BTC-FDUSD"


def history(policy=None, owner=OWNER, **opening_updates):
    policy = policy or policy_for("grid", "pair")
    opening = {"observed_at": "100", "equity": "200", "units": "200", "high_water_nav": "1",
               "initial_equity_quote": "200", "net_external_cashflow_quote": "0",
               "historical_max_loss_quote": "0", "prior_budget_breached": False,
               "applied_cashflows": {}, "evidence_sha256": SHA, "verified": True}
    opening.update(opening_updates)
    return {"schema": "continuous-risk-history-v1", "owner": owner,
            "quote_asset": policy["quote_asset"], "policy_sha256": canonical_sha256(policy),
            "complete": True, "cashflows_complete": True, "gaps": [],
            "source_evidence": [{"kind": "audited_economic_history", "sha256": SHA}],
            "opening": opening, "observations": []}


def candidate_and_approval(source=None, policy=None, owner=OWNER):
    policy = policy or policy_for("grid", "pair")
    candidate = prepare_continuous_candidate(source or history(policy, owner), policy=policy,
                                             owner=owner, quote_asset=policy["quote_asset"])
    state = candidate["projected_state"]
    approval = {"type": "explicit_risk_budget_review", "approved": True, "owner": owner,
                "quote_asset": policy["quote_asset"], "policy_sha256": canonical_sha256(policy),
                "candidate_sha256": candidate["candidate_sha256"], "history_sha256": candidate["history_sha256"],
                "equity": state["equity"] if state else "200", "units": state["units"] if state else "200",
                "reviewer": "test-operator", "authorization_ref": "explicit-user-risk-review",
                "authorization_sha256": SHA, "approved_at": "1000"}
    return candidate, approval


def seed(source=None, policy=None, owner=OWNER):
    candidate, approval = candidate_and_approval(source, policy, owner)
    return bootstrap_continuous_risk(candidate, approval, now="1000")


def observe(state, equity, clock=101, mode="enforce", flow=None, owner=OWNER, policy=None, **updates):
    kwargs = dict(mode=mode, policy=policy or policy_for("grid", "pair"), owner=owner,
                  quote_asset="FDUSD", equity=equity, observed_at=clock,
                  observation_id="observation-" + str(clock), evidence_sha256=SHA, external_cashflow=flow)
    kwargs.update(updates)
    return evaluate_continuous_risk(state, **kwargs)


def flow(state, amount, pre, identity="flow-1"):
    return {"flow_id": identity, "amount_quote": amount, "pre_flow_equity": pre,
            "approved": True, **state["identity"], "authorization_ref": "explicit-capital-allocation",
            "authorization_sha256": SHA}


def bundle_states(strategy="grid"):
    currency = "FDUSD" if strategy == "grid" else "USDT"
    owners = {"portfolio": strategy+":bot:portfolio", "pairs": {
        p:strategy+":bot:"+p for p in ("BTC-"+currency, "ETH-"+currency)}}
    portfolio = policy_for(strategy, "portfolio")
    capital = "420" if strategy == "grid" else "380"
    states = {"portfolio": seed(history(portfolio, owners["portfolio"], equity=capital,
                                      units=capital, initial_equity_quote=capital), portfolio, owners["portfolio"]), "pairs": {}}
    for pair, owner in owners["pairs"].items():
        policy = policy_for(strategy, "pair")
        capital = "200" if strategy == "grid" else "190"
        states["pairs"][pair] = seed(history(policy, owner, equity=capital, units=capital,
                                           initial_equity_quote=capital), policy, owner)
    return states, owners


class ContinuousRiskBudgetTest(unittest.TestCase):
    def test_policy_thresholds_and_currencies(self):
        for strategy, scope, dd, loss, currency in (
            ("grid", "pair", "3", "6", "FDUSD"), ("grid", "portfolio", "6", "24", "FDUSD"),
            ("dca", "pair", "8", "16", "USDT"), ("dca", "portfolio", "8", "32", "USDT"),
        ):
            with self.subTest(strategy=strategy, scope=scope):
                p = policy_for(strategy, scope)
                self.assertEqual((p["max_drawdown_pct"], p["max_loss_quote"], p["quote_asset"]), (dd, loss, currency))
                self.assertEqual(p["portfolio_reserve_quote"], "20" if strategy == "grid" and scope == "portfolio" else "0")

    def test_missing_anchor_has_no_synthetic_peak_and_protection_allowed(self):
        for previous in (None, {}, {"peak_equity": "999"}):
            with self.subTest(previous=previous):
                r = observe(previous, "200")
                self.assertEqual(r["state"], previous)
                self.assertEqual(r["decision"]["status"], "DATA_UNAVAILABLE")
                self.assertFalse(r["decision"]["ordinary_entry_allowed"])
                self.assertTrue(r["decision"]["protection_allowed"])
                self.assertFalse(r["decision"]["protective_exit_required"])
                self.assertNotIn("high_water_nav", r["decision"])

    def test_off_and_observe_do_not_change_permissions(self):
        previous = seed()
        r = observe(previous, "100", mode="off")
        self.assertEqual(r["state"], previous)
        self.assertTrue(r["decision"]["ordinary_entry_allowed"])
        r = observe(previous, "194", mode="observe")
        self.assertEqual(r["decision"]["status"], "BREACHED")
        self.assertTrue(r["decision"]["ordinary_entry_allowed"])
        self.assertFalse(r["decision"]["protective_exit_required"])
        r = observe(r["state"], "200", 102)
        self.assertFalse(r["decision"]["ordinary_entry_allowed"])

    def test_exact_loss_and_drawdown_threshold_latches(self):
        r = observe(seed(), "194")
        self.assertEqual(r["decision"]["loss_quote"], "6")
        self.assertEqual(Decimal(r["decision"]["drawdown_pct"]), Decimal("3"))
        self.assertEqual(r["state"]["breach"]["causes"], ["drawdown", "loss"])
        self.assertTrue(r["decision"]["protective_exit_required"])

    def test_profit_high_water_crossing_with_no_absolute_loss(self):
        state = observe(seed(), "220")["state"]
        r = observe(state, "213", 102)
        self.assertEqual(r["decision"]["loss_quote"], "0")
        self.assertGreater(Decimal(r["decision"]["drawdown_pct"]), Decimal(3))
        self.assertTrue(r["decision"]["latched"])

    def test_small_losses_accumulate_across_restart_reentry_and_new_model_metadata(self):
        state = seed()
        for index, equity in enumerate(("198", "196", "194"), 101):
            state = json.loads(json.dumps(state))
            r = observe(state, equity, index)
            state = r["state"]
        self.assertTrue(r["decision"]["latched"])
        self.assertEqual(state["initial_equity_quote"], "200")
        self.assertEqual(state["high_water_nav"], "1")
        r = observe(state, "230", 104)
        self.assertTrue(r["decision"]["latched"])
        self.assertEqual(r["state"]["historical_max_loss_quote"], "6")

    def test_trade_and_fee_equity_changes_never_mint_units(self):
        state = seed()
        for clock, equity in ((101, "200.1"), (102, "199.9"), (103, "199.89")):
            state = observe(state, equity, clock)["state"]
            self.assertEqual(state["units"], "200")

    def test_approved_deposit_and_withdrawal_keep_nav_and_existing_loss(self):
        state = observe(seed(), "198")["state"]
        r = observe(state, "297", 102, flow=flow(state, "99", "198"))
        self.assertEqual(r["state"]["nav"], "0.99")
        self.assertEqual(r["state"]["units"], "300")
        self.assertEqual(r["decision"]["loss_quote"], "2")
        state = r["state"]
        r = observe(state, "198", 103, flow=flow(state, "-99", "297", "withdrawal"))
        self.assertEqual(r["state"]["nav"], "0.99")
        self.assertEqual(r["state"]["units"], "200")
        self.assertEqual(r["decision"]["loss_quote"], "2")
        self.assertEqual(r["state"]["high_water_nav"], "1")

    def test_unapproved_wrong_owner_or_unbracketed_cashflow_fails_closed(self):
        state = seed();good = flow(state, "20", "200")
        for field, value in (("approved", False), ("owner", "other"), ("quote_asset", "USDT"),
                             ("policy_sha256", "b"*64), ("pre_flow_equity", "201"), ("authorization_ref", "")):
            with self.subTest(field=field):
                bad = deepcopy(good);bad[field] = value
                r = observe(state, "220", flow=bad)
                self.assertEqual(r["state"], state)
                self.assertEqual(r["decision"]["status"], "DATA_UNAVAILABLE")
                self.assertFalse(r["decision"]["ordinary_entry_allowed"])

    def test_observation_retry_idempotence_and_conflict(self):
        state = seed();f = flow(state, "20", "200")
        r = observe(state, "220", flow=f)
        self.assertEqual(observe(r["state"], "220", flow=f)["state"], r["state"])
        conflict = observe(r["state"], "221", flow=f)
        self.assertEqual(conflict["decision"]["status"], "DATA_UNAVAILABLE")
        duplicate = observe(r["state"], "240", 102, flow=flow(r["state"], "20", "220"))
        self.assertEqual(duplicate["decision"]["evidence_error"], "cashflow_already_applied")

    def test_nonfinite_missing_negative_or_reversed_observations_preserve_state(self):
        state = seed()
        for equity in (None, True, "NaN", "Infinity", "-1"):
            with self.subTest(equity=equity):
                r = observe(state, equity)
                self.assertEqual(r["state"], state)
                self.assertFalse(r["decision"]["ordinary_entry_allowed"])
        for clock in (99, 100, True, "NaN"):
            self.assertEqual(observe(state, "200", clock)["decision"]["status"], "DATA_UNAVAILABLE")

    def test_policy_owner_currency_and_hash_mismatch_fail_closed(self):
        state = seed();bad = deepcopy(state);bad["units"] = "1"
        self.assertEqual(observe(bad, "200")["decision"]["status"], "DATA_UNAVAILABLE")
        self.assertEqual(observe(state, "200", owner="another")["decision"]["status"], "DATA_UNAVAILABLE")
        self.assertEqual(observe(state, "200", quote_asset="USDT")["decision"]["status"], "DATA_UNAVAILABLE")
        changed = policy_for("grid", "pair");changed["max_loss_quote"] = "60"
        self.assertEqual(observe(state, "200", policy=changed)["decision"]["status"], "DATA_UNAVAILABLE")

    def test_bootstrap_cannot_approve_unknown_incomplete_or_conflicting_history(self):
        for update in ({"complete": False}, {"cashflows_complete": False}, {"gaps": [{"start": 1, "end": 2}]},
                       {"source_evidence": []}, {"opening": None}):
            with self.subTest(update=update):
                source = history();source.update(update)
                c, a = candidate_and_approval(source)
                self.assertFalse(c["ready_for_review"])
                with self.assertRaises(RiskEvidenceError):bootstrap_continuous_risk(c, a, now=1001)

    def test_bootstrap_explicit_approval_binds_exact_budget_and_history(self):
        candidate, approval = candidate_and_approval()
        for field, value in (("approved", False), ("owner", "other"), ("equity", "201"),
                             ("candidate_sha256", "f"*64), ("history_sha256", "f"*64),
                             ("authorization_ref", ""), ("approved_at", "1001")):
            with self.subTest(field=field):
                bad = deepcopy(approval);bad[field] = value
                with self.assertRaises(RiskEvidenceError):bootstrap_continuous_risk(candidate, bad, now=1000)

    def test_verified_opening_retains_historical_hwm_loss_and_breach(self):
        state = seed(history(equity="220", units="200", high_water_nav="1.2",
                             historical_max_loss_quote="8", prior_budget_breached=True))
        self.assertEqual(state["high_water_nav"], "1.2")
        self.assertEqual(state["historical_max_loss_quote"], "8")
        self.assertTrue(state["latched"])
        self.assertFalse(observe(state, "230")["decision"]["ordinary_entry_allowed"])

    def test_historical_loss_cannot_be_washed_by_false_prior_flag(self):
        self.assertTrue(seed(history(historical_max_loss_quote="6", prior_budget_breached=False))["latched"])

    def test_deposit_does_not_release_a_breached_budget(self):
        state = observe(seed(), "194")["state"]
        before = deepcopy(state["breach"])
        result = observe(state, "294", 102, flow=flow(state, "100", "194"))
        self.assertTrue(result["decision"]["latched"])
        self.assertFalse(result["decision"]["ordinary_entry_allowed"])
        self.assertEqual(result["decision"]["loss_quote"], "6")
        self.assertEqual(result["state"]["breach"], before)

    def test_cashflow_already_consumed_before_opening_cannot_be_replayed(self):
        state = seed(history(applied_cashflows={"older-transfer": SHA}))
        result = observe(state, "220", flow=flow(state, "20", "200", "older-transfer"))
        self.assertEqual(result["decision"]["status"], "DATA_UNAVAILABLE")
        self.assertEqual(result["decision"]["evidence_error"], "cashflow_already_applied")

    def test_semantic_loss_corruption_fails_even_with_recomputed_content_hash(self):
        state = observe(seed(), "198")["state"]
        state["historical_max_loss_quote"] = "0"
        state["state_sha256"] = canonical_sha256({k:v for k,v in state.items() if k != "state_sha256"})
        with self.assertRaises(RiskEvidenceError):validate_continuous_state(
            state,policy=policy_for("grid","pair"),owner=OWNER,quote_asset="FDUSD")

    def test_history_replay_uses_observed_economic_equity_and_latches_once(self):
        source = history()
        source["observations"] = [{"equity": value, "observed_at": str(index), "observation_id": str(index),
                                    "evidence_sha256": SHA, "verified": True}
                                   for index, value in ((101, "198"), (102, "196"), (103, "194"), (104, "210"))]
        state = seed(source)
        self.assertEqual(state["breach"]["observed_at"], "103")
        self.assertEqual(state["equity"], "210")
        self.assertTrue(state["latched"])

    def test_no_mutation_of_state_history_approval_or_external_flow(self):
        source = history();c, a = candidate_and_approval(source)
        before = deepcopy((source, c, a));state = bootstrap_continuous_risk(c, a, now=1000)
        self.assertEqual((source, c, a), before)
        f = flow(state, "20", "200");before = deepcopy((state, f))
        observe(state, "220", flow=f)
        self.assertEqual((state, f), before)

    def test_portfolio_does_not_add_reserve_inside_engine(self):
        p = policy_for("grid", "portfolio");owner = "grid:bot:portfolio"
        state = seed(history(p, owner, equity="420", units="420", initial_equity_quote="420"), p, owner)
        r = observe(state, "396", policy=p, owner=owner)
        self.assertEqual(r["decision"]["equity"], "396")
        self.assertEqual(r["decision"]["loss_quote"], "24")
        self.assertTrue(r["decision"]["latched"])

    def test_dca_cumulative_equity_has_no_risk_window_offset(self):
        p = policy_for("dca", "pair");owner = "dca:btc:BTC-USDT"
        state = seed(history(p, owner, equity="190", units="190", initial_equity_quote="190"), p, owner)
        r = observe(state, "174", policy=p, owner=owner, quote_asset="USDT")
        self.assertEqual(r["decision"]["loss_quote"], "16")
        self.assertTrue(r["decision"]["latched"])

    def test_bundle_load_requires_exact_file_bytes_pin_and_returns_copy(self):
        for strategy in ("grid", "dca"):
            with self.subTest(strategy=strategy):
                states, owners = bundle_states(strategy)
                bundle = build_continuous_bundle(states, strategy=strategy, owners=owners)
                raw = (json.dumps(bundle, indent=2)+"\n").encode()
                pin = hashlib.sha256(raw).hexdigest()
                self.assertEqual(load_continuous_bundle(raw, pin, strategy=strategy, owners=owners), states)
                with self.assertRaises(RiskEvidenceError):load_continuous_bundle(raw+b" ", pin, strategy=strategy, owners=owners)
                loaded = load_continuous_bundle(raw, pin, strategy=strategy, owners=owners)
                loaded["portfolio"]["units"] = "1"
                self.assertNotEqual(loaded, states)

    def test_bundle_rejects_mixed_review_wrong_currency_missing_scope_and_wrong_owner(self):
        states, owners = bundle_states()
        for mutate in (
            lambda s,o:s["pairs"].pop("ETH-FDUSD"),
            lambda s,o:o["pairs"].update({"BTC-FDUSD":"different-owner"}),
            lambda s,o:s["portfolio"].update(quote_asset="USDT"),
            lambda s,o:s["pairs"]["BTC-FDUSD"]["bootstrap"]["approval"].update(authorization_ref="different-review"),
        ):
            with self.subTest(mutate=mutate):
                bad, expected = deepcopy(states), deepcopy(owners);mutate(bad,expected)
                with self.assertRaises(RiskEvidenceError):build_continuous_bundle(bad,strategy="grid",owners=expected)

    def test_bundle_canonical_and_strategy_bindings_cannot_be_bypassed_by_new_bytes_hash(self):
        states, owners = bundle_states()
        bundle = build_continuous_bundle(states,strategy="grid",owners=owners)
        bundle["review_manifest"]["authorization_ref"] = "changed"
        raw = json.dumps(bundle).encode()
        with self.assertRaises(RiskEvidenceError):load_continuous_bundle(raw,hashlib.sha256(raw).hexdigest(),strategy="grid",owners=owners)
        with self.assertRaises(RiskEvidenceError):load_continuous_bundle(raw,hashlib.sha256(raw).hexdigest(),strategy="dca",owners=owners)

    def test_bundle_rejects_individually_valid_states_from_different_manual_reviews(self):
        states, owners = bundle_states()
        pair = "BTC-FDUSD";owner = owners["pairs"][pair];policy = policy_for("grid","pair")
        candidate, approval = candidate_and_approval(history(policy,owner),policy,owner)
        approval["authorization_ref"] = "different-explicit-review"
        states["pairs"][pair] = bootstrap_continuous_risk(candidate,approval,now=1000)
        with self.assertRaisesRegex(RiskEvidenceError,"bundle_review_manifest_mismatch"):
            build_continuous_bundle(states,strategy="grid",owners=owners)

    def test_bundle_requires_coherent_time_equity_capital_and_single_reserve(self):
        states, owners = bundle_states();policy = policy_for("grid","portfolio");owner = owners["portfolio"]
        for updates, reason in (
            ({"equity":"440","units":"440","initial_equity_quote":"440"}, "bundle_economic_scope_mismatch"),
            ({"equity":"420","units":"420","initial_equity_quote":"419"}, "bundle_economic_scope_mismatch"),
            ({"observed_at":"99","equity":"420","units":"420","initial_equity_quote":"420"}, "bundle_observation_times_mismatch"),
        ):
            with self.subTest(updates=updates):
                bad = deepcopy(states)
                bad["portfolio"] = seed(history(policy,owner,**updates),policy,owner)
                with self.assertRaisesRegex(RiskEvidenceError,reason):
                    build_continuous_bundle(bad,strategy="grid",owners=owners)


if __name__ == "__main__":
    unittest.main()
