"""Pure, persistent risk budgets across recovery, restarts and model changes.

Hashes bind content, not operator identity.  An approval is review evidence, not
a cryptographic signature.  Callers must authenticate operators, own persistence
and validate current economic-source freshness.  There is deliberately no reset
or clear-latch API and no automatic anchor from the current equity.
"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, InvalidOperation, localcontext
import hashlib
import json
import re


STATE_SCHEMA = "continuous-risk-state-v1"
DECISION_SCHEMA = "continuous-risk-decision-v1"
HISTORY_SCHEMA = "continuous-risk-history-v1"
CANDIDATE_SCHEMA = "continuous-risk-bootstrap-candidate-v1"
MODES = {"off", "observe", "enforce"}


class RiskEvidenceError(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise RiskEvidenceError(reason)


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _number(value, *, positive=False, signed=False):
    require(value is not None and not isinstance(value, bool), "missing_numeric_evidence")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise RiskEvidenceError("invalid_numeric_evidence") from None
    require(result.is_finite(), "nonfinite_numeric_evidence")
    require(signed or (result > 0 if positive else result >= 0), "invalid_numeric_sign")
    return result


def _text(value):
    return isinstance(value, str) and 0 < len(value) <= 256 and value.strip() == value


def _decimal_text(value):
    return format(value, "f")


def policy_for(strategy, scope):
    require(strategy in {"grid", "dca"} and scope in {"pair", "portfolio"}, "unsupported_policy")
    limits = {("grid", "pair"): ("3", "6"), ("grid", "portfolio"): ("6", "24"),
              ("dca", "pair"): ("8", "16"), ("dca", "portfolio"): ("8", "32")}
    drawdown, loss = limits[strategy, scope]
    return {"schema": "continuous-risk-policy-v1", "strategy": strategy, "scope": scope,
            "quote_asset": "FDUSD" if strategy == "grid" else "USDT",
            "max_drawdown_pct": drawdown, "max_loss_quote": loss,
            "breach_recovery": "explicit_manual_risk_budget_review",
            "portfolio_reserve_quote": "20" if (strategy, scope) == ("grid", "portfolio") else "0"}


def _identity(policy, owner, quote_asset):
    require(isinstance(policy, dict), "missing_policy")
    expected = policy_for(policy.get("strategy"), policy.get("scope"))
    require(policy == expected, "policy_definition_mismatch")
    require(_text(owner), "invalid_owner")
    require(quote_asset == policy["quote_asset"], "quote_asset_mismatch")
    return {"owner": owner, "quote_asset": quote_asset, "policy_sha256": canonical_sha256(policy)}


def _seal(state):
    state.pop("state_sha256", None)
    state["state_sha256"] = canonical_sha256(state)
    return state


def validate_continuous_state(state, *, policy, owner, quote_asset):
    """Validate a persisted state without mutation; raise on any broken binding."""
    identity = _identity(policy, owner, quote_asset)
    require(isinstance(state, dict) and state.get("schema") == STATE_SCHEMA, "missing_trusted_anchor")
    body = {k: v for k, v in state.items() if k != "state_sha256"}
    require(_sha(state.get("state_sha256")) and canonical_sha256(body) == state["state_sha256"], "state_hash_mismatch")
    require(state.get("identity") == identity and state.get("policy") == policy, "state_identity_mismatch")
    bootstrap = state.get("bootstrap")
    require(isinstance(bootstrap, dict) and all(_sha(bootstrap.get(k)) for k in (
        "candidate_sha256", "history_sha256", "approval_sha256", "opening_evidence_sha256")), "bootstrap_binding_missing")
    approval = bootstrap.get("approval")
    require(isinstance(approval, dict) and canonical_sha256(approval) == bootstrap["approval_sha256"], "approval_hash_mismatch")
    _approval_identity(approval, identity, bootstrap["candidate_sha256"], bootstrap["history_sha256"])
    require(approval.get("equity") == bootstrap.get("approved_equity")
            and approval.get("units") == bootstrap.get("approved_units"), "approval_capital_mismatch")
    _number(state.get("units"), positive=True)
    equity = _number(state.get("equity"))
    high = _number(state.get("high_water_nav"), positive=True)
    nav = _number(state.get("nav"))
    with localcontext() as context:
        context.prec = 50
        require(equity / _number(state["units"], positive=True) == nav and high >= nav, "nav_state_mismatch")
    _number(state.get("initial_equity_quote"), positive=True)
    _number(state.get("net_external_cashflow_quote"), signed=True)
    historical_loss = _number(state.get("historical_max_loss_quote"))
    _number(state.get("last_observed_at"), positive=True)
    require(type(state.get("latched")) is bool and isinstance(state.get("applied_cashflows"), dict), "invalid_latch_or_cashflow_state")
    require(all(_text(k) and _sha(v) for k, v in state["applied_cashflows"].items()), "cashflow_history_invalid")
    require(_text(state.get("last_observation_id")) and _sha(state.get("last_observation_sha256")), "observation_binding_missing")
    require(_sha(state.get("last_evidence_sha256")), "observation_source_missing")
    metrics = _metrics(state)
    require(historical_loss >= _number(metrics["loss_quote"]), "historical_loss_regressed")
    needs_latch = (_number(metrics["drawdown_pct"]) >= _number(policy["max_drawdown_pct"])
                   or historical_loss >= _number(policy["max_loss_quote"]))
    require(not needs_latch or state["latched"] is True, "historical_breach_not_latched")
    require(not state["latched"] or isinstance(state.get("breach"), dict) and bool(state["breach"]), "latch_evidence_missing")
    return True


def _metrics(state):
    with localcontext() as context:
        context.prec = 50
        equity, nav, high = (_number(state[k]) for k in ("equity", "nav", "high_water_nav"))
        pnl = equity - _number(state["initial_equity_quote"], positive=True) - _number(state["net_external_cashflow_quote"], signed=True)
        return {"nav": state["nav"], "units": state["units"], "high_water_nav": state["high_water_nav"],
                "equity": state["equity"], "cumulative_pnl_quote": _decimal_text(pnl),
                "loss_quote": _decimal_text(max(-pnl, Decimal(0))),
                "drawdown_pct": _decimal_text(max(Decimal(0), (high-nav)/high*100)),
                "historical_max_loss_quote": state["historical_max_loss_quote"]}


def _decision(state, *, mode, status, reason, valid):
    latched = state.get("latched") is True if isinstance(state, dict) else False
    blocked = not valid or latched or status == "BREACHED"
    value = {"schema": DECISION_SCHEMA, "mode": mode, "status": status,
             "ordinary_entry_allowed": mode != "enforce" or not blocked,
             "protection_allowed": True, "protective_exit_required": mode == "enforce" and valid and latched,
             "manual_budget_review_required": latched, "latched": latched, "reason": reason,
             "source_valid": valid}
    if valid:
        value.update(_metrics(state))
        value.update(owner=state["identity"]["owner"], quote_asset=state["identity"]["quote_asset"],
                     policy_sha256=state["identity"]["policy_sha256"], state_sha256=state["state_sha256"],
                     observed_at=state["last_observed_at"], breach=deepcopy(state.get("breach")))
    return value


def _apply_observation(previous, *, equity, observed_at, observation_id, evidence_sha256, external_cashflow):
    require(_text(observation_id) and _sha(evidence_sha256), "observation_evidence_missing")
    equity, clock = _number(equity), _number(observed_at, positive=True)
    observation = {"equity": _decimal_text(equity), "observed_at": _decimal_text(clock),
                   "observation_id": observation_id, "evidence_sha256": evidence_sha256,
                   "external_cashflow": external_cashflow}
    digest = canonical_sha256(observation)
    if observation_id == previous["last_observation_id"]:
        require(digest == previous["last_observation_sha256"], "observation_identity_conflict")
        return deepcopy(previous)
    require(clock > _number(previous["last_observed_at"], positive=True), "observation_not_strictly_newer")
    state = deepcopy(previous)
    with localcontext() as context:
        context.prec = 50
        units = _number(state["units"], positive=True)
        high = _number(state["high_water_nav"], positive=True)
        flows = _number(state["net_external_cashflow_quote"], signed=True)
        if external_cashflow is not None:
            flow = external_cashflow
            require(isinstance(flow, dict) and flow.get("approved") is True, "cashflow_not_approved")
            require(flow.get("owner") == state["identity"]["owner"]
                    and flow.get("quote_asset") == state["identity"]["quote_asset"]
                    and flow.get("policy_sha256") == state["identity"]["policy_sha256"], "cashflow_identity_mismatch")
            require(_text(flow.get("flow_id")) and _text(flow.get("authorization_ref"))
                    and _sha(flow.get("authorization_sha256")), "cashflow_authorization_missing")
            require(flow["flow_id"] not in state["applied_cashflows"], "cashflow_already_applied")
            amount = _number(flow.get("amount_quote"), signed=True)
            require(amount != 0, "zero_external_cashflow")
            pre = _number(flow.get("pre_flow_equity"), positive=True)
            require(equity == pre + amount, "cashflow_equity_not_bracketed")
            pre_nav = pre / units
            high = max(high, pre_nav)
            units += amount / pre_nav
            require(units > 0, "cashflow_exhausts_units")
            flows += amount
            state["applied_cashflows"][flow["flow_id"]] = canonical_sha256(flow)
        nav = equity / units
        state.update(equity=_decimal_text(equity), units=_decimal_text(units), nav=_decimal_text(nav),
                     high_water_nav=_decimal_text(max(high, nav)), net_external_cashflow_quote=_decimal_text(flows),
                     last_observed_at=_decimal_text(clock), last_observation_id=observation_id,
                     last_observation_sha256=digest, last_evidence_sha256=evidence_sha256)
        metrics = _metrics(state)
        state["historical_max_loss_quote"] = _decimal_text(max(
            _number(state["historical_max_loss_quote"]), _number(metrics["loss_quote"])))
        policy = state["policy"]
        causes = [name for name, amount, threshold in (
            ("drawdown", metrics["drawdown_pct"], policy["max_drawdown_pct"]),
            ("loss", metrics["loss_quote"], policy["max_loss_quote"])) if _number(amount) >= _number(threshold, positive=True)]
        if causes and not state["latched"]:
            state["latched"] = True
            state["breach"] = {"observed_at": _decimal_text(clock), "observation_id": observation_id,
                               "evidence_sha256": evidence_sha256, "causes": causes,
                               "drawdown_pct": metrics["drawdown_pct"], "loss_quote": metrics["loss_quote"]}
    return _seal(state)


def evaluate_continuous_risk(previous_state, *, mode="off", policy, owner, quote_asset,
                             equity, observed_at, observation_id, evidence_sha256, external_cashflow=None):
    """One economic observation. Off/observe never modify ordinary permissions.

    Invalid evidence preserves the previous state and closes only this ordinary
    entry gate in enforce mode. Protection is always permitted by this layer.
    """
    require(mode in MODES, "unsupported_mode")
    if mode == "off":
        return {"state": deepcopy(previous_state), "decision": _decision(
            previous_state, mode=mode, status="DISABLED", reason="continuous_risk_disabled", valid=False)}
    try:
        validate_continuous_state(previous_state, policy=policy, owner=owner, quote_asset=quote_asset)
        state = _apply_observation(previous_state, equity=equity, observed_at=observed_at,
                                   observation_id=observation_id, evidence_sha256=evidence_sha256,
                                   external_cashflow=external_cashflow)
        status = "BREACHED" if state["latched"] else "HEALTHY"
        reason = "explicit_manual_risk_budget_review_required" if state["latched"] else "continuous_budget_within_limits"
        return {"state": state, "decision": _decision(state, mode=mode, status=status, reason=reason, valid=True)}
    except (RiskEvidenceError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
        decision = _decision(previous_state, mode=mode, status="DATA_UNAVAILABLE",
                             reason="continuous_risk_evidence_unavailable", valid=False)
        decision["evidence_error"] = str(exc) if isinstance(exc, RiskEvidenceError) else type(exc).__name__
        return {"state": deepcopy(previous_state), "decision": decision}


def _approval_identity(approval, identity, candidate_sha256, history_sha256):
    require(approval.get("type") == "explicit_risk_budget_review" and approval.get("approved") is True,
            "explicit_risk_budget_approval_required")
    require(all(approval.get(k) == v for k, v in identity.items()), "approval_identity_mismatch")
    require(approval.get("candidate_sha256") == candidate_sha256 and approval.get("history_sha256") == history_sha256,
            "approval_history_mismatch")
    require(_text(approval.get("reviewer")) and _text(approval.get("authorization_ref"))
            and _sha(approval.get("authorization_sha256")), "approval_operator_evidence_missing")
    _number(approval.get("approved_at"), positive=True)


def prepare_continuous_candidate(history, *, policy, owner, quote_asset):
    """Build a deterministic candidate, never assert unverified history is true."""
    identity = _identity(policy, owner, quote_asset)
    issues = []
    if not isinstance(history, dict):
        history = {}
    if history.get("schema") != HISTORY_SCHEMA or any(history.get(k) != v for k, v in identity.items()):
        issues.append("history_identity_missing_or_mismatched")
    if history.get("complete") is not True or history.get("cashflows_complete") is not True or history.get("gaps") != []:
        issues.append("history_or_cashflow_coverage_incomplete")
    evidence = history.get("source_evidence")
    if not isinstance(evidence, list) or not evidence or not all(isinstance(v, dict) and _sha(v.get("sha256")) and _text(v.get("kind")) for v in evidence):
        issues.append("source_evidence_missing")
    try:
        state = _opening_state(history.get("opening"), identity, policy)
        observations = history.get("observations")
        require(isinstance(observations, list), "history_observations_missing")
        for row in observations:
            require(isinstance(row, dict) and row.get("verified") is True, "unverified_history_observation")
            state = _apply_observation(state, equity=row.get("equity"), observed_at=row.get("observed_at"),
                observation_id=row.get("observation_id"), evidence_sha256=row.get("evidence_sha256"),
                external_cashflow=row.get("external_cashflow"))
        projected = state
    except (RiskEvidenceError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
        issues.append(str(exc) if isinstance(exc, RiskEvidenceError) else "invalid_history_evidence")
        projected = None
    candidate = {"schema": CANDIDATE_SCHEMA, "identity": identity, "policy": deepcopy(policy),
                 "history_sha256": canonical_sha256(history), "history": deepcopy(history),
                 "issues": issues, "ready_for_review": not issues, "projected_state": projected}
    candidate["candidate_sha256"] = canonical_sha256(candidate)
    return candidate


def _opening_state(opening, identity, policy):
    require(isinstance(opening, dict) and opening.get("verified") is True and _sha(opening.get("evidence_sha256")), "trusted_opening_missing")
    equity = _number(opening.get("equity"));units = _number(opening.get("units"), positive=True)
    high = _number(opening.get("high_water_nav"), positive=True)
    initial = _number(opening.get("initial_equity_quote"), positive=True)
    flows = _number(opening.get("net_external_cashflow_quote"), signed=True)
    loss = _number(opening.get("historical_max_loss_quote"))
    require(type(opening.get("prior_budget_breached")) is bool, "historical_breach_unknown")
    cashflows = opening.get("applied_cashflows")
    require(isinstance(cashflows, dict) and all(_text(k) and _sha(v) for k, v in cashflows.items()), "historical_cashflow_identities_missing")
    clock = _number(opening.get("observed_at"), positive=True)
    with localcontext() as context:
        context.prec = 50
        nav = equity / units
        require(high >= nav and loss >= max(initial+flows-equity, Decimal(0)), "opening_high_water_or_loss_inconsistent")
        current_breach = ((high-nav)/high*100 >= _number(policy["max_drawdown_pct"])
                          or initial+flows-equity >= _number(policy["max_loss_quote"]))
    latched = (opening["prior_budget_breached"] or current_breach
               or loss >= _number(policy["max_loss_quote"], positive=True))
    return _seal({"schema": STATE_SCHEMA, "identity": identity, "policy": deepcopy(policy),
        "units": _decimal_text(units), "equity": _decimal_text(equity), "nav": _decimal_text(nav),
        "high_water_nav": _decimal_text(high), "initial_equity_quote": _decimal_text(initial),
        "net_external_cashflow_quote": _decimal_text(flows), "historical_max_loss_quote": _decimal_text(loss),
        "latched": latched, "breach": {"source": "verified_historical_opening", "evidence_sha256": opening["evidence_sha256"]} if latched else None,
        "last_observed_at": _decimal_text(clock), "last_observation_id": "bootstrap-opening",
        "last_observation_sha256": canonical_sha256(opening), "last_evidence_sha256": opening["evidence_sha256"],
        "applied_cashflows": deepcopy(cashflows)})


def bootstrap_continuous_risk(candidate, approval, *, now):
    """Approve a reviewed historical candidate. This never installs production state."""
    require(isinstance(candidate, dict) and candidate.get("schema") == CANDIDATE_SCHEMA, "candidate_missing")
    body = {k: v for k, v in candidate.items() if k != "candidate_sha256"}
    require(canonical_sha256(body) == candidate.get("candidate_sha256"), "candidate_hash_mismatch")
    identity = candidate["identity"]
    expected = prepare_continuous_candidate(candidate["history"], policy=candidate["policy"],
        owner=identity["owner"], quote_asset=identity["quote_asset"])
    require(candidate == expected and candidate.get("ready_for_review") is True, "candidate_not_verified")
    require(isinstance(approval, dict), "explicit_risk_budget_approval_required")
    _approval_identity(approval, identity, candidate["candidate_sha256"], candidate["history_sha256"])
    state = deepcopy(candidate["projected_state"])
    require(approval.get("equity") == state["equity"] and approval.get("units") == state["units"], "approval_capital_mismatch")
    clock = _number(now, positive=True);approved = _number(approval["approved_at"], positive=True)
    require(_number(state["last_observed_at"], positive=True) <= approved <= clock, "approval_clock_invalid")
    state["bootstrap"] = {"candidate_sha256": candidate["candidate_sha256"],
        "history_sha256": candidate["history_sha256"], "opening_evidence_sha256": candidate["history"]["opening"]["evidence_sha256"],
        "approval_sha256": canonical_sha256(approval), "approval": deepcopy(approval),
        "approved_equity": state["equity"], "approved_units": state["units"]}
    _seal(state)
    validate_continuous_state(state, policy=state["policy"], owner=identity["owner"], quote_asset=identity["quote_asset"])
    return state


def build_continuous_bundle(states, *, strategy, owners):
    """Bind exactly two pairs and one portfolio to the same manual review record."""
    currency = policy_for(strategy, "portfolio")["quote_asset"]
    pairs = {"BTC-" + currency, "ETH-" + currency}
    require(isinstance(states, dict) and set(states) == {"pairs", "portfolio"}
            and isinstance(states["pairs"], dict) and set(states["pairs"]) == pairs, "bundle_state_scope_mismatch")
    require(isinstance(owners, dict) and set(owners) == {"pairs", "portfolio"}
            and isinstance(owners["pairs"], dict) and set(owners["pairs"]) == pairs, "bundle_owner_scope_mismatch")
    review = None
    for pair in [None, *sorted(pairs)]:
        scope = "portfolio" if pair is None else "pair"
        state = states["portfolio"] if pair is None else states["pairs"][pair]
        owner = owners["portfolio"] if pair is None else owners["pairs"][pair]
        validate_continuous_state(state, policy=policy_for(strategy, scope), owner=owner, quote_asset=currency)
        approval = state["bootstrap"]["approval"]
        row = {k: approval[k] for k in ("reviewer", "authorization_ref", "authorization_sha256")}
        if review is None:
            review = row
        require(row == review, "bundle_review_manifest_mismatch")
    portfolio = states["portfolio"]
    pair_states = list(states["pairs"].values())
    reserve = _number(policy_for(strategy, "portfolio")["portfolio_reserve_quote"])
    require(all(_number(s["last_observed_at"], positive=True) == _number(portfolio["last_observed_at"], positive=True)
                for s in pair_states), "bundle_observation_times_mismatch")
    require(_number(portfolio["equity"]) == sum((_number(s["equity"]) for s in pair_states), Decimal(0)) + reserve
            and _number(portfolio["initial_equity_quote"]) == sum((_number(s["initial_equity_quote"]) for s in pair_states), Decimal(0)) + reserve
            and _number(portfolio["net_external_cashflow_quote"], signed=True) == sum(
                (_number(s["net_external_cashflow_quote"], signed=True) for s in pair_states), Decimal(0)),
            "bundle_economic_scope_mismatch")
    bundle = {"schema": "continuous-risk-state-bundle-v1", "strategy": strategy, "quote_asset": currency,
              "states": deepcopy(states), "review_manifest": review}
    bundle["bundle_sha256"] = canonical_sha256(bundle)
    return bundle


def load_continuous_bundle(payload, expected_sha256, *, strategy, owners):
    """Load pinned file BYTES, not a reserialized canonical pin; performs no I/O.

    The caller reads the explicitly configured file and must only install this
    bundle when it has no persisted cumulative states. Never reload on reentry,
    model replacement or ordinary restart to overwrite progressed state.
    """
    require(isinstance(payload, bytes) and len(payload) <= 16 * 1024 * 1024, "bundle_bytes_required")
    require(_sha(expected_sha256) and hashlib.sha256(payload).hexdigest() == expected_sha256, "bundle_file_bytes_hash_mismatch")
    try:
        bundle = json.loads(payload)
    except (ValueError, UnicodeError):
        raise RiskEvidenceError("bundle_json_invalid") from None
    require(isinstance(bundle, dict) and bundle.get("schema") == "continuous-risk-state-bundle-v1"
            and bundle.get("strategy") == strategy, "bundle_identity_mismatch")
    expected = build_continuous_bundle(bundle.get("states"), strategy=strategy, owners=owners)
    require(bundle == expected, "bundle_canonical_or_review_binding_mismatch")
    return deepcopy(bundle["states"])
