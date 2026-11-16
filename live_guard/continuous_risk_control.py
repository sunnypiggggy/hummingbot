"""DCA integration for persistent cumulative budgets, separate from cycle PnL.

This mixin never submits an order, resets a budget or invents an opening anchor.
Existing owned-inventory liquidation remains the only economic exit path.
"""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path

try:
    from continuous_risk_budget import (
        canonical_sha256, evaluate_continuous_risk, load_continuous_bundle, policy_for,
    )
    from dca_live_common import LIVE_PAIRS
except ModuleNotFoundError:
    from scripts.continuous_risk_budget import (
        canonical_sha256, evaluate_continuous_risk, load_continuous_bundle, policy_for,
    )
    from scripts.dca_live_common import LIVE_PAIRS


class ContinuousRiskControlMixin:
    def _continuous_mode(self):
        mode = str(getattr(self, "continuous_risk_mode", "off"))
        if mode not in {"off", "observe", "enforce"}:
            raise ValueError("unsupported DCA continuous risk mode")
        return mode

    def _continuous_owners(self):
        return {"portfolio": "dca:portfolio", "pairs": {
            pair: "dca:" + spec.bot_name for pair, spec in LIVE_PAIRS.items()}}

    def _load_continuous_bootstrap(self):
        if "continuous_risk_states" in self.state:
            return  # An existing, even invalid, state is never silently replaced.
        path = getattr(self, "continuous_risk_bootstrap_path", "")
        pin = getattr(self, "continuous_risk_bootstrap_sha256", "")
        if not path or not pin:
            return
        try:
            states = load_continuous_bundle(Path(path).read_bytes(), pin, strategy="dca",
                                            owners=self._continuous_owners())
            self.state["continuous_risk_states"] = states
            self.state.pop("continuous_risk_bootstrap_error", None)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.state["continuous_risk_bootstrap_error"] = type(exc).__name__

    def _continuous_inventory(self, now):
        try:
            status = json.loads(self.inventory_ledger.status_path.read_text(encoding="utf-8"))
            age = now - float(status["generated_at"])
            if status.get("sources_healthy") is not True or not -5 <= age <= 90:
                return None
            return status
        except (OSError, AttributeError, ValueError, TypeError, KeyError):
            return None

    @staticmethod
    def _continuous_economic_equity(snapshot, inventory, owner, now):
        if not isinstance(snapshot, dict) or not isinstance(inventory, dict):
            return None
        try:
            pair = snapshot["pair"]
            asset = pair.split("-", 1)[0]
            account = inventory["assets"][asset]
            owned, quote, mark = (Decimal(str(snapshot[k])) for k in ("owned_base", "quote_balance", "mark_price"))
            contract_owned = Decimal(str(account["owners"][owner]))
            age = now - float(snapshot["observed_at"])
            if (not all(value.is_finite() for value in (owned, quote, mark, contract_owned))
                    or owned < 0 or mark <= 0 or owned != contract_owned
                    or Decimal(str(account["ownership_deficit"])) != 0
                    or snapshot.get("reconciliation_status") != "RECONCILED" or not -5 <= age <= 90):
                return None
            # Do not use snapshot.equity/pnl_quote: those contain the recovery
            # period offset. Base-denominated fees are already in owned_base.
            return quote + owned * mark
        except (ValueError, TypeError, KeyError, ArithmeticError):
            return None

    def _update_continuous_risk(self, snapshots, *, now, risk_actions_enabled):
        mode = self._continuous_mode()
        if mode == "off":
            if "continuous_risk" in self.state:
                self.state["continuous_risk"] = {"schema": "continuous-risk-view-v1", "mode": "off"}
            return
        self._load_continuous_bootstrap()
        original = self.state.get("continuous_risk_states")
        malformed = original is not None and not isinstance(original, dict)
        previous = original if isinstance(original, dict) else {}
        raw_pairs = previous.get("pairs")
        malformed = malformed or (raw_pairs is not None and not isinstance(raw_pairs, dict))
        states = {"pairs": dict(raw_pairs) if isinstance(raw_pairs, dict) else {}, "portfolio": previous.get("portfolio")}
        if malformed:
            states = {"pairs": {}, "portfolio": None}
        owners = self._continuous_owners()
        view = {"schema": "continuous-risk-view-v1", "mode": mode, "pairs": {}}
        inventory = self._continuous_inventory(now)
        equities = {}
        for pair, spec in LIVE_PAIRS.items():
            source = snapshots.get(spec.bot_name)
            snapshot = source if isinstance(source, dict) else None
            economic = self._continuous_economic_equity(snapshot, inventory, owners["pairs"][pair], now)
            equities[pair] = economic
            evidence = canonical_sha256({"owner": owners["pairs"][pair], "equity": None if economic is None else str(economic),
                "observed_at": now, "inventory_evidence": str((inventory or {}).get("evidence_sha256")),
                "source": {k: str((snapshot or {}).get(k)) for k in (
                    "owned_base", "quote_balance", "mark_price", "observed_at", "database_event_at")}})
            result = evaluate_continuous_risk(states["pairs"].get(pair), mode=mode, policy=policy_for("dca", "pair"),
                owner=owners["pairs"][pair], quote_asset="USDT", equity=economic, observed_at=now,
                observation_id=f"dca:{pair}:{now}", evidence_sha256=evidence)
            states["pairs"][pair], view["pairs"][pair] = result["state"], result["decision"]
        total = sum(equities.values(), Decimal(0)) if all(v is not None for v in equities.values()) else None
        evidence = canonical_sha256({"scope": "dca:portfolio", "observed_at": now,
                                    "pair_decisions": view["pairs"]})
        result = evaluate_continuous_risk(states["portfolio"], mode=mode, policy=policy_for("dca", "portfolio"),
            owner=owners["portfolio"], quote_asset="USDT", equity=total, observed_at=now,
            observation_id=f"dca:portfolio:{now}", evidence_sha256=evidence)
        states["portfolio"], view["portfolio"] = result["state"], result["decision"]
        if not malformed:
            self.state["continuous_risk_states"] = states
        self.state["continuous_risk"] = view
        # Journal the latch before any later ordinary order/reentry or exit.
        self._save()
        for pair, spec in LIVE_PAIRS.items():
            snapshot = snapshots.get(spec.bot_name)
            if snapshot is None:
                continue
            pair_decision = view["pairs"][pair]
            portfolio = view["portfolio"]
            blocked = not self._continuous_gate_allowed(pair)
            if risk_actions_enabled and mode == "enforce" and (
                    pair_decision.get("protective_exit_required") is True or portfolio.get("protective_exit_required") is True):
                scope = "portfolio" if portfolio.get("protective_exit_required") is True else "strategy"
                self._trigger_recoverable(spec.bot_name, snapshot, mechanism="cumulative_risk_budget", scope=scope,
                    trigger_value=portfolio.get("loss_quote") if scope == "portfolio" else pair_decision.get("loss_quote"),
                    reason="累计风险预算已触发；退出后需人工风险预算复核")
                recovery = self.state["bots"][spec.bot_name]["recovery"]
                recovery["latch_after_exit"] = True
                constraints = recovery.setdefault("recovery_constraints", {})
                constraints["manual_budget_review_required"] = True
            recovery = self.state.get("bots", {}).get(spec.bot_name, {}).get("recovery")
            if isinstance(recovery, dict):
                recovery["continuous_risk_pair"] = pair
                recovery["continuous_entry_allowed"] = not blocked
        self._save()

    def _continuous_gate_allowed(self, pair):
        if self._continuous_mode() != "enforce":
            return True
        view = self.state.get("continuous_risk") or {}
        if not isinstance(view, dict):
            return False
        pairs = view.get("pairs")
        pair_decision = pairs.get(pair) if isinstance(pairs, dict) else None
        portfolio = view.get("portfolio")
        return (view.get("mode") == "enforce" and isinstance(pair_decision, dict) and isinstance(portfolio, dict)
                and pair_decision.get("ordinary_entry_allowed") is True
                and portfolio.get("ordinary_entry_allowed") is True)

    def _reentry_permitted(self, state, macro, technical, portfolio_all_gates):
        if self._continuous_mode() == "enforce" and not self._continuous_gate_allowed(state.get("continuous_risk_pair")):
            return False
        return super()._reentry_permitted(state, macro, technical, portfolio_all_gates)
