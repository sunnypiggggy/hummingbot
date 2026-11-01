"""Daily target execution. No exchange object is constructed by this module."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import inspect

from .contracts import OWNER, PAIR, RuntimeConfig, dec, digest
from .ledger import ACTIVE, TERMINAL
from .broker import OrderRejected


class SharedBridge:
    def __init__(self, shared, ledger, config):
        self.shared, self.ledger, self.config = shared, ledger, config

    def flush(self):
        for row in self.ledger.pending_settlements():
            self.shared.settle_fill(OWNER, row["intent_id"], row["trade_id"], row["quote_delta"],
                                    fee_quote=row["fee_quote"], base_delta=row["base_delta"])
            self.ledger.settlement_delivered(row["trade_id"])
        events = self.ledger.pending_evidence()
        if events:
            # The economic journal keeps every transition; the shared owner
            # view consumes only the newest snapshot after all settlements.
            receipt = self.shared.publish_owner_evidence(events[-1]["payload"])
            self.ledger.set("last_shared_publication", receipt)
            self.ledger.set("last_shared_payload", events[-1]["payload"])
            for event in events:
                self.ledger.delivered(event["id"])

    def heartbeat(self):
        self.flush()
        payload = self.ledger.get("last_shared_payload")
        if payload:
            receipt = self.shared.publish_owner_evidence(payload)
            self.ledger.set("last_shared_publication", receipt)

    def reasons(self, now):
        result = []
        if not self.ledger.get("funding_registered", False):
            result.append("FUNDING_NOT_REGISTERED")
        if self.config.account_fingerprint in (None, "UNBOUND"):
            result.append("ACCOUNT_NOT_BOUND")
        ack = self.shared.acknowledgement(OWNER, self.ledger.wallet()["revision"])
        if not ack or not ack.get("accepted"):
            result.append("GUARD_OWNER_NOT_ACKNOWLEDGED")
        elif (ack.get("account_fingerprint") != self.config.account_fingerprint
              or ack.get("owner_key") != OWNER or ack.get("pair") != PAIR
              or not ack.get("generation")
              or not -2 <= now - float(ack.get("updated_at", 0)) <= self.config.acknowledgement_max_age):
            result.append("GUARD_ACK_INVALID_OR_STALE")
        elif ack.get("protocol") != "registered-owner-v1":
            result.append("GUARD_ACK_PROTOCOL_MISMATCH")
        else:
            self.ledger.set("last_accepted_guard_owner", ack)
        capabilities = self.shared.shared_capabilities(
            require_grid=True, expected_grid_generation=self.config.expected_grid_generation,
            expected_grid_hook_sha256=self.config.expected_grid_hook_sha256)
        if not capabilities or not capabilities.get("ready", False):
            result.append("SHARED_GRID_RESERVATIONS_NOT_READY")
        return result

    def protective_reasons(self, now):
        reasons = []
        if not self.ledger.get("funding_registered", False):
            reasons.append("FUNDING_NOT_REGISTERED")
        if self.config.account_fingerprint in (None, "UNBOUND"):
            reasons.append("ACCOUNT_NOT_BOUND")
        handshake = self.ledger.get("last_accepted_guard_owner", {})
        if (not handshake.get("accepted") or handshake.get("protocol") != "registered-owner-v1"
                or handshake.get("account_fingerprint") != self.config.account_fingerprint
                or handshake.get("owner_key") != OWNER or handshake.get("pair") != PAIR):
            reasons.append("OWNER_NEVER_ACKNOWLEDGED_BY_GUARD")
        if self.ledger.pending_settlements():
            reasons.append("ECONOMIC_SETTLEMENT_PENDING")
        try:
            evidence = self.shared.registered_owner_exit_evidence(OWNER)
        except (AttributeError, RuntimeError):
            evidence = {}
        if (not evidence or evidence.get("account_fingerprint") != self.config.account_fingerprint
                or evidence.get("pair") != PAIR
                or dec(evidence.get("owned_base", -1)) != self.ledger.wallet()["eth"]
                or dec(evidence.get("cash_quote", -1)) != self.ledger.wallet()["cash"]):
            reasons.append("REGISTERED_SETTLED_OWNERSHIP_MISMATCH")
        return reasons

    def reserve(self, client_id, side, quantity, maximum_cost):
        if side == "BUY":
            return self.shared.reserve_quote(OWNER, client_id, maximum_cost)
        return self.shared.reserve_base(OWNER, client_id, "ETH", quantity)

    def release(self, client_id):
        self.shared.release_reservation(OWNER, client_id)
        self.shared.release_base(OWNER, client_id)


class ExecutionEngine:
    def __init__(self, ledger, broker, rules, *, config=None, shared=None):
        self.ledger, self.broker, self.rules = ledger, broker, rules
        self.config = config or RuntimeConfig()
        self.shared = shared
        self.last_reasons = ["STOPPED"]
        self.last_result = "STOPPED"

    def plan_daily(self, action, market, now):
        """Freeze one remaining ETH quantity, not an intraday weight controller."""
        if self.ledger.active_orders():
            raise RuntimeError("Reconcile and cancel previous day orders before a new signal")
        if not -1 <= float(action) <= 1:
            raise ValueError("Action outside normalized range")
        day = datetime.fromtimestamp(now, timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        existing = self.ledger.intent(day.date().isoformat())
        if existing:
            return existing
        wallet = self.ledger.wallet()
        weight = dec(".95") * max(dec(action), dec(0))
        nav = wallet["cash"] + wallet["eth"] * market.mid
        current_weight = wallet["eth"] * market.mid / nav
        difference = weight * nav / market.mid - wallet["eth"]
        side = "BUY" if difference >= 0 else "SELL"
        force_exit = weight <= 0 and wallet["eth"] > 0
        quantity = abs(difference) if force_exit or abs(weight - current_weight) >= dec(self.config.rebalance_band) else dec(0)
        return self.ledger.create_intent(
            day=day.date().isoformat(), side=side, quantity=quantity,
            target_weight=weight, not_before=day.timestamp() + (3600 if side == "BUY" else 0),
            expires=day.timestamp() + 86400, now=now)

    async def _apply_response(self, order, response, now):
        if response is None:
            self.ledger.update_order(order["client_id"], "UNKNOWN", now=now, recovery_required=True)
            return False
        if response.get("client_id") != order["client_id"]:
            raise ValueError("Broker response belongs to a different client order")
        for fill in response.get("fills", []):
            self.ledger.apply_fill(fill, now=now)
            if ((order["kind"] == "LIMIT_MAKER" and (not fill["maker"] or dec(fill["fee"]) > 0))):
                self.ledger.set("maker_execution_violation", True)
        current = self.ledger.order(order["client_id"])
        reported = dec(response.get("executed_qty", "-1"))
        if reported < 0 or reported != dec(current["filled"]):
            self.ledger.update_order(order["client_id"], "UNKNOWN", now=now, recovery_required=True)
            return False
        status = response.get("status", "UNKNOWN")
        if status == "EXPIRED_IN_MATCH":
            self.ledger.set("last_stp_prevention", {"client_id": order["client_id"], "at": now})
        self.ledger.update_order(order["client_id"], status, exchange_id=response.get("exchange_id"),
                                 now=now, recovery_required=status == "UNKNOWN")
        if self.shared:
            self.shared.flush()
            if status in TERMINAL:
                self.shared.release(order["client_id"])
                self.shared.shared.mark_owned_order_terminal(OWNER, order["client_id"])
        return status in TERMINAL

    async def reconcile(self, now):
        for order in self.ledger.active_orders():
            try:
                response = await self.broker.query(order["client_id"])
                await self._apply_response(order, response, now)
            except Exception as error:
                self.ledger.set("last_order_error", type(error).__name__)
                self.ledger.update_order(order["client_id"], "UNKNOWN", now=now, recovery_required=True)
        if self.shared:
            self.shared.flush()

    async def _cancel(self, order, now):
        self.ledger.update_order(order["client_id"], "CANCEL_PENDING", now=now)
        try:
            response = await self.broker.cancel(order["client_id"])
            return await self._apply_response(order, response, now)
        except Exception as error:
            self.ledger.set("last_order_error", type(error).__name__)
            self.ledger.update_order(order["client_id"], "UNKNOWN", now=now, recovery_required=True)
            return False

    async def cancel_own_orders(self, now):
        await self.reconcile(now)
        for order in self.ledger.active_orders():
            if order["status"] == "UNKNOWN":
                return False
            if not await self._cancel(order, now):
                return False
        return not self.ledger.active_orders()

    async def _opposing_owned_orders(self, side, price, *, market_order=False):
        # Same account means the same STP group even when API keys differ.
        rows = await self.broker.account_open_orders()
        other_side = "SELL" if side == "BUY" else "BUY"
        result = []
        for row in rows:
            if row.get("side") != other_side:
                continue
            if self.ledger.order(row.get("client_id", "")) is not None:
                continue
            resting = dec(row["price"])
            crosses = price >= resting if side == "BUY" else price <= resting
            # A lower-priced foreign bid need not block sale into external
            # top-of-book liquidity. Explicit EXPIRE_TAKER remains the final
            # guard if a market order reaches a deeper self-owned quote.
            if crosses:
                result.append(row)
        return result

    async def _submit(self, *, intent_id, side, kind, quantity, price, now):
        if not self.shared:
            return await self._submit_reserved(intent_id=intent_id, side=side, kind=kind,
                                               quantity=quantity, price=price, now=now)
        if not self.shared.shared.acquire_lease("ETH", OWNER, ttl_seconds=30):
            self.last_reasons = ["ETH_ASSET_LEASE_BUSY"]
            return "WAITING_ASSET_LEASE"
        try:
            if side == "SELL":
                exchange_total = await self.broker.account_total("ETH")
                self.shared.shared.assert_exit_allowed(asset="ETH", exchange_total=exchange_total,
                                                       owner_key=OWNER, requested_quantity=quantity)
            return await self._submit_reserved(intent_id=intent_id, side=side, kind=kind,
                                               quantity=quantity, price=price, now=now)
        finally:
            self.shared.shared.release_lease("ETH", OWNER)

    async def _submit_reserved(self, *, intent_id, side, kind, quantity, price, now):
        previous = [row for row in self.ledger.orders() if row["intent_id"] == intent_id]
        if previous and now - previous[-1]["created_at"] < self.config.reprice_seconds:
            return "WAITING_REPRICE_COOLDOWN"
        attempts = len(previous)
        client_id = "sac-" + digest({"intent": intent_id, "attempt": attempts})[:28]
        maximum_cost = quantity * price if side == "BUY" else dec(0)
        self.ledger.reserve_order(client_id=client_id, intent_id=intent_id, side=side,
                                  kind=kind, quantity=quantity, price=price,
                                  maximum_cost=maximum_cost, now=now)
        if self.shared:
            try:
                self.shared.reserve(client_id, side, quantity, maximum_cost)
                self.shared.shared.record_owned_order(OWNER, client_id, PAIR, side)
                self.shared.flush()
            except Exception:
                self.ledger.update_order(client_id, "REJECTED", now=now)
                self.shared.release(client_id)
                self.shared.flush()
                raise
        # SUBMITTING is durable before network I/O; unknown outcomes are never
        # auto-retried with either this ID or a different one.
        try:
            response = await self.broker.place(client_id=client_id, side=side, kind=kind,
                                                quantity=quantity, price=price,
                                                self_trade_prevention="EXPIRE_TAKER")
            await self._apply_response(self.ledger.order(client_id), response, now)
        except OrderRejected:
            self.ledger.update_order(client_id, "REJECTED", now=now)
            if self.shared:
                self.shared.flush()
                self.shared.release(client_id)
                self.shared.shared.mark_owned_order_terminal(OWNER, client_id)
            return "REJECTED"
        except Exception as error:
            self.ledger.set("last_order_error", type(error).__name__)
            self.ledger.update_order(client_id, "UNKNOWN", now=now, recovery_required=True)
            return "ORDER_UNKNOWN"
        return "SUBMITTED"

    async def tick(self, market, fees, now, *, trading_enabled=False, protective_enabled=False):
        await self.reconcile(now)
        self.ledger.expire_intents(now)
        if not 0 <= now - market.observed_at <= self.config.market_max_age:
            if protective_enabled:
                await self.cancel_own_orders(now)
            self.last_reasons, self.last_result = ["MARKET_STALE"], "PAUSED"
            return self.last_result
        # A missing commission snapshot cannot silently become a zero fee.
        exit_rate = fees.taker_sell if fees is not None else dec(".002")
        if fees is not None:
            self.ledger.set("last_verified_bnb_status", {"enabled": fees.bnb_burn, "at": fees.observed_at})
        risk = self.ledger.mark(market.bid, market.mid, exit_rate, now=now)
        wallet = self.ledger.wallet()
        reasons = []
        if self.shared:
            reasons.extend(self.shared.reasons(now))
        else:
            reasons.append("SHARED_INVENTORY_NOT_CONNECTED")
        if not wallet["accounting_healthy"]:
            reasons.append("FEE_ASSET_RECONCILIATION_REQUIRED")
        if wallet["risk_locked"]:
            if not protective_enabled:
                self.last_reasons, self.last_result = reasons + ["RISK_LOCKED_NO_EXIT_AUTHORITY"], "STOPPED"
                return self.last_result
            if not await self.cancel_own_orders(now):
                self.last_reasons, self.last_result = ["EXIT_ORDER_UNRESOLVED"], "EXIT_PENDING"
                return self.last_result
            if self.ledger.get("last_verified_bnb_status", {}).get("enabled") is True:
                self.last_reasons, self.last_result = ["RISK_LOCKED", "BNB_POLICY_BLOCKED"], "EXIT_PENDING"
                return self.last_result
            # Always stop adding risk first. Ordinary Grid readiness can never
            # prevent cancellation of our own known hanging BUY.
            protected_reasons = self.shared.protective_reasons(now) if self.shared else ["SHARED_INVENTORY_NOT_CONNECTED"]
            if not wallet["accounting_healthy"]:
                protected_reasons.append("FEE_ASSET_RECONCILIATION_REQUIRED")
            if protected_reasons:
                self.last_reasons, self.last_result = protected_reasons + ["RISK_LOCKED"], "EXIT_PENDING"
                return self.last_result
            quantity = self.rules.quantity(self.ledger.wallet()["eth"])
            if not self.rules.tradable(quantity, market.bid):
                self.last_reasons, self.last_result = ["RISK_LOCKED", "EXIT_DUST_OR_FLAT"], "LOCKED"
                return self.last_result
            if await self._opposing_owned_orders("SELL", market.bid, market_order=True):
                self.last_reasons, self.last_result = ["RISK_LOCKED", "OTHER_OWNER_STP_CONFLICT"], "EXIT_PENDING"
                return self.last_result
            previous = [row for row in self.ledger.orders() if row["kind"] == "MARKET"]
            if previous and now - previous[-1]["created_at"] < self.config.reprice_seconds:
                self.last_reasons, self.last_result = ["RISK_LOCKED", "EXIT_RETRY_COOLDOWN"], "EXIT_PENDING"
                return self.last_result
            self.last_reasons = ["RISK_LOCKED"]
            self.last_result = await self._submit(intent_id="protective-exit", side="SELL", kind="MARKET",
                                                  quantity=quantity, price=market.bid, now=now)
            if self.ledger.get("last_stp_prevention", {}).get("at") == now:
                self.last_reasons.append("STP_PREVENTED_MATCH")
            if self.ledger.active_orders() or self.ledger.wallet()["eth"] > 0:
                self.last_result = "EXIT_PENDING"
            return self.last_result
        if not trading_enabled:
            reasons.append("STOPPED")
        if fees is None or not fees.normal_allowed(now, self.config.fee_max_age):
            reasons.append("ZERO_MAKER_FEE_NOT_VERIFIED_OR_BNB_ENABLED")
        if self.ledger.get("maker_execution_violation", False):
            reasons.append("ACTUAL_MAKER_EXECUTION_OR_FEE_VIOLATION")
        if reasons:
            # On permission loss cancel only known own maker orders. Unknown
            # economic state retains reservations until it is reconciled.
            pending = self.ledger.active_orders()
            waiting_for_own_update = (set(reasons) <= {"GUARD_OWNER_NOT_ACKNOWLEDGED"}
                                      and pending and now - pending[0]["created_at"] < self.config.acknowledgement_max_age)
            if protective_enabled and not waiting_for_own_update:
                await self.cancel_own_orders(now)
            self.last_reasons, self.last_result = reasons, "PAUSED"
            return self.last_result
        day = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
        intent = self.ledger.intent(day)
        active = self.ledger.active_orders()
        if active:
            order = active[0]
            if order["status"] == "UNKNOWN":
                self.last_reasons, self.last_result = ["ORDER_UNKNOWN"], "PAUSED"
                return self.last_result
            if not intent or intent["intent_id"] != order["intent_id"] or now >= intent["expires"]:
                await self._cancel(order, now)
                self.last_reasons, self.last_result = [], "OLD_ORDER_CANCELED"
                return self.last_result
            price = self.rules.price(market.bid if order["side"] == "BUY" else market.ask, order["side"])
            if price == dec(order["price"]) or now - order["created_at"] < self.config.reprice_seconds:
                self.last_reasons, self.last_result = [], "RESTING"
                return self.last_result
            if not await self._cancel(order, now):
                self.last_reasons, self.last_result = ["CANCEL_NOT_CONFIRMED"], "PAUSED"
                return self.last_result
            # Next tick rechecks the Guard acknowledgement before replacement.
            self.last_reasons, self.last_result = [], "REPRICE_CANCELED"
            return self.last_result
        if not intent or intent["status"] != "PENDING" or not intent["not_before"] <= now < intent["expires"]:
            self.last_reasons, self.last_result = [], "WAITING_DAILY_SIGNAL_OR_BUY_HOUR"
            return self.last_result
        side = intent["side"]
        price = self.rules.price(market.bid if side == "BUY" else market.ask, side)
        quantity = self.rules.quantity(dec(intent["quantity"]) - dec(intent["filled"]))
        available = self.ledger.available()
        if side == "BUY":
            nav = available["cash"] + available["eth"] * market.mid
            spendable = max(dec(0), available["available_cash"] - nav * dec(self.config.cash_floor))
            quantity = min(quantity, self.rules.quantity(spendable / price))
        else:
            quantity = min(quantity, self.rules.quantity(available["available_eth"]))
        if not self.rules.tradable(quantity, price):
            self.last_reasons, self.last_result = ["MINIMUM_ORDER_OR_ROUNDING"], "WAITING"
            return self.last_result
        if await self._opposing_owned_orders(side, price):
            self.last_reasons, self.last_result = ["OTHER_OWNER_STP_CONFLICT"], "WAITING"
            return self.last_result
        self.last_reasons = []
        self.last_result = await self._submit(intent_id=intent["intent_id"], side=side, kind="LIMIT_MAKER",
                                              quantity=quantity, price=price, now=now)
        return self.last_result
