"""Opt-in shared owner and quote reservations, with no exchange side effects.

The Guard owns reconciliation. Registered evidence is durable and is never
deleted when the derived ``owners`` view is rebuilt. Monetary updates and
reservations use the parent ledger's BEGIN IMMEDIATE transaction.
"""
from __future__ import annotations

import hashlib
import json
import time
from decimal import Decimal
from typing import Any, Mapping


PROTOCOL = "registered-owner-v1"
FRESH_SECONDS = 60


def number(value: Any) -> Decimal:
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("finite monetary value required")
    return result


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


class SharedAccountProtocol:
    """Mixed into UnifiedInventoryLedger; disabled clients keep old behavior."""

    def _initialize_shared_protocol(self, connection) -> None:
        connection.executescript("""
        CREATE TABLE IF NOT EXISTS registered_owner_evidence (
            owner_key TEXT PRIMARY KEY, account_fingerprint TEXT NOT NULL,
            pair TEXT NOT NULL, asset TEXT NOT NULL, revision INTEGER NOT NULL,
            payload_json TEXT NOT NULL, evidence_sha256 TEXT NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS registered_owner_ack (
            owner_key TEXT PRIMARY KEY, payload_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS shared_capabilities (
            consumer TEXT PRIMARY KEY, account_fingerprint TEXT NOT NULL,
            generation TEXT NOT NULL, observed_at REAL NOT NULL,
            proof_json TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE IF NOT EXISTS quote_allocations (
            owner_key TEXT NOT NULL, asset TEXT NOT NULL,
            initial_amount TEXT NOT NULL, cash TEXT NOT NULL,
            funding_reference TEXT NOT NULL UNIQUE, account_fingerprint TEXT NOT NULL,
            updated_at REAL NOT NULL, PRIMARY KEY(owner_key,asset)
        );
        CREATE TABLE IF NOT EXISTS quote_reservations (
            owner_key TEXT NOT NULL, intent_id TEXT NOT NULL, asset TEXT NOT NULL,
            maximum_cost TEXT NOT NULL, remaining TEXT NOT NULL,
            client_order_id TEXT, status TEXT NOT NULL, updated_at REAL NOT NULL,
            PRIMARY KEY(owner_key,intent_id)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS shared_order_reservation_id
            ON quote_reservations(client_order_id) WHERE client_order_id IS NOT NULL;
        CREATE TABLE IF NOT EXISTS shared_fill_settlements (
            owner_key TEXT NOT NULL, trade_id TEXT NOT NULL, payload_json TEXT NOT NULL,
            recorded_at REAL NOT NULL, PRIMARY KEY(owner_key,trade_id)
        );
        CREATE TABLE IF NOT EXISTS base_reservations (
            owner_key TEXT NOT NULL, intent_id TEXT NOT NULL, asset TEXT NOT NULL,
            quantity TEXT NOT NULL, remaining TEXT NOT NULL, status TEXT NOT NULL,
            updated_at REAL NOT NULL, PRIMARY KEY(owner_key,intent_id)
        );
        CREATE TABLE IF NOT EXISTS registered_base_balances (
            owner_key TEXT NOT NULL, asset TEXT NOT NULL, quantity TEXT NOT NULL,
            PRIMARY KEY(owner_key,asset)
        );
        CREATE TABLE IF NOT EXISTS shared_owned_orders (
            owner_key TEXT NOT NULL, client_order_id TEXT NOT NULL, pair TEXT NOT NULL,
            side TEXT NOT NULL, terminal INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(owner_key,client_order_id)
        );
        """)
        capability_columns = {row["name"] for row in connection.execute("PRAGMA table_info(shared_capabilities)")}
        if "proof_json" not in capability_columns:
            connection.execute("ALTER TABLE shared_capabilities ADD COLUMN proof_json TEXT NOT NULL DEFAULT '{}'")

    @staticmethod
    def _bound_account(connection, account_fingerprint: str | None = None) -> str:
        row = connection.execute("SELECT value FROM meta WHERE key='account_fingerprint'").fetchone()
        if row is None or not row["value"] or (account_fingerprint is not None and row["value"] != account_fingerprint):
            raise RuntimeError("shared account identity missing or changed")
        return str(row["value"])

    def bound_account_fingerprint(self) -> str:
        with self._connection() as connection:
            return self._bound_account(connection)

    def publish_owner_evidence(self, evidence: Mapping[str, Any]) -> dict:
        payload = dict(evidence)
        owner = str(payload.get("owner_key", ""))
        pair = str(payload.get("pair", ""))
        revision = payload.get("revision")
        if not owner or pair != "ETH-FDUSD" or type(revision) is not int or revision < 1:
            raise ValueError("registered ETH-FDUSD owner, positive integer revision required")
        for key in ("owned_base", "cash_quote", "reserved_quote"):
            payload[key] = str(number(payload.get(key, "0")))
            if number(payload[key]) < 0:
                raise ValueError("negative owner evidence")
        if number(payload["reserved_quote"]) > number(payload["cash_quote"]):
            raise ValueError("owner cash reservation exceeds cash")
        payload.setdefault("fill_cursor", "")
        payload.setdefault("in_flight", False)
        account = str(payload.get("account_fingerprint", ""))
        supplied_hash = payload.pop("evidence_sha256", None)
        actual_hash = digest(payload)
        # A producer may have a journal hash; preserve it as provenance but
        # always bind the acknowledged snapshot to our canonical payload hash.
        if supplied_hash:
            payload["producer_evidence_sha256"] = str(supplied_hash)
        payload_hash = digest(payload)
        now = time.time()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._bound_account(connection, account)
            previous = connection.execute("SELECT * FROM registered_owner_evidence WHERE owner_key=?", (owner,)).fetchone()
            if previous is not None:
                if previous["pair"] != pair or previous["account_fingerprint"] != account or revision < int(previous["revision"]):
                    raise RuntimeError("owner identity/revision rollback")
                if revision == int(previous["revision"]) and previous["evidence_sha256"] != payload_hash:
                    raise RuntimeError("same owner revision has different economic evidence")
            base_balance = connection.execute("SELECT quantity FROM registered_base_balances WHERE owner_key=? AND asset='ETH'", (owner,)).fetchone()
            if base_balance is None:
                connection.execute("INSERT INTO registered_base_balances VALUES(?,'ETH',?)", (owner, payload["owned_base"]))
            elif revision > int(previous["revision"]) and number(base_balance["quantity"]) != number(payload["owned_base"]):
                raise RuntimeError("owner snapshot disagrees with settled base balance")
            connection.execute(
                "INSERT OR REPLACE INTO registered_owner_evidence VALUES(?,?,?,?,?,?,?,?)",
                (owner, account, pair, "ETH", revision, json.dumps(payload, sort_keys=True), payload_hash, now),
            )
        return {"protocol": PROTOCOL, "owner_key": owner, "revision": revision,
                "evidence_sha256": payload_hash, "producer_payload_sha256": actual_hash}

    def _merge_registered_ownership(self, connection, ownership, account, now):
        merged = {asset: dict(owners) for asset, owners in ownership.items()}
        records = []
        for row in connection.execute("SELECT * FROM registered_owner_evidence"):
            payload = json.loads(row["payload_json"])
            healthy = bool(row["account_fingerprint"] == account and 0 <= now - float(row["updated_at"]) <= FRESH_SECONDS)
            # Last known inventory is retained even when freshness fails.
            balance = connection.execute("SELECT quantity FROM registered_base_balances WHERE owner_key=? AND asset=?", (row["owner_key"], row["asset"])).fetchone()
            merged.setdefault(row["asset"], {})[row["owner_key"]] = number(balance["quantity"] if balance else payload["owned_base"])
            records.append({**dict(row), "fresh": healthy, "in_flight": bool(payload.get("in_flight"))})
        return merged, records

    def _ack_registered_owners(self, connection, records, account, now, healthy):
        acknowledgements = {}
        for row in records:
            ack = {"protocol": PROTOCOL, "generation": "guard-shared-owner-v1",
                   "account_fingerprint": account, "owner_key": row["owner_key"],
                   "pair": row["pair"], "revision": int(row["revision"]),
                   "evidence_sha256": row["evidence_sha256"],
                   "accepted": bool(healthy and row["fresh"]), "updated_at": now,
                   "reason": "" if healthy and row["fresh"] else "shared_owner_or_sources_unhealthy"}
            connection.execute("INSERT OR REPLACE INTO registered_owner_ack VALUES(?,?)", (row["owner_key"], json.dumps(ack, sort_keys=True)))
            if ack["accepted"]:
                connection.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (
                    "registered_owner_accepted:" + row["owner_key"], json.dumps(ack, sort_keys=True)))
            acknowledgements[row["owner_key"]] = ack
        return acknowledgements

    def owner_ack(self, owner_key: str) -> dict:
        with self._connection() as connection:
            row = connection.execute("SELECT payload_json FROM registered_owner_ack WHERE owner_key=?", (owner_key,)).fetchone()
        return json.loads(row["payload_json"]) if row else {}

    def acknowledgement(self, owner: str, revision: int) -> dict:
        ack = self.owner_ack(owner)
        if ack and (ack["revision"] != revision or time.time() - ack["updated_at"] > FRESH_SECONDS):
            ack = {**ack, "accepted": False, "reason": "ack_revision_or_freshness"}
        return ack

    def registered_owner_exit_evidence(self, owner, account_fingerprint=None, *, expected_base=None,
                                       expected_cash=None, pair="ETH-FDUSD", now=None) -> dict:
        """Read settled ownership for a separately authorized protective exit.

        This is not a normal-order enable switch. A caller still obtains the
        asset lease, reconciles its orders, and checks current exchange total.
        A lagging current Guard revision/Grid heartbeat need not forbid a
        reduction of already confirmed, economically settled own inventory.
        """
        now = time.time() if now is None else float(now)
        with self._connection() as connection:
            account_fingerprint = self._bound_account(connection, account_fingerprint)
            registration = connection.execute("SELECT * FROM registered_owner_evidence WHERE owner_key=?", (owner,)).fetchone()
            acceptance = connection.execute("SELECT value FROM meta WHERE key=?", ("registered_owner_accepted:" + owner,)).fetchone()
            balance = connection.execute("SELECT quantity FROM registered_base_balances WHERE owner_key=? AND asset='ETH'", (owner,)).fetchone()
            allocation = connection.execute("SELECT * FROM quote_allocations WHERE owner_key=? AND asset='FDUSD'", (owner,)).fetchone()
            if registration is None or acceptance is None or balance is None or allocation is None:
                raise RuntimeError("protective ownership has no acknowledged registration/funding")
            accepted = json.loads(acceptance["value"])
            if (registration["account_fingerprint"] != account_fingerprint or registration["pair"] != pair
                    or allocation["account_fingerprint"] != account_fingerprint
                    or accepted.get("account_fingerprint") != account_fingerprint
                    or accepted.get("protocol") != PROTOCOL or accepted.get("accepted") is not True
                    or not 0 <= now - float(registration["updated_at"]) <= FRESH_SECONDS):
                raise RuntimeError("protective owner identity or current publication is not trusted")
            owned, cash = number(balance["quantity"]), number(allocation["cash"])
            if (expected_base is not None and owned != number(expected_base)) or (expected_cash is not None and cash != number(expected_cash)):
                raise RuntimeError("protective owner wallet differs from settled shared ledger")
            base_reserved = sum((number(row["remaining"]) for row in connection.execute(
                "SELECT remaining FROM base_reservations WHERE owner_key=? AND asset='ETH' AND status='ACTIVE'", (owner,))), Decimal(0))
            return {"protocol": PROTOCOL, "account_fingerprint": account_fingerprint,
                    "owner_key": owner, "pair": pair, "registered_revision": int(registration["revision"]),
                    "last_accepted_revision": int(accepted["revision"]),
                    "generation": accepted["generation"], "owned_base": str(owned),
                    "cash_quote": str(cash), "reserved_base": str(base_reserved),
                    "evidence_sha256": registration["evidence_sha256"], "accepted": True}

    def heartbeat_capability(self, consumer: str, account_fingerprint: str, generation: str, *, proof=None) -> None:
        if consumer not in {"grid-fdusd", "guard"} or not generation:
            raise ValueError("unknown shared-account participant")
        proof = dict(proof or {})
        if consumer == "grid-fdusd" and not (
            proof.get("protocol") == PROTOCOL and proof.get("enabled") is True
            and proof.get("process_identity") and len(str(proof.get("hook_sha256", ""))) == 64
            and proof.get("loaded_source_sha256") == generation
        ):
            raise ValueError("running Grid hook generation evidence required")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._bound_account(connection, account_fingerprint)
            connection.execute("INSERT OR REPLACE INTO shared_capabilities VALUES(?,?,?,?,?)", (consumer, account_fingerprint, generation, time.time(), json.dumps(proof, sort_keys=True)))

    def shared_capabilities(self, *, require_grid: bool = True, expected_grid_generation=None, expected_grid_hook_sha256=None) -> dict:
        now = time.time()
        with self._connection() as connection:
            account = self._bound_account(connection)
            rows = {r["consumer"]: dict(r) for r in connection.execute("SELECT * FROM shared_capabilities")}
        required = {"guard", "grid-fdusd"} if require_grid else {"guard"}
        ready = all(key in rows and rows[key]["account_fingerprint"] == account and 0 <= now - rows[key]["observed_at"] <= FRESH_SECONDS for key in required)
        for row in rows.values():
            row["proof"] = json.loads(row.pop("proof_json", "{}"))
        if require_grid and ready:
            grid = rows["grid-fdusd"]
            proof = grid["proof"]
            ready = bool(proof.get("protocol") == PROTOCOL and proof.get("enabled") is True
                         and proof.get("process_identity") and len(str(proof.get("hook_sha256", ""))) == 64
                         and proof.get("loaded_source_sha256") == grid["generation"]
                         and (expected_grid_generation is None or grid["generation"] == expected_grid_generation)
                         and (expected_grid_hook_sha256 is None or proof["hook_sha256"] == expected_grid_hook_sha256))
        return {"protocol": PROTOCOL, "ready": ready, "participants": rows, "account_fingerprint": account}

    @staticmethod
    def _quote_balance(connection, asset: str, account_free=None):
        if account_free is not None:
            value = number(account_free)
            if value < 0:
                raise ValueError("negative account free balance")
            return value, value
        row = connection.execute("SELECT value FROM meta WHERE key=?", ("quote_snapshot:" + asset,)).fetchone()
        if row is None:
            raise RuntimeError("fresh reconciled quote balance required")
        snapshot = json.loads(row["value"])
        if not 0 <= time.time() - float(snapshot["observed_at"]) <= 30:
            raise RuntimeError("shared quote balance expired")
        return number(snapshot["free"]), number(snapshot["total"])

    def register_allocation(self, owner, asset, amount, funding_reference, account_fingerprint, *, account_free=None) -> dict:
        amount = number(amount)
        if asset != "FDUSD" or amount < 0 or not owner or not funding_reference:
            raise ValueError("explicit nonnegative FDUSD allocation required")
        now = time.time()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._bound_account(connection, account_fingerprint)
            previous = connection.execute("SELECT * FROM quote_allocations WHERE owner_key=? AND asset=?", (owner, asset)).fetchone()
            if previous:
                if previous["account_fingerprint"] != account_fingerprint or previous["funding_reference"] != funding_reference or number(previous["initial_amount"]) != amount:
                    raise RuntimeError("allocation identity or initial amount changed")
                return dict(previous)
            free, total = self._quote_balance(connection, asset, account_free)
            allocated = sum((number(r["cash"]) for r in connection.execute("SELECT cash FROM quote_allocations WHERE asset=?", (asset,))), Decimal(0))
            if amount > free or amount + allocated > total:
                raise RuntimeError("insufficient verified unallocated FDUSD")
            connection.execute("INSERT INTO quote_allocations VALUES(?,?,?,?,?,?,?)", (owner, asset, str(amount), str(amount), funding_reference, account_fingerprint, now))
        return {"owner_key": owner, "asset": asset, "cash": str(amount), "initial_amount": str(amount)}

    register_quote_allocation = register_allocation

    def allocation(self, owner, asset="FDUSD") -> dict:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM quote_allocations WHERE owner_key=? AND asset=?", (owner, asset)).fetchone()
        return dict(row) if row else {}

    def reserve_quote(self, owner, intent_id, maximum_cost, *, account_free=None, base_asset=None) -> dict:
        cost = number(maximum_cost)
        if cost <= 0 or not intent_id:
            raise ValueError("positive maximum cost and intent required")
        now = time.time()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            asset = base_asset or ("ETH" if str(owner).startswith("sac:") else None)
            if asset:
                lease = connection.execute("SELECT holder,expires_at FROM leases WHERE asset=?", (asset,)).fetchone()
                if lease is not None and float(lease["expires_at"]) > time.time() and lease["holder"] != owner:
                    raise RuntimeError("base inventory lease held by another guard")
            allocation = connection.execute("SELECT * FROM quote_allocations WHERE owner_key=? AND asset='FDUSD'", (owner,)).fetchone()
            if allocation is None:
                raise RuntimeError("owner has no FDUSD allocation")
            self._bound_account(connection, allocation["account_fingerprint"])
            old = connection.execute("SELECT * FROM quote_reservations WHERE owner_key=? AND intent_id=?", (owner, intent_id)).fetchone()
            if old:
                if number(old["maximum_cost"]) != cost or old["status"] != "ACTIVE":
                    raise RuntimeError("reservation cannot be rewritten/reopened")
                return dict(old)
            free, total = self._quote_balance(connection, "FDUSD", account_free)
            allocated_cash = sum((number(row["cash"]) for row in connection.execute("SELECT cash FROM quote_allocations WHERE asset='FDUSD'")), Decimal(0))
            if allocated_cash > total:
                raise RuntimeError("shared FDUSD ownership deficit; funding reconciliation required")
            rows = list(connection.execute("SELECT * FROM quote_reservations WHERE asset='FDUSD' AND status IN ('ACTIVE','TERMINAL_PENDING')"))
            own_reserved = sum((number(r["remaining"]) for r in rows if r["owner_key"] == owner), Decimal(0))
            total_reserved = sum((number(r["remaining"]) for r in rows), Decimal(0))
            if cost + own_reserved > number(allocation["cash"]) or cost + total_reserved > free:
                raise RuntimeError("insufficient owned or account unreserved FDUSD")
            connection.execute("INSERT INTO quote_reservations VALUES(?,?,?,?,?,NULL,'ACTIVE',?)", (owner, intent_id, "FDUSD", str(cost), str(cost), now))
        return {"owner_key": owner, "intent_id": intent_id, "remaining": str(cost), "status": "ACTIVE"}

    def attach_reservation_order(self, owner, intent_id, client_order_id) -> None:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT client_order_id,status FROM quote_reservations WHERE owner_key=? AND intent_id=?", (owner, intent_id)).fetchone()
            if row is None or row["status"] != "ACTIVE" or row["client_order_id"] not in (None, client_order_id):
                raise RuntimeError("reservation order identity changed")
            connection.execute("UPDATE quote_reservations SET client_order_id=?,updated_at=? WHERE owner_key=? AND intent_id=?", (client_order_id, time.time(), owner, intent_id))

    def reservation_for_order(self, owner, client_order_id) -> dict:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM quote_reservations WHERE owner_key=? AND client_order_id=?", (owner, client_order_id)).fetchone()
        return dict(row) if row else {}

    def record_owned_order(self, owner, client_order_id, pair, side) -> None:
        if side not in {"BUY", "SELL"} or not pair.endswith("-FDUSD") or not client_order_id:
            raise ValueError("explicit FDUSD strategy order identity required")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            old = connection.execute("SELECT * FROM shared_owned_orders WHERE owner_key=? AND client_order_id=?", (owner, client_order_id)).fetchone()
            if old and (old["pair"] != pair or old["side"] != side):
                raise RuntimeError("owned order identity changed")
            connection.execute("INSERT OR IGNORE INTO shared_owned_orders VALUES(?,?,?,?,0)", (owner, client_order_id, pair, side))

    def known_order(self, owner, client_order_id) -> dict:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM shared_owned_orders WHERE owner_key=? AND client_order_id=?", (owner, client_order_id)).fetchone()
        return dict(row) if row else {}

    def mark_owned_order_terminal(self, owner, client_order_id) -> None:
        with self._connection() as connection:
            connection.execute("UPDATE shared_owned_orders SET terminal=1 WHERE owner_key=? AND client_order_id=?", (owner, client_order_id))

    def settle_fill(self, owner, intent_id, trade_id, quote_delta, fee_quote=0, *, base_delta=0) -> bool:
        # quote_delta ALREADY includes the quote fee; fee_quote is audit only.
        delta, fee, base = number(quote_delta), number(fee_quote), number(base_delta)
        if fee < 0 or not trade_id:
            raise ValueError("real trade identity/nonnegative fee required")
        if str(owner).startswith("sac:") and not ((delta < 0 and base > 0) or (delta > 0 and base < 0)):
            raise ValueError("SAC fill requires opposite real quote and ETH cashflows")
        payload = {"intent_id": intent_id, "quote_delta": str(delta), "fee_quote": str(fee), "base_delta": str(base)}
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = connection.execute("SELECT payload_json FROM shared_fill_settlements WHERE owner_key=? AND trade_id=?", (owner, str(trade_id))).fetchone()
            if previous:
                if json.loads(previous["payload_json"]) != payload:
                    raise RuntimeError("same trade has conflicting economics")
                return False
            allocation = connection.execute("SELECT * FROM quote_allocations WHERE owner_key=? AND asset='FDUSD'", (owner,)).fetchone()
            if allocation is None or number(allocation["cash"]) + delta < 0:
                raise RuntimeError("fill exceeds strategy quote ownership")
            if delta < 0:
                reservation = connection.execute("SELECT * FROM quote_reservations WHERE owner_key=? AND intent_id=? AND status IN ('ACTIVE','TERMINAL_PENDING')", (owner, intent_id)).fetchone()
                if reservation is None:
                    raise RuntimeError("buy fill exceeds reserved maximum cost")
                # Record an unexpected REAL quote fee rather than losing the
                # filled ETH from shared ownership. The gross purchase must
                # still fit the original maximum, and the fee may consume only
                # this owner's otherwise unreserved cash. It never authorizes
                # a larger order; the runtime separately locks normal trading.
                prior_gross = Decimal(0)
                for row in connection.execute("SELECT payload_json FROM shared_fill_settlements WHERE owner_key=?", (owner,)):
                    economic = json.loads(row["payload_json"])
                    if economic["intent_id"] == intent_id and number(economic["quote_delta"]) < 0:
                        prior_gross += -number(economic["quote_delta"]) - number(economic["fee_quote"])
                gross = -delta - fee
                other_reserved = sum((number(row["remaining"]) for row in connection.execute(
                    "SELECT remaining FROM quote_reservations WHERE owner_key=? AND intent_id<>? AND status IN ('ACTIVE','TERMINAL_PENDING')", (owner, intent_id))), Decimal(0))
                if (gross <= 0 or prior_gross + gross > number(reservation["maximum_cost"])
                        or number(allocation["cash"]) + delta < other_reserved):
                    raise RuntimeError("buy gross exceeds reservation or real fee exceeds own unreserved cash")
                remaining = max(Decimal(0), number(reservation["remaining"]) + delta)
                connection.execute("UPDATE quote_reservations SET remaining=?,updated_at=? WHERE owner_key=? AND intent_id=?", (str(remaining), time.time(), owner, intent_id))
            if base < 0:
                reservation = connection.execute("SELECT * FROM base_reservations WHERE owner_key=? AND intent_id=? AND status='ACTIVE'", (owner, intent_id)).fetchone()
                if reservation is None or -base > number(reservation["remaining"]):
                    raise RuntimeError("sell fill exceeds reserved ETH")
                connection.execute("UPDATE base_reservations SET remaining=?,updated_at=? WHERE owner_key=? AND intent_id=?", (str(number(reservation["remaining"]) + base), time.time(), owner, intent_id))
            base_balance = connection.execute("SELECT quantity FROM registered_base_balances WHERE owner_key=? AND asset='ETH'", (owner,)).fetchone()
            if base != 0:
                if base_balance is None or number(base_balance["quantity"]) + base < 0:
                    raise RuntimeError("fill exceeds registered owned ETH")
                connection.execute("UPDATE registered_base_balances SET quantity=? WHERE owner_key=? AND asset='ETH'", (str(number(base_balance["quantity"]) + base), owner))
            connection.execute("UPDATE quote_allocations SET cash=?,updated_at=? WHERE owner_key=? AND asset='FDUSD'", (str(number(allocation["cash"]) + delta), time.time(), owner))
            connection.execute("INSERT INTO shared_fill_settlements VALUES(?,?,?,?)", (owner, str(trade_id), json.dumps(payload, sort_keys=True), time.time()))
        return True

    settle_quote_fill = settle_fill

    def release_reservation(self, owner, intent_id) -> None:
        with self._connection() as connection:
            connection.execute("UPDATE quote_reservations SET remaining='0',status='RELEASED',updated_at=? WHERE owner_key=? AND intent_id=?", (time.time(), owner, intent_id))

    release_quote_reservation = release_reservation

    def mark_reservation_terminal(self, owner, intent_id) -> None:
        """Terminal event is not proof that all economic fills were consumed."""
        with self._connection() as connection:
            connection.execute("UPDATE quote_reservations SET status='TERMINAL_PENDING',updated_at=? WHERE owner_key=? AND intent_id=? AND status='ACTIVE'", (time.time(), owner, intent_id))

    def terminal_quote_reservations(self, owner) -> list:
        with self._connection() as connection:
            return [dict(row) for row in connection.execute("SELECT * FROM quote_reservations WHERE owner_key=? AND status='TERMINAL_PENDING'", (owner,))]

    def has_settled_trade(self, owner, trade_id) -> bool:
        with self._connection() as connection:
            return connection.execute("SELECT 1 FROM shared_fill_settlements WHERE owner_key=? AND trade_id=?", (owner, str(trade_id))).fetchone() is not None

    def has_registered_pair(self, pair) -> bool:
        with self._connection() as connection:
            return connection.execute("SELECT 1 FROM registered_owner_evidence WHERE pair=?", (pair,)).fetchone() is not None

    def order_owner(self, client_order_id, pair) -> str | None:
        with self._connection() as connection:
            rows = list(connection.execute("SELECT owner_key FROM shared_owned_orders WHERE client_order_id=? AND pair=?", (client_order_id, pair)))
        if len(rows) > 1:
            raise RuntimeError("ambiguous shared order ownership")
        return str(rows[0]["owner_key"]) if rows else None

    def reserve_base(self, owner, intent_id, asset, quantity) -> dict:
        quantity = number(quantity)
        if quantity <= 0 or asset not in {"ETH", "BTC"}:
            raise ValueError("positive owned base reservation required")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            lease = connection.execute("SELECT holder,expires_at FROM leases WHERE asset=?", (asset,)).fetchone()
            if lease is not None and float(lease["expires_at"]) > time.time() and lease["holder"] != owner:
                raise RuntimeError("base inventory lease held by another guard")
            old = connection.execute("SELECT * FROM base_reservations WHERE owner_key=? AND intent_id=?", (owner, intent_id)).fetchone()
            if old:
                if number(old["quantity"]) != quantity or old["asset"] != asset or old["status"] != "ACTIVE":
                    raise RuntimeError("base reservation cannot be rewritten/reopened")
                return dict(old)
            evidence = connection.execute("SELECT quantity FROM registered_base_balances WHERE owner_key=? AND asset=?", (owner, asset)).fetchone()
            if evidence:
                owned = number(evidence["quantity"])
            else:
                row = connection.execute("SELECT quantity FROM owners WHERE owner_key=? AND asset=?", (owner, asset)).fetchone()
                owned = number(row["quantity"]) if row else Decimal(0)
            reserved = sum((number(r["remaining"]) for r in connection.execute("SELECT remaining FROM base_reservations WHERE owner_key=? AND asset=? AND status='ACTIVE'", (owner, asset))), Decimal(0))
            if quantity + reserved > owned:
                raise RuntimeError("sell reservation exceeds own base inventory")
            connection.execute("INSERT INTO base_reservations VALUES(?,?,?,?,?,'ACTIVE',?)", (owner, intent_id, asset, str(quantity), str(quantity), time.time()))
        return {"owner_key": owner, "intent_id": intent_id, "remaining": str(quantity)}

    def release_base(self, owner, intent_id) -> None:
        with self._connection() as connection:
            connection.execute("UPDATE base_reservations SET remaining='0',status='RELEASED',updated_at=? WHERE owner_key=? AND intent_id=?", (time.time(), owner, intent_id))
