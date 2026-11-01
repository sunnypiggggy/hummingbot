"""One-writer economic journal for the SAC owner's 200 FDUSD account.

Exchange fills, not order intentions, move cash or inventory. SQLite transactions
also append an outbox event, so a restart cannot silently lose ownership evidence.
"""
from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
import json
import math
import sqlite3
import time

from .contracts import OWNER, PAIR, canonical, dec, digest

ACTIVE = ("SUBMITTING", "NEW", "PARTIALLY_FILLED", "CANCEL_PENDING", "UNKNOWN")
TERMINAL = ("FILLED", "CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH")


class Ledger:
    def __init__(self, directory, *, account_fingerprint="UNBOUND"):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "sac.sqlite"
        self.account_fingerprint = account_fingerprint
        with self.transaction() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS wallet(id INTEGER PRIMARY KEY CHECK(id=1),
                    cash TEXT NOT NULL, eth TEXT NOT NULL, high_water TEXT NOT NULL,
                    mtm_high_water TEXT NOT NULL, risk_locked INTEGER NOT NULL,
                    risk_reason TEXT NOT NULL, accounting_healthy INTEGER NOT NULL,
                    revision INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS intents(
                    intent_id TEXT PRIMARY KEY, day TEXT UNIQUE NOT NULL, side TEXT NOT NULL,
                    quantity TEXT NOT NULL, filled TEXT NOT NULL DEFAULT '0',
                    target_weight TEXT NOT NULL, not_before REAL NOT NULL,
                    expires REAL NOT NULL, status TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS orders(
                    client_id TEXT PRIMARY KEY, intent_id TEXT NOT NULL, side TEXT NOT NULL,
                    kind TEXT NOT NULL, quantity TEXT NOT NULL, price TEXT NOT NULL,
                    filled TEXT NOT NULL DEFAULT '0', quote_filled TEXT NOT NULL DEFAULT '0',
                    reserved_quote TEXT NOT NULL, status TEXT NOT NULL,
                    created_at REAL NOT NULL, updated_at REAL NOT NULL,
                    exchange_id TEXT, recovery_required INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS fills(
                    trade_id TEXT PRIMARY KEY, client_id TEXT NOT NULL, payload TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL, quantity TEXT NOT NULL, quote TEXT NOT NULL,
                    fee TEXT NOT NULL, fee_asset TEXT NOT NULL, maker INTEGER NOT NULL,
                    created_at REAL NOT NULL, executed_at REAL NOT NULL, received_at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS journal(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL,
                    payload TEXT NOT NULL, created_at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS outbox(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, revision INTEGER NOT NULL,
                    payload TEXT NOT NULL, delivered INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS economic_outbox(
                    trade_id TEXT PRIMARY KEY, intent_id TEXT NOT NULL,
                    quote_delta TEXT NOT NULL, base_delta TEXT NOT NULL,
                    fee_quote TEXT NOT NULL, delivered INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS model_hour_marks(
                    hour_end REAL PRIMARY KEY, price TEXT NOT NULL);
            """)
            fill_columns = {row["name"] for row in db.execute("PRAGMA table_info(fills)")}
            for column in ("executed_at", "received_at"):
                if column not in fill_columns:
                    db.execute(f"ALTER TABLE fills ADD COLUMN {column} REAL")
            for row in db.execute("SELECT trade_id,payload,created_at FROM fills WHERE executed_at IS NULL OR received_at IS NULL").fetchall():
                actual_time = float(json.loads(row["payload"]).get("timestamp", row["created_at"]))
                db.execute("UPDATE fills SET executed_at=?,received_at=? WHERE trade_id=?",
                           (actual_time, row["created_at"], row["trade_id"]))
            existing = db.execute("SELECT value FROM meta WHERE key='account_fingerprint'").fetchone()
            if existing and json.loads(existing[0]) != account_fingerprint:
                unbound = json.loads(existing[0]) == "UNBOUND" and account_fingerprint != "UNBOUND"
                economically_empty = not db.execute("SELECT 1 FROM fills LIMIT 1").fetchone() and not db.execute("SELECT 1 FROM orders LIMIT 1").fetchone()
                if not (unbound and economically_empty):
                    raise ValueError("Persisted SAC account identity changed")
                db.execute("UPDATE meta SET value=? WHERE key='account_fingerprint'", (canonical(account_fingerprint),))
            db.execute("INSERT OR IGNORE INTO meta VALUES('account_fingerprint',?)", (canonical(account_fingerprint),))
            db.execute("INSERT OR IGNORE INTO wallet VALUES(1,'200','0','200','200',0,'',1,0)")
            db.execute("INSERT OR IGNORE INTO meta VALUES('mode','\"STOPPED\"')")
            db.execute("INSERT OR IGNORE INTO meta VALUES('funding_registered','false')")

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA journal_mode=WAL")
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def get(self, key, default=None):
        with self.transaction() as db:
            row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return default if row is None else json.loads(row[0])

    def set(self, key, value):
        with self.transaction() as db:
            db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, canonical(value)))

    @staticmethod
    def _journal(db, kind, payload, now):
        db.execute("INSERT INTO journal(kind,payload,created_at) VALUES(?,?,?)", (kind, canonical(payload), now))

    def _publish(self, db, now):
        db.execute("UPDATE wallet SET revision=revision+1 WHERE id=1")
        wallet = dict(db.execute("SELECT * FROM wallet WHERE id=1").fetchone())
        active = [dict(row) for row in db.execute("SELECT * FROM orders WHERE status IN (?,?,?,?,?)", ACTIVE)]
        cursor = db.execute("SELECT COALESCE(MAX(rowid),0) FROM fills").fetchone()[0]
        reserved = sum((dec(row["reserved_quote"]) for row in active), dec(0))
        evidence = dict(account_fingerprint=self.account_fingerprint, owner_key=OWNER, pair=PAIR,
                        revision=wallet["revision"], owned_base=wallet["eth"], cash_quote=wallet["cash"],
                        fill_cursor=str(cursor), reserved_quote=str(reserved), in_flight=bool(active), updated_at=now)
        db.execute("INSERT INTO outbox(revision,payload) VALUES(?,?)", (wallet["revision"], canonical(evidence)))

    def publish(self, now=None):
        with self.transaction() as db:
            self._publish(db, time.time() if now is None else now)

    def pending_evidence(self):
        with self.transaction() as db:
            return [{**dict(row), "payload": json.loads(row["payload"])}
                    for row in db.execute("SELECT * FROM outbox WHERE delivered=0 ORDER BY id")]

    def delivered(self, event_id):
        with self.transaction() as db:
            db.execute("UPDATE outbox SET delivered=1 WHERE id=?", (event_id,))

    def pending_settlements(self):
        with self.transaction() as db:
            return [dict(row) for row in db.execute("SELECT * FROM economic_outbox WHERE delivered=0 ORDER BY rowid")]

    def settlement_delivered(self, trade_id):
        with self.transaction() as db:
            db.execute("UPDATE economic_outbox SET delivered=1 WHERE trade_id=?", (str(trade_id),))

    def wallet(self):
        with self.transaction() as db:
            value = dict(db.execute("SELECT * FROM wallet WHERE id=1").fetchone())
            for key in ("cash", "eth", "high_water", "mtm_high_water"):
                value[key] = dec(value[key])
            value["risk_locked"] = bool(value["risk_locked"])
            value["accounting_healthy"] = bool(value["accounting_healthy"])
            return value

    def active_orders(self):
        with self.transaction() as db:
            return [dict(row) for row in db.execute("SELECT * FROM orders WHERE status IN (?,?,?,?,?) ORDER BY created_at", ACTIVE)]

    def order(self, client_id):
        with self.transaction() as db:
            row = db.execute("SELECT * FROM orders WHERE client_id=?", (client_id,)).fetchone()
            return dict(row) if row else None

    def orders(self):
        with self.transaction() as db:
            return [dict(row) for row in db.execute("SELECT * FROM orders ORDER BY created_at")]

    def available(self):
        wallet = self.wallet()
        orders = self.active_orders()
        wallet["available_cash"] = wallet["cash"] - sum((dec(x["reserved_quote"]) for x in orders), dec(0))
        wallet["available_eth"] = wallet["eth"] - sum((dec(x["quantity"]) - dec(x["filled"])
                                                        for x in orders if x["side"] == "SELL"), dec(0))
        if min(wallet["available_cash"], wallet["available_eth"]) < 0:
            raise RuntimeError("Local reservations exceed owned funds")
        return wallet

    def create_intent(self, *, day, side, quantity, target_weight, not_before, expires, now):
        if side not in ("BUY", "SELL") or dec(quantity) < 0 or expires <= not_before:
            raise ValueError("Invalid daily intention")
        intent_id = "sac-" + digest({"day": day, "owner": OWNER})[:24]
        with self.transaction() as db:
            old = db.execute("SELECT * FROM intents WHERE day=?", (day,)).fetchone()
            if old:
                return dict(old)
            db.execute("INSERT INTO intents VALUES(?,?,?,?,?,?,?,?,?)", (
                intent_id, day, side, str(dec(quantity)), "0", str(dec(target_weight)),
                not_before, expires, "PENDING" if dec(quantity) > 0 else "COMPLETED"))
            self._journal(db, "daily_intent", {"intent_id": intent_id, "day": day,
                          "side": side, "quantity": str(dec(quantity)), "target_weight": str(dec(target_weight))}, now)
            return dict(db.execute("SELECT * FROM intents WHERE intent_id=?", (intent_id,)).fetchone())

    def intent(self, day):
        with self.transaction() as db:
            row = db.execute("SELECT * FROM intents WHERE day=?", (day,)).fetchone()
            return dict(row) if row else None

    def expire_intents(self, now):
        with self.transaction() as db:
            db.execute("UPDATE intents SET status='EXPIRED' WHERE expires<=? AND status='PENDING'", (now,))

    def reserve_order(self, *, client_id, intent_id, side, kind, quantity, price,
                      maximum_cost, now):
        quantity, price, maximum_cost = dec(quantity), dec(price), dec(maximum_cost)
        if side not in ("BUY", "SELL") or kind not in ("LIMIT_MAKER", "MARKET") or quantity <= 0:
            raise ValueError("Invalid order")
        with self.transaction() as db:
            old = db.execute("SELECT * FROM orders WHERE client_id=?", (client_id,)).fetchone()
            if old:
                raise RuntimeError("Client ID has already been used; query, never resubmit")
            active = list(db.execute("SELECT * FROM orders WHERE status IN (?,?,?,?,?)", ACTIVE))
            if active:
                raise RuntimeError("At most one active order")
            wallet = db.execute("SELECT * FROM wallet WHERE id=1").fetchone()
            if side == "BUY" and (maximum_cost < quantity * price or maximum_cost > dec(wallet["cash"])):
                raise ValueError("Buy exceeds own available funds")
            if side == "SELL" and quantity > dec(wallet["eth"]):
                raise ValueError("Sell exceeds own inventory")
            db.execute("INSERT INTO orders VALUES(?,?,?,?,?,?, '0','0',?,'SUBMITTING',?,?,NULL,0)", (
                client_id, intent_id, side, kind, str(quantity), str(price),
                str(maximum_cost if side == "BUY" else dec(0)), now, now))
            self._journal(db, "order_reserved", {"client_id": client_id, "side": side,
                          "quantity": str(quantity), "maximum_cost": str(maximum_cost)}, now)
            self._publish(db, now)

    def update_order(self, client_id, status, *, exchange_id=None, now=None, recovery_required=False):
        if status not in ACTIVE + TERMINAL:
            raise ValueError("Unrecognized exchange status")
        now = time.time() if now is None else now
        with self.transaction() as db:
            row = db.execute("SELECT * FROM orders WHERE client_id=?", (client_id,)).fetchone()
            if not row:
                raise ValueError("Order is not owned by this runtime")
            # A delayed NEW event may not revive a terminal order.
            if row["status"] in TERMINAL and status in ACTIVE and not (status == "UNKNOWN" and recovery_required):
                return
            new_exchange_id = str(exchange_id) if exchange_id is not None else row["exchange_id"]
            if (row["status"] == status and row["exchange_id"] == new_exchange_id
                    and bool(row["recovery_required"]) == bool(recovery_required)):
                return
            reserve = "0" if status in TERMINAL else row["reserved_quote"]
            db.execute("UPDATE orders SET status=?,exchange_id=COALESCE(?,exchange_id),updated_at=?,"
                       "reserved_quote=?,recovery_required=? WHERE client_id=?",
                       (status, str(exchange_id) if exchange_id is not None else None,
                        now, reserve, int(recovery_required), client_id))
            self._journal(db, "order_state", {"client_id": client_id, "status": status}, now)
            self._publish(db, now)

    def apply_fill(self, fill, *, now=None):
        required = ("trade_id", "client_id", "side", "quantity", "quote", "fee", "fee_asset", "maker", "timestamp")
        if any(key not in fill for key in required) or type(fill["maker"]) is not bool:
            raise ValueError("Full actual fill evidence is required")
        now = time.time() if now is None else now
        payload = {key: fill[key] for key in required}
        payload = {**payload, "trade_id": str(payload["trade_id"])}
        event_time = float(fill.get("timestamp", now))
        if not math.isfinite(event_time) or event_time > now + 2:
            raise ValueError("Invalid or future actual trade timestamp")
        if "timestamp" in fill:
            payload["timestamp"] = event_time
        quantity, quote, fee = (dec(fill[key]) for key in ("quantity", "quote", "fee"))
        if quantity <= 0 or quote <= 0 or fee < 0:
            raise ValueError("Invalid fill economics")
        payload.update({key: str(dec(fill[key]).normalize()) for key in ("quantity", "quote", "fee")})
        checksum = digest(payload)
        with self.transaction() as db:
            prior = db.execute("SELECT payload_sha256 FROM fills WHERE trade_id=?", (payload["trade_id"],)).fetchone()
            if prior:
                if prior[0] != checksum:
                    raise RuntimeError("Duplicate trade ID has conflicting evidence")
                return False
            order = db.execute("SELECT * FROM orders WHERE client_id=?", (fill["client_id"],)).fetchone()
            if not order or order["side"] != fill["side"]:
                raise ValueError("Fill belongs to a foreign order")
            filled = dec(order["filled"]) + quantity
            if filled > dec(order["quantity"]):
                raise ValueError("Fill exceeds submitted quantity")
            wallet = db.execute("SELECT * FROM wallet WHERE id=1").fetchone()
            cash, eth = dec(wallet["cash"]), dec(wallet["eth"])
            fee_quote = fee if fill["fee_asset"] == "FDUSD" else dec(0)
            fee_eth = fee if fill["fee_asset"] == "ETH" else dec(0)
            if fill["side"] == "BUY":
                cash, eth = cash - quote - fee_quote, eth + quantity - fee_eth
            else:
                cash, eth = cash + quote - fee_quote, eth - quantity - fee_eth
            if min(cash, eth) < 0:
                raise ValueError("Actual fill would exceed this owner's funds; reconciliation required")
            healthy = wallet["accounting_healthy"] and (fee == 0 or fill["fee_asset"] in ("FDUSD", "ETH"))
            db.execute("UPDATE wallet SET cash=?,eth=?,accounting_healthy=? WHERE id=1", (str(cash), str(eth), int(healthy)))
            db.execute("INSERT INTO economic_outbox VALUES(?,?,?,?,?,0)", (
                payload["trade_id"], order["client_id"], str(cash - dec(wallet["cash"])),
                str(eth - dec(wallet["eth"])), str(fee_quote)))
            db.execute("INSERT INTO fills(trade_id,client_id,payload,payload_sha256,quantity,quote,fee,fee_asset,maker,created_at,executed_at,received_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (
                payload["trade_id"], fill["client_id"], canonical(payload), checksum,
                str(quantity), str(quote), str(fee), fill["fee_asset"], int(fill["maker"]), now, event_time, now))
            status = "FILLED" if filled == dec(order["quantity"]) else (
                order["status"] if order["status"] in TERMINAL else "PARTIALLY_FILLED")
            reserve = max(dec(0), dec(order["reserved_quote"]) - quote - fee_quote)
            if status in TERMINAL:
                reserve = dec(0)
            db.execute("UPDATE orders SET filled=?,quote_filled=?,reserved_quote=?,status=?,updated_at=? WHERE client_id=?",
                       (str(filled), str(dec(order["quote_filled"]) + quote), str(reserve), status, now, fill["client_id"]))
            intent = db.execute("SELECT * FROM intents WHERE intent_id=?", (order["intent_id"],)).fetchone()
            if intent:
                intent_filled = dec(intent["filled"]) + quantity
                db.execute("UPDATE intents SET filled=?,status=? WHERE intent_id=?", (
                    str(intent_filled), "COMPLETED" if intent_filled >= dec(intent["quantity"]) else intent["status"],
                    order["intent_id"]))
            self._journal(db, "fill", payload, now)
            self._publish(db, now)
            return True

    def mark(self, bid, mid, taker_sell_rate, *, now=None):
        bid, mid, rate = dec(bid), dec(mid), dec(taker_sell_rate)
        if bid <= 0 or mid < bid or not 0 <= rate < 1:
            raise ValueError("Invalid valuation evidence")
        now = time.time() if now is None else now
        with self.transaction() as db:
            wallet = db.execute("SELECT * FROM wallet WHERE id=1").fetchone()
            nav = dec(wallet["cash"]) + dec(wallet["eth"]) * bid * (1 - rate)
            mtm = dec(wallet["cash"]) + dec(wallet["eth"]) * mid
            peak = max(dec(wallet["high_water"]), nav)
            drawdown = max(dec(0), 1 - nav / peak)
            locked = bool(wallet["risk_locked"]) or drawdown >= dec(".10")
            reason = wallet["risk_reason"] or ("DRAWDOWN_10_PERCENT" if locked else "")
            db.execute("UPDATE wallet SET high_water=?,risk_locked=?,risk_reason=? WHERE id=1",
                       (str(peak), int(locked), reason))
            if locked and not wallet["risk_locked"]:
                self._journal(db, "risk_locked", {"nav": str(nav), "peak": str(peak), "drawdown": str(drawdown)}, now)
                db.execute("INSERT OR REPLACE INTO meta VALUES('mode','\"STOPPED\"')")
            db.execute("INSERT OR REPLACE INTO meta VALUES('last_valuation',?)", (canonical({
                "nav": str(nav), "mtm": str(mtm), "drawdown": str(drawdown), "at": now}),))
            return {"nav": nav, "mtm": mtm, "drawdown": drawdown, "risk_locked": locked}

    def mark_model_hours(self, marks, *, known_before):
        """Hourly-close high-water for observation13, independent of live risk.

        Fills are replayed at exchange event time, so a poll after an hour
        boundary cannot assign that trade to an earlier completed bar.
        """
        with self.transaction() as db:
            for hour_end, price in marks:
                hour_end, price = float(hour_end), dec(price)
                if (not math.isfinite(hour_end) or hour_end % 3600 != 0
                        or hour_end > known_before or price <= 0):
                    raise ValueError("Only completed UTC hour closes may mark the model")
                old = db.execute("SELECT price FROM model_hour_marks WHERE hour_end=?", (hour_end,)).fetchone()
                if old and dec(old["price"]) != price:
                    raise ValueError("Previously completed hour price changed")
                db.execute("INSERT OR IGNORE INTO model_hour_marks VALUES(?,?)", (hour_end, str(price)))
            fills = iter(db.execute("SELECT payload,executed_at FROM fills ORDER BY executed_at,trade_id"))
            following = next(fills, None)
            cash, eth, high_water = dec(200), dec(0), dec(200)
            for mark in db.execute("SELECT * FROM model_hour_marks WHERE hour_end<=? ORDER BY hour_end", (known_before,)):
                while following is not None and following["executed_at"] <= mark["hour_end"]:
                    fill = json.loads(following["payload"])
                    quantity, quote, fee = (dec(fill[key]) for key in ("quantity", "quote", "fee"))
                    sign = 1 if fill["side"] == "BUY" else -1
                    eth += sign * quantity - (fee if fill["fee_asset"] == "ETH" else dec(0))
                    cash -= sign * quote + (fee if fill["fee_asset"] == "FDUSD" else dec(0))
                    following = next(fills, None)
                if min(cash, eth) < 0:
                    raise RuntimeError("Historical owned account replay became negative")
                high_water = max(high_water, cash + eth * dec(mark["price"]))
            db.execute("UPDATE wallet SET mtm_high_water=? WHERE id=1", (str(high_water),))
            return high_water

    def reset_risk(self, *, acknowledge, now=None):
        if acknowledge != "I_REVIEWED_SAC_ETH_FDUSD_RISK":
            raise ValueError("Explicit local risk review acknowledgement required")
        if self.active_orders() or self.wallet()["eth"] > 0:
            raise RuntimeError("Outstanding orders or inventory must be reconciled before reset")
        now = time.time() if now is None else now
        with self.transaction() as db:
            cash = db.execute("SELECT cash FROM wallet WHERE id=1").fetchone()[0]
            db.execute("UPDATE wallet SET risk_locked=0,risk_reason='',high_water=?,mtm_high_water=? WHERE id=1", (cash, cash))
            db.execute("INSERT OR REPLACE INTO meta VALUES('mode','\"STOPPED\"')")
            self._journal(db, "risk_reviewed", {"cash": cash, "mode": "STOPPED"}, now)

    def status(self):
        wallet = self.available()
        with self.transaction() as db:
            fills = db.execute("SELECT COUNT(*) FROM fills").fetchone()[0]
            fees = {}
            for row in db.execute("SELECT fee,fee_asset FROM fills"):
                fees[row["fee_asset"]] = fees.get(row["fee_asset"], dec(0)) + dec(row["fee"])
        return {**wallet, "mode": self.get("mode", "STOPPED"), "funding_registered": self.get("funding_registered", False),
                "fill_count": fills, "fees_by_asset": fees, "orders": self.active_orders(),
                "valuation": self.get("last_valuation"), "account_fingerprint": self.account_fingerprint,
                "owner": OWNER, "pair": PAIR}
