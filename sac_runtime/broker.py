"""Mock broker and an explicit opt-in Hummingbot Binance adapter.

There is deliberately no cancel-all method. Native objects and secrets are
constructed only by ``from_secret(..., live_authorized=True)``.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import hmac
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .contracts import ExchangeRules, Fees, Market, PAIR, SYMBOL, dec


class OrderRejected(RuntimeError):
    """A definitive exchange rejection, as distinct from a network ambiguity."""


class MockBroker:
    def __init__(self):
        self.orders = {}
        self.foreign_orders = []
        self.private_requests = 0
        self.economic_requests = 0
        self.mock_requests = 0
        self.uncertain_next_submit = False
        self.uncertain_next_cancel = False
        self.balances = {"ETH": dec(0), "FDUSD": dec(200)}

    async def place(self, *, client_id, side, kind, quantity, price, self_trade_prevention):
        if client_id in self.orders or not client_id.startswith("sac-"):
            raise ValueError("Duplicate or foreign client ID")
        if self_trade_prevention != "EXPIRE_TAKER":
            raise ValueError("Unsafe STP mode")
        self.mock_requests += 1
        self.orders[client_id] = {"client_id": client_id, "side": side, "kind": kind,
                                  "quantity": str(quantity), "price": str(price), "executed_qty": "0",
                                  "exchange_id": str(len(self.orders) + 1), "status": "NEW", "fills": [],
                                  "self_trade_prevention": self_trade_prevention}
        if self.uncertain_next_submit:
            self.uncertain_next_submit = False
            raise TimeoutError("Simulated unknown submission outcome")
        return copy.deepcopy(self.orders[client_id])

    async def query(self, client_id):
        return copy.deepcopy(self.orders.get(client_id))

    async def cancel(self, client_id):
        if not client_id.startswith("sac-") or client_id not in self.orders:
            raise ValueError("Can cancel own orders only")
        self.mock_requests += 1
        if self.uncertain_next_cancel:
            self.uncertain_next_cancel = False
            raise TimeoutError("Simulated cancel uncertainty")
        if self.orders[client_id]["status"] not in {"FILLED", "EXPIRED_IN_MATCH"}:
            self.orders[client_id]["status"] = "CANCELED"
        return copy.deepcopy(self.orders[client_id])

    async def account_open_orders(self):
        return copy.deepcopy(self.foreign_orders + [row for row in self.orders.values()
                                                    if row["status"] in {"NEW", "PARTIALLY_FILLED"}])

    def fill(self, client_id, *, quantity, price, fee="0", fee_asset="FDUSD", maker=True, trade_id=None, timestamp=None):
        order = self.orders[client_id]
        quantity, price = dec(quantity), dec(price)
        filled = dec(order["executed_qty"]) + quantity
        if filled > dec(order["quantity"]):
            raise ValueError("Mock overfill")
        order["executed_qty"] = str(filled)
        order["status"] = "FILLED" if filled == dec(order["quantity"]) else "PARTIALLY_FILLED"
        order["fills"].append({"trade_id": str(trade_id or f"{order['exchange_id']}-{len(order['fills'])}"),
                               "client_id": client_id, "side": order["side"], "quantity": str(quantity),
                               "quote": str(quantity * price), "fee": str(fee), "fee_asset": fee_asset, "maker": maker,
                               "timestamp": time.time() if timestamp is None else float(timestamp)})
        sign = 1 if order["side"] == "BUY" else -1
        self.balances["ETH"] += sign * quantity - (dec(fee) if fee_asset == "ETH" else dec(0))
        self.balances["FDUSD"] -= sign * quantity * price + (dec(fee) if fee_asset == "FDUSD" else dec(0))

    async def account_total(self, asset):
        return self.balances.get(asset, dec(0))


class HummingbotBroker:
    """Uses the compiled connector's signing, throttling and order submission.

    Read backfills are scoped to the actual order ID. A cancellation is never
    considered settled until query status and actual trade quantities agree.
    """
    def __init__(self, connector, *, api_key, api_secret):
        self.connector = connector
        self._api_key, self._api_secret = api_key, api_secret
        self.private_requests = self.economic_requests = 0
        self.rules = None
        self._owned_ids = set()

    @classmethod
    def from_secret(cls, path, *, live_authorized=False):
        if not live_authorized:
            raise RuntimeError("Native connector requires an explicit armed session")
        secret = json.loads(Path(path).read_text(encoding="utf-8"))
        if set(secret) - {"api_key", "api_secret"}:
            raise ValueError("Secret may contain only the selected Binance key and secret")
        key, value = secret.get("api_key"), secret.get("api_secret")
        if not key or not value:
            raise ValueError("Incomplete Binance secret")
        from hummingbot.connector.exchange.binance.binance_exchange import BinanceExchange
        connector = BinanceExchange(binance_api_key=key, binance_api_secret=value,
                                    trading_pairs=[PAIR], trading_required=True,
                                    self_trade_prevention_mode="EXPIRE_TAKER")
        return cls(connector, api_key=key, api_secret=value)

    @property
    def account_fingerprint(self):
        return hashlib.sha256(self._api_key.encode()).hexdigest()

    async def initialize(self):
        await self.connector._update_time_synchronizer()
        response = await self.connector._api_get(path_url="/exchangeInfo", params={"symbol": SYMBOL})
        info = next((row for row in response["symbols"] if row["symbol"] == SYMBOL), None)
        self.rules = ExchangeRules.from_exchange_info(info or {})
        await self.connector._update_trading_rules()
        return self.rules

    async def _get(self, path, params=None):
        self.private_requests += 1
        return await self.connector._api_get(path_url=path, params=params or {}, is_auth_required=True,
                                             limit_id="/account" if path == "/account/commission" else path)

    async def account_free(self):
        response = await self._get("/account")
        if response.get("canTrade") is not True:
            raise ValueError("Account cannot trade")
        return {row["asset"]: dec(row["free"]) for row in response["balances"]}

    async def account_total(self, asset):
        response = await self._get("/account")
        row = next((row for row in response["balances"] if row["asset"] == asset), None)
        if row is None:
            raise ValueError("Required asset missing from account response")
        return dec(row["free"]) + dec(row["locked"])

    def _bnb_status_read(self):
        # SAPI has a different prefix from the connector's Spot base URL.
        # This narrowly scoped GET has no mutating counterpart and no retries.
        stamp = int(self.connector._time_synchronizer.time() * 1000)
        query = urlencode({"timestamp": stamp, "recvWindow": 5000})
        signature = hmac.new(self._api_secret.encode(), query.encode(), hashlib.sha256).hexdigest()
        request = Request("https://api.binance.com/sapi/v1/bnbBurn?" + query + "&signature=" + signature,
                          headers={"X-MBX-APIKEY": self._api_key}, method="GET")
        try:
            with urlopen(request, timeout=10) as response:
                value = json.load(response)
        except Exception as error:
            # Never propagate a signed URL from an HTTP exception.
            raise RuntimeError("Account BNB discount status could not be verified") from None
        if type(value.get("spotBNBBurn")) is not bool:
            raise ValueError("Malformed BNB discount status")
        return value["spotBNBBurn"]

    async def fees(self):
        commission = await self._get("/account/commission", {"symbol": SYMBOL})
        self.private_requests += 1
        bnb = await asyncio.to_thread(self._bnb_status_read)
        return Fees.from_account_commission(commission, bnb_burn=bnb, observed_at=time.time())

    async def market(self):
        value = await self.connector._api_get(path_url="/ticker/bookTicker", params={"symbol": SYMBOL})
        return Market(dec(value["bidPrice"]), dec(value["askPrice"]), time.time())

    async def hourly(self, *, end_time):
        import pandas as pd
        rows, start = [], int((end_time - 200 * 86400) * 1000)
        end = int(end_time * 1000)
        while start < end:
            batch = await self.connector._api_get(path_url="/klines", params={
                "symbol": SYMBOL, "interval": "1h", "startTime": start, "endTime": end - 1, "limit": 1000},
                limit_id="/exchangeInfo")
            if not batch:
                raise ValueError("Missing warmup market hours")
            rows.extend(batch)
            following = int(batch[-1][0]) + 3600000
            if following <= start:
                raise ValueError("Nonprogressing market pagination")
            start = following
        frame = pd.DataFrame([[float(x) for x in row[1:6]] for row in rows],
                             index=pd.to_datetime([row[0] for row in rows], unit="ms", utc=True),
                             columns=["open", "high", "low", "close", "volume"])
        return frame.loc[frame.index < pd.Timestamp(end_time, unit="s", tz="UTC")]

    def register_existing_orders(self, orders):
        for order in orders:
            if not order["client_id"].startswith("sac-"):
                raise ValueError("Foreign persisted order")
            self._owned_ids.add(order["client_id"])

    async def place(self, *, client_id, side, kind, quantity, price, self_trade_prevention):
        if client_id in self._owned_ids or not client_id.startswith("sac-"):
            raise ValueError("Duplicate or foreign client ID")
        if self_trade_prevention != "EXPIRE_TAKER" or self.rules is None:
            raise ValueError("Verified exchange rules and safe STP required")
        from hummingbot.core.data_type.common import OrderType, TradeType
        self._owned_ids.add(client_id)
        self.private_requests += 1
        self.economic_requests += 1
        try:
            exchange_id, _ = await self.connector._place_order(
                order_id=client_id, trading_pair=PAIR, amount=quantity,
                trade_type=TradeType.BUY if side == "BUY" else TradeType.SELL,
                order_type=OrderType.LIMIT_MAKER if kind == "LIMIT_MAKER" else OrderType.MARKET,
                price=price, self_trade_prevention_mode="EXPIRE_TAKER")
        except IOError as error:
            # Binance -2010 denotes an order rejected by the engine. Do not
            # classify a timeout, a 5xx, or an unknown acknowledgement as this.
            if '"code":-2010' in str(error).replace(" ", "") or '"code":-1013' in str(error).replace(" ", ""):
                raise OrderRejected("Exchange rejected the order") from None
            raise
        if exchange_id == "UNKNOWN":
            return None
        return await self.query(client_id)

    async def query(self, client_id):
        if client_id not in self._owned_ids:
            raise ValueError("Order not registered in this runtime's journal")
        response = await self._get("/order", {"symbol": SYMBOL, "origClientOrderId": client_id})
        if response.get("clientOrderId") != client_id or response.get("symbol") != SYMBOL:
            raise ValueError("Order identity mismatch")
        rows, cursor = [], 0
        while True:
            params = {"symbol": SYMBOL, "orderId": response["orderId"], "limit": 1000}
            params["fromId"] = cursor
            page = await self._get("/myTrades", params)
            if any(row.get("orderId") != response["orderId"] or row.get("symbol", SYMBOL) != SYMBOL for row in page):
                raise ValueError("Foreign trade in scoped backfill")
            rows.extend(page)
            if len(page) < 1000:
                break
            next_cursor = int(page[-1]["id"]) + 1
            if cursor is not None and next_cursor <= cursor:
                raise ValueError("Nonprogressing trade backfill")
            cursor = next_cursor
        fills = [{"trade_id": str(row["id"]), "client_id": client_id,
                  "side": "BUY" if row["isBuyer"] else "SELL", "quantity": row["qty"],
                  "quote": row["quoteQty"], "fee": row["commission"],
                  "fee_asset": row["commissionAsset"], "maker": row["isMaker"],
                  "timestamp": row["time"] / 1000} for row in rows]
        return {"client_id": client_id, "exchange_id": str(response["orderId"]),
                "executed_qty": response["executedQty"], "status": response["status"], "fills": fills}

    async def cancel(self, client_id):
        if client_id not in self._owned_ids:
            raise ValueError("Cannot cancel another owner's order")
        self.private_requests += 1
        self.economic_requests += 1
        await self.connector._api_delete(path_url="/order", params={"symbol": SYMBOL, "origClientOrderId": client_id},
                                          is_auth_required=True)
        return await self.query(client_id)

    async def account_open_orders(self):
        self.private_requests += 1
        rows = await self.connector._api_get(path_url="/openOrders", params={"symbol": SYMBOL},
                                             is_auth_required=True, limit_id="/account")
        return [{"client_id": row["clientOrderId"], "side": row["side"], "price": row["price"]} for row in rows]

    async def close(self):
        # Close native HTTP sessions without invoking connector cancel helpers.
        factory = getattr(self.connector, "_web_assistants_factory", None)
        if factory is not None:
            connection = getattr(factory, "_connections_factory", None)
            session = getattr(connection, "_shared_client", None)
            if session is not None and not session.closed:
                await session.close()
