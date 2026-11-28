from __future__ import annotations

import hashlib
import hmac
import time
from decimal import Decimal
from typing import Any, Dict, Optional
from urllib.parse import urlencode

import aiohttp


class BinanceOrderNotFoundError(IOError):
    """Raised when Binance explicitly reports an order does not exist."""


def _is_order_not_found(status: int, payload: Any) -> bool:
    if status not in {200, 400, 404} or not isinstance(payload, dict):
        return False
    if payload.get("code") in (-2013, "-2013"):
        return True
    message = str(payload.get("msg", payload.get("message", ""))).strip().lower().rstrip(".")
    return message in {"order does not exist", "order not found"}


class BinanceStocksReadClient:
    """Small read-only client for runtime reconciliation.

    Deliberately contains no place/cancel method. Economic actions must pass
    through ExecutorService and the managed connector.
    """

    def __init__(self, rest_url: str, api_key: str = "", api_secret: str = ""):
        self.rest_url = rest_url.rstrip("/")
        self.api_key = api_key
        self.api_secret = api_secret.encode()
        self._session: Optional[aiohttp.ClientSession] = None
        self._time_offset_ms = 0

    async def start(self) -> None:
        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        try:
            response = await self._request("GET", "/api/v3/time")
            server_ms = int(response.get("serverTime", int(time.time() * 1000)))
            self._time_offset_ms = server_ms - int(time.time() * 1000)
        except Exception:
            self._time_offset_ms = 0

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def _request(
        self, method: str, path: str, params: Optional[Dict[str, Any]] = None, signed: bool = False
    ) -> Any:
        if self._session is None:
            raise RuntimeError("Binance client is not started")
        query = dict(params or {})
        headers: Dict[str, str] = {"X-MBX-APIKEY": self.api_key} if self.api_key else {}
        if signed:
            if not self.api_key or not self.api_secret:
                raise PermissionError("read-only Binance Stocks credentials are unavailable")
            query.update({"timestamp": int(time.time() * 1000) + self._time_offset_ms, "recvWindow": 5000})
            encoded = urlencode(query)
            query["signature"] = hmac.new(self.api_secret, encoded.encode(), hashlib.sha256).hexdigest()
            headers["X-MBX-APIKEY"] = self.api_key
        try:
            async with self._session.request(method, f"{self.rest_url}{path}", params=query, headers=headers) as response:
                payload = await response.json(content_type=None)
                if path == "/sapi/v1/equity/order/detail" and _is_order_not_found(response.status, payload):
                    raise BinanceOrderNotFoundError(f"Binance Stocks {path} order not found")
                if response.status >= 400:
                    raise IOError(f"Binance Stocks {path} failed HTTP {response.status}")
                if isinstance(payload, dict) and str(payload.get("status", "S")).upper() == "F":
                    raise IOError(f"Binance Stocks {path} rejected request")
                return payload
        except BinanceOrderNotFoundError:
            raise
        except (aiohttp.ClientError, TimeoutError, ValueError):
            # Transport exceptions may contain the full signed URL.
            raise IOError(f"Binance Stocks {path} did not return a usable response") from None

    @staticmethod
    def payload(response: Any) -> Any:
        if isinstance(response, dict):
            for key in ("data", "result"):
                if key in response and response[key] is not None:
                    return response[key]
        return response

    async def exchange_info(self) -> Any:
        return self.payload(await self._request("GET", "/sapi/v1/equity/market/exchangeInfo"))

    async def quote(self, symbol: str) -> Dict[str, Any]:
        requested_at_ms = int(time.time() * 1000) + self._time_offset_ms
        row = self.payload(await self._request(
            "GET", "/sapi/v1/equity/market/quote", {"symbol": symbol.upper()}
        ))
        if not isinstance(row, dict) or row.get("symbol", row.get("s")) != symbol.upper():
            raise IOError("missing or mismatched equity quote")
        return dict(row, requestStartedAt=requested_at_ms)

    async def open_orders(self, symbol: Optional[str] = None) -> Any:
        rows = self.payload(await self._request("GET", "/sapi/v1/equity/order/open-orders", signed=True))
        if not isinstance(rows, list) or any(
            not isinstance(row, dict) or not row.get("symbol") or row.get("side") not in {"BUY", "SELL"}
            for row in rows
        ):
            raise IOError("invalid open equity orders response")
        return [row for row in rows if symbol is None or row["symbol"] == symbol.upper()]

    async def history_window(
        self, kind: str, start_ms: int, end_ms: int, symbol: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[dict]:
        if kind not in {"order", "trade"} or not 0 <= start_ms <= end_ms:
            raise ValueError("invalid equity history window")
        if limit is not None and limit <= 0:
            raise ValueError("history limit must be positive")
        page_size = min(100, limit) if limit is not None else 100
        params = {"startTime": start_ms, "endTime": end_ms, "size": page_size, "current": 1}
        if symbol:
            params["symbol"] = symbol.upper()
        expected_total = None
        seen = set()
        output = []
        id_field = "executionId" if kind == "trade" else "orderId"
        while True:
            page = self.payload(await self._request(
                "GET", f"/sapi/v1/equity/{kind}/history", params, signed=True
            ))
            if not isinstance(page, dict) or not isinstance(page.get("rows"), list):
                raise IOError("invalid equity history page")
            if (page.get("page") != params["current"] or page.get("size") != page_size
                    or type(page.get("total")) is not int or page["total"] < 0):
                raise IOError("invalid equity history pagination")
            if expected_total is None:
                expected_total = page["total"]
            expected_count = min(page_size, expected_total - len(output))
            if page["total"] != expected_total or len(page["rows"]) != expected_count:
                raise IOError("equity history window changed or has missing rows")
            for row in page["rows"]:
                identity = row.get(id_field) if isinstance(row, dict) else None
                if not isinstance(identity, str) or not identity or identity in seen:
                    raise IOError("invalid or duplicate equity history identity")
                output.append(row)
                seen.add(identity)
            if len(output) == expected_total or (limit is not None and len(output) >= limit):
                return output[:limit]
            params["current"] += 1

    async def _recent_history(self, kind, symbol, limit, start_ms, end_ms):
        end = end_ms if end_ms is not None else int(time.time() * 1000) + self._time_offset_ms
        start = start_ms if start_ms is not None else max(0, end - 86_400_000)
        return await self.history_window(kind, start, end, symbol, limit)

    async def order_history(self, symbol=None, limit=100, *, start_ms=None, end_ms=None):
        return await self._recent_history("order", symbol, limit, start_ms, end_ms)

    async def trade_history(self, symbol=None, limit=100, *, start_ms=None, end_ms=None):
        return await self._recent_history("trade", symbol, limit, start_ms, end_ms)

    async def order_detail(self, *, order_id=None, client_order_id=None):
        if bool(order_id) == bool(client_order_id):
            raise ValueError("exactly one order identity is required")
        params = {"orderId": order_id} if order_id else {"clientOrderId": client_order_id}
        row = self.payload(await self._request("GET", "/sapi/v1/equity/order/detail", params, signed=True))
        if (not isinstance(row, dict) or not row.get("orderId")
                or any(row.get(key) != value for key, value in params.items())):
            raise IOError("equity order detail identity mismatch")
        return row

    async def funding_assets(self):
        rows = self.payload(await self._request(
            "POST", "/sapi/v1/asset/get-funding-asset", {"needBtcValuation": "false"}, signed=True,
        ))
        if not isinstance(rows, list):
            raise IOError("invalid funding wallet response")
        return rows

    async def api_restrictions(self):
        data = self.payload(await self._request("GET", "/sapi/v1/account/apiRestrictions", signed=True))
        if not isinstance(data, dict) or type(data.get("enableReading")) is not bool:
            raise IOError("invalid Binance API restrictions")
        return data

    async def funding_snapshot(self):
        # Orders can change while the request is in flight. Only treat local changes made
        # before request start as covered by this observation; receipt time is for display.
        observed_at_ms = int(time.time() * 1000)
        rows = await self.funding_assets()
        positions, seen = [], set()
        cash_total = cash_available = Decimal(0)
        for row in rows:
            asset = row.get("asset") if isinstance(row, dict) else None
            if not isinstance(asset, str) or not asset or asset in seen:
                raise IOError("invalid or duplicate funding wallet asset")
            seen.add(asset)
            if asset != "USDC" and not asset.startswith("EQ_"):
                continue
            if asset == "EQ_":
                raise IOError("empty funding equity symbol")
            amounts = {k: Decimal(str(row[k])) for k in ("free", "locked", "freeze", "withdrawing")}
            if any(not value.is_finite() or value < 0 for value in amounts.values()):
                raise IOError("invalid funding wallet quantity")
            total = sum(amounts.values(), Decimal(0))
            if asset == "USDC":
                cash_total, cash_available = total, amounts["free"]
            else:
                positions.append(dict(asset=asset, symbol=asset[3:], total=total,
                                      available=amounts["free"], **amounts))
        return dict(source="binance_funding_wallet", observed_at_ms=observed_at_ms,
                    received_at_ms=int(time.time() * 1000),
                    items=positions, usdc_total=cash_total, usdc_available=cash_available)

    async def funding_positions(self):
        return await self.funding_snapshot()

    async def funding_usdc(self) -> tuple[Decimal, Decimal]:
        snapshot = await self.funding_snapshot()
        return snapshot["usdc_total"], snapshot["usdc_available"]
