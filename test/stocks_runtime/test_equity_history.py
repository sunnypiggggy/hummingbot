from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hummingbot.connector.exchange.binance_stocks.binance_stocks_fills import cumulative_fill
from stocks_runtime.binance_client import BinanceStocksReadClient
from stocks_runtime.reconciliation import HistoryReconciler


@pytest.mark.asyncio
async def test_history_follows_all_pages_using_a_fixed_millisecond_window():
    client = BinanceStocksReadClient("https://invalid")
    requests = []

    async def reply(method, path, params, signed):
        requests.append((method, path, params.copy(), signed))
        start = (params["current"] - 1) * 100
        rows = [{"executionId": str(i)} for i in range(start, min(start + 100, 205))]
        return {"total": 205, "size": 100, "page": params["current"], "rows": rows}

    client._request = reply
    result = await client.history_window("trade", 1000, 2000)
    assert len(result) == 205
    assert requests == [
        ("GET", "/sapi/v1/equity/trade/history", {"startTime": 1000, "endTime": 2000, "size": 100, "current": i}, True)
        for i in [1, 2, 3]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("page", [
    {"total": 1, "size": 100, "page": 1, "rows": []},
    {"total": 1, "size": 100, "page": 2, "rows": [{"executionId": "a"}]},
    {"total": 2, "size": 100, "page": 1, "rows": [{"executionId": "x"}, {"executionId": "x"}]},
    {"status": "F"},
])
async def test_history_never_treats_incomplete_pages_as_empty(page):
    client = BinanceStocksReadClient("https://invalid")
    client._request = AsyncMock(return_value=page)
    with pytest.raises(IOError):
        await client.history_window("trade", 1000, 2000)


@pytest.mark.asyncio
async def test_funding_separates_equity_and_cash_and_rejects_incomplete_balances():
    client = BinanceStocksReadClient("https://invalid")
    row = dict(asset="EQ_SB", free="0.50", locked="0.2", freeze="0.03", withdrawing="0.01")
    client._request = AsyncMock(return_value=[row, dict(row, asset="USDC"), {"asset": "SB"}])
    snap = await client.funding_snapshot()
    client._request.assert_awaited_once_with(
        "POST", "/sapi/v1/asset/get-funding-asset", {"needBtcValuation": "false"}, signed=True
    )
    assert snap["items"] == [dict(asset="EQ_SB", symbol="SB", free=Decimal(".50"), available=Decimal(".50"),
                                  locked=Decimal(".2"), freeze=Decimal(".03"), withdrawing=Decimal(".01"),
                                  total=Decimal(".74"))]
    assert (snap["usdc_total"], snap["usdc_available"]) == (Decimal(".74"), Decimal(".50"))
    client._request.return_value = [dict(row, locked="-0.2")]
    with pytest.raises(IOError):
        await client.funding_snapshot()
    client._request.return_value = {"data": {}}
    with pytest.raises(IOError):
        await client.funding_snapshot()


@pytest.mark.asyncio
async def test_open_orders_filters_the_account_list_locally():
    client = BinanceStocksReadClient("https://invalid")
    rows = [{"symbol": "ABC", "side": "BUY"}, {"symbol": "DEF", "side": "SELL"}]
    client._request = AsyncMock(return_value=rows)
    assert await client.open_orders("def") == [rows[1]]
    client._request.assert_awaited_once_with("GET", "/sapi/v1/equity/order/open-orders", signed=True)
    client._request.return_value = [{"side": "SELL"}]
    with pytest.raises(IOError):
        await client.open_orders("def")


def test_official_fill_handles_null_notional_execution_prices_and_late_fee():
    detail = {"filledQty": "1.25", "filledTotal": None, "avgFilledPrice": "105", "fee": "0.1",
              "trades": [{"qty": "1", "price": "100"}, {"qty": ".25", "price": "124"}]}
    assert cumulative_fill(detail) == (Decimal("1.25"), Decimal("131"), Decimal(".1"))
    assert cumulative_fill(dict(detail, fee=".15"))[-1] == Decimal(".15")
    assert cumulative_fill({"filledQty": "0", "filledTotal": None, "fee": "0"}) == (0, 0, 0)
    assert cumulative_fill({"filledQuantity": "1", "filledAmount": "90", "fee": "1"}) == (1, 90, 1)
    with pytest.raises(ValueError):
        cumulative_fill({"status": "CANCELED"})


@pytest.mark.asyncio
async def test_restart_overlap_reconciles_timed_out_order_via_two_ids(monkeypatch):
    ledger = SimpleNamespace(order_prefix="x-HBSTK", record_cumulative_fill=AsyncMock())
    rec = HistoryReconciler(ledger, 1000, 90_000)
    assert not rec.ready
    monkeypatch.setattr("stocks_runtime.reconciliation.time.time", lambda: 100)
    known = {"exchange_order_id": None, "client_order_id": "x-HBSTKabc", "symbol": "ABC",
             "side": "BUY", "status": "UNKNOWN"}
    rec._managed_orders = AsyncMock(return_value=({"x-HBSTKabc": known}, {}))
    rec._commit = AsyncMock(return_value=False)
    rec._mark_unknown = AsyncMock()
    trade = {"orderId": "one", "executionId": "fill-1", "symbol": "ABC", "side": "BUY",
             "executionAt": 93_000, "qty": "1", "price": "9"}
    detail = {"orderId": "one", "clientOrderId": "x-HBSTKabc", "symbol": "ABC", "side": "BUY",
              "status": "FILLED", "filledQty": "1", "filledTotal": "9", "fee": ".2"}
    client = SimpleNamespace(history_window=AsyncMock(side_effect=[[trade], []]), order_detail=AsyncMock(return_value=detail))
    await rec.refresh(client)
    assert client.history_window.await_args_list[0].args == ("trade", 30_000, 100_000)
    client.order_detail.assert_awaited_once_with(client_order_id="x-HBSTKabc")
    ledger.record_cumulative_fill.assert_awaited_once_with(
        client_order_id="x-HBSTKabc", exchange_order_id="one", cumulative_base=Decimal(1),
        cumulative_quote=Decimal(9), cumulative_fee=Decimal(".2"), status="FILLED")
    rec._commit.assert_awaited_once_with([("fill-1","one","ABC","BUY",93000,Decimal(1),Decimal(9),"managed")],100000,100000)


@pytest.mark.asyncio
async def test_unmatched_prefixed_order_keeps_original_checkpoint(monkeypatch):
    ledger = SimpleNamespace(order_prefix="x-HBSTK", record_cumulative_fill=AsyncMock())
    rec = HistoryReconciler(ledger, 50_000, 50_000)
    rec._managed_orders = AsyncMock(return_value=({}, {}))
    rec._commit = AsyncMock()
    rec._mark_unknown = AsyncMock()
    detail = {"orderId": "unknown", "clientOrderId": "x-HBSTK-unverified"}
    client = SimpleNamespace(history_window=AsyncMock(side_effect=[[{"orderId": "unknown"}], []]),
                             order_detail=AsyncMock(return_value=detail))
    monkeypatch.setattr("stocks_runtime.reconciliation.time.time", lambda: 60)
    with pytest.raises(ValueError, match="unresolved"):
        await rec.refresh(client)
    rec._mark_unknown.assert_awaited_once()
    rec._commit.assert_not_awaited()
    assert rec.last_complete_ms == 50_000
