"""Opt-in Grid hooks and Guard cancellation against real shared SQLite."""
import asyncio
from decimal import Decimal
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from live_guard.account_inventory import UnifiedInventoryLedger, api_key_fingerprint
from hummingbot.core.data_type.common import OrderType, TradeType
from hummingbot.core.data_type.trade_fee import DeductedFromReturnsTradeFee
from hummingbot.strategy.strategy_v2_base import StrategyV2Base


@pytest.fixture
def grid(tmp_path):
    from test.test_grid_live_runtime_risk import GridLiveRuntimeRiskTest
    strategy = GridLiveRuntimeRiskTest().strategy()
    strategy.config.shared_account_protocol_enabled = True
    strategy.config.shared_account_inventory_directory = str(tmp_path)
    strategy.loaded_source_sha256 = "a" * 64
    strategy.loaded_at = time.time()
    strategy.startup_reconcile_complete = True
    strategy.connector.api_key = "fake-only-grid-key"
    shared = UnifiedInventoryLedger(tmp_path)
    account = api_key_fingerprint(strategy.connector.api_key)
    shared.bind_account(account)
    shared.reconcile(account_fingerprint=account, balances={
        "BTC": {"free": "1", "total": "1"}, "ETH": {"free": "1", "total": "1"},
        "FDUSD": {"free": "620", "total": "620"}},
        ownership={"BTC": {strategy._SHARED_OWNER: ".002"}, "ETH": {strategy._SHARED_OWNER: ".05"}},
        evidence_sha256="fake-economic-source", open_order_counts={}, sources_healthy=True)
    return strategy, shared


def test_grid_buy_reserves_own_quote_and_market_reentry_is_blocked(grid):
    strategy, shared = grid
    with patch.object(StrategyV2Base, "buy", return_value="grid-test-buy"):
        strategy._submit_ordinary_grid_order("ETH-FDUSD", "BUY", Decimal("2000"), Decimal(".01"), generation=1)
    reservation = shared.reservation_for_order(strategy._SHARED_OWNER, "grid-test-buy")
    assert Decimal(reservation["remaining"]) == Decimal("20.020")
    assert shared.known_order(strategy._SHARED_OWNER, "grid-test-buy")["side"] == "BUY"
    capability = shared.shared_capabilities()
    assert capability["ready"] and capability["participants"]["grid-fdusd"]["proof"]["process_identity"]
    with pytest.raises(RuntimeError, match="MARKET reentry"):
        strategy.buy("binance", "ETH-FDUSD", Decimal(".01"), OrderType.MARKET)


def test_cancel_event_keeps_reserve_until_late_fill_and_rest_final_evidence(grid):
    strategy, shared = grid
    with patch.object(StrategyV2Base, "buy", return_value="grid-test-buy"):
        strategy._submit_ordinary_grid_order("ETH-FDUSD", "BUY", Decimal("2000"), Decimal(".01"), generation=1)
    strategy._forget_order("grid-test-buy")
    reservation = shared.reservation_for_order(strategy._SHARED_OWNER, "grid-test-buy")
    assert reservation["status"] == "TERMINAL_PENDING" and Decimal(reservation["remaining"]) > 0
    fill = SimpleNamespace(trading_pair="ETH-FDUSD", order_id="grid-test-buy", price=Decimal("2000"),
        amount=Decimal(".01"), order_type=OrderType.LIMIT_MAKER, trade_type=TradeType.BUY,
        trade_fee=DeductedFromReturnsTradeFee(percent=Decimal("0")), exchange_trade_id="late-trade")
    strategy.did_fill_order(fill)
    assert Decimal(shared.allocation(strategy._SHARED_OWNER)["cash"]) == (
        strategy.config.reserve_quote + sum((row.quote for row in strategy.ledgers.values()), Decimal("0")))
    assert "grid-test-buy" not in strategy.ledgers["ETH-FDUSD"].open_order_ids
    strategy.connector._order_tracker = SimpleNamespace(all_fillable_orders={
        "grid-test-buy": SimpleNamespace(trading_pair="ETH-FDUSD")})
    strategy.connector.exchange_symbol_associated_to_pair = AsyncMock(return_value="ETHFDUSD")
    strategy.connector._api_get = AsyncMock(side_effect=[
        {"status": "CANCELED", "orderId": "10", "executedQty": ".01"}, [{"id": "late-trade", "qty": ".01"}],
    ])
    asyncio.run(strategy._settle_shared_terminal_orders(shared))
    assert shared.reservation_for_order(strategy._SHARED_OWNER, "grid-test-buy")["status"] == "RELEASED"


def test_grid_guard_cancels_only_proven_grid_orders_and_rejects_unknown(grid):
    strategy, shared = grid
    from live_guard.grid_live_guard import Guard
    guard = Guard.__new__(Guard)
    guard.inventory_ledger = shared
    guard.database = lambda name: None
    calls = []
    guard.emergency_exchange = SimpleNamespace(
        _signed=lambda method, path, params: calls.append((method, path, params)),
        cancel_all_orders=lambda pair: (_ for _ in ()).throw(AssertionError("pair cancellation prohibited")))
    account = shared.bound_account_fingerprint()
    shared.publish_owner_evidence({"account_fingerprint": account, "owner_key": "sac:eth-fdusd-200",
        "pair": "ETH-FDUSD", "revision": 1, "owned_base": "0", "cash_quote": "200"})
    shared.record_owned_order(strategy._SHARED_OWNER, "grid-test", "ETH-FDUSD", "BUY")
    shared.record_owned_order("sac:eth-fdusd-200", "sac-test", "ETH-FDUSD", "BUY")
    foreign = guard._cancel_grid_pair_orders("FDUSD", "ETH-FDUSD", [
        {"clientOrderId": "grid-test"}, {"clientOrderId": "sac-test"}])
    assert foreign == [{"clientOrderId": "sac-test"}]
    assert calls == [("DELETE", "/api/v3/order", {"symbol": "ETHFDUSD", "origClientOrderId": "grid-test"})]
    with pytest.raises(RuntimeError, match="ownership unknown"):
        guard._cancel_grid_pair_orders("FDUSD", "ETH-FDUSD", [{"clientOrderId": "manual-order"}])


def test_connector_stp_is_explicit_verified_and_old_default_is_unchanged():
    from hummingbot.connector.exchange.binance.binance_exchange import BinanceExchange
    async def check():
        default = BinanceExchange("fake-key", "fake-secret", trading_pairs=["ETH-FDUSD"], trading_required=False)
        default.exchange_symbol_associated_to_pair = AsyncMock(return_value="ETHFDUSD")
        default._api_post = AsyncMock(return_value={"orderId": 1, "transactTime": 1000})
        args = dict(order_id="fake-order", trading_pair="ETH-FDUSD", amount=Decimal(".01"),
                    trade_type=TradeType.BUY, order_type=OrderType.LIMIT_MAKER, price=Decimal("2000"))
        await default._place_order(**args)
        assert "selfTradePreventionMode" not in default._api_post.call_args.kwargs["data"]
        with pytest.raises(ValueError, match="not verified"):
            await default._place_order(**args, self_trade_prevention_mode="EXPIRE_TAKER")
        default._allowed_stp_modes["ETH-FDUSD"] = ("EXPIRE_TAKER", "EXPIRE_MAKER")
        await default._place_order(**args, self_trade_prevention_mode="EXPIRE_TAKER")
        assert default._api_post.call_args.kwargs["data"]["selfTradePreventionMode"] == "EXPIRE_TAKER"
        with pytest.raises(ValueError, match="not verified"):
            await default._place_order(**args, self_trade_prevention_mode="EXPIRE_MAKER")
    asyncio.run(check())
