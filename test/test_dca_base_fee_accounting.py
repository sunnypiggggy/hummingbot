import json
from decimal import Decimal as D

import pytest

from scripts.dca_live_common import base_fee_correction, trade_pnl_from_rows
from live_guard.dca_live_report import row_metrics
from live_guard.telegram_notifications import build_event, format_event


def fill(side="BUY", token="ETH", fee="0.00000720"):
    return (side, 2564590000, 7200, 18465, 1789873350000,
            json.dumps({"percent": "0", "flat_fees": [{"token": token, "amount": fee}]}), "ETH-USDT")


def test_actual_base_fee_reduces_inventory_not_cash_twice():
    row = fill()
    result = trade_pnl_from_rows([row], D("2564.59"))
    report = row_metrics([row])
    assert result["net_base"] == D("0.0071928")
    assert result["quote_cashflow"] - result["fees_quote"] == -D("0.0072") * D("2564.59")
    assert report["net_base"] == result["net_base"]
    assert report["cashflow_quote"] == result["quote_cashflow"]
    assert trade_pnl_from_rows([row], D("2564.59")) == result


def test_quote_and_third_currency_do_not_change_base():
    for token in ("USDT", "BNB"):
        assert base_fee_correction(fill(token=token)) == (D(0), D(0))


def test_sell_fee_and_partial_fills_are_actual_units():
    result = trade_pnl_from_rows([fill("SELL"), fill("BUY")], D("2564.59"))
    assert result["net_base"] == -D("0.0000144")


def test_legacy_rows_are_not_guessed_and_invalid_evidence_is_rejected():
    assert base_fee_correction(fill()[:5]) == (D(0), D(0))
    with pytest.raises(ValueError):
        base_fee_correction(fill(fee="NaN"))
    with pytest.raises(ValueError):
        base_fee_correction((*fill()[:5], "broken", "ETH-USDT"))


def test_deficit_message_reports_the_restricted_action():
    event = build_event(
        source="test", strategy="account", bot="shared-binance-spot", pair="BTC-USDT",
        mechanism="account_inventory", transition="INVENTORY_OWNERSHIP_DEFICIT",
        reason="confirmed_strategy_ownership_exceeds_exchange_balance", severity="warning",
        action="fail_closed_no_liquidation", correlation_id="fee-related-deficit",
        details={"ownership_deficit": "0.00000552", "runtime": {"trading_normal": False}},
    )
    text = format_event(event)
    assert "差额 0.00000552 BTC" in text
    assert "暂停这项余额卖出" in text
    assert "交易正常" not in text
