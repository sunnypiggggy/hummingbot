"""Meaningful boundary checks for the new public-data/fixed-model study."""
import numpy as np
import pandas as pd
import pytest

from sac_runtime.stability_forward import (
    START, END, FIELDS, closed_rest_rows, validate_frame, summarize_short, rest_repair_file,
)


def frame(start=START, end=END):
    index = pd.date_range(start, end, freq="h", inclusive="left", name="timestamp")
    return pd.DataFrame({"open": 100., "high": 101., "low": 99., "close": 100., "volume": 2.}, index=index)


def test_no_gap_interpolation_duplicate_or_nonfinite():
    original = frame()
    assert validate_frame(original, START, END) is original
    for bad in (original.iloc[:-1], pd.concat([original, original.iloc[-1:]]), original.assign(volume=np.nan)):
        with pytest.raises(ValueError):
            validate_frame(bad, START, END)


def test_invalid_ohlc_is_rejected():
    with pytest.raises(ValueError):
        validate_frame(frame().assign(low=102.), START, END)


def test_inclusive_rest_end_cannot_add_unfinished_candle():
    opened = int(START.value // 10**6)
    end = int(END.value // 10**6)
    rows = [[opened, "100", "101", "99", "100", "2", opened + 3599999],
            [end, "100", "101", "99", "100", "2", end + 3599999]]
    result = closed_rest_rows(rows, start=START, end=END, server_time_ms=end + 1000)
    assert len(result) == 1
    assert result.index[0] == START
    assert list(result) == list(FIELDS)


def test_unclosed_rest_candle_fails_instead_of_looking_ahead():
    opened = int(START.value // 10**6)
    with pytest.raises(ValueError, match="Unclosed"):
        closed_rest_rows([[opened, "100", "101", "99", "100", "2", opened + 3599999]],
                         start=START, end=END, server_time_ms=opened + 1000)


def test_short_window_never_annualizes_and_cash_does_not_invent_trades():
    equity = frame()[[]].assign(equity=10000., cash=10000., base_value=0., exposure=0.)
    result = {"equity": equity, "fills": pd.DataFrame()}
    summary = summarize_short(result, group="sac", seed=0, scenario="base")
    assert summary["net_return"] == summary["max_drawdown"] == summary["fills"] == 0
    assert summary["cash_only"] is True
    assert summary["cagr"] is summary["sharpe_daily"] is summary["calmar"] is None
    assert summary["annualized"] is summary["untouched_forward_test"] is False


def test_financial_failure_cannot_be_replaced_with_zero():
    equity = frame()[[]].assign(equity=10000., cash=9999., base_value=0., exposure=0.)
    with pytest.raises(AssertionError):
        summarize_short({"equity": equity, "fills": pd.DataFrame()}, group="sac", seed=0, scenario="base")


def test_fee_accounting_uses_actual_fills():
    equity = frame()[[]].assign(equity=9999., cash=8999., base_value=1000., exposure=1000/9999.)
    fill = pd.DataFrame([{"side": "BUY", "qty": 10., "price": 100., "fee": 1.}])
    summary = summarize_short({"equity": equity, "fills": fill}, group="sac", seed=0, scenario="base")
    assert summary["fees"] == 1.
    assert summary["total_notional"] == 1000.
    with pytest.raises(AssertionError, match="costs"):
        summarize_short({"equity": equity, "fills": fill.assign(fee=0.)}, group="sac", seed=0, scenario="base")


def test_rest_repair_resolves_hash_bound_cached_body_without_path_field(tmp_path):
    import hashlib
    path = tmp_path / "patches/ETHUSDT_20261103T0000_n2.json"
    path.parent.mkdir()
    path.write_bytes(b"[]")
    proof = {"timestamp": START.isoformat(), "requested_hours": 2,
             "sha256": hashlib.sha256(b"[]").hexdigest()}
    assert rest_repair_file(tmp_path, "ETHUSDT", proof) == path
    path.write_bytes(b"[1]")
    with pytest.raises(ValueError, match="receipt"):
        rest_repair_file(tmp_path, "ETHUSDT", proof)
