from decimal import Decimal

import pytest

from sac_runtime.stability_maker_pilot import PublicBook, PublicClient


def book():
    result = PublicBook()
    result.snapshot({"lastUpdateId": 10, "bids": [["2000.00", "1.2"]],
                     "asks": [["2000.01", "2.3"]]})
    return result


def event(lower=11, upper=12, bids=(), asks=()):
    return {"U": lower, "u": upper, "b": list(bids), "a": list(asks)}


def test_snapshot_is_not_claimed_synchronized():
    current = book()
    assert current.synced is False
    assert current.update(event())
    assert current.synced and current.last == 12


def test_old_events_cannot_rewind_or_change_book():
    current = book()
    assert not current.update(event(8, 10, bids=[["2000.00", "999"]]))
    assert current.last == 10 and current.bids[Decimal("2000.00")] == Decimal("1.2")


def test_gap_fails_closed_until_new_snapshot():
    current = book()
    current.update(event())
    with pytest.raises(ValueError, match="sequence gap"):
        current.update(event(14, 15))
    assert current.synced is False and current.last == 12
    current.snapshot({"lastUpdateId": 15, "bids": [["2000", "1"]], "asks": [["2001", "1"]]})
    assert not current.synced
    assert current.update(event(16, 17))


def test_decimal_levels_and_deletions():
    current = book()
    current.update(event(bids=[["1999.99", "0.00000001"]]))
    assert current.bids[Decimal("1999.99")] == Decimal("0.00000001")
    current.update(event(13, 13, bids=[["1999.99", "0"]]))
    assert Decimal("1999.99") not in current.bids


def test_crossed_book_is_not_valid_evidence():
    current = book()
    with pytest.raises(ValueError, match="crossed"):
        current.update(event(bids=[["2001", "1"]]))
    assert current.synced is False


def test_private_or_order_endpoints_rejected_before_network(tmp_path):
    current = PublicClient(tmp_path)
    for endpoint in ("order", "account", "openOrders", "userDataStream", "../order"):
        with pytest.raises(ValueError, match="public market"):
            current.get(endpoint)
    assert current.requests == [] and not list(tmp_path.iterdir())
