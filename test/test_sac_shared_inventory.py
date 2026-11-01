"""Real SQLite shared-account accounting; no credentials or HTTP calls."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import time

import pytest

from live_guard.account_inventory import UnifiedInventoryLedger


ACCOUNT = "test-shared-account"
OWNER = "sac:eth-fdusd-200"


def reconcile(ledger, *, now=None, eth="1", cash="600", ownership=None):
    return ledger.reconcile(
        account_fingerprint=ACCOUNT,
        balances={"BTC": {"free": "0", "total": "0"}, "ETH": {"free": eth, "total": eth},
                  "FDUSD": {"free": cash, "total": cash}},
        ownership=ownership or {"ETH": {"grid:grid-live-fdusd-400": "0.5"}},
        evidence_sha256="test-economic-source", open_order_counts={}, sources_healthy=True,
        confirmation_cycles=1, confirmation_seconds=0, now=time.time() if now is None else now,
    )


def publish(ledger, *, revision=1, base="0.1", cash="200", in_flight=False):
    return ledger.publish_owner_evidence({"account_fingerprint": ACCOUNT, "owner_key": OWNER,
        "pair": "ETH-FDUSD", "revision": revision, "owned_base": base,
        "cash_quote": cash, "reserved_quote": "0", "fill_cursor": "trade-0",
        "in_flight": in_flight})


@pytest.fixture
def ledger(tmp_path):
    result = UnifiedInventoryLedger(tmp_path)
    result.bind_account(ACCOUNT)
    reconcile(result)
    return result


def test_guard_rebuild_preserves_registered_owner_and_ack_revision(ledger):
    evidence = publish(ledger)
    assert ledger.owner_ack(OWNER) == {}
    first = reconcile(ledger)
    second = reconcile(ledger)
    assert first["assets"]["ETH"]["owners"][OWNER] == "0.1"
    assert second["assets"]["ETH"]["owners"][OWNER] == "0.1"
    ack = ledger.acknowledgement(OWNER, 1)
    assert ack["accepted"] and ack["protocol"] == "registered-owner-v1"
    assert ack["account_fingerprint"] == ACCOUNT
    assert ack["evidence_sha256"] == evidence["evidence_sha256"]
    assert not ledger.acknowledgement(OWNER, 2)["accepted"]


def test_stale_owner_keeps_inventory_and_blocks_residual_liquidation(ledger):
    publish(ledger)
    result = reconcile(ledger, now=time.time() + 120)
    assert result["assets"]["ETH"]["owners"][OWNER] == "0.1"
    assert not result["sources_healthy"]
    assert not result["assets"]["ETH"]["confirmation_eligible"]
    assert not result["registered_owners"][OWNER]["accepted"]


def test_unsettled_owner_blocks_residual_exit_without_zeroing(ledger):
    publish(ledger, in_flight=True)
    result = reconcile(ledger)
    assert result["assets"]["ETH"]["owners"][OWNER] == "0.1"
    assert not result["assets"]["ETH"]["confirmation"]["confirmed"]
    # A normal resting maker order does not invalidate protocol recognition.
    assert result["registered_owners"][OWNER]["accepted"]


def test_revision_conflict_identity_and_rollback_are_rejected(ledger):
    publish(ledger)
    with pytest.raises(RuntimeError, match="same owner revision"):
        publish(ledger, base="0.2")
    publish(ledger, revision=2)
    with pytest.raises(RuntimeError, match="rollback"):
        publish(ledger, revision=1)
    with pytest.raises(RuntimeError, match="identity"):
        ledger.publish_owner_evidence({"account_fingerprint": "another", "owner_key": "different",
            "pair": "ETH-FDUSD", "revision": 1})


def test_funding_once_and_unallocated_cash_not_account_total(ledger):
    ledger.register_allocation("grid", "FDUSD", "400", "grid-initial", ACCOUNT)
    ledger.register_allocation(OWNER, "FDUSD", "200", "sac-initial", ACCOUNT)
    ledger.register_allocation(OWNER, "FDUSD", "200", "sac-initial", ACCOUNT)
    assert ledger.allocation(OWNER)["cash"] == "200"
    with pytest.raises(RuntimeError, match="unallocated"):
        ledger.register_allocation("other", "FDUSD", "1", "other-initial", ACCOUNT)
    with pytest.raises(RuntimeError, match="identity"):
        ledger.register_allocation(OWNER, "FDUSD", "201", "sac-initial", ACCOUNT)


def test_grid_and_sac_concurrent_reservations_never_double_spend(ledger):
    ledger.register_allocation("grid", "FDUSD", "400", "grid-initial", ACCOUNT)
    ledger.register_allocation(OWNER, "FDUSD", "200", "sac-initial", ACCOUNT)
    def reserve(job):
        owner, intent, cost = job
        try:
            ledger.reserve_quote(owner, intent, cost)
            return True
        except RuntimeError:
            return False
    with ThreadPoolExecutor(max_workers=4) as pool:
        done = list(pool.map(reserve, [("grid", "g1", "250"), ("grid", "g2", "250"),
                                       (OWNER, "s1", "150"), (OWNER, "s2", "150")]))
    assert sum(done) == 2
    assert done[:2].count(True) == 1 and done[2:].count(True) == 1


def test_partial_buy_fee_dedupe_and_profit_compounding(ledger):
    publish(ledger, base="0")
    ledger.register_allocation(OWNER, "FDUSD", "200", "sac-initial", ACCOUNT)
    ledger.reserve_quote(OWNER, "buy-1", "190")
    ledger.attach_reservation_order(OWNER, "buy-1", "sac-client-1")
    assert ledger.settle_fill(OWNER, "buy-1", "t1", "-100.1", ".1", base_delta=".05")
    assert not ledger.settle_fill(OWNER, "buy-1", "t1", "-100.1", ".1", base_delta=".05")
    assert Decimal(ledger.allocation(OWNER)["cash"]) == Decimal("99.9")
    assert Decimal(ledger.reservation_for_order(OWNER, "sac-client-1")["remaining"]) == Decimal("89.9")
    with pytest.raises(RuntimeError, match="conflicting"):
        ledger.settle_fill(OWNER, "buy-1", "t1", "-100.2", ".1", base_delta=".05")
    ledger.release_reservation(OWNER, "buy-1")
    publish(ledger, revision=2, base=".05", cash="99.9")
    ledger.reserve_base(OWNER, "sell-1", "ETH", ".05")
    ledger.settle_fill(OWNER, "sell-1", "t2", "110", "0", base_delta="-.05")
    assert Decimal(ledger.allocation(OWNER)["cash"]) == Decimal("209.9")
    ledger.release_base(OWNER, "sell-1")
    with pytest.raises(RuntimeError, match="own base"):
        ledger.reserve_base(OWNER, "sell-again", "ETH", ".001")


def test_fill_failure_rolls_back_quote_and_base_reservation(ledger):
    publish(ledger, base=".1")
    ledger.register_allocation(OWNER, "FDUSD", "200", "sac-initial", ACCOUNT)
    ledger.reserve_base(OWNER, "s1", "ETH", ".05")
    with pytest.raises(RuntimeError, match="reserved ETH"):
        ledger.settle_fill(OWNER, "s1", "bad-fill", "200", base_delta="-.1")
    assert ledger.allocation(OWNER)["cash"] == "200"
    ledger.settle_fill(OWNER, "s1", "good-fill", "100", base_delta="-.05")
    assert ledger.allocation(OWNER)["cash"] == "300"


def test_fresh_guard_and_grid_capability_are_both_required(ledger):
    assert not ledger.shared_capabilities()["ready"]
    with pytest.raises(ValueError, match="generation"):
        ledger.heartbeat_capability("grid-fdusd", ACCOUNT, "grid-source-hash")
    ledger.heartbeat_capability("grid-fdusd", ACCOUNT, "grid-source-hash", proof={
        "protocol": "registered-owner-v1", "enabled": True, "process_identity": "test:1",
        "hook_sha256": "a" * 64, "loaded_source_sha256": "grid-source-hash"})
    assert ledger.shared_capabilities()["ready"]
    assert not ledger.shared_capabilities(expected_grid_generation="different")["ready"]


def test_reopen_database_retains_spend_reservations_and_registered_owner(ledger):
    publish(ledger)
    ledger.register_allocation(OWNER, "FDUSD", "200", "sac-initial", ACCOUNT)
    ledger.reserve_quote(OWNER, "unknown-order", "190")
    other = UnifiedInventoryLedger(ledger.directory)
    with pytest.raises(RuntimeError, match="insufficient"):
        other.reserve_quote(OWNER, "must-not-resend", "20")
    assert reconcile(other)["assets"]["ETH"]["owners"][OWNER] == "0.1"


def test_common_eth_lease_prevents_competing_submission(ledger):
    publish(ledger)
    assert ledger.acquire_lease("ETH", "other-guard", ttl_seconds=30)
    with pytest.raises(RuntimeError, match="lease"):
        ledger.reserve_base(OWNER, "cannot-submit", "ETH", ".05")
    ledger.release_lease("ETH", "other-guard")
    assert ledger.acquire_lease("ETH", OWNER, ttl_seconds=30)
    ledger.reserve_base(OWNER, "maker-sell", "ETH", ".05")
    ledger.release_lease("ETH", OWNER)
    # Persistent reservation survives the short asset lease; it is not a
    # day-long mutex blocking other strategies' independently owned ETH.
    assert ledger.acquire_lease("ETH", "other-guard", ttl_seconds=30)


def test_quote_ownership_deficit_never_borrows_other_strategy_cash(ledger):
    ledger.register_allocation("grid", "FDUSD", "400", "grid-initial", ACCOUNT)
    ledger.register_allocation(OWNER, "FDUSD", "200", "sac-initial", ACCOUNT)
    reconcile(ledger, cash="599")
    with pytest.raises(RuntimeError, match="ownership deficit"):
        ledger.reserve_quote("grid", "cannot-use-sacs-cash", "400")


def test_protective_exit_uses_settled_partial_fill_before_new_guard_revision(ledger):
    publish(ledger)
    ledger.register_allocation(OWNER, "FDUSD", "200", "sac-initial", ACCOUNT)
    reconcile(ledger)
    ledger.reserve_quote(OWNER, "buy", "100")
    ledger.settle_fill(OWNER, "buy", "partial-buy", "-100", base_delta=".05")
    ledger.release_reservation(OWNER, "buy")
    publish(ledger, revision=2, base=".15", cash="100")
    assert not ledger.acknowledgement(OWNER, 2)["accepted"]
    proof = ledger.registered_owner_exit_evidence(OWNER, expected_base=".15", expected_cash="100")
    assert proof["accepted"] and proof["last_accepted_revision"] == 1
    # No new reconcile here: the old derived owners cache still says .1 ETH.
    allowed = ledger.assert_exit_allowed(asset="ETH", exchange_total=".65", owner_key=OWNER, requested_quantity=".15")
    assert Decimal(allowed["owners"][OWNER]) == Decimal(".15")
    with pytest.raises(RuntimeError, match="differs"):
        ledger.registered_owner_exit_evidence(OWNER, expected_base=".20")


def test_protective_exit_requires_past_guard_acceptance_and_fresh_publication(ledger):
    publish(ledger)
    ledger.register_allocation(OWNER, "FDUSD", "200", "sac-initial", ACCOUNT)
    with pytest.raises(RuntimeError, match="acknowledged"):
        ledger.registered_owner_exit_evidence(OWNER)
    reconcile(ledger)
    with pytest.raises(RuntimeError, match="not trusted"):
        ledger.registered_owner_exit_evidence(OWNER, now=time.time() + 120)


def test_real_unexpected_maker_fee_is_booked_without_borrowing_or_losing_eth(ledger):
    publish(ledger, base="0")
    ledger.register_allocation(OWNER, "FDUSD", "200", "sac-initial", ACCOUNT)
    reconcile(ledger)
    ledger.reserve_quote(OWNER, "full-maker", "190")
    ledger.settle_fill(OWNER, "full-maker", "fee-partial", "-100.05", ".05", base_delta=".05")
    ledger.settle_fill(OWNER, "full-maker", "fee-final", "-90.05", ".05", base_delta=".045")
    ledger.release_reservation(OWNER, "full-maker")
    publish(ledger, revision=2, base=".095", cash="9.9")
    proof = ledger.registered_owner_exit_evidence(OWNER, expected_base=".095", expected_cash="9.9")
    assert proof["accepted"]
    assert Decimal(ledger.allocation(OWNER)["cash"]) == Decimal("9.9")
    ledger.reserve_base(OWNER, "protective", "ETH", ".095")


def test_fee_allowance_never_expands_gross_order_or_other_reservations(ledger):
    publish(ledger, base="0")
    ledger.register_allocation(OWNER, "FDUSD", "200", "sac-initial", ACCOUNT)
    ledger.reserve_quote(OWNER, "maker", "190")
    with pytest.raises(RuntimeError, match="gross exceeds"):
        ledger.settle_fill(OWNER, "maker", "price-overrun", "-191.1", ".1", base_delta=".095")
    ledger.reserve_quote(OWNER, "other", "10")
    with pytest.raises(RuntimeError, match="unreserved cash"):
        ledger.settle_fill(OWNER, "maker", "fee-borrows-reserved", "-190.1", ".1", base_delta=".095")
    assert ledger.allocation(OWNER)["cash"] == "200"
