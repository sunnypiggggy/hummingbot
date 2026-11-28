"""Known Grid gaps, exercised without a real exchange, Guard, or trading account."""
import hashlib
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from test import test_grid_live_runtime_risk as grid


BTC, ETH = "BTC-FDUSD", "ETH-FDUSD"


def _tick_fixture():
    s = grid.GridLiveRuntimeRiskTest().strategy()
    s.config.trading_enabled = True
    s.config.bootstrap_from_quote = False
    s.config.risk_state_persist_seconds = 5
    s.config.inventory_exit_enabled = False
    s.pending_parameters = s.state_invalid_reason = None
    s.next_risk_persist = 9999
    s._set_current_timestamp(4000)
    s.reference_price = lambda pair: Decimal("70000" if pair == BTC else "2000")
    s.get_active_orders = lambda _: []
    s._poll_parameter_update = Mock()
    s._control_risk = Mock()
    s._poll_technical_buy_gate = Mock()
    s._poll_macro_gate = Mock()
    s._startup_order_reconciliation = lambda _: False
    return s


def _checkpoint_fixture(tmp_path):
    s = _tick_fixture()
    s.config.runtime_state_file = str(tmp_path / "grid.json")
    s.config.macro_gate_enabled = s.config.technical_buy_gate_enabled = False
    s.config.grid_range = Decimal(".06")
    s.config.grid_levels = 10
    s.reentry_order_ids = {}
    s.reentry_intents = {}
    s.portfolio_episode_baseline = Decimal("420")
    s.loaded_at = 100
    s.loaded_source_sha256 = hashlib.sha256(Path(grid.LivePortfolioGrid.on_tick.__code__.co_filename).read_bytes()).hexdigest()
    return s


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="v22 initial force-exit cancellation includes the healthy pair")
def test_initial_v22_exit_preserves_eth_orders():
    s = _tick_fixture()
    del s._poll_technical_buy_gate
    s.config.technical_buy_gate_enabled = s.config.technical_buy_fail_closed = True
    s.config.technical_buy_gate_poll_seconds = 5
    s.config.technical_buy_gate_max_age_seconds = 150
    s.config.technical_buy_gate_file = "sim"
    s.config.technical_model_sha256 = s.config.technical_feature_sha256 = ""
    active = [grid.Order("bid-btc", BTC), grid.Order("bid-eth", ETH)]
    for order in active:
        s.ledgers[order.trading_pair].open_order_ids.add(order.client_order_id)
        s.buy_order_ids.add(order.client_order_id)
    s.get_active_orders = lambda _: active
    cancellations = []
    s.cancel = lambda exchange, pair, order_id: cancellations.append((pair, order_id))
    native = {"runtime_gate_healthy": True, "execution_authorized": True,
              "execution_policy_version": "v22-risk-off-forced-exit-v2",
              "pairs": {BTC: {"buy_enabled": False, "force_exit": True}, ETH: {"buy_enabled": True}}}
    with (patch("walk_forward_portfolio_grid_live.load_runtime_xgboost_gate", return_value=native),
          patch("walk_forward_portfolio_grid_live.read_v23_buy_gate", return_value={"enabled": False})):
        s._poll_technical_buy_gate()
    assert s.pending_flatten == {BTC}
    assert cancellations == [(BTC, "bid-btc")]


@pytest.mark.parametrize("exit_kind", ["forced", "48h"])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="a pending local exit returns before the peer's gates")
def test_local_exit_continues_peer_gate_polling_and_preserves_its_deferred_layer(exit_kind):
    s = _tick_fixture()
    s._order_status(ETH)["maker_deferred_layers"] = [{"side": "SELL", "layer_id": "eth-offer"}]
    s._persist = Mock()
    if exit_kind == "forced":
        s.pending_flatten = {BTC}
        s._restore_inventory = Mock()
    else:
        s.config.inventory_exit_enabled = True
        s._process_inventory_exit_policy = lambda prices, active: True
    with patch("scripts.management_trading_snapshot.publish_grid"):
        s.on_tick()
    assert s._poll_technical_buy_gate.called and s._poll_macro_gate.called
    assert s._order_status(ETH)["maker_deferred_layers"] == [{"side": "SELL", "layer_id": "eth-offer"}]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="shared funding cannot submit a bounded Grid reentry")
@pytest.mark.skipif(not hasattr(grid.LivePortfolioGrid, "_shared_funding"), reason="this build has no shared funding adapter")
def test_shared_reentry_uses_a_bounded_owned_order_or_waits_for_budget():
    s = _tick_fixture()
    s.config.shared_account_protocol_enabled = True
    s.ledgers[BTC].base = Decimal(0)
    s.ledgers[BTC].quote = Decimal("25")
    shared = Mock()
    s._shared_funding = lambda: shared
    # Exercise the real funding wrapper. Only its downstream exchange submit is a stub.
    with patch.object(grid.LivePortfolioGrid.__mro__[1], "buy", return_value="sim-bounded") as exchange:
        try:
            s._reenter_pair(BTC, Decimal("70000"))
        except RuntimeError as exc:
            if "shared funding requires a bounded-price Grid BUY" not in str(exc):
                raise
    intent = s.reentry_intents.get(BTC, {})
    assert intent.get("state") not in {"SUBMISSION_UNKNOWN", "SUBMITTING", "UNKNOWN"}
    if exchange.called:
        assert shared.reserve_quote.called
        assert shared.reserve_quote.call_args.args[2] <= s.ledgers[BTC].quote
        assert intent["state"] == "SUBMITTED"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="a missing first checkpoint keeps the pending flag set")
def test_first_risk_checkpoint_can_establish_its_own_durable_state(tmp_path):
    s = _checkpoint_fixture(tmp_path)
    s.logger = lambda: Mock()
    try:
        s._persist_risk_checkpoint()
    except RuntimeError as exc:
        if "runtime state must exist before market reentry" not in str(exc):
            raise
    if getattr(s, "_risk_checkpoint_pending", False):
        with patch("scripts.management_trading_snapshot.publish_grid"):
            s.on_tick()
            s.on_tick()
    assert Path(s.config.runtime_state_file).is_file()
    assert not s._risk_checkpoint_pending


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="price drift only moves a Grid during a scheduled or fill refresh")
def test_price_escape_requests_targeted_grid_move_before_two_hour_refresh():
    s = _tick_fixture()
    s.grid_states[BTC] = grid.GridState(Decimal("49000"), Decimal("51000"), [Decimal("49000"), Decimal("51000")])
    s._request_pair_order_refresh = Mock()
    with patch("scripts.management_trading_snapshot.publish_grid"):
        s.on_tick()
    requested = [call.args[0] for call in s._request_pair_order_refresh.call_args_list]
    assert BTC in requested or s.grid_states[BTC].upper >= s.reference_price(BTC)
    assert ETH not in requested


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="every runtime snapshot synchronously rehashes unchanged strategy code")
def test_unchanged_strategy_source_is_read_at_most_once_for_two_snapshots(tmp_path):
    s = _checkpoint_fixture(tmp_path)
    reads = []
    read = Path.read_bytes

    def count_reads(path):
        if path.name == "walk_forward_portfolio_grid_live.py":
            reads.append(path)
        return read(path)

    with patch.object(Path, "read_bytes", count_reads):
        s._persist({})
        s._persist({})
    assert len(reads) <= 1
