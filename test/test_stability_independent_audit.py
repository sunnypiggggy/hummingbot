"""Hand-calculated economic and methodological failure cases for the auditor."""
from datetime import datetime, timedelta, timezone
import json
import math

import pytest

from sac_runtime import stability_independent_audit as audit


START = datetime(2026, 11, 3, tzinfo=timezone.utc)


def test_quantiles_and_sample_spread_have_hand_calculated_values():
    result = audit.independent_distribution(range(1, 31))
    assert result["median"] == 15.5
    assert result["mean"] == 15.5
    assert result["p05"] == pytest.approx(2.45)
    assert result["p10"] == pytest.approx(3.9)
    assert result["iqr"] == 14.5
    assert result["sample_std"] == pytest.approx(math.sqrt(77.5))
    with pytest.raises(ValueError, match="Nonfinite"):
        audit.independent_distribution([1., float("nan")])


def test_underwater_includes_recovery_and_preserves_end_drawdown():
    values = [100., 80., 90., 100., 100., 95., 94.]
    marks = [(START + timedelta(hours=i), value) for i, value in enumerate(values)]
    result = audit.risk_from_marks(marks, capital=100.)
    assert result["hourly_mdd"] == pytest.approx(.2)
    assert result["longest_underwater_hours"] == 3
    assert result["end_underwater"] is True
    assert result["end_drawdown"] == pytest.approx(.06)


def test_equal_peak_resets_anchor_and_unrecovered_spell_is_counted():
    marks = [(START + timedelta(hours=i), value) for i, value in enumerate([100., 100., 99., 98.])]
    result = audit.risk_from_marks(marks, capital=100.)
    assert result["longest_underwater_hours"] == 2
    assert result["hourly_mdd"] == pytest.approx(.02)
    flat = audit.risk_from_marks([(START, 100.), (START + timedelta(hours=1), 100.)], capital=100.)
    assert flat["longest_underwater_hours"] == 0
    assert flat["end_underwater"] is False


def test_daily_streaks_flat_breaks_and_thirty_day_compounding():
    boundaries = [(START + timedelta(days=i), value) for i, value in enumerate([100., 99., 98., 98., 97.])]
    result = audit.daily_diagnostics(boundaries)
    assert result["longest_negative_daily_streak"] == 2
    assert result["negative_daily_count"] == 3
    assert result["flat_daily_count"] == 1
    assert result["worst_rolling30_return"] is None
    declining = [(START + timedelta(days=i), 100. * .99 ** i) for i in range(34)]
    result = audit.daily_diagnostics(declining)
    assert result["longest_negative_daily_streak"] == 33
    assert result["rolling30_intervals"] == 4
    assert result["worst_rolling30_return"] == pytest.approx(.99 ** 30 - 1)
    with pytest.raises(ValueError, match="every complete UTC day"):
        audit.daily_diagnostics([boundaries[0], boundaries[2]])


def test_calendar_slicing_keeps_original_cash_and_partial_periods():
    start = datetime(2026, 10, 30, tzinfo=timezone.utc)
    boundaries = [(start + timedelta(days=i), value) for i, value in enumerate([100., 110., 121., 133.1])]
    rows = audit.calendar_slices(boundaries)
    months = {row["period"]: row for row in rows if row["period_type"] == "month"}
    assert months["2026-10"]["net_return"] == pytest.approx(.21)
    assert months["2026-11"]["net_return"] == pytest.approx(.1)
    assert months["2026-11"]["start_equity"] == 121.
    assert all(row["account_reset"] is False for row in rows)
    assert all(row["partial_calendar_period"] is True for row in rows)
    quarter = next(row for row in rows if row["period_type"] == "quarter")
    assert quarter["net_return"] == pytest.approx(.331)


def two_day_account():
    after_buy = 10000. - 100.02 - .10002
    after_sell = after_buy + 109.978 - .109978
    hourly = []
    for index in range(48):
        cash, base = (10000., 0.) if index == 0 else ((after_buy, 100.) if index < 24 else (after_sell, 0.))
        equity = cash + base
        hourly.append({"timestamp": (START + timedelta(hours=index)).isoformat(),
                       "equity": str(equity), "cash": str(cash), "base_value": str(base),
                       "exposure": str(base / equity)})
    boundary = [{"timestamp": START.isoformat(), "equity": "10000"},
                {"timestamp": (START + timedelta(days=1)).isoformat(), "equity": str(after_buy + 100.)},
                {"timestamp": (START + timedelta(days=2)).isoformat(), "equity": str(after_sell)}]
    fills = [{"timestamp": (START + timedelta(hours=1)).isoformat(), "asset_key": "ETHUSDT",
              "side": "BUY", "qty": "1", "price": "100.02", "reference_price": "100",
              "notional": "100.02", "fee": ".10002", "slippage_cost": ".02",
              "cash_after": str(after_buy), "quantity_after": "1"},
             {"timestamp": (START + timedelta(days=1)).isoformat(), "asset_key": "ETHUSDT",
              "side": "SELL", "qty": "1", "price": "109.978", "reference_price": "110",
              "notional": "109.978", "fee": ".109978", "slippage_cost": ".022",
              "cash_after": str(after_sell), "quantity_after": "0"}]
    weights = [{"date": (START + timedelta(days=index)).isoformat(), "asset_key": "ETHUSDT",
                "target_weight": ".01" if index == 0 else "0", "rebalanced": "True"} for index in range(2)]
    return hourly, boundary, fills, weights


def test_buy_sell_costs_cash_inventory_and_open_hour_labels_reconcile():
    hourly, boundary, fills, weights = two_day_account()
    metrics, _ = audit.reconstruct_path(hourly, boundary, fills, weights,
        start=START, finish=START + timedelta(days=2), cost="base")
    assert metrics["final_equity_usdt"] == pytest.approx(10009.748002)
    assert metrics["net_return"] == pytest.approx(.0009748002)
    assert metrics["fees_usdt"] == pytest.approx(.209998)
    assert metrics["slippage_cost"] == pytest.approx(.042)
    assert metrics["hourly_mdd"] == pytest.approx(.000012002)
    assert metrics["longest_underwater_hours"] == 24
    assert metrics["final_eth_quantity"] == 0
    assert metrics["active_fill_days"] == 2
    assert metrics["fills"] == 2


def test_account_rejects_missing_hour_and_overselling():
    hourly, boundary, fills, weights = two_day_account()
    with pytest.raises(ValueError, match="Incomplete hourly"):
        audit.reconstruct_path(hourly[:-1], boundary, fills, weights,
            start=START, finish=START + timedelta(days=2), cost="base")
    fills[1].update(qty="1.1", notional="120.9758", fee=".1209758", slippage_cost=".0242")
    with pytest.raises(ValueError, match="sold unowned ETH"):
        audit.reconstruct_path(hourly, boundary, fills, weights,
            start=START, finish=START + timedelta(days=2), cost="base")


def test_account_rejects_cost_change_and_decision_filter_drift():
    hourly, boundary, fills, weights = two_day_account()
    fills[0]["fee"] = "0"
    with pytest.raises(ValueError, match="one-sided fee"):
        audit.reconstruct_path(hourly, boundary, fills, weights,
            start=START, finish=START + timedelta(days=2), cost="base")
    hourly, boundary, fills, weights = two_day_account()
    weights[0]["target_weight"] = ".96"
    with pytest.raises(ValueError, match="95%"):
        audit.reconstruct_path(hourly, boundary, fills, weights,
            start=START, finish=START + timedelta(days=2), cost="base")


def test_actual_market_prices_drive_cash_inventory_and_each_hour_nav():
    hourly, _, fills, _ = two_day_account()
    market = {START + timedelta(hours=index): {"open": 110. if index == 24 else 100., "close": 100.}
              for index in range(48)}
    audit.verify_hourly_ledger_marks(hourly, fills, market)
    # A superficially reconciled NAV must still fail if the actual price changed.
    market[START + timedelta(hours=2)]["close"] = 101.
    with pytest.raises(ValueError, match="actual market close"):
        audit.verify_hourly_ledger_marks(hourly, fills, market)


def test_manifest_rejects_outside_root_and_modified_bytes(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    source = root / "evidence.txt"
    source.write_text("frozen", encoding="utf-8")
    manifest = {"evidence.txt": {"sha256": audit.digest_file(source), "bytes": source.stat().st_size}}
    assert audit.verify_manifest(root, manifest) == 1
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Bound source bytes changed"):
        audit.verify_manifest(root, manifest)
    outside = tmp_path / "outside.txt"
    outside.write_text("private", encoding="utf-8")
    with pytest.raises(ValueError, match="inside its declared root"):
        audit.inside(root, "../outside.txt")


def test_protocol_hash_and_no_selection_boundary_fail_closed(tmp_path):
    protocol = {"groups": list(audit.GROUPS), "seeds": list(range(30)),
                "training_performed": False, "hyperparameter_search": False,
                "seed_selection": False, "production_changes": False,
                "deployment_authorized": False, "private_requests": 0, "real_orders": 0,
                "trading_contract": {"protective_stop": False},
                "historical": {"period": ["2025-10-23T00:00:00Z", "2026-10-23T00:00:00Z"]},
                "retrospective_extension": {"period": ["2026-11-03T00:00:00Z", "2026-11-05T00:00:00Z"],
                                            "no_annualization": True, "no_interpolation": True},
                "costs": {"base": {"fee_each_side": .001, "adverse_slippage_each_side": .0002},
                          "stress": {"fee_each_side": .002, "adverse_slippage_each_side": .0005}},
                "frozen_at_utc": "2026-11-05T14:43:15.899607Z"}
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    original_hash = audit.digest_file(path)
    assert audit.verify_protocol(tmp_path, original_hash)["seed_selection"] is False
    with pytest.raises(ValueError, match="preregistered hash"):
        audit.verify_protocol(tmp_path, "0" * 64)
    protocol["seed_selection"] = True
    path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ValueError, match="Study boundary changed"):
        audit.verify_protocol(tmp_path, audit.digest_file(path))


def test_complete_population_does_not_accept_best_seed_subset():
    rows = [{"group": group, "seed": seed, "cost": cost}
            for group in audit.GROUPS for seed in range(30) for cost in audit.COSTS]
    audit._complete_population(rows)
    with pytest.raises(ValueError, match="no selected subset"):
        audit._complete_population(rows[:-1])
    rows[-1] = dict(rows[0])
    with pytest.raises(ValueError, match="no selected subset"):
        audit._complete_population(rows)
