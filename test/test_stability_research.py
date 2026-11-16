"""Hand-calculated path, calendar, population, and no-write admission checks."""
import csv
from datetime import datetime, timedelta, timezone
import gzip
import json
import math

import pytest

from sac_runtime import stability_research as study


T0 = datetime(2025, 1, 1, tzinfo=timezone.utc)


def test_high_water_duration_uses_observation_close_and_includes_recovery():
    values = [100., 90., 80., 100., 95., 100.]
    result = study.path_risk([T0 + timedelta(hours=i + 1) for i in range(6)], values, T0, 100.)
    assert result["hourly_mdd"] == pytest.approx(.2)
    assert result["longest_underwater_hours"] == 3
    assert result["longest_underwater_start"] == (T0 + timedelta(hours=1)).isoformat()
    assert result["longest_underwater_end"] == (T0 + timedelta(hours=4)).isoformat()
    assert result["longest_underwater_end_censored"] is False
    assert result["end_underwater"] is False


def test_unrecovered_underwater_duration_is_right_censored():
    result = study.path_risk([T0 + timedelta(hours=i + 1) for i in range(4)], [110., 100., 90., 100.], T0, 100.)
    assert result["hourly_mdd"] == pytest.approx(1 - 90 / 110)
    assert result["longest_underwater_hours"] == 3
    assert result["longest_underwater_end_censored"] is True
    assert result["end_underwater"] is True
    assert result["end_drawdown"] == pytest.approx(1 - 100 / 110)


def test_initial_capital_is_a_peak_even_before_first_hour_close():
    result = study.path_risk([T0 + timedelta(hours=i + 1) for i in range(3)], [95., 90., 100.], T0, 100.)
    assert result["hourly_mdd"] == pytest.approx(.1)
    assert result["longest_underwater_hours"] == 3
    assert result["longest_underwater_start"] == T0.isoformat()
    assert result["longest_underwater_end_censored"] is False


def test_cash_path_is_explicitly_idle_without_fictitious_underwater_spells():
    result = study.path_risk([T0 + timedelta(hours=i + 1) for i in range(4)], [100.] * 4, T0, 100.)
    assert result["hourly_mdd"] == 0
    assert result["longest_underwater_hours"] == 0
    assert result["longest_underwater_start"] is None


def test_path_rejects_duplicate_marks_and_nonfinite_equity():
    with pytest.raises(ValueError, match="ordered"):
        study.path_risk([T0 + timedelta(hours=1)] * 2, [100., 90.], T0, 100.)
    with pytest.raises(ValueError, match="Nonfinite"):
        study.path_risk([T0 + timedelta(hours=1)], [float("nan")], T0, 100.)


def test_negative_daily_streak_is_broken_by_flat_day():
    values = [100., 90., 81., 89.1, 89.1, 80.19]
    result = study.daily_risk([(T0 + timedelta(days=i), x) for i, x in enumerate(values)])
    assert result["longest_negative_daily_streak"] == 2
    assert result["negative_daily_count"] == 3
    assert result["flat_daily_count"] == 1
    assert result["positive_daily_count"] == 1
    assert result["worst_rolling30_return"] is None


def test_rolling30_uses_complete_thirty_day_account_intervals():
    values = [100.] * 30 + [80., 90.]
    result = study.daily_risk([(T0 + timedelta(days=i), x) for i, x in enumerate(values)])
    assert result["rolling30_intervals"] == 2
    assert result["worst_rolling30_return"] == pytest.approx(-.2)
    assert result["worst_rolling30_start"] == T0.isoformat()
    assert result["worst_rolling30_end"] == (T0 + timedelta(days=30)).isoformat()


def test_month_slices_compound_without_resetting_the_account():
    first = datetime(2025, 10, 30, tzinfo=timezone.utc)
    path = [(first + timedelta(days=i), x) for i, x in enumerate([100., 110., 121., 108.9])]
    rows = study.period_returns(path)
    months = [x for x in rows if x["period_type"] == "month"]
    assert [x["period"] for x in months] == ["2025-10", "2025-11"]
    assert months[0]["net_return"] == pytest.approx(.21)
    assert months[1]["net_return"] == pytest.approx(-.1)
    assert months[1]["start_equity"] == 121.
    assert math.prod(1 + x["net_return"] for x in months) - 1 == pytest.approx(.089)
    assert all(x["partial_calendar_period"] for x in months)
    assert all(x["account_reset"] is False for x in rows)


def test_seed_quantile_and_sample_deviation_have_fixed_definitions():
    values = [0., 1., 2., 3.]
    result = study.distribution(values)
    assert result["p05"] == pytest.approx(.15)
    assert result["p10"] == pytest.approx(.3)
    assert result["median"] == 1.5
    assert result["sample_std"] == pytest.approx(math.sqrt(5 / 3))
    assert study.quantile([5.], .05) == 5.


def population():
    return [{"group": g, "seed": s, "scenario": c, "window_id": "evaluation"}
            for g in study.GROUPS for s in study.SEEDS for c in study.COSTS]


def test_population_requires_all_seeds_and_both_costs():
    rows = population()
    assert len(study.select_population(rows)) == 300
    with pytest.raises(ValueError, match="population"):
        study.select_population(rows[:-1])
    rows[-1] = dict(rows[0])
    with pytest.raises(ValueError, match="population"):
        study.select_population(rows)


def test_seed_lower_tail_mean_uses_three_actual_seed_returns():
    rows = population()
    names = ("hourly_mdd", "longest_underwater_hours", "longest_negative_daily_streak", "worst_rolling30_return",
             "average_exposure", "idle_hour_fraction", "idle_full_days", "active_fill_days", "rebalanced_days",
             "fills", "fees_usdt", "turnover")
    for row in rows:
        row["cost"] = row.pop("scenario")
        row.update({x: 0 for x in names})
        row.update(net_return=row["seed"] / 100., end_underwater=False)
    result = study.aggregate_accounts(rows)[0]
    assert result["return_seed_lower_tail_mean_3of30"] == pytest.approx(.01)
    assert result["metrics"]["net_return"]["p05"] == pytest.approx(.0145)
    assert result["positive_seeds"] == 29
    assert result["flat_seeds"] == 1
    assert result["zero_fill_seeds"] == 30


def test_hash_mismatch_and_source_output_overlap_do_not_create_outputs(tmp_path):
    source = tmp_path / "source"; source.mkdir()
    protocol = tmp_path / "protocol.json"; protocol.write_text("{}", encoding="utf-8")
    output = tmp_path / "new-output"
    with pytest.raises(ValueError, match="protocol hash"):
        study.analyze(source, output, protocol, "0" * 64)
    assert not output.exists()
    with pytest.raises(ValueError, match="separate"):
        study.analyze(source, source / "unsafe", protocol, study.sha(protocol))
    assert not (source / "unsafe").exists()


def test_reader_rejects_paths_outside_source_root(tmp_path):
    source = tmp_path / "source"; source.mkdir()
    outside = tmp_path / "outside.json"; outside.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="outside-root"):
        study.SourceReader(source).json("../outside.json")


def test_flat_annual_account_reconciles_without_fabricating_trades(tmp_path):
    run_id = "sac__seed0__evaluation__base"
    folder = tmp_path / "accounts" / run_id; folder.mkdir(parents=True)

    def csv_file(name, fields, rows):
        opener = gzip.open if name.endswith(".gz") else open
        with opener(folder / name, "wt", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)

    model_hash = "a" * 64
    summary = {"run_id": run_id, "group": "sac", "seed": 0, "scenario": "base",
               "start": study.iso(study.START), "end_exclusive": study.iso(study.END),
               "net_return": 0., "max_drawdown": 0., "fills": 0, "fees": 0., "slippage_cost": 0.,
               "total_notional": 0., "average_exposure": 0., "final_equity": 10000., "model_sha256": model_hash}
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    metadata = {"model_sha256": model_hash, "training": False, "initial_capital": 10000.,
                "fee_rate": .001, "slippage": .0002, "forced_final_liquidation": False,
                "protective_stop": False, "final_cash": 10000.}
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    hourly = [{"timestamp": study.iso(study.START + timedelta(hours=i)), "equity": 10000.,
               "cash": 10000., "base_value": 0., "exposure": 0.} for i in range(8760)]
    csv_file("equity_1h.csv.gz", list(hourly[0]), hourly)
    boundaries = [{"timestamp": study.iso(study.START + timedelta(days=i)), "equity": 10000.} for i in range(366)]
    csv_file("daily_equity.csv", list(boundaries[0]), boundaries)
    csv_file("boundary_equity.csv", list(boundaries[0]), boundaries)
    csv_file("fills.csv", ["timestamp", "asset_key", "side", "qty", "notional", "fee", "slippage_cost", "price", "cash_after", "quantity_after"], [])
    weights = [{"date": study.iso(study.START + timedelta(days=i)), "asset_key": "ETHUSDT", "rebalanced": "False"} for i in range(365)]
    csv_file("weights.csv", list(weights[0]), weights)
    metrics, periods = study.analyze_account(study.SourceReader(tmp_path), summary)
    assert metrics["net_return"] == 0
    assert metrics["fills"] == 0
    assert metrics["idle_full_days"] == 365
    assert metrics["idle_hour_fraction"] == 1
    assert metrics["longest_underwater_hours"] == 0
    assert metrics["rolling30_intervals"] == 336
    assert len(periods) == 18
    hourly[1]["timestamp"] = hourly[0]["timestamp"]
    csv_file("equity_1h.csv.gz", list(hourly[0]), hourly)
    with pytest.raises(ValueError, match="gap, duplicate"):
        study.analyze_account(study.SourceReader(tmp_path), summary)
