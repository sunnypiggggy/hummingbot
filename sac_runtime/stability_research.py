"""Read-only stability diagnostics for the frozen ETHUSDT 150-model study.

This module never imports a learner, downloads market data, selects a seed,
changes an account, or sends an order. It independently recalculates metrics
from the 300 existing annual account paths using only the Python standard
library. New output is bound to an explicitly supplied research-protocol hash.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import statistics


GROUPS = ("sac", "modsac0", "modsac_p025", "modsac_p05", "modsac_p1")
SEEDS = tuple(range(30))
COSTS = {"base": {"fee": .001, "slippage": .0002},
         "stress": {"fee": .002, "slippage": .0005}}
START = datetime(2025, 10, 23, tzinfo=timezone.utc)
END = datetime(2026, 10, 23, tzinfo=timezone.utc)
CAPITAL = 10000.
FLAT_EPSILON = 1e-12
SCHEMA = "ethusdt-frozen150-historical-stability-v1"

DEFINITIONS = {
    "population": "5 fixed model groups x seeds0..29 x2 costs;300 independent annual accounts; one already-observed market year",
    "account_continuity": "Each path is the original continuous10000USDT account; no period reset, seed switching, ensemble, fitting, or new inference",
    "bounds": "UTC [2025-10-23T00:00:00Z,2026-10-23T00:00:00Z);365 complete days",
    "returns": "Fractional net mark-to-market returns after the original cost scenario; final holdings are not forcibly liquidated",
    "seed_quantiles": "Linear interpolation at(n-1)*p; seed sample standard deviation uses ddof1",
    "return_seed_lower_tail_mean_3of30": "Arithmetic mean of the three lowest annual seed returns within one group/cost; descriptive seed lower tail, not future market CVaR or a profit probability",
    "hourly_mdd": "Positive magnitude of min(equity/running_peak-1), including initial capital; same original hour-close path",
    "hourly_timestamps": "Source labels are hour opens marked at hour close; duration calculations place each mark at source timestamp+1h",
    "longest_underwater_hours": "Hours from the most recent observed high-water mark to recovery at an equal/higher peak or study end. End-unrecovered spells are right-censored. Relative equality tolerance1e-12",
    "longest_negative_daily_streak": "Consecutive complete UTC days with close-to-close account return below -1e-12; a flat or positive day breaks the streak",
    "worst_rolling30_return": "Minimum equity[t]/equity[t-30days]-1 over336 overlapping complete30-day intervals; original account state retained",
    "average_exposure": "Arithmetic mean of8760 actual hourly ETH market-value/equity ratios; target95% is not an actual drifting-exposure cap",
    "idle_hour_fraction": "Fraction of hour-close observations with exposure<=1e-12; descriptive frozen fractional-ledger flatness",
    "idle_full_days": "Number of complete days whose24 hour-close exposures are all<=1e-12",
    "active_fill_days": "Distinct UTC dates with at least one recorded BUY or SELL fill",
    "rebalanced_days": "Dates flagged rebalanced=True in the original365 decision rows; distinct from executed-fill days",
    "period_returns": "Calendar month/quarter slices of the original continuous account's daily boundary equity; partial first/last periods are labelled; slice products reconcile to annual return",
    "stage_labels": "Calendar months and quarters only; no retrospectively invented bull/bear regime labels",
    "limitations": "All historical paths were already observed; seed variation does not create independent market histories. No new forward simulation, maker queue, real fills, or live performance is established by this diagnostic",
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def stamp(value):
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Explicit timezone required")
    return parsed.astimezone(timezone.utc)


def iso(value):
    return value.astimezone(timezone.utc).isoformat()


def finite(value, label="number"):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite " + label)
    return number


def close(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=2e-10, abs_tol=1e-8):
        raise ValueError(f"Reconciliation failed: {label}: {actual!r} != {expected!r}")


def quantile(values, probability):
    ordered = sorted(finite(x) for x in values)
    if not ordered or not 0 <= probability <= 1:
        raise ValueError("Nonempty values and probability in[0,1] required")
    location = (len(ordered) - 1) * probability
    lower = math.floor(location)
    upper = math.ceil(location)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (location - lower)


def distribution(values):
    values = [finite(x) for x in values]
    if not values:
        raise ValueError("Empty distribution")
    return {"count": len(values), "mean": statistics.fmean(values),
            "median": statistics.median(values), "p05": quantile(values, .05),
            "p10": quantile(values, .1), "q1": quantile(values, .25),
            "q3": quantile(values, .75), "p90": quantile(values, .9),
            "p95": quantile(values, .95), "min": min(values), "max": max(values),
            "iqr": quantile(values, .75) - quantile(values, .25),
            "sample_std": statistics.stdev(values) if len(values) > 1 else 0.}


def path_risk(mark_times, equities, initial_time, capital):
    """Calculate MDD and longest high-water-to-recovery spell on close marks."""
    if not equities or len(mark_times) != len(equities):
        raise ValueError("Nonempty aligned path required")
    peak, peak_time, previous = finite(capital), initial_time, initial_time
    previous_underwater = False
    if peak <= 0:
        raise ValueError("Positive capital required")
    mdd = 0.
    best = {"hours": 0., "start": None, "end": None, "end_censored": False}
    for time, supplied in zip(mark_times, equities):
        equity = finite(supplied, "equity")
        if time <= previous or equity <= 0:
            raise ValueError("Strictly ordered marks and positive equity required")
        previous = time
        mdd = max(mdd, max(0., 1 - equity / peak))
        underwater = equity < peak * (1 - FLAT_EPSILON)
        duration = (time - peak_time).total_seconds() / 3600
        if underwater:
            if duration > best["hours"]:
                best = {"hours": duration, "start": iso(peak_time), "end": iso(time), "end_censored": True}
        else:
            if previous_underwater and duration >= best["hours"]:
                best = {"hours": duration, "start": iso(peak_time), "end": iso(time), "end_censored": False}
            peak = max(peak, equity)
            peak_time = time
        previous_underwater = underwater
    return {"hourly_mdd": mdd, "longest_underwater_hours": best["hours"],
            "longest_underwater_start": best["start"], "longest_underwater_end": best["end"],
            "longest_underwater_end_censored": best["end_censored"],
            "end_underwater": previous_underwater,
            "end_drawdown": max(0., 1 - float(equities[-1]) / peak)}


def daily_risk(boundaries):
    if len(boundaries) < 2:
        raise ValueError("At least one complete day required")
    longest = running = 0
    longest_start = longest_end = running_start = None
    returns = []
    for (before_time, before), (after_time, after) in zip(boundaries, boundaries[1:]):
        if after_time - before_time != timedelta(days=1) or before <= 0 or after <= 0:
            raise ValueError("Complete positive daily boundaries required")
        change = after / before - 1
        returns.append(change)
        if change < -FLAT_EPSILON:
            running += 1
            running_start = before_time if running == 1 else running_start
            if running > longest:
                longest, longest_start, longest_end = running, running_start, after_time
        else:
            running, running_start = 0, None
    windows = [(boundaries[i][1] / boundaries[i - 30][1] - 1,
                boundaries[i - 30][0], boundaries[i][0]) for i in range(30, len(boundaries))]
    worst = min(windows, key=lambda x: x[0]) if windows else (None, None, None)
    return {"longest_negative_daily_streak": longest,
            "longest_negative_daily_streak_start": iso(longest_start) if longest_start else None,
            "longest_negative_daily_streak_end": iso(longest_end) if longest_end else None,
            "negative_daily_count": sum(x < -FLAT_EPSILON for x in returns),
            "flat_daily_count": sum(abs(x) <= FLAT_EPSILON for x in returns),
            "positive_daily_count": sum(x > FLAT_EPSILON for x in returns),
            "worst_rolling30_return": worst[0],
            "worst_rolling30_start": iso(worst[1]) if worst[1] else None,
            "worst_rolling30_end": iso(worst[2]) if worst[2] else None,
            "rolling30_intervals": len(windows)}


def period_returns(boundaries):
    """Slice one continuous path at calendar boundaries, retaining all state."""
    if len(boundaries) < 2:
        raise ValueError("Daily path required")
    output = []
    for kind in ("month", "quarter"):
        slices = defaultdict(list)
        for i, (time, _) in enumerate(boundaries[:-1]):
            key = f"{time.year:04d}-{time.month:02d}" if kind == "month" else f"{time.year:04d}-Q{(time.month - 1) // 3 + 1}"
            slices[key].append(i)
        for label, indexes in slices.items():
            first, last = indexes[0], indexes[-1] + 1
            start, end = boundaries[first][0], boundaries[last][0]
            month = start.month if kind == "month" else 3 * ((start.month - 1) // 3) + 1
            calendar_start = datetime(start.year, month, 1, tzinfo=timezone.utc)
            next_month = month + (1 if kind == "month" else 3)
            calendar_end = datetime(start.year + (next_month - 1) // 12, (next_month - 1) % 12 + 1, 1, tzinfo=timezone.utc)
            output.append({"period_type": kind, "period": label, "start": iso(start),
                           "end_exclusive": iso(end), "complete_days": last - first,
                           "partial_calendar_period": start != calendar_start or end != calendar_end,
                           "start_equity": boundaries[first][1], "end_equity": boundaries[last][1],
                           "net_return": boundaries[last][1] / boundaries[first][1] - 1,
                           "account_reset": False})
        close(math.prod(1 + x["net_return"] for x in output if x["period_type"] == kind),
              boundaries[-1][1] / boundaries[0][1], kind + " product")
    return output


def select_population(rows):
    selected = [row for row in rows if row.get("window_id", row.get("split")) == "evaluation"]
    expected = {(g, s, c) for g in GROUPS for s in SEEDS for c in COSTS}
    actual = [(r.get("group"), r.get("seed"), r.get("scenario")) for r in selected]
    if len(actual) != 300 or set(actual) != expected or len(set(actual)) != len(actual):
        raise ValueError("Exactly5groups x30seeds x2costs annual population required")
    return sorted(selected, key=lambda r: (GROUPS.index(r["group"]), r["seed"], r["scenario"]))


class SourceReader:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}

    def raw(self, relative):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError("Missing or outside-root source file: " + str(relative))
        payload = path.read_bytes()
        self.files[str(path.relative_to(self.root)).replace("\\", "/")] = {
            "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
        return payload

    def json(self, relative):
        return json.loads(self.raw(relative).decode("utf-8-sig"))

    def csv(self, relative):
        payload = self.raw(relative)
        if str(relative).endswith(".gz"):
            payload = gzip.decompress(payload)
        return list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))


def analyze_account(reader, row):
    run_id = row["run_id"]
    expected_id = f"{row['group']}__seed{row['seed']}__evaluation__{row['scenario']}"
    if run_id != expected_id or stamp(row["start"]) != START or stamp(row["end_exclusive"]) != END:
        raise ValueError("Unexpected account identity or annual bounds")
    folder = Path("accounts") / run_id
    hourly = reader.csv(folder / "equity_1h.csv.gz")
    daily = reader.csv(folder / "daily_equity.csv")
    boundary = reader.csv(folder / "boundary_equity.csv")
    fills = reader.csv(folder / "fills.csv")
    weights = reader.csv(folder / "weights.csv")
    metadata = reader.json(folder / "metadata.json")
    saved = reader.json(folder / "summary.json")
    if len(hourly) != 8760 or len(daily) != 366 or len(boundary) != 366 or len(weights) != 365:
        raise ValueError("Incomplete annual account path")
    for key in ("net_return", "max_drawdown", "fills", "fees", "average_exposure", "final_equity"):
        close(finite(row[key]), finite(saved[key]), "aggregate/account summary " + key)
    if metadata.get("model_sha256") != row["model_sha256"] or metadata.get("training") is not False:
        raise ValueError("Model identity or no-training evidence differs")
    close(finite(metadata["initial_capital"]), CAPITAL, "capital")
    close(finite(metadata["fee_rate"]), COSTS[row["scenario"]]["fee"], "fee scenario")
    close(finite(metadata["slippage"]), COSTS[row["scenario"]]["slippage"], "slippage scenario")
    if metadata.get("forced_final_liquidation") is not False or metadata.get("protective_stop") is not False:
        raise ValueError("Unexpected final liquidation or protection")

    equities, exposures, closes, idle_daily = [], [], [(START, CAPITAL)], []
    for i, point in enumerate(hourly):
        time = stamp(point["timestamp"])
        if time != START + timedelta(hours=i):
            raise ValueError("Hourly gap, duplicate, or out-of-order mark")
        equity, cash, base, exposure = [finite(point[k], k) for k in ("equity", "cash", "base_value", "exposure")]
        if equity <= 0 or min(cash, base, exposure) < -1e-8:
            raise ValueError("Invalid spot account value")
        close(equity, cash + base, "hourly NAV")
        close(exposure, base / equity, "hourly exposure")
        equities.append(equity); exposures.append(exposure)
        if i % 24 == 23:
            closes.append((time + timedelta(hours=1), equity))
            idle_daily.append(all(x <= FLAT_EPSILON for x in exposures[-24:]))
    for supplied, (time, equity), bound in zip(daily, closes, boundary):
        if stamp(supplied["timestamp"]) != time or stamp(bound["timestamp"]) != time:
            raise ValueError("Daily boundary timing differs from hourly closes")
        close(finite(supplied["equity"]), equity, "daily/hourly close")
        close(finite(bound["equity"]), equity, "boundary/hourly close")
    risk = path_risk([START + timedelta(hours=i + 1) for i in range(8760)], equities, START, CAPITAL)
    close(risk["hourly_mdd"], abs(finite(row["max_drawdown"])), "hourly MDD")
    close(equities[-1], finite(row["final_equity"]), "final NAV")
    close(equities[-1] / CAPITAL - 1, finite(row["net_return"]), "net return")
    close(statistics.fmean(exposures), finite(row["average_exposure"]), "mean exposure")

    fill_days, buy_count, sell_count = set(), 0, 0
    cash, quantity, fees, notional, slippage = CAPITAL, 0., 0., 0., 0.
    previous = START
    for fill in fills:
        time = stamp(fill["timestamp"])
        if not START <= time < END or time < previous or fill["asset_key"] != "ETHUSDT":
            raise ValueError("Invalid fill identity or chronology")
        previous = time
        qty, value, fee, slip = [finite(fill[k], k) for k in ("qty", "notional", "fee", "slippage_cost")]
        if qty <= 0 or value <= 0 or fee < 0 or slip < -1e-8:
            raise ValueError("Invalid fill economics")
        close(value, qty * finite(fill["price"]), "fill notional")
        close(fee, value * COSTS[row["scenario"]]["fee"], "fill fee")
        if fill["side"] == "BUY":
            cash -= value + fee; quantity += qty; buy_count += 1
        elif fill["side"] == "SELL":
            cash += value - fee; quantity -= qty; sell_count += 1
        else:
            raise ValueError("Unknown fill side")
        if cash < -1e-8 or quantity < -1e-8:
            raise ValueError("Negative spot cash/inventory")
        close(cash, finite(fill["cash_after"]), "fill cash ledger")
        close(quantity, finite(fill["quantity_after"]), "fill inventory ledger")
        fees += fee; notional += value; slippage += slip
        fill_days.add(time.date())
    for actual, expected, label in ((len(fills), row["fills"], "fills"), (fees, row["fees"], "fees"),
                                     (notional, row["total_notional"], "turnover notional"),
                                     (slippage, row["slippage_cost"], "slippage"),
                                     (cash, metadata["final_cash"], "final cash")):
        close(float(actual), finite(expected), label)
    rebalanced = 0
    for i, decision in enumerate(weights):
        if stamp(decision["date"]) != START + timedelta(days=i) or decision["asset_key"] != "ETHUSDT":
            raise ValueError("Decision path incomplete or foreign inventory")
        if decision["rebalanced"] not in ("True", "False"):
            raise ValueError("Unknown rebalance flag")
        rebalanced += decision["rebalanced"] == "True"
    identity = {"run_id": run_id, "group": row["group"], "seed": row["seed"], "cost": row["scenario"],
                "model_sha256": row["model_sha256"], "capital_usdt": CAPITAL,
                "start": iso(START), "end_exclusive": iso(END)}
    metrics = {**identity, "net_return": equities[-1] / CAPITAL - 1, **risk, **daily_risk(closes),
               "average_exposure": statistics.fmean(exposures), "maximum_exposure": max(exposures),
               "idle_hour_count": sum(x <= FLAT_EPSILON for x in exposures),
               "idle_hour_fraction": sum(x <= FLAT_EPSILON for x in exposures) / 8760,
               "idle_full_days": sum(idle_daily), "active_fill_days": len(fill_days),
               "rebalanced_days": rebalanced, "fills": len(fills), "buy_fills": buy_count,
               "sell_fills": sell_count, "fees_usdt": fees, "turnover": notional / CAPITAL,
               "final_equity_usdt": equities[-1], "final_cash_usdt": cash, "final_eth_quantity": max(quantity, 0.),
               "source_summary_reconciled": True, "ledger_reconciled": True}
    periods = [{**identity, **period} for period in period_returns(closes)]
    return metrics, periods


def aggregate_accounts(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["group"], row["cost"])].append(row)
    output = []
    metric_names = ("net_return", "hourly_mdd", "longest_underwater_hours", "longest_negative_daily_streak",
                    "worst_rolling30_return", "average_exposure", "idle_hour_fraction", "idle_full_days",
                    "active_fill_days", "rebalanced_days", "fills", "fees_usdt", "turnover")
    for group in GROUPS:
        for cost in COSTS:
            members = grouped[group, cost]
            if len(members) != 30 or {x["seed"] for x in members} != set(SEEDS):
                raise ValueError("Each summary requires all30 seeds")
            returns = [x["net_return"] for x in members]
            output.append({"group": group, "cost": cost, "seeds": 30,
                           "return_seed_lower_tail_mean_3of30": statistics.fmean(sorted(returns)[:3]),
                           "drawdown_seed_upper_tail_mean_3of30": statistics.fmean(sorted((x["hourly_mdd"] for x in members), reverse=True)[:3]),
                           "positive_seeds": sum(x > FLAT_EPSILON for x in returns),
                           "negative_seeds": sum(x < -FLAT_EPSILON for x in returns),
                           "flat_seeds": sum(abs(x) <= FLAT_EPSILON for x in returns),
                           "zero_fill_seeds": sum(x["fills"] == 0 for x in members),
                           "end_underwater_seeds": sum(x["end_underwater"] for x in members),
                           "metrics": {name: distribution(x[name] for x in members) for name in metric_names}})
    return output


def aggregate_periods(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["group"], row["cost"], row["period_type"], row["period"])].append(row)
    output = []
    for key, members in sorted(grouped.items()):
        if len(members) != 30 or {x["seed"] for x in members} != set(SEEDS):
            raise ValueError("Every calendar slice requires30 original accounts")
        output.append({"group": key[0], "cost": key[1], "period_type": key[2], "period": key[3],
                       "seeds": 30, **{name: members[0][name] for name in ("start", "end_exclusive", "complete_days", "partial_calendar_period")},
                       "positive_seeds": sum(x["net_return"] > FLAT_EPSILON for x in members),
                       "returns": distribution(x["net_return"] for x in members)})
    return output


def write_json(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def write_csv(path, rows):
    fields = list(rows[0]) if rows else []
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def analyze(source_root, output, research_protocol, research_protocol_sha256):
    source_root, output, research_protocol = map(lambda x: Path(x).resolve(), (source_root, output, research_protocol))
    if output.is_relative_to(source_root) or source_root.is_relative_to(output):
        raise ValueError("Output must be separate from the immutable source study")
    if sha(research_protocol) != research_protocol_sha256:
        raise ValueError("Research protocol hash differs; formal analysis not admitted")
    if not isinstance(read_json(research_protocol), dict):
        raise ValueError("Research protocol must be an object")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output is nonempty; preserve existing evidence")
    reader = SourceReader(source_root)
    protocol = reader.json("protocol.json")
    source_summary = reader.json("summary.json")
    audit = reader.json("independent_final_audit.json")
    if audit.get("passed") is not True:
        raise ValueError("Original final independent audit must pass")
    source_plan = protocol["plan"]
    if source_plan["symbol"] != "ETHUSDT" or source_plan["capital"] != CAPITAL or source_plan["protective_stop"] is not False:
        raise ValueError("Source scope differs from the frozen ETHUSDT10000 no-protection study")
    if source_plan["costs"] != COSTS or source_plan["seeds"] != list(SEEDS):
        raise ValueError("Source costs or complete seed population differ")
    population = select_population(source_summary)
    accounts, periods = [], []
    for row in population:
        result, slices = analyze_account(reader, row)
        accounts.append(result); periods.extend(slices)
    models = {(row["group"], row["seed"]): row["model_sha256"] for row in accounts}
    if len(models) != 150 or len({(x["group"], x["seed"], x["model_sha256"]) for x in accounts}) != 150:
        raise ValueError("Expected150 unchanged model identities across costs")
    groups, period_groups = aggregate_accounts(accounts), aggregate_periods(periods)
    # Verify every source actually read is still byte-identical before publishing.
    for name, evidence in reader.files.items():
        if sha(source_root / name) != evidence["sha256"]:
            raise ValueError("Source changed while computing: " + name)
    if sha(research_protocol) != research_protocol_sha256:
        raise ValueError("Research protocol changed during analysis")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "account_metrics.json", accounts)
    write_csv(output / "account_metrics.csv", accounts)
    write_json(output / "group_statistics.json", groups)
    write_json(output / "period_returns.json", periods)
    write_csv(output / "period_returns.csv", periods)
    write_json(output / "period_group_statistics.json", period_groups)
    write_json(output / "definitions.json", DEFINITIONS)
    manifest = {"schema": SCHEMA, "source_root": str(source_root), "files": reader.files,
                "research_protocol": str(research_protocol), "research_protocol_sha256": research_protocol_sha256,
                "analysis_source": str(Path(__file__).resolve()), "analysis_source_sha256": sha(__file__)}
    write_json(output / "source_manifest.json", manifest)
    receipt = {"schema": SCHEMA, "passed": True, "computed_at_utc": datetime.now(timezone.utc).isoformat(),
               "research_protocol_sha256": research_protocol_sha256,
               "source_protocol_sha256": reader.files["protocol.json"]["sha256"],
               "source_summary_sha256": reader.files["summary.json"]["sha256"],
               "source_final_audit_sha256": reader.files["independent_final_audit.json"]["sha256"],
               "accounts": len(accounts), "models": len(models), "groups": len(groups),
               "calendar_account_slices": len(periods), "calendar_group_slices": len(period_groups),
               "source_files_read_and_rechecked": len(reader.files),
               "source_population_complete": True, "account_summaries_reconciled": True,
               "cash_and_inventory_ledgers_reconciled": True, "period_products_reconciled": True,
               "training_performed": False, "model_inference_performed": False,
               "seed_selection_performed": False, "new_market_data_downloaded": False,
               "private_requests": 0, "real_orders": 0, "fresh_forward_test": False,
               "outputs": {p.name: {"sha256": sha(p), "bytes": p.stat().st_size} for p in sorted(output.iterdir()) if p.is_file()}}
    write_json(output / "analysis_receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--research-protocol", type=Path, required=True)
    parser.add_argument("--research-protocol-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.source_root, args.output, args.research_protocol,
                             args.research_protocol_sha256), ensure_ascii=False))


if __name__ == "__main__":
    main()
