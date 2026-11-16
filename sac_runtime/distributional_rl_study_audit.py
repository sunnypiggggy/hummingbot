"""Independent, standard-library-only audit of the fixed new-RL study.

This module deliberately imports neither the runner, an environment, a learner,
NumPy, pandas nor torch. It derives one-coin fills analytically from the saved
daily actions, rebuilds causal observations and every hourly cash/coin mark, and
binds each gate to the exact input bytes. It never trains or evaluates a model.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import zipfile

GROUPS = ("sac", "dsact", "redq")
NEW = GROUPS[1:]
TRAIN = ("2020-01-01T00:00:00Z", "2025-01-01T00:00:00Z")
VALIDATION = (TRAIN[1], "2025-10-23T00:00:00Z")
YEAR = (VALIDATION[1], "2026-10-23T00:00:00Z")
COSTS = {"base": {"fee": .001, "slippage": .0002},
         "stress": {"fee": .002, "slippage": .0005}}
DATA_SHA = "415d74119995d2814d7cd900e01373ae059715e3b471748cebf744eb4c4ee705"
PROBE_PLAN_SHA = "a800b107461f1804bb19324437d1c24dcf73e5fa32ef41b5eaf8758fb1897a52"
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)


class AuditError(AssertionError):
    """Evidence is incomplete, inconsistent, or outside the frozen contract."""


def require(condition, message):
    if not condition:
        raise AuditError(message)


def stamp(value):
    out = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    require(out.tzinfo is not None, "Timezone missing: " + str(value))
    return out.astimezone(timezone.utc)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_constant=lambda value: (_ for _ in ()).throw(AuditError("Nonfinite JSON: " + value)))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def finite(value):
    out = float(value)
    require(math.isfinite(out), "Nonfinite economic/metric evidence")
    return out


def near(actual, expected, label, atol=2e-6, rtol=2e-10):
    a, b = finite(actual), finite(expected)
    require(abs(a - b) <= atol + rtol * max(abs(a), abs(b)),
            f"{label}: actual={a:.17g}, independently expected={b:.17g}")
    return abs(a - b)


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def iter_csv_rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def csv_rows(path):
    return list(iter_csv_rows(path))


def file_hashes(directory):
    directory = Path(directory)
    return {p.relative_to(directory).as_posix(): sha(p)
            for p in sorted(directory.rglob("*")) if p.is_file()}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def model_set_hash(root, p):
    return canonical_hash({f"{g}/seed{s}": sha(Path(root) / "models" / g / f"seed{s}" / "manifest.json")
                           for g in p["groups"] for s in p["seeds"]})


def npz_arrays(path):
    """Read the tiny parity arrays without importing the implementation stack."""
    result = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            raw = archive.read(name)
            require(raw[:6] == b"\x93NUMPY", "Invalid NumPy evidence header")
            major = raw[6]
            require(major in (1, 2, 3), "Unsupported NumPy evidence version")
            size = 2 if major == 1 else 4
            length = int.from_bytes(raw[8:8 + size], "little")
            header = ast.literal_eval(raw[8 + size:8 + size + length].decode("latin1"))
            require(not header["fortran_order"], "Unexpected Fortran-order parity array")
            dtype = header["descr"]
            require(dtype in ("<f4", "<f8", "=f4", "=f8", "<i4", "<i8", "=i4", "=i8"), "Unsupported parity dtype: " + dtype)
            count = math.prod(header["shape"])
            code = ("f" if dtype.endswith("4") else "d") if dtype[1] == "f" else ("i" if dtype.endswith("4") else "q")
            values = struct.unpack("<" + str(count) + code, raw[8 + size + length:])
            require(all(math.isfinite(v) for v in values), "Nonfinite raw parity evidence")
            result[name.removesuffix(".npy")] = {"shape": header["shape"], "values": values}
    return result


def numeric_audit(folder, gates):
    folder = Path(folder)
    receipt = read(folder / "numeric_registration.json")
    arrays = npz_arrays(folder / "action_parity.npz")
    expected = {"observations", "native_gpu32", "canonical_cpu64", "canonical_gpu64", "canonical_cpu_api32",
                "initial_completed_episode_indices", "actual_training_probe_indices"}
    require(set(arrays) == expected, "Missing/extra numeric arrays")
    obs = arrays["observations"]
    require(len(obs["shape"]) == 2 and obs["shape"][1] == 13 and 2 <= obs["shape"][0] <= 130,
            "Numeric probes must contain at most65 initial plus65 actual train-only13D observations")
    n = obs["shape"][0]
    provenance = {"initial_completed_episode_indices", "actual_training_probe_indices"}
    for key in expected - {"observations", *provenance}:
        require(arrays[key]["shape"] == (n, 1), "Action parity shape differs")
    for key in provenance:
        require(len(arrays[key]["shape"]) == 1 and 1 <= arrays[key]["shape"][0] <= 65
                and all(type(i) is int and i >= 0 for i in arrays[key]["values"]), "Invalid numerical probe provenance indices")
    initial_indices = arrays["initial_completed_episode_indices"]["values"]
    actual_indices = arrays["actual_training_probe_indices"]["values"]
    initial_count, actual_count = len(initial_indices), len(actual_indices)
    require(n == initial_count + actual_count and receipt["initial_account_observations"] == initial_count
            and receipt["actual_training_observations"] == actual_count, "Numeric probe provenance counts differ")
    require(receipt["initial_completed_episode_indices"] == list(initial_indices)
            and receipt["actual_training_probe_indices"] == list(actual_indices), "Numeric receipt/raw provenance differs")
    record = read(folder / "training_record.json")
    completed = [e for e in record["training_episodes"] if e["completed_steps"] == 32]
    actual_observations = record["parity_observations"]

    def even_indices(length):
        count = min(65, length)
        require(count > 0, "Training probe source is empty")
        return tuple((length - 1) * i // (count - 1) for i in range(count)) if count > 1 else (0,)

    require(initial_indices == even_indices(len(completed)) and actual_indices == even_indices(len(actual_observations)),
            "Numerical probes did not use the predeclared evenly spaced full-record selection")
    for i, source_index in enumerate(actual_indices):
        source = actual_observations[source_index]
        require(len(source) == 13 and tuple(f32(finite(v)) for v in source)
                == obs["values"][(initial_count + i) * 13:(initial_count + i + 1) * 13],
                "Actual numerical probe differs from its recorded training observation")
    raw = lambda key: arrays[key]["values"]
    target = lambda x: .95 * min(1., max(0., x))
    math_error = max(abs(a - b) for a, b in zip(raw("canonical_cpu64"), raw("canonical_gpu64")))
    transfer_error = max(abs(target(a) - target(b)) for a, b in zip(raw("native_gpu32"), raw("canonical_cpu_api32")))
    raw_transfer_error = max(abs(target(a) - target(b)) for a, b in zip(raw("native_gpu32"), raw("canonical_cpu64")))
    require(all(f32(a) == b for a, b in zip(raw("canonical_cpu64"), raw("canonical_cpu_api32"))),
            "Canonical FP32 API is not an exact FP32 conversion of mathematical actor")
    require(math_error <= gates["math64_abs"] and transfer_error <= gates["native32_target_abs"]
            and raw_transfer_error <= gates["native32_target_abs"], "Fixed numerical policy gate failed")
    require(receipt["passed"] is True and receipt["source_unchanged"] is True and receipt["observations"] == n,
            "Numerical receipt is incomplete")
    near(receipt["cpu64_gpu64_max_abs"], math_error, "CPU/GPU math parity receipt", 1e-18, 1e-12)
    near(receipt["native32_vs_cpu64_target_max_abs"], transfer_error, "Native/canonical transfer receipt", 1e-18, 1e-12)
    require(receipt["gates"] == gates, "Numeric tolerance changed after probe")
    return {"observations": n, "cpu64_gpu64_max_abs": math_error,
            "initial_account_observations": initial_count, "actual_training_observations": actual_count,
            "initial_completed_episode_indices": list(initial_indices), "actual_training_probe_indices": list(actual_indices),
            "native32_canonical_api_target_max_abs": transfer_error,
            "native32_canonical_math_target_max_abs": raw_transfer_error,
            "receipt_sha256": sha(folder / "numeric_registration.json"),
            "raw_arrays_sha256": sha(folder / "action_parity.npz")}


class Market:
    """A private hourly market and independently derived daily causal features."""
    def __init__(self, path, end=None):
        self.path = Path(path)
        self.hours = {}
        cutoff = stamp(end) if end is not None else None
        previous = None
        for row in iter_csv_rows(path):
            at = stamp(row["timestamp"])
            if cutoff is not None and at >= cutoff:
                break
            require(at.minute == at.second == at.microsecond == 0, "Nonhourly market timestamp")
            require(previous is None or at == previous + HOUR, "Missing/duplicate/unordered market hour")
            values = {k: float(row[k]) if row[k] else math.nan for k in ("open", "high", "low", "close", "volume")}
            self.hours[at] = values
            previous = at
        require(self.hours, "Empty market evidence")
        self.days = sorted({t.replace(hour=0) for t in self.hours})
        self.daily_close, self.daily_volume, self.complete = {}, {}, {}
        for day in self.days:
            rows = [self.hours.get(day + h * HOUR) for h in range(24)]
            valid = lambda r: r is not None and all(math.isfinite(r[k]) and (r[k] >= 0 if k == "volume" else r[k] > 0)
                                                   for k in ("open", "high", "low", "close", "volume"))
            self.complete[day] = all(valid(r) for r in rows)
            last = rows[-1]
            self.daily_close[day] = last["close"] if last and math.isfinite(last["close"]) and last["close"] > 0 else math.nan
            vols = [r["volume"] for r in rows if r is not None and math.isfinite(r["volume"]) and r["volume"] >= 0]
            self.daily_volume[day] = math.fsum(vols) if len(vols) == 24 else math.nan
        self.features = {}
        for day in self.days:
            prior = day - DAY
            close = lambda n: self.daily_close.get(prior - n * DAY, math.nan)
            ratio = lambda a, b: a / b if math.isfinite(b) and b != 0 else math.nan
            ret = lambda n: ratio(close(n), close(n + 1)) - 1
            mean = lambda data, n: statistics.fmean(data.get(prior - i * DAY, math.nan) for i in range(n))
            vals = [ret(0) / .1, (ratio(close(0), close(7)) - 1) / .3, (ratio(close(0), close(30)) - 1) / .5,
                    ratio(close(0), close(90)) - 1, (ratio(close(0), close(180)) - 1) / 2,
                    (ratio(close(0), mean(self.daily_close, 20)) - 1) / .2,
                    (ratio(close(0), mean(self.daily_close, 60)) - 1) / .35,
                    (ratio(close(0), mean(self.daily_close, 200)) - 1) / .5]
            returns = [ret(i) for i in range(30)]
            std = math.sqrt(math.fsum((v - statistics.fmean(returns)) ** 2 for v in returns) / 29) if all(math.isfinite(x) for x in returns) else math.nan
            vals += [std / .1, (ratio(self.daily_volume.get(prior, math.nan), mean(self.daily_volume, 30)) - 1) / 2]
            if all(math.isfinite(x) for x in vals):
                self.features[day] = [min(10., max(-10., x)) for x in vals]

    def price(self, at, field):
        require(at in self.hours, "Market evidence missing: " + at.isoformat())
        value = finite(self.hours[at][field])
        require(value > 0, "Nonpositive price")
        return value

    def eligible(self, start=TRAIN[0], end=TRAIN[1], days=32):
        first, stop = stamp(start), stamp(end)
        result = []
        while first + days * DAY <= stop:
            if all(self.complete.get(first + i * DAY, False) and first + i * DAY in self.features for i in range(days)):
                result.append(first)
            first += DAY
        return result


class CashLedger:
    """Analytical fractional spot ledger; no implementation helper is reused."""
    def __init__(self, capital, fee, slippage):
        self.initial = self.cash = finite(capital)
        self.qty = self.basis = self.realized = 0.
        self.fee, self.slippage = fee, slippage
        self.fills = []

    def value(self, price):
        return self.cash + self.qty * price

    def fill(self, side, quantity, reference, at):
        require(quantity > 0 and side in ("BUY", "SELL"), "Invalid independently reconstructed fill")
        price = reference * (1 + (self.slippage if side == "BUY" else -self.slippage))
        notional = quantity * price
        fee = notional * self.fee
        realized = 0.
        if side == "BUY":
            require(notional + fee <= self.cash + 1e-8, "Independent cash funding failed")
            self.cash -= notional + fee
            self.qty += quantity
            self.basis += notional + fee
        else:
            require(quantity <= self.qty + 1e-12 and self.qty > 0, "Independent owned-inventory bound failed")
            quantity = min(quantity, self.qty)
            notional, fee = quantity * price, quantity * price * self.fee
            removed = self.basis * quantity / self.qty
            realized = notional - fee - removed
            self.cash += notional - fee
            self.realized += realized
            self.qty -= quantity
            self.basis -= removed
            if self.qty <= 1e-14:
                self.qty = self.basis = 0.
        if -1e-8 < self.cash < 0:
            self.cash = 0.
        require(self.cash >= 0 and self.qty >= 0, "Negative independent cash/inventory")
        row = {"timestamp": at, "side": side, "qty": quantity, "reference_price": reference, "price": price,
               "notional": notional, "fee": fee, "slippage_cost": quantity * abs(price - reference),
               "cash_after": self.cash, "quantity_after": self.qty, "realized_pnl": realized}
        self.fills.append(row)
        return row

    def sell_target(self, target, price, at):
        nav, held = self.value(price), self.qty * price
        cost = 1 - (1 - self.slippage) * (1 - self.fee)
        # Solve N + c*max(held - target*N,0) = initial analytically.
        after = (nav - cost * held) / (1 - cost * target) if held > target * nav else nav
        reduction = max(held - target * after, 0.)
        if reduction > 1e-9:
            self.fill("SELL", min(reduction / price, self.qty), price, at)

    def buy_target(self, target, price, at):
        nav, held = self.value(price), self.qty * price
        cost = (1 + self.slippage) * (1 + self.fee) - 1
        # Solve N + c*max(target*N - held,0) = initial analytically.
        after = (nav + cost * held) / (1 + cost * target) if target * nav > held else nav
        desired = max(target * after - held, 0.)
        reserve = max(.05, 1 - target)
        affordable = max(0., (self.cash - reserve * nav) / (1 + cost - reserve * cost))
        amount = min(desired, affordable)
        if amount > 1e-9:
            self.fill("BUY", amount / price, price, at)


def audit_account(case, market, bounds, scenario, *, model_manifest_sha256=None):
    """Fully reconstruct an account from its frozen actions and public OHLCV."""
    case = Path(case)
    start, end = map(stamp, bounds)
    actions, metadata, summary = read(case / "actions.json"), read(case / "metadata.json"), read(case / "summary.json")
    costs = COSTS[scenario]
    require(len(actions) == (end - start).days, "Missing/extra daily actions")
    near(metadata["initial_capital"], 10000., "Independent account capital", 0., 0.)
    require(metadata["training"] is False and metadata.get("protective_stop") is False,
            "Replay contains training/protective trading")
    require(metadata.get("forced_final_liquidation") is False and metadata.get("bnb_fee_discount") is False,
            "Unexpected final liquidation or BNB fee funding")
    near(metadata["fee_rate"], costs["fee"], "Fee contract", 0., 0.)
    near(metadata["slippage"], costs["slippage"], "Slippage contract", 0., 0.)
    if model_manifest_sha256 is not None:
        require(summary["model_manifest_sha256"] == model_manifest_sha256, "Account model-manifest binding changed")
    equity, fills, weights = csv_rows(case / "equity_1h.csv.gz"), csv_rows(case / "fills.csv"), csv_rows(case / "weights.csv")
    boundary = csv_rows(case / "boundary_equity.csv")
    require(len(equity) == int((end - start) / HOUR) and len(weights) == len(actions), "Incomplete hourly/day records")
    require(len(boundary) == len(actions) + 1 and stamp(boundary[0]["timestamp"]) == start, "Incomplete initial/day-boundary records")
    near(boundary[0]["equity"], 10000., "Initial boundary capital", 0., 0.)
    near(boundary[0]["reward"], 0., "Initial boundary reward", 0., 0.)
    ledger = CashLedger(10000., **costs)
    high = nav = 10000.
    max_error, position, rebuilt, daily_values, exposures = 0., 0, [], [], []
    rebalanced_days = 0
    for i, action in enumerate(actions):
        day = start + i * DAY
        require(stamp(action["date"]) == day and len(action["action"]) == 1, "Daily action date/shape mismatch")
        require(day in market.features and market.complete.get(day), "Incomplete causal market day")
        observation = action["observation"]
        require(len(observation) == 13, "Observation dimension mismatch")
        previous_price = market.price(day - HOUR, "close")
        before = ledger.value(previous_price)
        initial_drawdown = max(0., 1 - nav / high)
        deepest = initial_drawdown
        expected_obs = market.features[day] + [ledger.qty * previous_price / before, ledger.cash / before, initial_drawdown]
        for j, value in enumerate(expected_obs):
            near(observation[j], f32(min(10., max(-10., value))), f"Causal observation {day} feature{j}", 2.5e-6, 1e-7)
        raw = finite(action["action"][0])
        target = .95 * max(0., min(1., max(-1., raw)))
        require(len(action["target_weights"]) == 2, "Target dimension mismatch")
        near(action["target_weights"][0], target, "Action→ETH target", 1e-14, 1e-14)
        near(action["target_weights"][1], 1 - target, "Action→cash target", 1e-14, 1e-14)
        actual = ledger.qty * previous_price / before
        execute = (target <= 1e-12 and actual > 0) or abs(target - actual) >= .025
        rebalanced_days += int(execute)
        row = weights[i]
        require(stamp(row["date"]) == day and row["asset_key"] == "ETHUSDT", "Daily weight identity mismatch")
        require(row["rebalanced"].lower() == str(execute).lower(), "Rebalance band/forced-cash decision mismatch")
        near(row["target_weight"], target, "Saved daily target")
        if execute:
            ledger.sell_target(target, market.price(day, "open"), day)
        for hour in range(24):
            at = day + hour * HOUR
            if execute and hour == 1:
                ledger.buy_target(target, market.price(at, "open"), at)
            price = market.price(at, "close")
            marked = ledger.value(price)
            high = max(high, marked)
            deepest = max(deepest, 1 - marked / high)
            expected_row = {"equity": marked, "cash": ledger.cash, "base_value": ledger.qty * price,
                            "exposure": ledger.qty * price / marked}
            saved = equity[position]
            require(stamp(saved["timestamp"]) == at, "Hourly timestamp missing/duplicate/unordered")
            for key, value in expected_row.items():
                max_error = max(max_error, near(saved[key], value, f"Hourly {at} {key}"))
            rebuilt.append(marked)
            exposures.append(expected_row["exposure"])
            position += 1
        reward = 100 * (math.log(marked / nav) - .25 * max(deepest - initial_drawdown, 0.))
        nav = marked
        daily_values.append(nav)
        require(stamp(boundary[i + 1]["timestamp"]) == day + DAY, "Day-boundary timestamp differs")
        near(boundary[i + 1]["equity"], nav, "Day-boundary equity")
        near(boundary[i + 1]["reward"], reward, "Independent hourly-drawdown reward", 2e-8, 1e-9)
        near(row["actual_weight"], ledger.qty * price / nav, "Day-end ETH exposure")
    require(len(fills) == len(ledger.fills), "Fill count differs from independent action replay")
    for saved, expected in zip(fills, ledger.fills):
        require(stamp(saved["timestamp"]) == expected["timestamp"] and saved["side"] == expected["side"]
                and saved["asset_key"] == "ETHUSDT", "Fill time/side/owned-asset mismatch")
        require(expected["timestamp"].hour == (0 if expected["side"] == "SELL" else 1), "Execution-hour mismatch")
        for key, value in expected.items():
            if key not in ("timestamp", "side"):
                max_error = max(max_error, near(saved[key], value, "Independent fill " + key))
    fees = math.fsum(row["fee"] for row in ledger.fills)
    notional = math.fsum(row["notional"] for row in ledger.fills)
    slippage = math.fsum(row["slippage_cost"] for row in ledger.fills)
    unrealized = ledger.qty * price - ledger.basis
    for key, value in {"final_equity": nav, "final_cash": ledger.cash, "fees": fees, "total_notional": notional,
                       "slippage_cost": slippage, "realized_pnl": ledger.realized, "unrealized_pnl": unrealized}.items():
        near(metadata[key], value, "Metadata " + key)
    require(set(metadata["final_positions"]) <= {"ETHUSDT"}, "Foreign account inventory")
    near(metadata["final_positions"].get("ETHUSDT", 0.), ledger.qty, "Final owned inventory", 2e-9)
    near(nav - 10000., ledger.realized + unrealized, "Independent realized/open PNL bridge")
    near(metadata["final_liquidation_equity"], ledger.cash + ledger.qty * price * (1 - costs["fee"]) * (1 - costs["slippage"]), "Hypothetical liquidation")
    peaks, peak = [], 10000.
    for value in rebuilt:
        peak = max(peak, value)
        peaks.append(value / peak - 1)
    daily_returns = [v / (daily_values[i - 1] if i else 10000.) - 1 for i, v in enumerate(daily_values)]
    deviation = statistics.stdev(daily_returns) if len(daily_returns) > 1 else 0.
    computed = {"initial_capital": 10000., "final_equity": nav, "net_pnl": nav - 10000., "net_return": nav / 10000. - 1,
                "max_drawdown": min(peaks), "fees": fees, "total_notional": notional, "turnover": notional / 10000.,
                "slippage_cost": slippage, "final_cash": ledger.cash, "final_base_value": ledger.qty * price,
                "observed_hours": len(equity), "fills": len(fills), "average_exposure": statistics.fmean(exposures),
                "buy_fills": sum(f["side"] == "BUY" for f in ledger.fills),
                "sell_fills": sum(f["side"] == "SELL" for f in ledger.fills)}
    liquidation = ledger.cash + ledger.qty * price * (1 - costs["fee"]) * (1 - costs["slippage"])
    cagr = math.expm1(math.log(nav / 10000.) * 365 / (end - start).days)
    computed.update(net_liquidation_equity=liquidation, net_liquidation_return=liquidation / 10000. - 1, cagr=cagr)
    if min(peaks) < -1e-15:
        computed["calmar"] = cagr / abs(min(peaks))
    else:
        require(summary["calmar"] is None, "Calmar must remain unavailable without drawdown")
    if deviation > 1e-15:
        computed["sharpe_daily"] = statistics.fmean(daily_returns) / deviation * math.sqrt(365)
    else:
        require(summary["sharpe_daily"] is None, "Sharpe must remain unavailable without daily variation")
    for key, value in computed.items():
        near(summary[key], value, "Summary " + key)
    execution = read(case / "execution.json")
    require(execution["passed"] is True and execution["private_requests"] == execution["real_orders"] == 0,
            "Private request/real-order or replay execution gate failed")
    require(execution["counters_before"] == execution["counters_after"], "Replay changed learner counters")
    repeated = execution.get("repeated_equal") is True or read(case / "repeat_audit.json")["passed"] is True
    require(repeated, "Frozen repeated replay missing")
    stability = stability_metrics(start, end, rebuilt, exposures, ledger.fills, rebalanced_days)
    return {"passed": True, "hours": len(equity), "days": len(actions), "fills": len(fills),
            "max_cash_equity_or_fill_abs_error": max_error, "summary": computed,
            "stability": stability,
            "files_sha256": file_hashes(case)}


def stability_metrics(start, end, hourly, exposures, fills, rebalanced_days):
    """Continuous account diagnostics, with explicit calendar/rolling scopes."""
    current, longest, underwater, peak = 0, 0, 0, 10000.
    for value in hourly:
        peak = max(peak, value)
        if value < peak:
            current += 1
            underwater += 1
            longest = max(longest, current)
        else:
            current = 0
    path = [10000., *hourly]
    rolling = [path[i] / path[i - 720] - 1 for i in range(720, len(path))]

    def slices(quarter=False):
        result, cursor = [], start
        while cursor < end:
            natural_month = ((cursor.month - 1) // 3) * 3 + 1 if quarter else cursor.month
            natural_start = cursor.replace(month=natural_month, day=1, hour=0, minute=0, second=0, microsecond=0)
            advance = 3 if quarter else 1
            month = natural_start.month + advance
            natural_end = natural_start.replace(year=natural_start.year + (month - 1) // 12, month=(month - 1) % 12 + 1)
            stop = min(end, natural_end)
            a, b = int((cursor - start) / HOUR), int((stop - start) / HOUR)
            open_value, close_value = path[a], path[b]
            period = f"{natural_start.year}-Q{(natural_start.month - 1) // 3 + 1}" if quarter else natural_start.strftime("%Y-%m")
            result.append({"period": period, "start": cursor.isoformat(), "end_exclusive": stop.isoformat(),
                           "opening_equity": open_value, "closing_equity": close_value,
                           "net_return": close_value / open_value - 1, "net_pnl": close_value - open_value,
                           "complete_days": (stop - cursor).days, "hours": b - a,
                           "partial_calendar_period": cursor != natural_start or stop != natural_end})
            cursor = stop
        near(math.prod(1 + row["net_return"] for row in result) - 1, hourly[-1] / 10000. - 1,
             "Calendar slice compounding", 1e-12, 1e-12)
        return result

    active = len({row["timestamp"].date() for row in fills})
    return {"longest_underwater_hours": longest, "underwater_hours": underwater,
            "underwater_fraction": underwater / len(hourly), "underwater_definition": "hourly close strictly below running peak, initial10000 included",
            "worst_rolling30d_return": min(rolling) if rolling else None,
            "rolling30d_definition": "consecutive720 hourly returns, opening capital included for first window",
            "average_exposure": statistics.fmean(exposures), "all_cash_hours": sum(x <= 1e-12 for x in exposures),
            "active_days": active, "idle_days": (end - start).days - active, "rebalanced_days": rebalanced_days,
            "active_day_definition": "UTC calendar day with at least one actual fill",
            "monthly_slices": slices(), "quarterly_slices": slices(True)}


def fixed_protocol(root, probe=False):
    root = Path(root)
    p = read(root / "protocol.json")
    digest = sha(root / "protocol.json")
    require(p["schema"] == "ethusdt-dsact-redq-fixed-recipes-v1", "Wrong research protocol schema")
    require(read(root / "protocol_receipt.json")["sha256"] == digest, "Protocol receipt mismatch")
    require(p["seeds"] == ([0] if probe else list(range(30))), "Incomplete or selected seed set")
    require(p["groups"] == list(GROUPS) and p["new_groups"] == list(NEW), "Incomplete/extra algorithm group")
    require(p["steps"] == (1024 if probe else 32768) and p["episode_days"] == 32, "Changed step/episode budget")
    require(p["role"] == ("diagnostic_unique_probe" if probe else "formal30seed_fixed_recipe_comparison"), "Wrong study role")
    require(tuple(p["train"]) == TRAIN and tuple(p["validation"]) == VALIDATION and tuple(p["evaluation"]) == YEAR,
            "Calendar changed")
    require(p["symbol"] == "ETHUSDT" and p["capital"] == 10000. and p["feature_dim"] == 13 and p["action_dim"] == 1,
            "Account/observation contract changed")
    require(p["costs"] == COSTS and p["training_costs"] == COSTS["base"], "Cost assumptions changed")
    for key, expected in {"protective_stop": False, "filters_enabled": False, "parameter_search": False,
                          "seed_selection": False, "test_year_already_observed": True, "fresh_holdout": False,
                          "production_changes": False, "private_requests": 0, "real_orders": 0,
                          "annual_performance_values_read_during_preparation": False,
                          "max_target_coin_weight": .95, "cash_floor": .05, "rebalance_band": .025,
                          "drawdown_penalty": .25, "sell_hour_utc": 0, "buy_hour_utc": 1}.items():
        require(p[key] == expected, "Fixed protocol field changed: " + key)
    require(p["numeric_gates"] == {"native32_target_abs": 2e-5, "math64_abs": 2e-12}, "Numeric gates changed")
    audit_recipes(p["recipes"], p["upstream_sha256"])
    require(p["probe_plan_sha256"] == PROBE_PLAN_SHA, "Probe precommitment changed")
    require(p["dataset"]["sha256"] == DATA_SHA and sha(p["dataset"]["path"]) == DATA_SHA, "Dataset bytes changed")
    require(sha(Path(p["dataset"]["path"]).parent / "manifest.json") == p["dataset"]["manifest_sha256"], "Dataset manifest changed")
    source = Path(p["source_directory"])
    require(sha(__file__) == p["source_sha256"]["sac_runtime/distributional_rl_study_audit.py"], "Executing independent-audit source differs from frozen source")
    for relative, expected in p["source_sha256"].items():
        require(sha(source / relative) == expected, "Frozen source changed: " + relative)
    for field in ("vendor_sha256", "upstream_sha256"):
        require(field != "upstream_sha256" or bool(p[field]), "Pinned upstream source missing")
        for relative, expected in p[field].items():
            require(sha(root / relative) == expected, "Pinned vendor/source changed: " + relative)
    policy = p["resource_policy"]
    require(0 < len(set(policy["cpus"])) == len(policy["cpus"]) <= 77 and policy["threads_per_worker"] == 1
            and policy["cpu_pool_limit"] == 77 and policy["fresh_interpreter_per_training_and_replay_job"] is True,
            "CPU/fresh-interpreter resource contract changed")
    return p, digest


def audit_recipes(recipes, upstream):
    require(set(recipes) == set(NEW), "Native recipe coverage differs")
    for group in NEW:
        params = recipes[group]["parameters"]
        for key, expected in {"learning_rate": .0003, "gamma": .995, "batch_size": 128,
                "buffer_size": 100000, "learning_starts": 512, "hidden_sizes": [128, 128],
                "target_entropy": -1.}.items():
            require(params[key] == expected, "Shared study parameter changed: " + group + "/" + key)
    dsact, redq = recipes["dsact"], recipes["redq"]
    require(dsact["upstream_commit"] == "53447f45cee394a01c1fac2a8b2cd6db1a1f6d54"
            and redq["source_commit"] == "7b5d1bff39291a57325a2836bd397a55728960bb",
            "Official source commit identity differs")
    require(dsact["parameters"]["gradient_steps"] == 1 and dsact["parameters"]["policy_delay"] == 2
            and dsact["parameters"]["initial_log_alpha"] == 1., "Native DSAC-T update/temperature changed")
    for key, expected in {"num_critics": 10, "target_subset_size": 2, "replay_ratio": 20,
                           "policy_delay": 20, "initial_effective_alpha": .2, "initial_log_alpha": 0.}.items():
        require(redq["parameters"][key] == expected, "Native REDQ mechanism changed: " + key)
    require(len(dsact["source_files_sha256"]) == 8, "DSAC-T reference coverage differs")
    for relative, expected in dsact["source_files_sha256"].items():
        require(upstream.get("upstream/dsact/" + relative) == expected, "DSAC-T pinned reference differs")
    require(upstream.get("upstream/dsact/dsac_v2.py") == "e407804f8fe2e34ecd53f33f7e5ef51f334530f3527dd0ab9d90c571cbee0dde"
            and upstream.get("upstream/redq/redq/algos/redq_sac.py") == "0a113f8910e12fc8a2adcbb7b7d8b53882db43fa9bace8cc85583d897f31ed58"
            and upstream.get("upstream/redq/redq/algos/core.py") == "cb2ff8dd198a8531d06048bd26872f2606da16c53135b3609ca9d7b22a92dc35"
            and upstream.get("upstream/redq/LICENSE") == "58e71a4694af7cc9c908b3456e12baddd4cda15f185523975a42361ab2ff8a49",
            "Official learner/policy/license source identity differs")


def resolve_market(p, explicit=None, end=None):
    portable = p.get("portable_market") or p.get("portable_usdt")
    if portable is None:
        parent = read(Path(p["parent"]["directory"]) / "protocol.json")
        portable = parent.get("portable_usdt")
    require(portable is not None, "SHA-bound portable public hourly market is required")
    path = Path(explicit or portable["path"])
    require(sha(path) == portable["sha256"], "Portable hourly market bytes changed")
    if "source_dataset_sha256" in portable:
        require(portable["source_dataset_sha256"] == DATA_SHA, "Portable hourly source data identity changed")
    market = Market(path, end=end)
    return market, {"path": str(path), "sha256": sha(path), "source_dataset_sha256": DATA_SHA,
                    "parsed_end_exclusive": end, "maximum_parsed_market_hour": max(market.hours).isoformat(),
                    "complete_file_sha_only": "Hash binds the original file; OHLCV parsing and feature construction stop at this phase's exclusive cutoff"}


def audit_counters(group, steps, counters, record):
    """Independent native optimizer-budget checks for both fixed recipes."""
    require(group in NEW and counters == record["counters"], "Unexpected group or counter evidence")
    require(counters["environment_steps"] == steps and counters["replay_add_calls"] == steps
            and counters["replay_transitions"] == steps, "Actual environment/replay budget differs")
    require(counters["replay_size"] == steps and counters["replay_position"] == steps,
            "Actual replay storage coverage differs")
    n = steps - 512
    expected = n * (20 if group == "redq" else 1)
    actor = n if group == "redq" else n // 2
    require(counters["gradient_update_rounds"] == expected, "Gradient-update budget differs")
    require(counters["critic_optimizer_steps"] == expected, "Joint critic optimizer budget differs")
    require(counters["actor_optimizer_steps"] == actor
            and counters["entropy_optimizer_steps"] == actor, "Delayed actor/entropy budget differs")
    require(counters["target_update_rounds"] == (expected if group == "redq" else actor),
            "Target-network update budget differs")
    if group == "redq":
        require(counters["individual_critic_optimizer_steps"] == expected * 10,
                "Ten independent REDQ critics did not receive the declared updates")
        require(counters["critic_optimizer_steps_per_network"] == [expected] * 10,
                "REDQ per-network optimizer budget differs")
        require(counters["replay_sample_calls"] == expected and counters["target_subset_draws"] == expected,
                "REDQ fresh replay/subset sampling budget differs")
        optimizers = {"critic": expected, "actor": actor, "entropy": actor}
    else:
        optimizers = {"q1": expected, "q2": expected, "actor": actor, "temperature": actor}
    require(counters["optimizer_steps"] == optimizers,
            "Individual optimizer counters differ from the fixed native budget")
    require(counters["optimizer_current_stage_steps"] == optimizers,
            "Actual Adam optimizer steps differ from reported counters")


def audit_fit_complete(complete, p, protocol_sha, model_set_sha):
    require(complete["passed"] is True and complete["protocol_sha256"] == protocol_sha
            and complete["models"] == len(p["seeds"]) * len(NEW)
            and complete["model_set_sha256"] == model_set_sha,
            "Fit-complete/model-set gate differs")


def training_models(root, p, market):
    root = Path(root)
    wanted = {(g, s) for g in NEW for s in p["seeds"]}
    found = {(g.name, int(s.name.removeprefix("seed"))) for g in (root / "models").iterdir()
             if g.is_dir() and g.name != "sac" for s in g.iterdir() if s.is_dir() and s.name.startswith("seed")}
    require(found == wanted, "New training model/seed completeness differs")
    eligible = set(market.eligible())
    results = []
    for group, seed in sorted(wanted):
        folder = root / "models" / group / f"seed{seed}"
        require(not (folder / "failed.json").exists(), "Failed training attempt retained: " + str(folder))
        manifest, execution, record = (read(folder / name) for name in ("manifest.json", "execution.json", "training_record.json"))
        require(read(folder / "complete.json")["passed"] is True, "Missing model-complete gate")
        require(read(folder / "complete.json")["manifest_sha256"] == sha(folder / "manifest.json"), "Completion manifest changed")
        require(manifest["protocol_sha256"] == sha(root / "protocol.json") and manifest["group"] == group
                and manifest["seed"] == seed and manifest["steps"] == p["steps"] and manifest["recipe"] == p["recipes"][group],
                "Model identity/recipe/protocol changed")
        require(manifest["actual_parameters"] == p["recipes"][group]["parameters"],
                "Actual learner configuration differs from the frozen recipe")
        require(manifest["full_training_state_saved"] is True and manifest["new_training"] is True,
                "Incomplete training state or silently reused new model")
        checkpoint = folder / manifest["checkpoint_argument"]
        actual = {f.relative_to(folder).as_posix(): sha(f) for f in checkpoint.rglob("*") if f.is_file()} if checkpoint.is_dir() else {checkpoint.relative_to(folder).as_posix(): sha(checkpoint)}
        require(actual == manifest["checkpoint_files_sha256"] and actual, "Checkpoint bytes/coverage changed")
        require(execution["parameter_digest"] == manifest["parameter_digest"]
                and execution["model_manifest_sha256"] == sha(folder / "manifest.json"), "Execution/checkpoint binding changed")
        require(stamp(execution["maximum_input_hour"]) < stamp(TRAIN[1]), "Future/validation input entered training")
        counters = execution["counters"]
        audit_counters(group, p["steps"], counters, record)
        history = record["training_episodes"]
        complete = [e for e in history if e["completed_steps"] == 32]
        require(len(complete) == p["steps"] // 32 and sum(e["completed_steps"] for e in history) == p["steps"],
                "Training episode/daily-step coverage differs")
        calendar = [(stamp(e["start"]), stamp(e["end_exclusive"])) for e in complete]
        require(all(first in eligible and stop == first + 32 * DAY for first, stop in calendar), "Training sampled outside causal eligible32-day windows")
        original = read(Path(p["original_sac_models"][str(seed)]["directory"]) / "record.json")
        prior_history = original.get("training_episodes") or original.get("training", {}).get("training_episode_history")
        require(prior_history is not None, "Original same-seed training calendar missing")
        old_calendar = [(stamp(e["start"]), stamp(e["end_exclusive"])) for e in prior_history if e["completed_steps"] == 32]
        require(calendar == old_calendar[:len(calendar)], "Same-seed original training calendar differs")
        numeric = numeric_audit(folder, p["numeric_gates"])
        arrays = npz_arrays(folder / "action_parity.npz")["observations"]["values"]
        # The first segment is checked against independently derived causal
        # reset features; the second is byte-checked to actual saved collector
        # observations in numeric_audit, including their nonzero account state.
        for i, episode_index in enumerate(numeric["initial_completed_episode_indices"]):
            first, _ = calendar[episode_index]
            candidate = tuple(f32(x) for x in market.features[first] + [0., 1., 0.])
            require(all(abs(a - b) <= 2.5e-6 for a, b in zip(arrays[i * 13:(i + 1) * 13], candidate)),
                    "Initial parity observation differs from its exact training episode reset")
        require(execution["torch_threads"] == 1 and set(execution["affinity"]) == set(p["resource_policy"]["cpus"]), "Actual training CPU budget differs")
        require(execution["deterministic_algorithms"] is True and execution["cublas_workspace_config"] == ":4096:8",
                "Actual deterministic kernel contract differs")
        device = execution["device"]
        require(device["fresh_interpreter_per_job"] is True and device["requested_gpu_uuid"] == device["actual_gpu_uuid"], "Actual GPU/fresh-worker evidence differs")
        results.append({"group": group, "seed": seed, "manifest_sha256": sha(folder / "manifest.json"),
                        "execution_sha256": sha(folder / "execution.json"), "training_record_sha256": sha(folder / "training_record.json"),
                        "checkpoint_files_sha256": actual, "counters": counters, "numeric": numeric})
    require(len({read(root / "models" / g / f"seed{s}" / "execution.json")["pid"] for g, s in wanted}) == len(wanted),
            "Training jobs did not use unique interpreters/PIDs")
    launch = read(root / "fit_launch.json")
    devices = launch["devices"]
    require(len(devices) == len(set(devices)) == 2 and launch["models"] == len(wanted), "Two-GPU/model launch contract differs")
    actual_devices = [read(root / "models" / g / f"seed{s}" / "execution.json")["device"]["actual_gpu_uuid"] for g, s in wanted]
    require(set(actual_devices) == set(devices) and abs(actual_devices.count(devices[0]) - actual_devices.count(devices[1])) <= 1,
            "Training did not balance both declared GPUs")
    return results


def baseline_audit(root, p, *, accounts=False):
    root = Path(root)
    parent = Path(p["parent"]["directory"])
    for filename, key in (("protocol.json", "protocol_sha256"), ("summary.json", "summary_sha256"),
                          ("independent_final_audit.json", "final_audit_sha256")):
        require(sha(parent / filename) == p["parent"][key], "Original SAC study evidence changed: " + filename)
    require(read(parent / "independent_final_audit.json")["passed"] is True, "Historical SAC audit failed")
    evidence = []
    for seed in p["seeds"]:
        source = p["original_sac_models"][str(seed)]
        src, dst = Path(source["directory"]), root / "models/sac" / f"seed{seed}"
        require(sha(src / "manifest.json") == source["manifest_sha256"]
                and sha(src / "record.json") == source["record_sha256"], "Original SAC source manifest/record changed")
        manifest = read(src / "manifest.json")
        require(sha(src / manifest["model_file"]) == source["model_sha256"], "Original SAC source checkpoint changed")
        require(file_hashes(src) == file_hashes(dst), "SAC reused-model copy differs")
        evidence.append({"seed": seed, "source_files_sha256": file_hashes(src)})
    if accounts:
        for row in p["baseline_cases"]:
            src, dst = Path(row["directory"]), root / "accounts" / row["run_id"]
            require(sha(src / "summary.json") == row["summary_sha256"], "Original SAC account summary changed")
            require(file_hashes(src) == file_hashes(dst), "SAC reused-account copy differs")
    return evidence


def quantile(values, probability):
    ordered = sorted(map(finite, values))
    require(ordered and 0 <= probability <= 1, "Invalid quantile input")
    at = (len(ordered) - 1) * probability
    lo, hi = math.floor(at), math.ceil(at)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (at - lo)


def distribution(values):
    values = list(map(finite, values))
    require(len(values) == 30, "Statistical comparison must retain all30 seeds")
    ordered = sorted(values)
    return {"n": 30, "mean": statistics.fmean(values), "median": statistics.median(values),
            "sample_std": statistics.stdev(values), "min": ordered[0], "max": ordered[-1],
            "p05": quantile(values, .05), "p10": quantile(values, .1), "p90": quantile(values, .9),
            "p95": quantile(values, .95), "bottom_3_mean": statistics.fmean(ordered[:3]),
            "negative_count": sum(v < 0 for v in values)}


def statistics_audit(rows):
    grouped = defaultdict(dict)
    for row in rows:
        group = row.get("group") or row.get("strategy") or row.get("algorithm")
        key = group, row["scenario"]
        require(row["seed"] not in grouped[key], "Duplicate seed in comparison")
        grouped[key][row["seed"]] = row
    result = {}
    for group in GROUPS:
        for scenario in COSTS:
            values = grouped[group, scenario]
            require(set(values) == set(range(30)), "Seed exclusion in statistical comparison")
            key = group + "__" + scenario
            result[key] = {metric: distribution(values[s][metric] for s in range(30))
                           for metric in ("net_return", "max_drawdown", "fees", "turnover")}
            if group != "sac":
                baseline = grouped["sac", scenario]
                result[key]["paired_return_minus_original_sac"] = distribution(values[s]["net_return"] - baseline[s]["net_return"] for s in range(30))
    return {"all_seeds_retained": True, "quantiles": "linear interpolation at(n-1)*p",
            "lower_tail": "bottom_3_mean is empirical lower10% of30 outcomes; no seed is selected for deployment",
            "interpretation": "Seed variability on one already-observed market year; not30 independent markets or a fresh holdout",
            "groups": result}


def bound_audit(root, filename, p, *, before=None):
    root = Path(root)
    out = read(root / filename)
    require(out["passed"] is True and out["protocol_sha256"] == sha(root / "protocol.json"), "Missing/stale independent gate: " + filename)
    if before is not None:
        require(stamp(out["completed_at_utc"]) <= before, "Independent gate was written after dependent execution")
    for relative, expected in out.get("bound_files_sha256", {}).items():
        require(sha(root / relative) == expected, "Gate-bound input changed: " + relative)
    return out


def audit(root, phase, *, probe_plan=None, market_path=None, probe_root=None):
    root = Path(root).resolve()
    probe = phase == "probe"
    p, protocol_sha = fixed_protocol(root, probe)
    cutoff = TRAIN[1] if phase in ("probe", "training") else VALIDATION[1] if phase == "validation" else YEAR[1]
    market, market_evidence = resolve_market(p, market_path, cutoff)
    eligible_digest = canonical_hash([str(x) for x in market.eligible()])
    require(eligible_digest == p["eligible_dates_sha256"], "Independent causal eligible-window calendar differs")
    result = {"schema": "eth-new-rl-independent-stdlib-audit-v1", "phase": phase,
              "protocol_sha256": protocol_sha, "market": market_evidence,
              "independent_implementation": True, "private_requests": 0, "real_orders": 0,
              "performance_cutoff": False, "parameter_or_seed_selection": False,
              "bound_files_sha256": {"protocol.json": protocol_sha, "protocol_receipt.json": sha(root / "protocol_receipt.json")}}
    if probe_plan:
        require(sha(probe_plan) == PROBE_PLAN_SHA, "Probe plan bytes changed")
        plan = read(probe_plan)
        require(plan["seed"] == 0 and plan["environment_steps"] == 1024 and plan["training_only"] is True
                and plan["probe_return_not_used_for_selection"] is True and plan["unique_probe_per_group"] is True,
                "Probe plan identity changed")
    if phase in ("probe", "training"):
        if probe:
            require(probe_plan is not None, "Independent probe requires precommitted plan")
            require(not (root / "validation_summary.json").exists() and not (root / "evaluation_summary.json").exists(),
                    "Technical probe accessed performance replay")
            if (root / "accounts").exists():
                require(not any((root / "accounts").iterdir()), "Technical probe must use train-only inputs")
        else:
            if (root / "accounts").exists():
                require(not any(case.is_dir() and not case.name.startswith("sac__") for case in (root / "accounts").iterdir()),
                        "New performance replay preceded independent training audit")
            evidence = p.get("technical_probe")
            where = Path(probe_root or (evidence or {}).get("directory", ""))
            require((where / "independent_probe_audit.json").is_file(), "Formal training requires independent unique-probe audit")
            receipt = read(where / "independent_probe_audit.json")
            pp = read(where / "protocol.json")
            require(receipt["passed"] is True and receipt["protocol_sha256"] == sha(where / "protocol.json"), "Probe audit/protocol changed")
            require(pp["recipes"] == p["recipes"] and pp["source_sha256"] == p["source_sha256"]
                    and pp["numeric_gates"] == p["numeric_gates"] and pp["probe_plan_sha256"] == PROBE_PLAN_SHA,
                    "Formal source/recipe/tolerance changed after unique probe")
            if evidence:
                require(sha(where / "independent_probe_audit.json") == evidence["audit_sha256"], "Probe approval receipt changed")
            result["probe_audit_sha256"] = sha(where / "independent_probe_audit.json")
            result["baseline"] = baseline_audit(root, p)
        result["models"] = training_models(root, p, market)
        complete = read(root / "fit_complete.json")
        result["model_set_sha256"] = model_set_hash(root, p)
        audit_fit_complete(complete, p, protocol_sha, result["model_set_sha256"])
        result["fit_complete_sha256"] = sha(root / "fit_complete.json")
        result["bound_files_sha256"]["fit_complete.json"] = result["fit_complete_sha256"]
        for model in result["models"]:
            prefix = f"models/{model['group']}/seed{model['seed']}/"
            result["bound_files_sha256"].update({prefix + key: model[key.replace(".json", "_sha256")]
                for key in ("manifest.json", "execution.json", "training_record.json")})
            result["bound_files_sha256"].update({prefix + key: value for key, value in model["checkpoint_files_sha256"].items()})
            result["bound_files_sha256"].update({prefix + name: sha(root / prefix / name)
                                                for name in ("numeric_registration.json", "action_parity.npz", "complete.json")})
        if not probe:
            probe_time = stamp(receipt["completed_at_utc"])
            require(all(stamp(read(root / "models" / g / f"seed{s}" / "execution.json")["started_at"]) >= probe_time
                        for g in NEW for s in p["seeds"]), "Formal training began before independent probe audit")
    else:
        require(phase in ("validation", "final"), "Unknown audit phase")
        training = bound_audit(root, "independent_training_audit.json", p)
        result["model_set_sha256"] = model_set_hash(root, p)
        require(training["model_set_sha256"] == result["model_set_sha256"]
                and training["fit_complete_sha256"] == sha(root / "fit_complete.json"), "Audited trained model set changed")
        result["training_audit_sha256"] = sha(root / "independent_training_audit.json")
        result["bound_files_sha256"]["independent_training_audit.json"] = result["training_audit_sha256"]
        baseline_audit(root, p, accounts=True)
        window = "validation" if phase == "validation" else "evaluation"
        if phase == "final":
            validation = bound_audit(root, "independent_validation_audit.json", p)
            require(validation["training_audit_sha256"] == result["training_audit_sha256"], "Validation audit used another training state")
            result["validation_audit_sha256"] = sha(root / "independent_validation_audit.json")
            result["bound_files_sha256"]["independent_validation_audit.json"] = result["validation_audit_sha256"]
        else:
            require(not any((root / "accounts" / f"{g}__seed{s}__evaluation__{c}").exists()
                            for g in NEW for s in range(30) for c in COSTS), "Annual replay preceded independent validation audit")
        rows = read(root / (window + "_summary.json"))
        expected = {(g, s, c) for g in GROUPS for s in range(30) for c in COSTS}
        require(len(rows) == 180, "Each formal window requires180 independent accounts")
        actual = {(row.get("group") or row.get("strategy"), row["seed"], row["scenario"]) for row in rows}
        require(actual == expected, "Missing/duplicate/selected account in formal window")
        cases = []
        for group, seed, scenario in sorted(expected):
            run_id = f"{group}__seed{seed}__{window}__{scenario}"
            case = root / "accounts" / run_id
            model_hash = sha(root / "models" / group / f"seed{seed}" / "manifest.json")
            rebuilt = audit_account(case, market, p[window], scenario, model_manifest_sha256=model_hash)
            row = next(r for r in rows if (r.get("group") or r.get("strategy"), r["seed"], r["scenario"]) == (group, seed, scenario))
            for metric, value in rebuilt["summary"].items():
                near(row[metric], value, "Aggregate summary " + metric)
            if group != "sac":
                execution = read(case / "execution.json")
                require(execution["protocol_sha256"] == protocol_sha and execution["model_manifest_sha256"] == model_hash,
                        "Replay source/protocol/model binding differs")
                require(stamp(execution["at"]) >= stamp(training["completed_at_utc"]), "Replay preceded independent training audit")
                if phase == "final":
                    require(stamp(execution["at"]) >= stamp(validation["completed_at_utc"]), "Annual replay preceded independent validation audit")
            cases.append({"run_id": run_id, **rebuilt})
            result["bound_files_sha256"].update({f"accounts/{run_id}/" + key: value for key, value in rebuilt["files_sha256"].items()})
        result["accounts"] = cases
        result["statistics"] = statistics_audit(rows)
        for group in GROUPS:
            for scenario in COSTS:
                selected = [case for case in cases if case["run_id"].startswith(group + "__") and case["run_id"].endswith("__" + scenario)]
                result["statistics"]["groups"][group + "__" + scenario]["stability"] = {
                    metric: distribution(case["stability"][metric] for case in selected)
                    for metric in ("longest_underwater_hours", "underwater_fraction", "worst_rolling30d_return",
                                   "active_days", "idle_days", "rebalanced_days", "all_cash_hours", "average_exposure")}
        result[window + "_summary_sha256"] = sha(root / (window + "_summary.json"))
        result["bound_files_sha256"][window + "_summary.json"] = result[window + "_summary_sha256"]
    result["passed"] = True
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("probe", "training", "validation", "final"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--probe-plan", type=Path)
    parser.add_argument("--market", type=Path)
    parser.add_argument("--probe-root", type=Path)
    args = parser.parse_args()
    name = "independent_" + args.phase + "_audit.json"
    target = args.root / name
    require(not target.exists(), "Never overwrite an independent gate; preserve prior evidence")
    try:
        result = audit(args.root, args.phase, probe_plan=args.probe_plan, market_path=args.market, probe_root=args.probe_root)
    except Exception as error:
        result = {"schema": "eth-new-rl-independent-stdlib-audit-v1", "phase": args.phase, "passed": False,
                  "completed_at_utc": datetime.now(timezone.utc).isoformat(), "error_type": type(error).__name__,
                  "error": str(error), "protocol_sha256": sha(args.root / "protocol.json")}
        with target.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
        raise
    with target.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": result["passed"], "phase": args.phase, "file": str(target)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
