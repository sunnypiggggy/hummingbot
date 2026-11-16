"""Independent standard-library verification of frozen ETH stability research.

No learner, analysis producer, exchange client, or report module is imported.
The auditor reconstructs money and path metrics from original CSV evidence and
checks the complete seed populations, time boundaries, and source hashes.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import struct
from urllib.parse import parse_qs, urlparse
import zipfile


GROUPS = ("sac", "modsac0", "modsac_p025", "modsac_p05", "modsac_p1")
SEEDS = tuple(range(30))
COSTS = {"base": (.001, .0002), "stress": (.002, .0005)}
CAPITAL = 10000.
FLAT_EPSILON = 1e-12
RATIO_ABS_TOLERANCE = 2e-10
MONEY_ABS_TOLERANCE = 1e-7
RELATIVE_TOLERANCE = 2e-10
QUANTITY_ABS_TOLERANCE = 1e-10
HISTORICAL_START = datetime(2025, 10, 23, tzinfo=timezone.utc)
HISTORICAL_END = datetime(2026, 10, 23, tzinfo=timezone.utc)
EXTENSION_START = datetime(2026, 11, 3, tzinfo=timezone.utc)
EXTENSION_END = datetime(2026, 11, 5, tzinfo=timezone.utc)


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def utc(value):
    instant = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if instant.tzinfo is None:
        raise ValueError("Naive timestamp is inadmissible")
    return instant.astimezone(timezone.utc)


def number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite economic number")
    return result


def assert_close(actual, expected, label, *, money=False, quantity=False):
    absolute = (MONEY_ABS_TOLERANCE if money else
                QUANTITY_ABS_TOLERANCE if quantity else RATIO_ABS_TOLERANCE)
    if not math.isclose(number(actual), number(expected),
                        rel_tol=RELATIVE_TOLERANCE, abs_tol=absolute):
        raise ValueError(f"Independent reconstruction differs for {label}: {actual!r} versus {expected!r}")


def assert_fields(actual, expected, prefix=""):
    for field, value in expected.items():
        if field not in actual:
            raise ValueError("Missing independently checked field " + prefix + field)
        supplied = actual[field]
        if isinstance(value, dict):
            assert_fields(supplied, value, prefix + field + ".")
        elif isinstance(value, bool) or value is None or isinstance(value, (str, int)):
            if supplied != value:
                raise ValueError("Independent discrete field differs: " + prefix + field)
        else:
            assert_close(supplied, value, prefix + field,
                         money=field.endswith("usdt") or field.endswith("equity"),
                         quantity="quantity" in field)


def read_csv(path):
    payload = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        payload = gzip.decompress(payload)
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Evidence must be a file inside its declared root: " + str(relative))
    return path


def percentile(values, probability):
    ordered = sorted(number(value) for value in values)
    if not ordered or not 0 <= probability <= 1:
        raise ValueError("A nonempty finite population and probability are required")
    index = probability * (len(ordered) - 1)
    lower = int(index)
    fraction = index - lower
    return ordered[lower] if lower == len(ordered) - 1 else (
        (1 - fraction) * ordered[lower] + fraction * ordered[lower + 1])


def independent_distribution(values):
    values = tuple(number(value) for value in values)
    if not values:
        raise ValueError("Empty seed population")
    mean = math.fsum(values) / len(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1) if len(values) > 1 else 0.
    quartile1, quartile3 = percentile(values, .25), percentile(values, .75)
    return {"count": len(values), "mean": mean, "median": percentile(values, .5),
            "p05": percentile(values, .05), "p10": percentile(values, .1),
            "q1": quartile1, "q3": quartile3, "p90": percentile(values, .9),
            "p95": percentile(values, .95), "min": min(values), "max": max(values),
            "iqr": quartile3 - quartile1, "sample_std": math.sqrt(variance)}


def risk_from_marks(marks, capital=CAPITAL):
    """Use explicit close instants; a recovered spell includes recovery time.

    ``marks`` starts with the initial capital at the start instant. Equal peaks
    reset the anchor; the final unfinished spell is right-censored. A 1e-12
    relative tolerance is used only for recovery, never to alter actual MDD.
    """
    if len(marks) < 2 or number(capital) <= 0:
        raise ValueError("Initial mark and positive-valued subsequent marks required")
    if number(marks[0][1]) != number(capital):
        raise ValueError("First mark must be actual initial cash")
    peak, anchor = number(capital), marks[0][0]
    previous = anchor
    open_spell = False
    spells = []
    max_drawdown = 0.
    for instant, value in marks[1:]:
        equity = number(value)
        if equity <= 0 or instant <= previous:
            raise ValueError("Positive equity and strictly increasing mark instants required")
        previous = instant
        max_drawdown = max(max_drawdown, 1 - equity / peak)
        if equity >= peak * (1 - FLAT_EPSILON):
            if open_spell:
                spells.append(((instant - anchor).total_seconds() / 3600, anchor, instant, False))
            peak, anchor, open_spell = max(peak, equity), instant, False
        else:
            open_spell = True
    if open_spell:
        spells.append(((marks[-1][0] - anchor).total_seconds() / 3600, anchor, marks[-1][0], True))
    longest = max(spells, key=lambda spell: spell[0]) if spells else (0., None, None, False)
    return {"hourly_mdd": max(0., max_drawdown), "longest_underwater_hours": longest[0],
            "end_underwater": open_spell, "end_drawdown": max(0., 1 - marks[-1][1] / peak)}


def daily_diagnostics(boundaries):
    if len(boundaries) < 2:
        raise ValueError("At least two day boundaries required")
    for (before, value), (after, following) in zip(boundaries, boundaries[1:]):
        if after - before != timedelta(days=1) or min(number(value), number(following)) <= 0:
            raise ValueError("Daily input must contain every complete UTC day")
    changes = [following[1] / before[1] - 1 for before, following in zip(boundaries, boundaries[1:])]
    runs, running = [], 0
    for change in changes + [0.]:
        if change < -FLAT_EPSILON:
            running += 1
        elif running:
            runs.append(running)
            running = 0
    rolling = [boundaries[index + 30][1] / boundaries[index][1] - 1
               for index in range(len(boundaries) - 30)]
    return {"longest_negative_daily_streak": max(runs, default=0),
            "negative_daily_count": sum(change < -FLAT_EPSILON for change in changes),
            "flat_daily_count": sum(abs(change) <= FLAT_EPSILON for change in changes),
            "positive_daily_count": sum(change > FLAT_EPSILON for change in changes),
            "worst_rolling30_return": min(rolling) if rolling else None,
            "rolling30_intervals": len(rolling)}


def calendar_slices(boundaries):
    """Partition by dates of observed daily returns, retaining original NAV."""
    output = []
    for kind in ("month", "quarter"):
        buckets = defaultdict(list)
        for index, (instant, _) in enumerate(boundaries[:-1]):
            key = (instant.year, instant.month if kind == "month" else (instant.month - 1) // 3 + 1)
            buckets[key].append(index)
        for (year, part), indexes in sorted(buckets.items()):
            first, last = indexes[0], indexes[-1] + 1
            start, finish = boundaries[first][0], boundaries[last][0]
            month = part if kind == "month" else (part - 1) * 3 + 1
            calendar_start = datetime(year, month, 1, tzinfo=timezone.utc)
            next_month = month + (1 if kind == "month" else 3)
            calendar_end = datetime(year + (next_month - 1) // 12, (next_month - 1) % 12 + 1, 1,
                                    tzinfo=timezone.utc)
            output.append({"period_type": kind,
                           "period": f"{year:04d}-{part:02d}" if kind == "month" else f"{year:04d}-Q{part}",
                           "start": start.isoformat(), "end_exclusive": finish.isoformat(),
                           "complete_days": len(indexes),
                           "partial_calendar_period": start != calendar_start or finish != calendar_end,
                           "start_equity": boundaries[first][1], "end_equity": boundaries[last][1],
                           "net_return": boundaries[last][1] / boundaries[first][1] - 1,
                           "account_reset": False})
        assert_close(math.prod(1 + row["net_return"] for row in output if row["period_type"] == kind),
                     boundaries[-1][1] / boundaries[0][1], kind + " complete-product")
    return output


def reconstruct_path(hourly, boundary, fills, weights, *, start, finish, cost):
    expected_hours = int((finish - start).total_seconds() // 3600)
    expected_days = expected_hours // 24
    if len(hourly) != expected_hours or len(boundary) != expected_days + 1 or len(weights) != expected_days:
        raise ValueError("Incomplete hourly, daily, or policy-decision path")
    marks = [(start, CAPITAL)]
    exposure, idle = [], []
    for index, row in enumerate(hourly):
        instant = utc(row["timestamp"])
        if instant != start + timedelta(hours=index):
            raise ValueError("Hourly gap, duplicate, or displaced timestamp")
        equity, cash, base_value = [number(row[field]) for field in ("equity", "cash", "base_value")]
        if equity <= 0 or min(cash, base_value) < -MONEY_ABS_TOLERANCE:
            raise ValueError("Invalid spot cash or inventory valuation")
        assert_close(equity, cash + base_value, "hourly cash plus owned inventory", money=True)
        actual_exposure = base_value / equity
        assert_close(row["exposure"], actual_exposure, "hourly actual exposure")
        exposure.append(actual_exposure)
        idle.append(actual_exposure <= FLAT_EPSILON)
        marks.append((instant + timedelta(hours=1), equity))
    boundaries = []
    for index, row in enumerate(boundary):
        instant = utc(row["timestamp"])
        expected_time, value = marks[index * 24]
        if instant != expected_time:
            raise ValueError("Daily boundary is not a real completed-hour mark")
        assert_close(row["equity"], value, "daily boundary NAV", money=True)
        boundaries.append((instant, value))
    money, owned, all_fees, all_notional, all_slippage = CAPITAL, 0., [], [], []
    fill_dates, buys, sells, previous_fill = set(), 0, 0, start
    fee_rate, slip_rate = COSTS[cost]
    for row in fills:
        instant = utc(row["timestamp"])
        if not start <= instant < finish or instant < previous_fill or row["asset_key"] != "ETHUSDT":
            raise ValueError("Fill has foreign inventory, time leakage, or nonmonotone order")
        previous_fill = instant
        quantity, price, reference, notional, fee = [number(row[field]) for field in
            ("qty", "price", "reference_price", "notional", "fee")]
        if min(quantity, price, reference, notional) <= 0 or fee < 0:
            raise ValueError("Fill amounts must be positive with nonnegative fees")
        assert_close(notional, price * quantity, "fill quantity times price", money=True)
        assert_close(fee, notional * fee_rate, "declared one-sided fee", money=True)
        if row["side"] == "BUY":
            if instant.hour != 1:
                raise ValueError("Purchase outside frozen01UTC execution hour")
            assert_close(price, reference * (1 + slip_rate), "buy adverse slippage", money=True)
            money -= notional + fee
            owned += quantity
            buys += 1
        elif row["side"] == "SELL":
            if instant.hour != 0:
                raise ValueError("Sale outside frozen00UTC execution hour")
            assert_close(price, reference * (1 - slip_rate), "sell adverse slippage", money=True)
            money += notional - fee
            owned -= quantity
            sells += 1
        else:
            raise ValueError("Unsupported fill side")
        if money < -MONEY_ABS_TOLERANCE or owned < -QUANTITY_ABS_TOLERANCE:
            raise ValueError("Strategy borrowed cash or sold unowned ETH")
        assert_close(row["cash_after"], money, "post-fill cash", money=True)
        assert_close(row["quantity_after"], owned, "post-fill owned ETH", quantity=True)
        slip_value = quantity * abs(price - reference)
        assert_close(row["slippage_cost"], slip_value, "slippage amount", money=True)
        all_fees.append(fee)
        all_notional.append(notional)
        all_slippage.append(slip_value)
        fill_dates.add(instant.date())
    rebalances = 0
    for index, row in enumerate(weights):
        if utc(row["date"]) != start + timedelta(days=index) or row["asset_key"] != "ETHUSDT":
            raise ValueError("Policy day missing or unexpected traded asset")
        if row["rebalanced"] not in ("True", "False"):
            raise ValueError("Unknown decision execution state")
        if not -1e-7 <= number(row["target_weight"]) <= .95 + 1e-7:
            raise ValueError("Target weight exceeds frozen95% spot cap")
        rebalances += row["rebalanced"] == "True"
    metrics = {"net_return": marks[-1][1] / CAPITAL - 1, **risk_from_marks(marks),
               **daily_diagnostics(boundaries), "average_exposure": math.fsum(exposure) / len(exposure),
               "maximum_exposure": max(exposure), "idle_hour_count": sum(idle),
               "idle_hour_fraction": sum(idle) / len(idle),
               "idle_full_days": sum(all(idle[index:index + 24]) for index in range(0, len(idle), 24)),
               "active_fill_days": len(fill_dates), "rebalanced_days": rebalances,
               "fills": len(fills), "buy_fills": buys, "sell_fills": sells,
               "fees_usdt": math.fsum(all_fees), "turnover": math.fsum(all_notional) / CAPITAL,
               "slippage_cost": math.fsum(all_slippage), "final_equity_usdt": marks[-1][1],
               "final_cash_usdt": money, "final_eth_quantity": max(0., owned)}
    return metrics, calendar_slices(boundaries)


def verify_protocol(root, expected_sha256):
    path = Path(root) / "protocol.json"
    if digest_file(path) != expected_sha256:
        raise ValueError("Study protocol differs from the preregistered hash")
    protocol = read_json(path)
    if protocol["groups"] != list(GROUPS) or protocol["seeds"] != list(SEEDS):
        raise ValueError("Predeclared complete model population changed")
    for field in ("training_performed", "hyperparameter_search", "seed_selection", "production_changes",
                  "deployment_authorized"):
        if protocol[field] is not False:
            raise ValueError("Study boundary changed: " + field)
    for field in ("private_requests", "real_orders"):
        if protocol[field] != 0:
            raise ValueError("Research must contain zero private requests and real orders")
    if protocol["trading_contract"]["protective_stop"] is not False:
        raise ValueError("Unrequested protective-stop change")
    if [utc(value) for value in protocol["historical"]["period"]] != [HISTORICAL_START, HISTORICAL_END]:
        raise ValueError("Historical comparison window changed")
    extension = protocol["retrospective_extension"]
    if [utc(value) for value in extension["period"]] != [EXTENSION_START, EXTENSION_END]:
        raise ValueError("Short retrospective window changed")
    if extension["no_annualization"] is not True or extension["no_interpolation"] is not True:
        raise ValueError("Short replay must forbid annualization and interpolation")
    for cost, (fee, slip) in COSTS.items():
        supplied = protocol["costs"][cost]
        if supplied != {"fee_each_side": fee, "adverse_slippage_each_side": slip}:
            raise ValueError("Research cost contract changed")
    if utc(protocol["frozen_at_utc"]) <= EXTENSION_END:
        raise ValueError("A past replay must not be relabelled as this protocol's prospective test")
    return protocol


def verify_manifest(source_root, files):
    checked = 0
    for relative, declared in files.items():
        path = inside(source_root, relative)
        if digest_file(path) != declared["sha256"] or path.stat().st_size != declared["bytes"]:
            raise ValueError("Bound source bytes changed: " + relative)
        checked += 1
    return checked


def local_evidence(root, declared, *, relative=None):
    """Resolve a copied study's Linux record without changing frozen records."""
    if relative is not None:
        return inside(root, relative)
    path = Path(str(declared))
    if path.is_file():
        return path.resolve()
    normalized = str(declared).replace("\\", "/")
    if normalized.startswith(("forward_data/", "forward_replay/")):
        return inside(root, normalized)
    for marker in ("/forward_data/", "/forward_replay/"):
        if marker in normalized:
            return inside(root, marker.strip("/") + "/" + normalized.split(marker, 1)[1])
    repository = Path(__file__).resolve().parents[1]
    if normalized == "/home/sunny/research/eth_fdusd_sac_200_20261031/data/dataset.pkl.gz":
        return inside(repository / "data", "eth_fdusd_sac_20261031/dataset.pkl.gz")
    if "/data/" in normalized:
        candidate = repository / "data" / normalized.rsplit("/data/", 1)[1]
        if candidate.is_file():
            return inside(repository / "data", normalized.rsplit("/data/", 1)[1])
    if "/research/" in normalized:
        return inside(repository / "results/backtests", normalized.split("/research/", 1)[1])
    raise ValueError("No explicit local evidence mirror for " + str(declared))


def verify_extension_data(root, specification):
    """Validate 200-day warmup + 48 actual hours without importing pandas."""
    folder = Path(root) / "forward_data"
    manifest = read_json(folder / "manifest.json")
    if manifest["interpolated"] is not False or manifest["market_substitution"] is not False:
        raise ValueError("Interpolation or substituted market cannot support this study")
    if [utc(value) for value in manifest["window"]] != [EXTENSION_START, EXTENSION_END]:
        raise ValueError("Downloaded market window differs from protocol")
    warmup = EXTENSION_START - timedelta(days=200)
    if utc(manifest["warmup_start"]) != warmup:
        raise ValueError("Insufficient or changed200-day warmup")
    server = read_json(folder / "public_server_time.json")
    if int(server["serverTime"]) <= int(EXTENSION_END.timestamp() * 1000):
        raise ValueError("Evaluation candles have not closed at public server time")
    if set(manifest["markets"]) != {"ETHUSDT", "ETHFDUSD"}:
        raise ValueError("Expected genuine ETHUSDT and separate ETHFDUSD markets")
    market_rows, archive_count, rest_count, retained_sources = {}, 0, 0, {}
    for symbol, item in manifest["markets"].items():
        path = local_evidence(root, item["path"], relative="forward_data/" + symbol + "_hourly.csv.gz")
        if digest_file(path) != item["sha256"]:
            raise ValueError("Prepared market CSV hash changed")
        rows = read_csv(path)
        if len(rows) != 4848 or item["rows"] != 4848 or item["evaluation_rows"] != 48:
            raise ValueError("Exactly200warmup+2evaluation days required")
        values = {}
        for index, row in enumerate(rows):
            instant = utc(row["timestamp"])
            if instant != warmup + timedelta(hours=index):
                raise ValueError("Market gap, duplicate, or out-of-order hour")
            point = {field: number(row[field]) for field in ("open", "high", "low", "close", "volume")}
            if (min(point[field] for field in ("open", "high", "low", "close")) <= 0
                    or point["volume"] < 0 or point["high"] < max(point["open"], point["close"], point["low"])
                    or point["low"] > min(point["open"], point["close"], point["high"])):
                raise ValueError("Invalid actual market OHLCV")
            values[instant] = point
        original = item["original_dataset"]
        if original != specification["source_datasets"][symbol]:
            raise ValueError("Original market identity changed during preparation")
        original_path = local_evidence(root, original["path"])
        if (digest_file(original_path) != original["dataset_sha256"]
                or digest_file(original_path.parent / "manifest.json") != original["manifest_sha256"]):
            raise ValueError("Original retained market dataset or manifest SHA changed")
        retained_sources[symbol] = {"recorded_path": original["path"], "local_mirror": str(original_path),
                                    "dataset_sha256": original["dataset_sha256"],
                                    "manifest_sha256": original["manifest_sha256"]}
        evidenced_evaluation_hours = set()
        for proof in item["archive_evidence"]:
            if proof.get("missing") is True:
                continue
            if proof["verified"] is not True:
                raise ValueError("Unverified official archive")
            archive = local_evidence(root, proof["path"])
            checksum = local_evidence(root, proof["checksum_path"])
            if (digest_file(archive) != proof["sha256"] or digest_file(checksum) != proof["checksum_sha256"]
                    or checksum.read_text(encoding="utf-8").split()[0].lower() != proof["sha256"]):
                raise ValueError("Official archive/checksum evidence does not match")
            with zipfile.ZipFile(archive) as zipped:
                names = [name for name in zipped.namelist() if name.endswith(".csv")]
                if len(names) != 1:
                    raise ValueError("Unexpected market archive contents")
                tape = csv.reader(io.StringIO(zipped.read(names[0]).decode("utf-8-sig")))
                for row in tape:
                    if not row or not row[0].isdigit():
                        continue
                    divisor = 1000000 if int(row[0]) > 100000000000000 else 1000
                    instant = datetime.fromtimestamp(int(row[0]) / divisor, timezone.utc)
                    if instant not in values:
                        continue
                    if EXTENSION_START <= instant < EXTENSION_END:
                        evidenced_evaluation_hours.add(instant)
                    for field, raw in zip(("open", "high", "low", "close", "volume"), row[1:6]):
                        assert_close(values[instant][field], raw, symbol + " official archive " + field)
            archive_count += 1
        for proof in item["rest_repairs"]:
            if proof.get("interpolated") is not False:
                raise ValueError("REST gap filled without real evidence")
            query = parse_qs(urlparse(proof["url"]).query)
            if query.get("symbol") != [symbol] or query.get("interval") != ["1h"]:
                raise ValueError("REST source identity is wrong")
            instant = utc(proof["timestamp"])
            suffix = "" if proof["requested_hours"] == 1 else "_n" + str(proof["requested_hours"])
            relative = "forward_data/rest/" + symbol + "/patches/" + symbol + "_" + instant.strftime("%Y%m%dT%H%M") + suffix + ".json"
            cache = read_json(inside(root, relative))
            if cache["url"] != proof["url"] or cache["sha256"] != proof["sha256"]:
                raise ValueError("REST response provenance differs")
            for row in cache["data"]:
                candle = datetime.fromtimestamp(int(row[0]) / 1000, timezone.utc)
                if candle not in values:
                    continue
                if EXTENSION_START <= candle < EXTENSION_END:
                    evidenced_evaluation_hours.add(candle)
                if int(row[6]) != int(row[0]) + 3599999 or int(row[6]) >= int(server["serverTime"]):
                    raise ValueError("Unclosed REST candle")
                for field, raw in zip(("open", "high", "low", "close", "volume"), row[1:6]):
                    assert_close(values[candle][field], raw, symbol + " actual REST " + field)
            rest_count += 1
        if evidenced_evaluation_hours != {EXTENSION_START + timedelta(hours=index) for index in range(48)}:
            raise ValueError("New48 evaluation candles lack complete archive/REST evidence")
        market_rows[symbol] = values
    return market_rows, {"passed": True, "markets": 2, "hours_each": 4848,
        "warmup_days": 200, "evaluation_hours_each": 48, "official_archives_rechecked": archive_count,
        "rest_repairs_semantically_rechecked": rest_count, "interpolated": False,
        "retained_source_mirrors_verified": retained_sources,
        "rest_original_body_bytes_preserved": False if rest_count else None,
        "rest_body_limitation": "Cached JSON preserves decoded values and original claimed response SHA, not original HTTP body bytes" if rest_count else None}


def verify_hourly_ledger_marks(hourly, fills, market):
    """Reconstruct cash, ETH and each hour-close NAV from the actual market."""
    money, owned, cursor = CAPITAL, 0., 0
    for row in hourly:
        opened = utc(row["timestamp"])
        closed = opened + timedelta(hours=1)
        while cursor < len(fills) and utc(fills[cursor]["timestamp"]) < closed:
            fill = fills[cursor]
            execution = utc(fill["timestamp"])
            assert_close(fill["reference_price"], market[execution]["open"], "actual execution hour open", money=True)
            if fill["side"] == "BUY":
                money -= number(fill["notional"]) + number(fill["fee"])
                owned += number(fill["qty"])
            else:
                money += number(fill["notional"]) - number(fill["fee"])
                owned -= number(fill["qty"])
            cursor += 1
        inventory_value = owned * market[opened]["close"]
        assert_close(row["cash"], money, "hour-close cash from actual fills", money=True)
        assert_close(row["base_value"], inventory_value, "hour-close ETH at actual market close", money=True)
        assert_close(row["equity"], money + inventory_value, "hour-close actual-price NAV", money=True)
    if cursor != len(fills):
        raise ValueError("Fills remained outside the actual hourly mark path")


def _identity(row, cost_key="cost"):
    return row["group"], int(row["seed"]), row[cost_key]


def _complete_population(rows, cost_key="cost"):
    identities = [_identity(row, cost_key) for row in rows]
    expected = {(group, seed, cost) for group in GROUPS for seed in SEEDS for cost in COSTS}
    if len(identities) != 300 or len(set(identities)) != 300 or set(identities) != expected:
        raise ValueError("Exactly5groups x30seeds x2costs required; no selected subset")


def audit_historical(root, protocol):
    folder = Path(root) / "historical"
    produced = read_json(folder / "account_metrics.json")
    group_rows = read_json(folder / "group_statistics.json")
    period_rows = read_json(folder / "period_returns.json")
    period_groups = read_json(folder / "period_group_statistics.json")
    manifest = read_json(folder / "source_manifest.json")
    receipt = read_json(folder / "analysis_receipt.json")
    if receipt["passed"] is not True or receipt["fresh_forward_test"] is not False:
        raise ValueError("Historical producer claims wrong study scope or failed")
    if manifest["research_protocol_sha256"] != digest_file(Path(root) / "protocol.json"):
        raise ValueError("Historical output not bound to this study")
    _complete_population(produced)
    source_root = Path(manifest["source_root"])
    source_summary = [row for row in read_json(source_root / "summary.json")
                      if row.get("window_id", row.get("split")) == "evaluation"]
    _complete_population(source_summary, "scenario")
    originals = {_identity(row, "scenario"): row for row in source_summary}
    expected_protocol_sources = protocol["source_receipts"]
    for name, expected_digest in expected_protocol_sources.items():
        if digest_file(inside(source_root, name)) != expected_digest:
            raise ValueError("Original frozen-study root receipt changed: " + name)
    reconstructed = []
    expected_periods = {}
    for row in produced:
        source = originals[_identity(row)]
        if row["run_id"] != source["run_id"] or row["model_sha256"] != source["model_sha256"]:
            raise ValueError("Historical model or run identity changed")
        account = inside(source_root, "accounts/" + source["run_id"] + "/summary.json").parent
        hourly = read_csv(account / "equity_1h.csv.gz")
        boundaries = read_csv(account / "boundary_equity.csv")
        values, periods = reconstruct_path(hourly, boundaries, read_csv(account / "fills.csv"),
            read_csv(account / "weights.csv"), start=HISTORICAL_START, finish=HISTORICAL_END, cost=row["cost"])
        assert_fields(row, {key: value for key, value in values.items() if key != "slippage_cost"}, source["run_id"] + ".")
        for field, actual in (("net_return", values["net_return"]),
                              ("max_drawdown", -values["hourly_mdd"]),
                              ("average_exposure", values["average_exposure"]),
                              ("fees", values["fees_usdt"]), ("slippage_cost", values["slippage_cost"]),
                              ("final_equity", values["final_equity_usdt"]), ("fills", values["fills"])):
            assert_close(source[field], actual, "original annual " + field,
                         money=field in ("fees", "slippage_cost", "final_equity"))
        if row["source_summary_reconciled"] is not True or row["ledger_reconciled"] is not True:
            raise ValueError("Producer omitted account reconciliation")
        reconstructed.append({**values, "group": row["group"], "seed": row["seed"], "cost": row["cost"]})
        for period in periods:
            expected_periods[(row["run_id"], period["period_type"], period["period"])] = period
    metrics = ("net_return", "hourly_mdd", "longest_underwater_hours", "longest_negative_daily_streak",
               "worst_rolling30_return", "average_exposure", "idle_hour_fraction", "idle_full_days",
               "active_fill_days", "rebalanced_days", "fills", "fees_usdt", "turnover")
    if len(group_rows) != 10 or len({(row["group"], row["cost"]) for row in group_rows}) != 10:
        raise ValueError("Ten complete historical group/cost summaries required")
    for row in group_rows:
        members = [case for case in reconstructed if (case["group"], case["cost"]) == (row["group"], row["cost"])]
        returns = sorted(case["net_return"] for case in members)
        if len(members) != 30:
            raise ValueError("Historical aggregate lost seeds")
        expected = {"seeds": 30, "return_seed_lower_tail_mean_3of30": math.fsum(returns[:3]) / 3,
                    "drawdown_seed_upper_tail_mean_3of30": math.fsum(sorted((case["hourly_mdd"] for case in members), reverse=True)[:3]) / 3,
                    "positive_seeds": sum(value > FLAT_EPSILON for value in returns),
                    "negative_seeds": sum(value < -FLAT_EPSILON for value in returns),
                    "flat_seeds": sum(abs(value) <= FLAT_EPSILON for value in returns),
                    "zero_fill_seeds": sum(case["fills"] == 0 for case in members),
                    "end_underwater_seeds": sum(case["end_underwater"] for case in members),
                    "metrics": {metric: independent_distribution(case[metric] for case in members) for metric in metrics}}
        assert_fields(row, expected, row["group"] + "/" + row["cost"] + ".")
    if len(period_rows) != len(expected_periods) or len(expected_periods) != 5400:
        raise ValueError("Continuous-account calendar slices incomplete")
    seen = set()
    for row in period_rows:
        key = row["run_id"], row["period_type"], row["period"]
        if key not in expected_periods or key in seen:
            raise ValueError("Duplicate or foreign calendar slice")
        seen.add(key)
        assert_fields(row, expected_periods[key], "period." + str(key) + ".")
    expected_period_groups = defaultdict(list)
    for row in period_rows:
        expected_period_groups[(row["group"], row["cost"], row["period_type"], row["period"])].append(row)
    if len(period_groups) != len(expected_period_groups) or len(period_groups) != 180:
        raise ValueError("Calendar group summaries incomplete")
    for row in period_groups:
        key = row["group"], row["cost"], row["period_type"], row["period"]
        members = expected_period_groups.pop(key)
        if len(members) != 30 or {item["seed"] for item in members} != set(SEEDS):
            raise ValueError("Calendar summary seed population changed")
        assert_fields(row, {"seeds": 30,
            "positive_seeds": sum(item["net_return"] > FLAT_EPSILON for item in members),
            "returns": independent_distribution(item["net_return"] for item in members)}, "calendar group.")
    source_files = verify_manifest(source_root, manifest["files"])
    for relative, declared in receipt["outputs"].items():
        path = inside(folder, relative)
        if digest_file(path) != declared["sha256"] or path.stat().st_size != declared["bytes"]:
            raise ValueError("Historical output changed after producer receipt")
    return {"passed": True, "accounts_independently_rebuilt": 300, "models": 150,
            "group_statistics_rebuilt": 10, "calendar_account_slices_rebuilt": 5400,
            "calendar_group_slices_rebuilt": 180, "bound_original_files_verified": source_files,
            "annual_roi_mdd_and_ledgers_reconciled": True, "historical_paths_already_observed": True,
            "no_new_inference_or_training": True}


def audit_extension(root, protocol):
    folder = Path(root) / "forward_replay"
    specification = read_json(folder / "protocol.json")
    protocol_receipt = read_json(folder / "protocol_receipt.json")
    if digest_file(folder / "protocol.json") != protocol_receipt["sha256"]:
        raise ValueError("Post-freeze replay protocol hash changed")
    if specification["parent_protocol"]["sha256"] != digest_file(Path(root) / "protocol.json"):
        raise ValueError("Replay is not bound to this research protocol")
    if (specification["groups"] != list(GROUPS) or specification["seeds"] != list(SEEDS)
            or specification["capital"] != CAPITAL or specification["symbol"] != "ETHUSDT"
            or specification["training_performed"] is not False
            or specification["protective_stop"] is not False
            or specification["annualized_metrics_allowed"] is not False
            or specification["untouched_forward_test"] is not False
            or specification["repeats"] != 2 or specification["expected_accounts"] != 300
            or specification["private_requests"] != 0 or specification["real_orders"] != 0):
        raise ValueError("Frozen replay scope changed")
    if [utc(value) for value in specification["window"]] != [EXTENSION_START, EXTENSION_END]:
        raise ValueError("Replay subprotocol silently changed dates")
    source_root = Path(protocol["source_study"])
    originals = {(row["group"], int(row["seed"])): row for row in read_json(source_root / "summary.json")
                 if row.get("window_id", row.get("split")) == "evaluation"}
    model_lookup = {}
    for model in specification["models"]:
        identity = model["group"], int(model["seed"])
        if identity in model_lookup or identity not in originals:
            raise ValueError("Model population is duplicated or not in the old source study")
        directory = source_root / "models" / identity[0] / ("seed" + str(identity[1]))
        if (digest_file(inside(directory, model["model_file"])) != model["model_sha256"]
                or model["model_sha256"] != originals[identity]["model_sha256"]
                or digest_file(directory / "comparison_manifest.json") != model["comparison_manifest_sha256"]):
            raise ValueError("Replayed model differs from the original frozen weights")
        model_lookup[identity] = model
    if set(model_lookup) != {(group, seed) for group in GROUPS for seed in SEEDS}:
        raise ValueError("Exactly all150 original models are required")
    for name, expected in specification["sources_sha256"].items():
        path = inside(folder / "frozen_source", name)
        if digest_file(path) != expected:
            raise ValueError("Frozen execution source changed: " + name)
    markets, data_audit = verify_extension_data(root, specification)
    rows = read_json(folder / "summary.json")
    _complete_population(rows, "scenario")
    completed = read_json(folder / "execution_complete.json")
    if (completed["passed"] is not True or completed["models"] != 150 or completed["accounts"] != 300
            or completed["repeated_accounts"] != 300
            or completed["summary_sha256"] != digest_file(folder / "summary.json")
            or completed["protocol_sha256"] != digest_file(folder / "protocol.json")
            or completed["private_requests"] != 0 or completed["real_orders"] != 0):
        raise ValueError("Replay completion receipt is incomplete or changed")
    continuation_audit = verify_continuation(root, specification)
    records = []
    for row in rows:
        group, seed, cost = _identity(row, "scenario")
        case_id = f"{group}__seed{seed}__post_freeze__{cost}"
        if row["run_id"] != case_id:
            raise ValueError("Short replay account identity changed")
        if utc(row["start"]) != EXTENSION_START or utc(row["end_exclusive"]) != EXTENSION_END:
            raise ValueError("Short replay period differs from frozen two-day window")
        if row["annualized"] is not False or row["untouched_forward_test"] is not False:
            raise ValueError("Short retrospective replay cannot claim annualization or blind forward evidence")
        for field in ("cagr", "sharpe_daily", "calmar"):
            if row.get(field) is not None:
                raise ValueError("Unsupported short-period annualized metric: " + field)
        account = inside(folder, "accounts/" + case_id + "/summary.json").parent
        source_summary = read_json(account / "summary.json")
        if source_summary != row:
            raise ValueError("Aggregate and per-account short summary differ")
        model = model_lookup[group, seed]
        if (row["model_sha256"] != model["model_sha256"]
                or row["comparison_manifest_sha256"] != model["comparison_manifest_sha256"]):
            raise ValueError("Short account loaded a different model")
        hourly = read_csv(account / "equity_1h.csv.gz")
        fills = read_csv(account / "fills.csv")
        weights = read_csv(account / "weights.csv")
        boundary = read_csv(account / "boundary_equity.csv")
        values, _ = reconstruct_path(hourly, boundary, fills, weights,
            start=EXTENSION_START, finish=EXTENSION_END, cost=cost)
        verify_hourly_ledger_marks(hourly, fills, markets["ETHUSDT"])
        metadata = read_json(account / "metadata.json")
        for field, actual in (("net_return", values["net_return"]), ("max_drawdown", -values["hourly_mdd"]),
                              ("fills", values["fills"]), ("fees", values["fees_usdt"]),
                              ("average_exposure", values["average_exposure"]),
                              ("final_equity", values["final_equity_usdt"])):
            assert_close(row[field], actual, "short replay " + field,
                         money=field in ("fees", "slippage_cost", "final_equity"))
        assert_close(metadata["slippage_cost"], values["slippage_cost"], "short replay actual slippage", money=True)
        assert_close(row["final_cash"], values["final_cash_usdt"], "short replay final cash", money=True)
        liquidation = values["final_cash_usdt"] + number(hourly[-1]["base_value"]) * (1 - COSTS[cost][1]) * (1 - COSTS[cost][0])
        assert_close(row["net_liquidation_equity"], liquidation, "separate terminal liquidation value", money=True)
        assert_close(row["initial_capital"], CAPITAL, "independent starting cash", money=True)
        if row.get("protective_stop") is not False or row.get("training_performed") is not False:
            raise ValueError("Short replay enabled unrequested protection")
        repeated = read_json(account / "repeat_audit.json")
        fingerprints = read_json(account / "fingerprints.json")
        if (repeated["passed"] is not True or repeated["actions_equal"] is not True
                or repeated["passes"] != 2 or repeated["fingerprints"] != fingerprints):
            raise ValueError("Missing or inconsistent duplicate replay evidence")
        for field, name in (("equity", "equity_1h.csv.gz"), ("fills", "fills.csv"),
                            ("weights", "weights.csv"), ("boundary_equity", "boundary_equity.csv")):
            payload = (account / name).read_bytes()
            if name.endswith(".gz"):
                payload = gzip.decompress(payload)
            if hashlib.sha256(payload).hexdigest() != fingerprints[field]:
                raise ValueError("Saved financial path differs from repeated replay fingerprint")
        actions = read_json(account / "actions.json")
        if len(actions) != 2:
            raise ValueError("Two-day replay must contain exactly two causal daily decisions")
        for index, action in enumerate(actions):
            if utc(action["date"]) != EXTENSION_START + timedelta(days=index):
                raise ValueError("Decision shifted outside fixed daily boundaries")
            if len(action["observation"]) != 13 or len(action["action"]) != 1:
                raise ValueError("Frozen observation or action shape changed")
            if not all(math.isfinite(float(value)) for value in action["observation"] + action["action"]):
                raise ValueError("Nonfinite policy input or action")
            target = .95 * max(-1., min(1., number(action["action"][0])), 0.)
            if len(action["target_weights"]) != 2:
                raise ValueError("Single-pair targets must include both owned coin and own cash")
            assert_close(action["target_weights"][0], target, "unchanged action-to-target map")
            assert_close(action["target_weights"][1], 1 - target, "cash target")
            assert_close(weights[index]["target_weight"], target, "recorded daily target")
            prior = hourly[index * 24 - 1] if index else {"base_value": 0., "cash": CAPITAL, "equity": CAPITAL}
            nav = number(prior["equity"])
            prior_peak = max([CAPITAL] + [number(point["equity"]) for point in hourly[:index * 24]])
            expected_account_features = [number(prior["base_value"]) / nav, number(prior["cash"]) / nav,
                                         max(0., 1 - nav / prior_peak)]
            for actual, expected in zip(action["observation"][-3:], expected_account_features):
                single_precision = struct.unpack("<f", struct.pack("<f", expected))[0]
                assert_close(actual, single_precision, "own-account state in causal policy input")
        records.append({"group": group, "seed": seed, "cost": cost, **values})
    for (group, seed), model in model_lookup.items():
        execution = read_json(folder / "model_execution" / f"{group}__seed{seed}.json")
        if (execution["passed"] is not True or execution["counters_before"] != execution["counters_after"]
                or execution["model"]["model_sha256"] != model["model_sha256"]
                or execution["private_requests"] != 0 or execution["real_orders"] != 0
                or execution["new_training"] != 0 or execution["threads"] != 1
                or len(execution["affinity"]) != 77 or len(execution["observations"]) != 4):
            raise ValueError("Original model training state, resource, or replay execution evidence differs")
    parity_records = [read_json(folder / f"gpu_parity_{device}.json") for device in (0, 1)]
    parity_ids = set()
    for device, parity in enumerate(parity_records):
        if (parity["passed"] is not True or parity["requested_physical_gpu"] != device
                or parity["models"] != 75 or parity["training_performed"] is not False
                or "V100" not in parity["actual_gpu_name"]):
            raise ValueError("Both actualV100s must independently check75 models")
        for check in parity["checks"]:
            identity = check["group"], int(check["seed"])
            if identity in parity_ids or check["model_sha256"] != model_lookup[identity]["model_sha256"]:
                raise ValueError("Cross-device parity model set is duplicated or changed")
            if (check["passed"] is not True or check["observations"] != 4
                    or number(check["math_error"]) > 2e-12 or number(check["target_error"]) > 1.9e-6):
                raise ValueError("Cross-device actions failed the original declared tolerances")
            parity_ids.add(identity)
    if set(model_lookup) != parity_ids or len({row["actual_gpu_uuid"] for row in parity_records}) != 2:
        raise ValueError("The same device cannot stand in for bothV100s")
    return {"passed": True, "accounts_independently_rebuilt": 300, "models": 150,
            "actual_complete_days_per_account": 2, "actual_hours_per_account": 48,
            "daily_decisions_verified": 600, "annualized": False,
            "retrospective_after_model_freeze": True, "this_protocol_prospective_test": False,
            "unchanged_model_hashes": 150, "actual_two_device_parity_models": len(parity_ids),
            "duplicate_replay_fingerprint_sets": 300, "actual_market_data_audit": data_audit,
            "scheduler_continuation": continuation_audit,
            "account_statistics": records}


def verify_continuation(root, specification):
    """Keep the initial scheduler failure and exact reused bytes visible."""
    folder = Path(root) / "forward_replay"
    plan = read_json(folder / "continuation_plan.json")
    plan_receipt = read_json(folder / "continuation_plan_receipt.json")
    completed = read_json(folder / "continuation.json")
    first = read_json(folder / "first_attempt_status.json")
    status = read_json(folder / "continuation_status.json")
    if (digest_file(folder / "continuation_plan.json") != plan_receipt["sha256"]
            or plan_receipt["sha256"] != completed["continuation_plan_sha256"]
            or digest_file(Path(root) / "forward_continuation.py") != plan["scheduler_source_sha256"]
            or plan["scheduler_source_sha256"] != completed["scheduler_source_sha256"]
            or plan["scheduler_source_sha256"] != plan_receipt["source_sha256"]
            or digest_file(folder / "first_attempt_status.json") != plan["first_attempt_status_sha256"]
            or digest_file(folder / "first_attempt_failure.log") != plan["first_attempt_failure_log_sha256"]
            or plan["original_protocol_sha256"] != digest_file(folder / "protocol.json")):
        raise ValueError("Continuation source or preserved failure evidence changed")
    if first["completed_cases"] != 154 or len(first["failures"]) != 73:
        raise ValueError("First-attempt77-completed/73-unstarted model boundary changed")
    if any("set_num_interop_threads" not in failure["error"] for failure in first["failures"]):
        raise ValueError("An economic failure cannot be reclassified as thread initialization")
    missing = {(row["group"], int(row["seed"])) for row in plan["missing_models"]}
    failed = {(row["model"]["group"], int(row["model"]["seed"])) for row in first["failures"]}
    reused = set(plan["reused_models"])
    complete_names = {f"{row['group']}__seed{row['seed']}" for row in specification["models"]}
    if (len(missing) != 73 or missing != failed or len(reused) != 77
            or reused & {f"{group}__seed{seed}" for group, seed in missing}
            or reused | {f"{group}__seed{seed}" for group, seed in missing} != complete_names):
        raise ValueError("Continuation changed the model population")
    for relative, expected in plan["reused_files_sha256"].items():
        if digest_file(inside(folder, relative)) != expected:
            raise ValueError("A previously completed financial file changed during continuation")
    if (completed["passed"] is not True or completed["reused_files_unchanged"] is not True
            or completed["reused_files_verified_unchanged"] != len(plan["reused_files_sha256"])
            or completed["reused_accounts"] != 154 or completed["new_accounts"] != 146
            or completed["financial_runner_changed"] is not False or completed["training_performed"] is not False
            or completed["max_tasks_per_child"] != 1 or len(completed["actual_affinity"]) != 77
            or status["failures"] or status["new_accounts_completed"] != 146):
        raise ValueError("Incomplete or nonpreserving fresh-worker continuation")
    delivery = read_json(Path(root) / "forward_delivery_manifest.json")
    if delivery["file_count"] != len(delivery["files"]):
        raise ValueError("Delivery manifest count differs")
    for relative, expected in delivery["files"].items():
        if digest_file(inside(root, relative)) != expected:
            raise ValueError("Transferred frozen evidence changed: " + relative)
    return {"passed": True, "initialization_failed_models_first_attempt": 73,
            "first_attempt_completed_accounts": 154, "fresh_worker_continuation_accounts": 146,
            "prior_files_independently_verified_unchanged": len(plan["reused_files_sha256"]),
            "delivery_files_sha_verified": delivery["file_count"],
            "financial_code_changed": False, "all_models_completed_in_first_attempt": False}


def _public_decimal(value, *, quantity=False):
    result = Decimal(str(value))
    if not result.is_finite() or (result < 0 if quantity else result <= 0):
        raise ValueError("Invalid public decimal price or quantity")
    return result


def replay_public_depth(snapshot, events):
    """Independent dictionary reconstruction, without importing pilot code."""
    last = int(snapshot["lastUpdateId"])
    sides = [{_public_decimal(price): _public_decimal(quantity, quantity=True) for price, quantity in snapshot[key]}
             for key in ("bids", "asks")]
    sides = [{price: size for price, size in side.items() if size > 0} for side in sides]
    applied, stale = 0, 0
    for event in events:
        lower, upper = int(event["U"]), int(event["u"])
        if lower > upper:
            raise ValueError("Depth update range is inverted")
        if upper <= last:
            stale += 1
            continue
        if not lower <= last + 1 <= upper:
            raise ValueError("Missing depth event; no consistent public book")
        for side, key in zip(sides, ("b", "a")):
            for raw_price, raw_size in event[key]:
                price, size = _public_decimal(raw_price), _public_decimal(raw_size, quantity=True)
                if size == 0:
                    side.pop(price, None)
                else:
                    side[price] = size
        if not sides[0] or not sides[1] or max(sides[0]) >= min(sides[1]):
            raise ValueError("Reconstructed public book is crossed or empty")
        last, applied = upper, applied + 1
    return {"applied": applied, "stale": stale, "last_update_id": last,
            "final_best_bid": str(max(sides[0])), "final_best_ask": str(min(sides[1]))}


def audit_maker_pilot(root, protocol):
    folder = Path(root) / "maker_pilot"
    receipt = read_json(folder / "receipt.json")
    if (receipt["protocol_sha256"] != digest_file(Path(root) / "protocol.json")
            or receipt["source_sha256"] != digest_file(folder / "observer_source.py")
            or receipt["events_sha256"] != digest_file(folder / receipt["events_path"])
            or receipt["frozen_models_sha256"] != digest_file(folder / "frozen_models.json")):
        raise ValueError("Public pilot protocol, observer, event, or model-list bytes changed")
    source = (folder / "observer_source.py").read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    allowed_imports = {"__future__", "argparse", "collections", "datetime", "decimal", "gzip", "hashlib",
                       "json", "pathlib", "time", "urllib", "websocket"}
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(item.name.split(".")[0] for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec", "__import__"}:
            raise ValueError("Observer must not dynamically acquire unreviewed capabilities")
    if imports - allowed_imports:
        raise ValueError("Observer imports an unreviewed private or order capability")
    client = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PublicClient")
    allowlist = next(ast.literal_eval(node.value) for node in client.body
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "ALLOWED" for target in node.targets))
    if allowlist != {"time", "exchangeInfo", "depth"}:
        raise ValueError("Public endpoint allowlist expanded")
    addresses = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
                 and isinstance(node.value, str) and node.value.startswith(("https://", "wss://"))}
    if addresses != {"https://data-api.binance.vision/api/v3/",
                     "wss://data-stream.binance.vision/stream?streams=ethfdusd@depth@100ms/ethfdusd@aggTrade"}:
        raise ValueError("Observer contains an additional unreviewed network destination")
    requests = []
    for proof in receipt["requests"]:
        path = inside(folder, proof["path"])
        if digest_file(path) != proof["sha256"]:
            raise ValueError("Public request evidence changed")
        request = read_json(path)
        if (request["endpoint"] not in allowlist or request["endpoint"] != proof["endpoint"]
                or request["method"] != "GET" or request["api_key_used"] is not False
                or request["http_status"] != 200 or request["receive_before_ns"] > request["receive_after_ns"]):
            raise ValueError("Public request is not a valid unauthenticated GET")
        expected_args = {} if request["endpoint"] == "time" else (
            {"symbol": "ETHFDUSD"} if request["endpoint"] == "exchangeInfo" else {"symbol": "ETHFDUSD", "limit": 1000})
        if request["arguments"] != expected_args:
            raise ValueError("Public pilot requested foreign market or additional parameters")
        requests.append(request)
    if [item["endpoint"] for item in requests] != ["time", "exchangeInfo", "depth"]:
        raise ValueError("The completed gap-free pilot must have exactly its three public requests")
    venue = datetime.fromtimestamp(int(requests[0]["data"]["serverTime"]) / 1000, timezone.utc)
    earliest = (venue + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    if utc(receipt["first_possible_daily_decision_utc"]) != earliest:
        raise ValueError("Observer invented or backfilled a daily decision time")
    market = requests[1]["data"]["symbols"]
    if (len(market) != 1 or market[0]["symbol"] != "ETHFDUSD" or market[0]["status"] != "TRADING"
            or "LIMIT_MAKER" not in market[0]["orderTypes"]):
        raise ValueError("Public market eligibility differs from the pilot receipt")
    preflight = read_json(folder / "market_preflight.json")
    if preflight["public_rules"] != market[0] or preflight["actual_account_commission_verified"] is not False:
        raise ValueError("Public rules cannot certify account-specific zero commission")
    models = read_json(folder / "frozen_models.json")
    if len(models) != 30 or {item["seed"] for item in models} != set(SEEDS):
        raise ValueError("Pilot must preserve the full predeclared30-seed identity cohort")
    for model in models:
        directory = Path(protocol["source_study"]) / "models/sac" / ("seed" + str(model["seed"]))
        manifest = read_json(directory / "manifest.json")
        if (digest_file(directory / manifest["model_file"]) != model["sha256"]
                or model["sha256"] != manifest["model_sha256"]
                or digest_file(directory / "manifest.json") != model["manifest_sha256"]
                or manifest["trained_symbol"] != "ETHUSDT"):
            raise ValueError("Pilot model identities changed")
    events = [json.loads(line) for line in gzip.decompress((folder / receipt["events_path"]).read_bytes()).decode().splitlines()]
    if not events:
        raise ValueError("No actual public events were recorded")
    depth, trades = [], []
    previous_received, previous_trade = None, None
    for event in events:
        received, published = int(event["received_at_ns"]), int(event["exchange_event_ms"])
        data = event["data"]
        if (data["s"] != "ETHFDUSD" or int(data["E"]) != published
                or previous_received is not None and received < previous_received):
            raise ValueError("Wrong symbol, fabricated exchange time, or nonmonotone reception")
        previous_received = received
        if data["e"] == "depthUpdate":
            if event["stream"] != "ethfdusd@depth@100ms":
                raise ValueError("Depth event belongs to an unreviewed stream")
            depth.append(data)
        elif data["e"] == "aggTrade":
            if event["stream"] != "ethfdusd@aggTrade" or type(data["m"]) is not bool:
                raise ValueError("Trade aggressor side or stream identity is unknown")
            _public_decimal(data["p"])
            if _public_decimal(data["q"], quantity=True) <= 0:
                raise ValueError("A real public trade must have positive quantity")
            if int(data["T"]) > int(data["E"]) or int(data["f"]) > int(data["l"]):
                raise ValueError("Trade time or underlying trade-ID range is invalid")
            identifier = int(data["a"])
            if previous_trade is not None and identifier != previous_trade + 1:
                raise ValueError("Actual public trade-ID sequence contains a gap")
            previous_trade = identifier
            trades.append(data)
        else:
            raise ValueError("An unreviewed public event type was recorded")
    book = replay_public_depth(requests[2]["data"], depth)
    assert_fields(receipt["counts"], {"events": len(events), "depthUpdate": len(depth),
                  "aggTrade": len(trades), "synchronized_depth_updates": book["applied"]}, "pilot counts.")
    for field, expected in (("first_exchange_event_ms", events[0]["exchange_event_ms"]),
                            ("last_exchange_event_ms", events[-1]["exchange_event_ms"]),
                            ("first_received_ns", events[0]["received_at_ns"]),
                            ("last_received_ns", events[-1]["received_at_ns"])):
        if receipt[field] != expected:
            raise ValueError("Pilot boundary timestamp is not from the actual event file")
    if receipt["passed"] is not True or receipt["failures"] or not trades or not book["applied"]:
        raise ValueError("Recorded pilot did not achieve its claimed transport preflight")
    for field in ("mature_daily_decisions", "eligible_intents", "simulated_orders", "simulated_fills",
                  "private_requests", "real_orders"):
        if receipt[field] != 0:
            raise ValueError("Transport observer has no authority to create economic evidence")
    for field in ("intent_completion_rate", "quantity_completion_rate", "net_return", "max_drawdown"):
        if receipt[field] is not None:
            raise ValueError("Zero-decision pilot must not fabricate a fill rate or return")
    for field in ("queue_identified", "account_commission_verified", "future_continuous_runner_started",
                  "training_performed", "deployment_performed"):
        if receipt[field] is not False:
            raise ValueError("Pilot overstated its execution or account evidence")
    wall_duration = (utc(receipt["finished_at_utc"]) - utc(receipt["started_at_utc"])).total_seconds()
    if abs(wall_duration - number(receipt["elapsed_seconds"])) > .01 or not 120 <= wall_duration <= 130:
        raise ValueError("Unexpected elapsed duration for the bounded120-second observer")
    return {"passed": True, "pilot_receipt_sha256": digest_file(folder / "receipt.json"),
        "observer_source_sha256": receipt["source_sha256"], "event_file_sha256": receipt["events_sha256"],
        "public_events_replayed": len(events), "depth_events": len(depth), "trade_events": len(trades),
        "synchronized_depth_updates": book["applied"], "stale_pre_snapshot_updates": book["stale"],
        "final_public_book": book, "actual_elapsed_seconds": wall_duration,
        "actual_event_reception_span_seconds": (events[-1]["received_at_ns"] - events[0]["received_at_ns"]) / 1e9,
        "frozen_model_identities_verified": 30, "model_prediction_performed_in_pilot": False,
        "reviewed_get_endpoints": sorted(allowlist), "private_or_order_client_present": False,
        "mature_daily_decisions": 0, "future_continuous_runner_started": False,
        "financial_performance_available": False, "queue_identified": False,
        "account_commission_verified": False, "earliest_possible_daily_decision_utc": earliest.isoformat(),
        "source_start_hash_recorded": False,
        "source_provenance_limit": "Preserved observer matches end receipt SHA; no process-start SHA field was recorded. Raw payload and bookkeeping outcomes were independently reconstructed."}


def audit(root, expected_protocol_sha256, stage="all"):
    root = Path(root).resolve()
    protocol = verify_protocol(root, expected_protocol_sha256)
    auditor_sha256 = digest_file(__file__)
    archived_source = root / "audit_sources" / auditor_sha256 / Path(__file__).name
    archived_source.parent.mkdir(parents=True, exist_ok=True)
    if not archived_source.exists():
        with archived_source.open("xb") as stream:
            stream.write(Path(__file__).read_bytes())
    if digest_file(archived_source) != auditor_sha256:
        raise ValueError("Archived auditor revision differs from its address")
    receipt = {"schema": "eth-rl-stability-independent-audit-v1", "passed": True,
               "computed_at_utc": datetime.now(timezone.utc).isoformat(),
               "protocol_sha256": expected_protocol_sha256, "auditor_sha256": auditor_sha256,
               "archived_auditor_source": str(archived_source),
               "stage": stage, "method": "Python standard library; rebuilt original CSV paths, no producer or learner imports",
               "tolerances": {"relative": RELATIVE_TOLERANCE, "ratios_absolute": RATIO_ABS_TOLERANCE,
                              "money_absolute_usdt": MONEY_ABS_TOLERANCE,
                              "quantity_absolute_eth": QUANTITY_ABS_TOLERANCE,
                              "flat_and_recovery_relative": FLAT_EPSILON},
               "training_performed": False, "private_requests": 0, "real_orders": 0,
               "claims": {"seed_rates_are_future_probabilities": False,
                          "old_year_is_unseen_holdout": False,
                          "short_replay_proves_stable_profit": False}}
    if stage in ("historical", "all"):
        receipt["historical"] = audit_historical(root, protocol)
    if stage in ("extension", "all"):
        receipt["extension"] = audit_extension(root, protocol)
    if stage in ("maker", "all"):
        receipt["maker_pilot"] = audit_maker_pilot(root, protocol)
    if digest_file(root / "protocol.json") != expected_protocol_sha256:
        raise ValueError("Protocol changed during independent audit")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--stage", choices=("historical", "extension", "maker", "all"), default="all")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    receipt = audit(args.root, args.protocol_sha256, args.stage)
    output = args.output or args.root / ("independent_" + args.stage + "_audit.json")
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": True, "output": str(output), "sha256": digest_file(output),
                      "stage": args.stage}, ensure_ascii=False))


if __name__ == "__main__":
    main()
