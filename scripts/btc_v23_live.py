"""Produce a verified BTC v23 signal, using public closed BTC-FDUSD candles only."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time

import numpy as np
import pandas as pd
import requests
import xgboost as xgb

from btc_v23_buy_guard import DELAY, HOUR, SCHEMA, WEEKLY_SIGNALS_SCHEMA, eligible_hour
from btc_v23_policy import (
    STABLE_OR_REBOUND, bounded_state, focused_price_conditions, grid_admission_evidence, grid_entry_allowed,
    price_confirmed_recovery,
)
from train_v23_btc_only import btc_features, load_hourly
from train_v23_btc_persistence import features as persistence_features
from v23_btc_only_gate import price_conditions, score_to_state


PUBLIC_URLS = ("https://data-api.binance.vision/api/v3/klines", "https://api.binance.com/api/v3/klines")
LOGGER = logging.getLogger(__name__)
ANCHOR_SCHEMA = "btc-v23-protection-anchor/1"
ANCHOR_FILES = ("BTCFDUSD_1h.csv.gz", "weak_history.csv.gz", "backstop_history.csv.gz", "weak.ubj", "backstop.ubj")


class CandleOverlapError(ValueError):
    def __init__(self, close_ts):
        super().__init__(f"BTC-FDUSD candle differs at close_ts={close_ts}")
        self.close_ts = close_ts


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def atomic_json(path, value):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            json.dump(value, file, allow_nan=False, separators=(",", ":"))
            file.write("\n")
            file.flush()
            os.chmod(temp, 0o644)
            os.fsync(file.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def decision_path(market, weak, backstop, policy):
    if not np.array_equal(weak.index, backstop.index) or not np.all(np.diff(weak.index) == HOUR):
        raise ValueError("Forecast timeline differs by model")
    broken, depth, weekly, rebound, recovery = focused_price_conditions(market)
    entry = (broken & depth.ge(policy["peak_drawdown_pct"]) & weekly.le(policy["max_weekly_return_pct"])
             & rebound.le(policy["max_rebound_pct"])).loc[weak.index]
    bad = weak.score.ge(weak.q95) & entry
    repaired = weak.score.le(weak.q70) & recovery.loc[weak.index]
    expiry_recovery = None
    if "weak_release_mode" in policy:
        if policy["weak_release_mode"] != STABLE_OR_REBOUND or policy["max_hours_since_confirmed_break"] != 120:
            raise ValueError("Unknown signed BTC v23 weak release policy")
        expiry_recovery = price_confirmed_recovery(market, weak, policy["max_rebound_pct"])
    admission = grid_entry_allowed(grid_admission_evidence(weak.score, weak.q95, market), policy["grid_profile"])
    inherited = price_conditions(market)
    inherited["weak"] &= market.close.lt(market.low.shift(1).rolling(20).min())
    parent = score_to_state(backstop.reset_index(), inherited, "q99", "quick")
    state = pd.DataFrame({"previous_pause": parent}, index=weak.index)
    for strategy in ("grid", "dca"):
        active = bounded_state(bad, repaired, policy["recovery_hours"], policy["max_hours_since_confirmed_break"],
                               eligible=admission if strategy == "grid" else None, expiry_recovery=expiry_recovery)
        state[strategy + "_persistence"] = active
        state[strategy] = parent | active
    return state


def protection_path(market, history, policy, anchor=None):
    if "weak_release_mode" in policy and anchor is None:
        raise ValueError("BTC v23 weak release policy requires its signed fixed anchor")
    if anchor is not None and (policy["max_hours_since_confirmed_break"] is None or "weak_release_mode" in policy):
        return anchor.state_for_market(market, recovery_policy=policy)
    challenger = decision_path(market, history["weak"], history["backstop"], policy)
    if anchor is None:
        return challenger
    from btc_v23_policy import anchored_protection_path

    fixed = anchor.state_for_market(market)
    return anchored_protection_path(challenger.loc[fixed.index], fixed, market.close)


def _read_manifest(path, release_sha256):
    if sha(path) != release_sha256:
        raise ValueError("v23 manifest identity mismatch")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest.get("schema") != SCHEMA or manifest.get("source_pair") != "BTC-FDUSD"
            or manifest.get("action") != "liquidate_owned"):
        raise ValueError("v23 manifest scope mismatch")
    return manifest


def _load_models(root, prefix=""):
    history, models = {}, {}
    for name in ("weak", "backstop"):
        history[name] = pd.read_csv(
            root / f"{prefix}{name}_history.csv.gz", float_precision="round_trip",
        ).set_index("signal_ts", verify_integrity=True)
        models[name] = xgb.Booster(params={"device": "cpu", "nthread": 1},
                                   model_file=root / f"{prefix}{name}.ubj")
    return history, models


def _score_model(model, matrix, times):
    if list(matrix.columns) != model.feature_names:
        raise ValueError("v23 feature order differs from the delivered weights")
    values = np.ascontiguousarray(matrix.loc[times], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Missing v23 features")
    return model.inplace_predict(values)


def _verify_latest_scores(seed, history, manifest, score):
    for name, compute in (("weak", persistence_features), ("backstop", btc_features)):
        spec = manifest["models"][name]
        expected = history[name].loc[history[name].index >= spec["start"]]
        predicted = score(name, compute(seed), expected.index)
        np.testing.assert_allclose(predicted, expected.score, rtol=0, atol=1e-6)
        for field, level in spec["thresholds"].items():
            np.testing.assert_array_equal(expected[field], level)
            # CPU prediction can vary by a few ULP, but each decision must match.
            if field == "q95":
                np.testing.assert_array_equal(predicted.astype(float) >= level, expected.score >= level)
            elif field == "q70":
                np.testing.assert_array_equal(predicted.astype(float) <= level, expected.score <= level)
            else:
                np.testing.assert_array_equal(predicted.astype(float) > level, expected.score > level)


def _project_history(market, history, manifest, score):
    end = int(market.index[-1])
    latest = int(history["weak"].index[-1])
    if not np.array_equal(history["weak"].index, history["backstop"].index) or end < latest:
        raise ValueError("BTC v23 forecast history exceeds available closed hours")
    future = np.arange(latest + HOUR, end + HOUR, HOUR)
    if not len(future):
        return history
    projected = {}
    for name, compute in (("weak", persistence_features), ("backstop", btc_features)):
        spec = manifest["models"][name]
        row = pd.DataFrame({"score": score(name, compute(market), future),
                            "fold": spec["fold"], **spec["thresholds"]}, index=pd.Index(future, name="signal_ts"))
        projected[name] = pd.concat([history[name], row], verify_integrity=True)
    return projected


class ProtectionAnchor:
    """The immutable fixed v23 predictor, optionally embedded in a weekly release."""

    def __init__(self, root, release_sha256):
        self.root = root
        source = _read_manifest(root / "manifest.json", release_sha256)
        embedded = "weekly_protection_anchor" in source
        self.prefix = "anchor_" if embedded else ""
        self.manifest_file = root / f"{self.prefix}manifest.json"
        if embedded:
            contract = source["weekly_protection_anchor"]
            if not isinstance(contract, dict) or contract.get("schema") != ANCHOR_SCHEMA:
                raise ValueError("Invalid BTC v23 protection anchor contract")
            self.release_sha256 = contract["anchor_release_sha256"]
            if source["files"].get("anchor_manifest.json") != self.release_sha256:
                raise ValueError("Weekly BTC v23 release does not pin its protection anchor")
            self.manifest = _read_manifest(self.manifest_file, self.release_sha256)
        else:
            self.release_sha256, self.manifest = release_sha256, source
        if "weekly_protection_anchor" in self.manifest:
            raise ValueError("BTC v23 anchors cannot contain another weekly anchor")
        for name in ANCHOR_FILES:
            identity = self.manifest["files"][name]
            mapped = self.prefix + name
            if (source["files"].get(mapped) != identity or sha(root / mapped) != identity):
                raise ValueError(f"BTC v23 anchor artefact identity mismatch for {mapped}")
        self.seed = load_hourly(root / f"{self.prefix}BTCFDUSD_1h.csv.gz")
        self.history, self.models = _load_models(root, self.prefix)
        _verify_latest_scores(self.seed, self.history, self.manifest, self._score)

    def copy_to(self, release):
        """Embed the original fixed files even when the reference is itself weekly."""
        shutil.copyfile(self.manifest_file, release / "anchor_manifest.json")
        for name in ANCHOR_FILES:
            shutil.copyfile(self.root / (self.prefix + name), release / ("anchor_" + name))
        return {"schema": ANCHOR_SCHEMA, "anchor_release_sha256": self.release_sha256}

    def _score(self, name, matrix, times):
        return _score_model(self.models[name], matrix, times)

    def state_for_market(self, market, *, recovery_policy=None):
        if not market.index.is_unique or not np.all(np.diff(market.index) == HOUR):
            raise ValueError("BTC v23 anchor needs a complete hourly market")
        policy = self.manifest["policy"]
        if recovery_policy is not None:
            if recovery_policy not in ({**policy, "max_hours_since_confirmed_break": None},
                                       {**policy, "weak_release_mode": STABLE_OR_REBOUND}):
                raise ValueError("BTC v23 signed anchor recovery may only disable or qualify the weak expiry")
            policy = recovery_policy
        pd.testing.assert_frame_equal(market.iloc[:len(self.seed)], self.seed, check_dtype=False, check_exact=True)
        history = _project_history(market, self.history, self.manifest, self._score)
        return decision_path(market, history["weak"], history["backstop"], policy)


class FrozenSignal:
    def __init__(self, root, release_sha256):
        self.manifest = _read_manifest(root / "manifest.json", release_sha256)
        for name, identity in self.manifest["files"].items():
            if Path(name).name != name or sha(root / name) != identity:
                raise ValueError(f"v23 artefact identity mismatch for {name}")
        self.seed = load_hourly(root / "BTCFDUSD_1h.csv.gz")
        self.market = self.seed
        self.history, self.models = _load_models(root)
        self.anchor = ProtectionAnchor(root, release_sha256) if "weekly_protection_anchor" in self.manifest else None
        verified = pd.read_csv(root / "evidence_flags.csv.gz").set_index("signal_ts", verify_integrity=True)
        self.state = self._decision_state(self.seed, self.history)
        pd.testing.assert_frame_equal(self.state, verified, check_dtype=False)
        self._verify_latest_models()
        self.frozen_history = self.history.copy()
        self.release_sha256 = release_sha256
        self.session = requests.Session()

    def _score(self, name, matrix, times):
        return _score_model(self.models[name], matrix, times)

    def _verify_latest_models(self):
        _verify_latest_scores(self.seed, self.history, self.manifest, self._score)

    def _decision_state(self, market, history):
        return protection_path(market, history, self.manifest["policy"], self.anchor)

    def _fetch(self, start, end):
        for url in PUBLIC_URLS:
            try:
                reply = self.session.get(url, params={"symbol": "BTCFDUSD", "interval": "1h",
                                                     "startTime": (start-HOUR)*1000, "endTime": end*1000-1,
                                                     "limit": (end-start)//HOUR + 1}, timeout=(4, 8))
                reply.raise_for_status()
                rows = reply.json()
                if not isinstance(rows, list):
                    raise ValueError("Unexpected candle response")
                samples = []
                for row in rows:
                    if len(row) < 7 or int(row[6]) + 1 != int(row[0]) + HOUR*1000 or int(row[0]) % (HOUR*1000):
                        raise ValueError("Invalid candle boundaries")
                    samples.append((int(row[0])//1000+HOUR, *map(float, row[1:6])))
                market = pd.DataFrame(samples, columns=["signal_ts", "open", "high", "low", "close", "volume"])
                market = market.set_index("signal_ts", verify_integrity=True)
                if (not np.array_equal(market.index, np.arange(start, end+HOUR, HOUR))
                        or not np.isfinite(market.to_numpy()).all() or market.low.le(0).any() or market.volume.lt(0).any()
                        or market.low.gt(market[["open", "close"]].min(axis=1)).any()
                        or market.high.lt(market[["open", "close"]].max(axis=1)).any()):
                    raise ValueError("Incomplete BTC market history")
                return market
            except (requests.RequestException, ValueError, TypeError, IndexError):
                continue
        raise ValueError("Completed BTC-FDUSD candles unavailable")

    def _market_through(self, market, target):
        cursor = int(market.index[-1])
        previous = market.iloc[-1].to_numpy()
        additions = []
        while cursor < target:
            stop = min(target, cursor + 999*HOUR)
            batch = self._fetch(cursor, stop)
            if not np.allclose(batch.iloc[0].to_numpy(), previous, rtol=1e-12, atol=1e-10):
                raise CandleOverlapError(cursor)
            additions.append(batch.iloc[1:])
            previous = batch.iloc[-1].to_numpy()
            cursor = stop
        if additions:
            return pd.concat([market, *additions], verify_integrity=True)
        return market

    def advance(self, target):
        """Extend closed-hour decisions, rebuilding the live tail on a corrected candle."""
        if target <= int(self.state.index[-1]):
            return
        history = self.history
        repaired_close = None
        try:
            market = self._market_through(self.market, target)
        except CandleOverlapError as error:
            if error.close_ts <= int(self.seed.index[-1]):
                raise
            # A corrected live candle invalidates derived features through the
            # target hour. Rebuild once from the signed anchor and verify every join.
            repaired_close = error.close_ts
            market = self._market_through(self.seed, target)
            history = self.frozen_history
        market = market.loc[:target]
        projected = _project_history(market, history, self.manifest, self._score)
        state = self._decision_state(market, projected)
        self.market, self.history, self.state = market, projected, state
        if repaired_close is not None:
            LOGGER.warning("BTC v23 rebuilt live candle history after a corrected close_ts=%s", repaired_close)

    def decision(self, target):
        if target not in self.state.index:
            raise ValueError("The requested v23 hour is unavailable")
        risk_off, began = {}, {}
        for name in ("grid", "dca"):
            path = self.state.loc[:target, name]
            risk_off[name] = bool(path.iat[-1])
            episode = path & ~path.shift(fill_value=False)
            began[name] = int(path.index[episode][-1]) if risk_off[name] else None
        return dict(schema=SCHEMA, release_sha256=self.release_sha256, source_pair="BTC-FDUSD",
                    healthy=True, signal_ts=target, effective_ts=target+DELAY,
                    risk_off=risk_off, episode_start=began)

    def refresh(self, now):
        """Legacy, top-level-only snapshot for the hour effective at now."""
        target = eligible_hour(now)
        self.advance(target)
        return {**self.decision(target), "generated_at": int(time.time())}


class SignalPublisher:
    """One inference worker serves independent legacy and Grid snapshots."""

    def __init__(self, model, prepare_grid, clock=time.time):
        self.model = model
        self.prepare_grid = prepare_grid
        self.clock = clock
        self.ready = {}
        self.failure = None
        self.lock = threading.Lock()
        self.updated = threading.Event()

    def _prepare(self, hour):
        with self.lock:
            if hour in self.ready:
                return True
        try:
            self.model.advance(hour)
            decision = self.model.decision(hour)
        # A failed inference must not terminate the worker or mask the other hour.
        except Exception as error:
            failure = (hour, type(error).__name__)
            with self.lock:
                previous, self.failure = self.failure, failure
            if previous != failure:
                LOGGER.warning("BTC v23 could not prepare close_ts=%s: %s", hour,
                               str(error) if isinstance(error, CandleOverlapError) else failure[1])
            return False
        with self.lock:
            self.ready[hour] = (decision, int(self.clock()))
            for expired in [ts for ts in self.ready if ts < hour - 2*HOUR]:
                del self.ready[expired]
        self.updated.set()
        return True

    def prepare(self, *, current_only=False):
        now = self.clock()
        current = eligible_hour(now)
        if self._prepare(current) and self.prepare_grid and not current_only:
            closed = int(now) // HOUR * HOUR
            if closed > current:
                self._prepare(closed)

    def snapshots(self):
        with self.lock:
            now = int(self.clock())
            current = eligible_hour(now)
            ready = self.ready.get(current)
            if ready is None:
                reason = self.failure[1] if self.failure and self.failure[0] == current else "SignalUnavailable"
                packet = dict(schema=SCHEMA, release_sha256=self.model.release_sha256, source_pair="BTC-FDUSD",
                              healthy=False, generated_at=now, reason=reason)
                return packet, packet
            packet = {**ready[0], "generated_at": now}
            pending = self.ready.get(current + HOUR)
            if self.prepare_grid and pending is not None:
                decision, prepared_at = pending
                if current + HOUR <= prepared_at <= now < current + HOUR + DELAY:
                    return packet, {**packet, "next_signal": {**decision, "prepared_at": prepared_at}}
            return packet, packet

    def work(self, stop):
        while not stop.is_set():
            self.prepare()
            now = self.clock()
            # Retry delayed market data and wake precisely at the next close or activation.
            closed = int(now) // HOUR * HOUR
            boundary = closed + DELAY if now < closed + DELAY else closed + HOUR
            stop.wait(min(15, boundary - now))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--output", type=Path, action="append", default=[])
    parser.add_argument("--grid-output", type=Path, action="append", default=[],
                        help="Grid-only path that can also carry the next closed hour before its activation")
    parser.add_argument("--combined-output", type=Path,
                        help="Publish one atomic weekly snapshot containing both strategies")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.combined_output is not None and (args.output or args.grid_output):
        parser.error("--combined-output cannot write legacy signal files")
    if {p.resolve() for p in args.output} & {p.resolve() for p in args.grid_output}:
        parser.error("--output and --grid-output must use separate paths")
    model = FrozenSignal(args.release, args.release_sha256)
    publisher = SignalPublisher(model, bool(args.grid_output) or args.combined_output is not None)
    # Try the current hour before the first heartbeat. Only the worker then touches model state.
    publisher.prepare(current_only=not args.once)
    stop = threading.Event()
    if not args.once:
        threading.Thread(target=publisher.work, args=(stop,), name="v23-inference", daemon=True).start()
    try:
        while True:
            publisher.updated.clear()
            packet, grid_packet = publisher.snapshots()
            if args.combined_output is not None:
                atomic_json(args.combined_output, {
                    "schema": WEEKLY_SIGNALS_SCHEMA, "release_sha256": model.release_sha256,
                    "grid": grid_packet, "dca": packet,
                })
            for path in args.output:
                atomic_json(path, packet)
            for path in args.grid_output:
                atomic_json(path, grid_packet)
            if args.once:
                print(json.dumps(packet))
                return 0 if packet["healthy"] else 1
            # Keep the current heartbeat fresh even if preparing the next hour stalls.
            activation = (eligible_hour(packet["generated_at"]) + HOUR) + DELAY
            publisher.updated.wait(max(0, min(15, activation - time.time())))
    finally:
        stop.set()


if __name__ == "__main__":
    raise SystemExit(main())
