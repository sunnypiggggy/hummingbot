"""Produce a verified BTC v23 signal, using public closed BTC-FDUSD candles only."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import requests
import xgboost as xgb

from btc_v23_buy_guard import DELAY, HOUR, SCHEMA, eligible_hour
from btc_v23_policy import bounded_state, focused_price_conditions, grid_admission_evidence, grid_entry_allowed
from train_v23_btc_only import btc_features, load_hourly
from train_v23_btc_persistence import features as persistence_features
from v23_btc_only_gate import price_conditions, score_to_state


PUBLIC_URLS = ("https://data-api.binance.vision/api/v3/klines", "https://api.binance.com/api/v3/klines")


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(value, file, allow_nan=False, separators=(",", ":"))
            file.write("\n")
            file.flush()
            os.fchmod(file.fileno(), 0o644)
            os.fsync(file.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def decision_path(market, weak, backstop, policy):
    if not np.array_equal(weak.index, backstop.index) or not np.all(np.diff(weak.index) == HOUR):
        raise ValueError("Forecast timeline differs by model")
    broken, depth, weekly, rebound, recovery = focused_price_conditions(market)
    entry = (broken & depth.ge(policy["peak_drawdown_pct"]) & weekly.le(policy["max_weekly_return_pct"])
             & rebound.le(policy["max_rebound_pct"])).loc[weak.index]
    bad = weak.score.ge(weak.q95) & entry
    repaired = weak.score.le(weak.q70) & recovery.loc[weak.index]
    admission = grid_entry_allowed(grid_admission_evidence(weak.score, weak.q95, market), policy["grid_profile"])
    inherited = price_conditions(market)
    inherited["weak"] &= market.close.lt(market.low.shift(1).rolling(20).min())
    parent = score_to_state(backstop.reset_index(), inherited, "q99", "quick")
    state = pd.DataFrame({"previous_pause": parent}, index=weak.index)
    for strategy in ("grid", "dca"):
        active = bounded_state(bad, repaired, policy["recovery_hours"], policy["max_hours_since_confirmed_break"],
                               eligible=admission if strategy == "grid" else None)
        state[strategy + "_persistence"] = active
        state[strategy] = parent | active
    return state


class FrozenSignal:
    def __init__(self, root, release_sha256):
        manifest = root / "manifest.json"
        if sha(manifest) != release_sha256:
            raise ValueError("v23 manifest identity mismatch")
        self.manifest = json.loads(manifest.read_text(encoding="utf-8"))
        if (self.manifest.get("schema") != SCHEMA or self.manifest.get("source_pair") != "BTC-FDUSD"
                or self.manifest.get("action") != "liquidate_owned"):
            raise ValueError("v23 manifest scope mismatch")
        for name, identity in self.manifest["files"].items():
            if Path(name).name != name or sha(root / name) != identity:
                raise ValueError(f"v23 artefact identity mismatch for {name}")
        self.seed = load_hourly(root / "BTCFDUSD_1h.csv.gz")
        self.market = self.seed
        self.history = {}
        self.models = {}
        for name in ("weak", "backstop"):
            self.history[name] = pd.read_csv(
                root / f"{name}_history.csv.gz", float_precision="round_trip",
            ).set_index("signal_ts", verify_integrity=True)
            self.models[name] = xgb.Booster(params={"device": "cpu", "nthread": 1},
                                            model_file=root / f"{name}.ubj")
        verified = pd.read_csv(root / "evidence_flags.csv.gz").set_index("signal_ts", verify_integrity=True)
        self.state = decision_path(self.seed, self.history["weak"], self.history["backstop"], self.manifest["policy"])
        pd.testing.assert_frame_equal(self.state, verified, check_dtype=False)
        self._verify_latest_models()
        self.release_sha256 = release_sha256
        self.session = requests.Session()

    def _score(self, name, matrix, times):
        if list(matrix.columns) != self.models[name].feature_names:
            raise ValueError("v23 feature order differs from the delivered weights")
        values = np.ascontiguousarray(matrix.loc[times], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Missing v23 features")
        return self.models[name].inplace_predict(values)

    def _verify_latest_models(self):
        for name, compute in (("weak", persistence_features), ("backstop", btc_features)):
            spec = self.manifest["models"][name]
            expected = self.history[name].loc[self.history[name].index >= spec["start"]]
            score = self._score(name, compute(self.seed), expected.index)
            np.testing.assert_allclose(score, expected.score, rtol=0, atol=1e-6)
            for field, level in spec["thresholds"].items():
                np.testing.assert_array_equal(expected[field], level)
                # CPU prediction can vary by a few ULP. The deployed runtime must
                # still reproduce every threshold decision in the frozen month.
                if field == "q95":
                    np.testing.assert_array_equal(score.astype(float) >= level, expected.score >= level)
                elif field == "q70":
                    np.testing.assert_array_equal(score.astype(float) <= level, expected.score <= level)
                else:
                    np.testing.assert_array_equal(score.astype(float) > level, expected.score > level)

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

    def refresh(self, now):
        target = eligible_hour(now)
        last_close = int(self.market.index[-1])
        if target > last_close:
            # Verify the join against an already observed candle and fetch only
            # closed K-lines. The full seed keeps the training feature warmup.
            additions = []
            cursor = last_close
            previous = self.market.iloc[-1].to_numpy()
            while cursor < target:
                stop = min(target, cursor + 999*HOUR)
                batch = self._fetch(cursor, stop)
                np.testing.assert_allclose(batch.iloc[0].to_numpy(), previous, rtol=1e-12, atol=1e-10)
                additions.append(batch.iloc[1:])
                previous = batch.iloc[-1].to_numpy()
                cursor = stop
            self.market = pd.concat([self.market, *additions], verify_integrity=True)
        if target > int(self.state.index[-1]):
            future = np.arange(int(self.history["weak"].index[-1])+HOUR, target+HOUR, HOUR)
            projected = {}
            for name, compute in (("weak", persistence_features), ("backstop", btc_features)):
                spec = self.manifest["models"][name]
                row = pd.DataFrame({"score": self._score(name, compute(self.market), future),
                                    "fold": spec["fold"], **spec["thresholds"]}, index=pd.Index(future, name="signal_ts"))
                projected[name] = pd.concat([self.history[name], row], verify_integrity=True)
            self.state = decision_path(self.market, projected["weak"], projected["backstop"], self.manifest["policy"])
        if int(self.state.index[-1]) != target:
            raise ValueError("The v23 signal is not at the eligible hour")
        risk_off, began = {}, {}
        for name in ("grid", "dca"):
            path = self.state[name]
            risk_off[name] = bool(path.iat[-1])
            episode = path & ~path.shift(fill_value=False)
            began[name] = int(path.index[episode][-1]) if risk_off[name] else None
        return dict(schema=SCHEMA, release_sha256=self.release_sha256, source_pair="BTC-FDUSD",
                    healthy=True, generated_at=int(time.time()), signal_ts=target, effective_ts=target+DELAY,
                    risk_off=risk_off, episode_start=began)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--output", type=Path, action="append", default=[])
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    model = FrozenSignal(args.release, args.release_sha256)
    while True:
        try:
            packet = model.refresh(time.time())
        except (ValueError, OSError, AssertionError, requests.RequestException) as error:
            packet = dict(schema=SCHEMA, release_sha256=args.release_sha256, source_pair="BTC-FDUSD",
                          healthy=False, generated_at=int(time.time()), reason=type(error).__name__)
        for path in args.output:
            atomic_json(path, packet)
        if args.once:
            print(json.dumps(packet))
            return 0 if packet["healthy"] else 1
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit(main())
