"""Freeze the selected BTC v23 risk signals and the independently replayed liquidation action."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
STUDY = ROOT / "results/backtests/v23_btc_persistence_20261122"
LEGACY = ROOT / "results/backtests/v23_btc_only_20261122"
sys.path.insert(0, str(SCRIPTS))

from btc_v23_buy_guard import SCHEMA
from train_v23_btc_only import verified_source
from train_v23_channel import save_csv


GRID = "score16_channel1.5_vol2"
DCA = "trend_w0_r4"
DECISION_SHA256 = "d33e27c45f37fcde98e7a78d5f3fda253a19231135404283af3d0747e1241d6d"
LEGACY_SHA256 = "bd73c990b8eaee78d951fd03c80da0cd7e3321bece7a351521e561058a74d682"


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(seed, output):
    validation = STUDY / "liquidation_validation"
    decision_file = STUDY / "grid_optimization/decision.json"
    training, prior = STUDY / "training", LEGACY / "training"
    if sha(decision_file) != DECISION_SHA256 or sha(prior / "manifest.json") != LEGACY_SHA256:
        raise ValueError("Different BTC v23 research release")
    decision, old = read(decision_file), read(prior / "manifest.json")
    if sha(training / "manifest.json") != decision["training_manifest_sha256"]:
        raise ValueError("Different persistence weights")
    current = read(training / "manifest.json")
    for name in ("folds.json", "predictions.csv.gz"):
        if (sha(training / name) != current["files"][name]
                or sha(prior / name) != old[name.replace(".csv.gz", "").replace(".json", "") + "_sha256"]):
            raise ValueError("Prediction history identity mismatch")
    selected = decision_file.with_name("btc_only_signals.csv.gz")
    if sha(selected) != decision["files"][selected.name]:
        raise ValueError("Selected signal history identity changed")
    market = verified_source(seed)
    economics = pd.read_csv(validation / "metrics.csv")
    acceptance = economics.loc[economics.strategy.eq("grid") & economics.gate_id.eq(GRID)
                               & economics.action.eq("exit") & economics.period.eq("pre_incident")]
    if (len(acceptance) != 2 or set(acceptance.slippage_bps) != {2, 4}
            or acceptance.pnl_gain.lt(-1e-9).any() or acceptance.drawdown_improvement_pp.lt(-1e-9).any()):
        raise ValueError("Selected Grid liquidation did not keep the historical acceptance criteria")
    if (decision["primary_gate"], decision["dca_gate"]) != (GRID, DCA):
        raise ValueError("Selected Grid/DCA gates changed")
    output.mkdir(parents=True)
    archive = pd.read_csv(selected, float_precision="round_trip", low_memory=False)
    grid, dca = [archive.loc[archive.gate_id.eq(gate)].set_index("signal_ts", verify_integrity=True)
                 for gate in (GRID, DCA)]
    pd.testing.assert_series_equal(grid.previous_pause, dca.previous_pause)
    flags = grid[["previous_pause"]].assign(grid_persistence=grid.persistence_pause, grid=grid.v23_active,
                                            dca_persistence=dca.persistence_pause, dca=dca.v23_active)
    save_csv(output / "evidence_flags.csv.gz", flags.reset_index())
    shutil.copy2(seed, output / "BTCFDUSD_1h.csv.gz")
    models = {}
    for name, dataset, family, thresholds in (
        ("weak", training, "weak120", ("q70", "q95")),
        ("backstop", prior, "continuing", ("q99",)),
    ):
        record = max((r for r in read(dataset / "folds.json") if r["family"] == family),
                     key=lambda r: r.get("start") or r["forecast_start"])
        path = dataset / record["model"]
        model_sha256 = record.get("sha256") or record["model_sha256"]
        if sha(path) != model_sha256:
            raise ValueError("Model does not match its frozen fold")
        forecasts = pd.read_csv(dataset / "predictions.csv.gz", float_precision="round_trip")
        forecasts = forecasts.loc[forecasts.family.eq(family), ["signal_ts", "fold", "score", *thresholds]]
        np.testing.assert_array_equal(forecasts.signal_ts, grid.index)
        if int(forecasts.signal_ts.iat[-1]) + 3600 != int(market.index[-1]):
            raise ValueError("Forecast archive does not end at the frozen replay boundary")
        save_csv(output / f"{name}_history.csv.gz", forecasts)
        shutil.copy2(path, output / f"{name}.ubj")
        models[name] = dict(family=family, fold=record["fold"], sha256=model_sha256,
                            start=record.get("start") or record["forecast_start"],
                            thresholds={key: record[key] for key in thresholds})
    for name in ("btc_v23_live.py", "btc_v23_buy_guard.py", "btc_v23_policy.py", "train_v23_btc_only.py",
                 "train_v23_btc_persistence.py", "train_v23_channel.py", "v23_btc_only_gate.py",
                 "v23_channel_geometry.py"):
        shutil.copy2(SCRIPTS / name, output / name)
    shutil.copy2(decision_file, output / "research_decision.json")
    for name in ("metrics.csv", "new_liquidations.csv"):
        shutil.copy2(validation / name, output / name)
    payload = dict(schema=SCHEMA, source_pair="BTC-FDUSD", action="liquidate_owned", models=models,
                   profiles={"grid": GRID, "dca": DCA},
                   policy={field: decision[field] for field in ("peak_drawdown_pct", "max_weekly_return_pct",
                           "max_rebound_pct", "recovery_hours", "max_hours_since_confirmed_break", "grid_profile")},
                   files={p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()})
    manifest = output / "manifest.json"
    manifest.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(sha(manifest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--market", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    freeze(args.market, args.output)
