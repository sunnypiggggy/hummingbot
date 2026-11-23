"""Attribute the locked regime model's effect to episodes missed at entry by signed BTC v22."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import evaluate_v23_channel as econ


PARENT_GATE = "regime_q975_cross_asset"
GATE = "missed_at_entry"
OUT = econ.STUDY / "missed_episode_replay"
RULE = {
    "status": "Post hoc attribution of the development-locked regime candidate after review of the historical losses.",
    "parent": PARENT_GATE, "actions": {"grid": "exit", "dca": "exit"},
    "rule": "At each observed false-to-true transition in the parent BTC gate, admit the whole episode only if native BTC Risk-Off is clear at that very close. Never arm an already-open episode when native risk later clears. End at parent recovery. Native gates always take precedence.",
    "selection": "No threshold, action, time window or candidate selection within this attribution. Report every period and whether any incremental historical exposure was actually exercised.",
}


def missed_at_entry(source):
    """A left-censored active episode has no verifiable owner and cannot be admitted."""
    if source.empty or not np.all(np.diff(source.signal_ts) == 3600):
        raise ValueError("Expected one row per consecutive closed hour")
    for column in ("native_risk_off", "v23_active"):
        if source[column].dtype != bool or source[column].isna().any():
            raise ValueError(f"Missing or invalid {column}")
    active = source.v23_active.to_numpy()
    native = source.native_risk_off.to_numpy()
    starts = np.zeros(len(active), dtype=bool)
    starts[1:] = active[1:] & ~active[:-1]
    admitted = False
    mask = np.zeros(len(active), dtype=bool)
    for i in range(len(active)):
        if starts[i]:
            admitted = not native[i]
        if not active[i]:
            admitted = False
        mask[i] = admitted
    return mask


def run():
    source = econ.base.DEFAULT
    parent = econ.STUDY / "economics_regime"
    lock = json.loads((parent / "selection_lock.json").read_text())
    if lock["locked_candidate"] != PARENT_GATE + "__grid_exit__dca_exit":
        raise ValueError("Expected the independently selected historical parent")
    raw = econ.read_frame(parent / "signals.csv.gz")
    original = raw[raw.gate_id.eq(PARENT_GATE) & raw.pair.eq("BTC-FDUSD")].sort_values("signal_ts").copy()
    original["parent_active"] = original.v23_active
    original["applied_v23"] = original["v23_active"] = missed_at_entry(original)
    original["combined_risk_off"] = original.native_risk_off | original.applied_v23
    original["gate_id"] = GATE
    native = econ.read_frame(source / "inputs/hourly.csv.gz")
    gate = econ.bar_gates(original)
    baseline = gate.copy()
    baseline["applied_v23"] = baseline["incremental"] = False
    baseline["combined_risk_off"] = baseline.native_risk_off
    starts = original.parent_active & ~original.parent_active.shift(1, fill_value=True)
    events = original.loc[starts, ["signal_ts", "native_risk_off", "applied_v23"]].copy()
    events["local_entry"] = events.signal_ts.map(econ.base.local)
    if OUT.exists():
        raise FileExistsError(f"Research attribution already exists: {OUT}")
    with TemporaryDirectory(dir=econ.STUDY) as temporary:
        stage = Path(temporary)
        books, inputs = stage / "books", stage / "inputs"
        books.mkdir()
        inputs.mkdir()
        econ.prepare_inputs(source / "inputs", inputs, native, original, [GATE])
        jobs = [(s, GATE, "exit", bps, inputs / GATE, books)
                for s, bps in itertools.product(("grid", "dca"), (2, 4))]
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(econ.economic_book, jobs))
        metrics, coverage, history = [], [], []
        for strategy, bps in itertools.product(("grid", "dca"), (2, 4)):
            native_book = econ.base.read_book(source / "books" / f"{strategy}_A_{bps}bps")
            case_book = econ.base.read_book(books / f"{strategy}_{GATE}_exit_{bps}bps")
            for identifier, action, book, states in [("native", "none", native_book, baseline),
                                                    (GATE, "exit", case_book, gate)]:
                metrics.extend(econ.book_metrics(strategy, identifier, action, bps, book, states, econ.WINDOWS))
                coverage.extend(econ.coverage_rows(strategy, identifier, action, bps, book, states))
            mark_before_nov = native_book[0]["ts"] <= econ.NOV
            fills_before = [book[1][book[1].bar_open < econ.NOV].reset_index(drop=True) for book in (native_book, case_book)]
            fills_before_native, fills_before_new = fills_before
            same_fills = fills_before_native.equals(fills_before_new)
            history.append(dict(strategy=strategy, slippage_bps=bps, native_pre_nov_fills=len(fills_before_native),
                                new_pre_nov_fills=len(fills_before_new), exact_fills=same_fills,
                                exact_5m_marks_and_ownership=all(np.array_equal(native_book[0][col][mark_before_nov],
                                case_book[0][col][mark_before_nov]) for col in native_book[0])))
        out = stage / "result"
        out.mkdir()
        books.rename(out / "books")
        econ.write_frame(econ.comparison(pd.DataFrame(metrics)), out / "metrics.csv")
        econ.write_frame(pd.DataFrame(coverage), out / "coverage.csv")
        econ.write_frame(original, out / "signals.csv.gz")
        econ.write_frame(events, out / "entry_ownership.csv")
        econ.base.write_json(out / "evidence.json", dict(
            protocol=RULE, parent_signals_sha256=econ.base.sha(parent / "signals.csv.gz"),
            source_manifest_sha256=econ.base.sha(source / "inputs/input_manifest.json"),
            script_sha256=econ.base.sha(Path(__file__)), history_reconciliation=history))
        out.rename(OUT)


if __name__ == "__main__":
    run()
