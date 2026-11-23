"""Compare immediate Grid exits and confirmed exits after a BTC-only v23 pause."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import audit_v23_channel as audit
import evaluate_v23_channel as econ
import train_v23_btc_only as training
from v23_interactive_report_data import metric_rows, recover_book


STUDY = training.OUT.parent
OUT = STUDY / "exit_confirmation"
PARENT_GATE = "break20_q99_quick"
PROTOCOL_SHA256 = "09fe6dd6be4dc774e11eccc2b79e64718b19953abc2544c2f72b335db125a4c2"
PARENT_STATES_SHA256 = "1d63a0d6150096aeac2f52ab645d462e5ae78ad7de2931f54cfd222a6f91c520"
CONFIRMATION_FIELD = "price_exit_confirmed"
HOUR = training.HOUR


def confirmation_path(rows, market, count):
    """The pause and exit share one episode. The trigger close is not a confirmation hour."""
    ts = rows.signal_ts.to_numpy(dtype=np.int64)
    if not len(ts) or ts[0] % HOUR or not np.all(np.diff(ts) == HOUR):
        raise ValueError("Expected one causal BTC v23 state per complete hour")
    if count < 1 or rows.v23_active.dtype != bool or rows.v23_active.iat[0]:
        raise ValueError("Missing episode entry or invalid stage configuration")
    close = market.close.loc[ts].to_numpy()
    floor = market.low.shift(1).rolling(20).min().loc[ts].to_numpy()
    original = rows.v23_active.to_numpy()
    confirmed = np.zeros(len(rows), dtype=bool)
    locked = np.full(len(rows), np.nan)
    streaks = np.zeros(len(rows), dtype=int)
    start = np.zeros(len(rows), dtype=bool)
    reference, streak, protected, exited = None, 0, False, False
    for i, active in enumerate(original):
        if not active:
            reference, streak, protected, exited = None, 0, False, False
            continue
        if not protected:
            if not np.isfinite(floor[i]) or not close[i] < floor[i]:
                raise ValueError("An episode did not begin at a completed BTC support break")
            reference = floor[i]
            protected = start[i] = True
        elif not exited:
            streak = streak + 1 if close[i] < reference else 0
            exited = streak >= count
        locked[i], streaks[i], confirmed[i] = reference, streak, exited
    return rows.assign(support=locked, confirmation_hours=streaks, episode_start=start, exit_confirmed=confirmed)


def archive_copy(source, target):
    target.mkdir()
    for p in source.iterdir():
        if p.is_file():
            try:
                (target / p.name).hardlink_to(p)
            except OSError:
                shutil.copyfile(p, target / p.name)


def grid_book(job):
    gate, bps, input_root, books = job
    with TemporaryDirectory(dir=books) as work:
        folder = Path(work)
        name = econ.base.run_book(("grid", "D", bps, input_root, folder, None),
                                  price_exit_field=None if gate == PARENT_GATE else CONFIRMATION_FIELD)
        (folder / name).rename(books / f"grid_{gate}_exit_{bps}bps")


def verify_immediate(parent, rebuilt, bps):
    suffix = f"grid_{PARENT_GATE}_exit_{bps}bps"
    old = econ.base.read_book(parent / "books" / suffix)
    new = econ.base.read_book(rebuilt / suffix)
    for name, v in old[0].items():
        np.testing.assert_array_equal(v, new[0][name])
    pd.testing.assert_frame_equal(old[1], new[1], check_exact=True)
    pd.testing.assert_frame_equal(old[2], new[2], check_exact=True)


def episode_rows(frame, book, strategy, action, bps, gate, end):
    data, fills, _ = book
    event = frame.episode_start.to_numpy()
    active = frame.v23_active.to_numpy()
    ends = np.flatnonzero(~active & np.r_[False, active[:-1]])
    holder = fills.loc[fills.pair.eq(econ.base.PAIRS[strategy][0]) & fills.side.eq("SELL")]
    for i in np.flatnonzero(event):
        t0 = int(frame.first_eligible_ts.iat[i])
        if not econ.START <= t0 < end:
            continue
        later = ends[ends > i]
        stop = int(later[0]) if len(later) else len(frame)
        t1 = min(int(frame.first_eligible_ts.iat[stop]), end) if stop < len(frame) else end
        idx = np.flatnonzero(frame.exit_confirmed.iloc[i:stop])
        possible = int(frame.first_eligible_ts.iat[i+int(idx[0])]) if len(idx) and action == "exit" else None
        receipts = holder.loc[holder.bar_open.between(t0,t1,inclusive="left")]
        new = receipts.loc[receipts.reason.eq("BTC_PRICE_PROTECTION")]
        other = receipts.loc[~receipts.reason.eq("BTC_PRICE_PROTECTION")]
        prev = (t0-econ.START)//econ.BAR
        if len(new) and (possible is None or new.bar_open.min() < possible):
            raise ValueError("Grid sold without the confirmation clock")
        yield dict(strategy=strategy, gate_id=gate, action=action, bps=bps, pause_start=t0, release=t1,
                   support=float(frame.support.iat[i]), confirmed_at=possible,
                   max_streak=int(frame.confirmation_hours.iloc[i:stop].max()),
                   native_at_start=bool(frame.native_risk_off.iat[i]),
                   owned_btc_before=float(data["BTC_base"][prev]),
                   direct_sell_at=int(new.bar_open.min()) if len(new) else None,
                   direct_qty=float(new.quantity.sum()),
                   first_other_sell_at=int(other.bar_open.iat[0]) if len(other) else None,
                   other_sell_qty=float(other.quantity.sum()))


def run(source, parent, output, protocol_file, btc_path, workers):
    if econ.base.sha(protocol_file) != PROTOCOL_SHA256:
        raise ValueError("Confirmation protocol differs from the sealed experiment")
    proto = json.loads(protocol_file.read_text(encoding="utf8"))
    src_identity = econ.base.sha(source / "inputs/input_manifest.json")
    parent_decision = json.loads((parent / "decision.json").read_text(encoding="utf8"))
    if src_identity != parent_decision["source_inputs_sha256"] or econ.base.sha(parent/"btc_only_signals.csv.gz") != PARENT_STATES_SHA256:
        raise ValueError("Cannot link the parent signals to the original 360-day inputs")
    btc = training.verified_source(btc_path)
    parent_frame = econ.read_frame(parent/"btc_only_signals.csv.gz")
    parent_frame = parent_frame.loc[parent_frame.gate_id.eq(PARENT_GATE)].sort_values("signal_ts")
    if set(parent_frame.pair) != {"BTC-FDUSD"} or not np.array_equal(
            parent_frame.signal_ts, np.arange(training.time_contract.FIRST, training.END, HOUR)):
        raise ValueError("Expected the complete standalone BTC protection timeline")
    signed = econ.read_frame(source/"inputs/hourly.csv.gz")
    native = signed.loc[signed.arm.eq("A") & signed.pair.eq("BTC-FDUSD")].set_index("signal_ts", verify_integrity=True)
    slots = {r["gate_id"]:r["subsequent_closed_hours"] for r in [proto["primary"], proto["sensitivity"]]}
    frames = {gid:confirmation_path(parent_frame, btc, count).assign(gate_id=gid) for gid,count in slots.items()}
    output.mkdir(exist_ok=True, parents=True)
    books = output/"books"
    books.mkdir()
    if protocol_file.resolve() != (output/"protocol.json").resolve():
        (output/"protocol.json").write_bytes(protocol_file.read_bytes())
    standalone = pd.concat(frames.values(), ignore_index=True)
    signals = standalone.loc[standalone.signal_ts.isin(native.index)].copy()
    signals["native_risk_off"] = native.risk_off.loc[signals.signal_ts].to_numpy(bool)
    signals["applied_v23"] = signals.v23_active
    signals["combined_risk_off"] = signals.native_risk_off | signals.applied_v23
    econ.write_frame(standalone,output/"btc_only_signals.csv.gz")
    econ.write_frame(signals,output/"signals.csv.gz")
    with TemporaryDirectory(dir=output) as temp:
        inputs = Path(temp)
        gate_ids = [*slots,PARENT_GATE]
        econ.prepare_inputs(source/"inputs",inputs,signed,pd.concat([signals,parent_frame],ignore_index=True),gate_ids)
        for ident in slots:
            path = inputs/ident/"hourly.csv.gz"
            rows = econ.read_frame(path)
            applicable = rows.pair.eq("BTC-FDUSD")
            flags = frames[ident].set_index("signal_ts").exit_confirmed
            rows[CONFIRMATION_FIELD] = False
            rows.loc[applicable,CONFIRMATION_FIELD] = flags.loc[rows.loc[applicable,"signal_ts"]].to_numpy(bool)
            econ.write_frame(rows,path)
        tasks = [(ident,bps,inputs/ident,books) for ident,bps in product(gate_ids,(2,4))]
        with ProcessPoolExecutor(max_workers=min(workers,len(tasks))) as pool:
            list(pool.map(grid_book,tasks))
    for bps in (2,4):
        verify_immediate(parent,books,bps)
    metrics, coverage, episodes, review = [], [], [], []
    periods = {name:tuple(econ.base.timestamp(s) for s in limits) for name,limits in proto["review"].items()}
    dates = {key:dict(start=span[0],end=span[1]) for key,span in econ.WINDOWS.items()}
    audit_count = 0
    for strategy,bps in product(econ.base.PAIRS,(2,4)):
        action = "exit" if strategy == "grid" else "pause"
        old_path = parent/"books"/f"{strategy}_{PARENT_GATE}_{action}_{bps}bps"
        original = econ.base.read_book(old_path)
        run_a = econ.base.read_book(source/"books"/f"{strategy}_A_{bps}bps")
        pair_data = {pair:econ.read_frame(source/"inputs"/(pair.replace("-","")+"_5m.csv.gz"))
                     for pair in econ.base.PAIRS[strategy]}
        quote = "FDUSD" if strategy=="grid" else "USDT"
        filters = json.loads((source/"inputs/filters.json").read_text(encoding="utf8"))
        prices = {p.split("-")[0].lower():np.r_[m.open.iat[0],m.close] for p,m in pair_data.items()}
        curve = next(iter(slots))
        frame_0 = signals.loc[signals.gate_id.eq(curve)].copy()
        base = econ.bar_gates(frame_0)
        base["incremental"] = base["applied_v23"] = False
        base["combined_risk_off"] = base.native_risk_off
        metrics.extend(econ.book_metrics(strategy,"native","none",bps,run_a,base,econ.WINDOWS))
        for ident in slots:
            path = books/f"{strategy}_{ident}_{action}_{bps}bps"
            if strategy == "dca":
                archive_copy(old_path,path)
            book = econ.base.read_book(path)
            rows = signals.loc[signals.gate_id.eq(ident)].reset_index(drop=True)
            states = econ.bar_gates(rows)
            if strategy == "grid":
                hour_confirmed = rows.set_index("signal_ts").exit_confirmed
                states["exit_confirmed"] = hour_confirmed.loc[(states.index-econ.BAR)//HOUR*HOUR].to_numpy(bool)
                f = book[1]
                sold = f.loc[f.reason.eq("BTC_PRICE_PROTECTION")]
                if (not states.exit_confirmed.loc[sold.bar_open].all()
                        or states.native_risk_off.loc[sold.bar_open].any()):
                    raise ValueError("Grid sold before the distinct exit mask")
            standardized = econ.book_metrics(strategy,ident,action,bps,book,states,econ.WINDOWS)
            metrics.extend(standardized)
            independently_marked, _ = recover_book(strategy,bps,"v23",book[0],book[1],pair_data,filters,book[0]["ts"])
            audit_count += len(metric_rows(pd.DataFrame(standardized), independently_marked,prices,book[1],
                                           strategy,bps,"v23",dates,book[0]["ts"],ident,action))
            coverage.extend(econ.coverage_rows(strategy,ident,action,bps,book,states))
            episodes.extend(episode_rows(rows,book,strategy,action,bps,ident,econ.END))
            for variant, snapshot in [("v22",run_a),("immediate",original),(ident,book)]:
                if variant in ("v22","immediate") and ident != curve:
                    continue
                for label,(lo,hi) in periods.items():
                    marks = audit.marks(snapshot[0],20. if quote=="FDUSD" else 0.,lo,hi)
                    f = snapshot[1]
                    sold = f.loc[f.reason.eq("BTC_PRICE_PROTECTION")&f.bar_open.between(lo,hi,inclusive="left")]
                    review.append(dict(strategy=strategy,bps=bps,variant=variant,period=label,**marks,
                                       direct_exits=len(sold),direct_qty=float(sold.quantity.sum())))
    metrics = econ.comparison(pd.DataFrame(metrics))
    for name, frame in [("metrics",metrics),("coverage",pd.DataFrame(coverage)),("episodes",pd.DataFrame(episodes)),
                        ("review_metrics",pd.DataFrame(review))]:
        econ.write_frame(frame,output/f"{name}.csv")
    econ.base.write_json(output/"decision.json", dict(
        primary_gate=proto["primary"]["gate_id"], sensitivity_gate=proto["sensitivity"]["gate_id"],
        protocol_sha256=PROTOCOL_SHA256, source_inputs_sha256=src_identity,
        source_predictions_sha256=parent_decision["predictions_sha256"], parent_states_sha256=PARENT_STATES_SHA256,
        grid_engine_sha256=econ.base.sha(Path(econ.base.grid.__file__)),
        execution_sha256=econ.base.sha(Path(econ.base.__file__)), independent_periods=audit_count,
        reproduced_immediate_grid_costs=[2,4], dca_action="pause", grid_action="confirm"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=econ.base.DEFAULT)
    parser.add_argument("--parent", type=Path, default=STUDY/"support_check")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--protocol", type=Path, default=OUT/"protocol.json")
    parser.add_argument("--market", type=Path, default=training.SOURCE)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.source,args.parent,args.output,args.protocol,args.market,args.workers)
