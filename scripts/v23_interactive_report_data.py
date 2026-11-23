"""Verified, lossless browser data for v22 and the two v23 replay studies."""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
from decimal import Decimal, ROUND_DOWN
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/backtests/v23_channel_20261122"
BTC_ONLY_STUDY = ROOT / "results/backtests/v23_btc_only_20261122"
PERSISTENCE_STUDY = ROOT / "results/backtests/v23_btc_persistence_20261122"
NATIVE = ROOT / "results/backtests/btc_price_protection_20261122"
BAR = 300
HOUR = 3600
REPLAY_GATE = "missed_at_entry"
STRATEGIES = {"grid": ("FDUSD", 200., 20.), "dca": ("USDT", 190., 0.)}
CHUNK_SIZE = 2048


def read(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_ts(stamp):
    return int(pd.Timestamp(stamp, tz="Asia/Taipei").timestamp())


def windows():
    start, apr, jul, oct23, nov, end = map(local_ts, (
        "2025-11-27 17:00", "2026-04-01 17:00", "2026-07-01 17:00", "2026-10-23 17:00",
        "2026-11-01 00:00", "2026-11-22 17:00"))
    spans = dict(full=(start, end), development=(start,jul), holdout=(jul,oct23),
                 pre_incident=(start,oct23), pre_nov=(start,nov), november=(nov,end),
                 baseline_period=(start,apr), spring=(apr,jul), incident=(oct23,end),
                 nov12_drop=(local_ts("2026-11-12 10:00"),local_ts("2026-11-15 10:00")),
                 nov18_drop=(local_ts("2026-11-18 14:00"),local_ts("2026-11-21 14:00")),
                 jan_feb=(local_ts("2026-01-01 08:00"),local_ts("2026-03-01 08:00")),
                 may_june=(local_ts("2026-05-01 08:00"),local_ts("2026-07-01 08:00")))
    return {k: {"start": v[0], "end": v[1]} for k,v in spans.items()}


class SeriesEncoder:
    """Reuse identical chunks across books, transform adjacent IEEE-754 bytes, then gzip."""

    def __init__(self):
        self.series = []
        self.chunks = []
        self.chunk_ids = {}
        self.series_ids = {}
        self.content = bytearray()

    def add(self, values, flag=False):
        a = np.ascontiguousarray(values, dtype="u1" if flag else "<f8")
        if a.ndim != 1 or not np.isfinite(a).all() or (flag and not np.isin(a, [0,1]).all()):
            raise ValueError("invalid chart series")
        width = a.itemsize
        chunk_ids = []
        for start in range(0,len(a),CHUNK_SIZE):
            part = a[start:start+CHUNK_SIZE]
            raw = part.view(np.uint8).reshape(-1,width)
            key = width, hashlib.sha256(raw).digest()
            if key not in self.chunk_ids:
                diff = raw.copy()
                diff[1:] ^= raw[:-1]
                self.chunk_ids[key] = len(self.chunks)
                self.chunks.append([len(self.content),len(part),width])
                self.content.extend(diff.T.tobytes())
            chunk_ids.append(self.chunk_ids[key])
        key = width, tuple(chunk_ids)
        if key not in self.series_ids:
            self.series_ids[key] = len(self.series)
            self.series.append([width,len(a),chunk_ids])
        return {"$":self.series_ids[key]}

    def finish(self, meta):
        raw = bytes(self.content)
        zipped = gzip.compress(raw,compresslevel=6,mtime=0)
        return dict(schema="v23-replay-browser/1",meta=meta,series=self.series,chunks=self.chunks,
                    byteLength=len(raw),blob=base64.b64encode(zipped).decode("ascii"))


def boolean(frame, key):
    values = frame[key]
    if not values.isin([True,False]).all():
        raise ValueError(f"invalid historical flag {key}")
    return values.to_numpy(bool)


def frozen_v23_forecasts(folder, time):
    manifest = json.loads((folder/"training_manifest.json").read_text(encoding="utf-8"))
    forecasts_path, folds_path = folder/"predictions.csv.gz", folder/"folds.json"
    if digest(forecasts_path)!=manifest["predictions_sha256"] or digest(folds_path)!=manifest["folds_sha256"]:
        raise ValueError("frozen v23 predictions or fold calibration do not match the training manifest")
    forecasts = read(forecasts_path, usecols=["pair","family","signal_ts","fold","score","q975"])
    folds = pd.DataFrame(json.loads(folds_path.read_text(encoding="utf-8")))
    result = {}
    for asset in ("BTC","ETH"):
        pair = asset+"-FDUSD"
        own = forecasts.loc[forecasts.pair.eq(pair)&forecasts.family.eq("underwater168h")]
        own = own.set_index("signal_ts",verify_integrity=True).loc[time]
        calibration = folds.loc[folds.pair.eq(pair)&folds.family.eq("underwater168h")].set_index("fold",verify_integrity=True)
        seen = calibration.loc[own.fold]
        if not ((seen.forecast_start.to_numpy()<=time)&(time<seen.forecast_end_exclusive.to_numpy())
                &(seen.fit_cutoff.to_numpy()<=time)).all():
            raise ValueError(f"{pair} v23 observations outside the forecast fold")
        for field in ("fit","cal"):
            if (seen[field].map(lambda x:x["max_mature"]).to_numpy()>=seen.fit_cutoff.to_numpy()).any():
                raise ValueError(f"{pair} v23 fold used an unavailable future label")
        np.testing.assert_array_equal(own.q975,seen.q975)
        result[asset] = own
    return result, {"v23PredictionsSHA256":manifest["predictions_sha256"],
                    "v23FoldsSHA256":manifest["folds_sha256"]}


def protection_data(native, case, gate, time, encoder):
    signed = read(native/"inputs/hourly.csv.gz")
    source = read(case/"signals.csv.gz", low_memory=False)
    out = {"start":int(time[0]),"count":len(time),"step":HOUR,"delay":BAR}
    source = source.loc[source.pair.eq("BTC-FDUSD") & source.gate_id.eq(gate)]
    channel = source.set_index("signal_ts", verify_integrity=True).loc[time]
    np.testing.assert_array_equal(channel.first_eligible_ts,time+BAR)
    for asset in ("btc","eth"):
        pair = asset.upper()+"-FDUSD"
        h = signed.loc[signed.arm.eq("A") & signed.pair.eq(pair)].set_index("signal_ts", verify_integrity=True).loc[time]
        np.testing.assert_array_equal(h.decision_ts,time+BAR)
        risk = boolean(h,"risk_off")
        out[asset+"Prob"] = encoder.add(h.probability)
        out[asset+"Threshold"] = encoder.add(h.threshold)
        out[asset+"Risk"] = encoder.add(risk,True)
        if asset=="btc":
            np.testing.assert_array_equal(risk, boolean(channel,"native_risk_off"))
    np.testing.assert_array_equal(boolean(channel,"combined_risk_off"),
                                  boolean(channel,"native_risk_off") | boolean(channel,"applied_v23"))
    out["v23Risk"] = encoder.add(boolean(channel,"applied_v23"),True)
    out["btcCombined"] = encoder.add(boolean(channel,"combined_risk_off"),True)
    return out, channel, source


def signal_data(native, case, axis, encoder):
    time = np.arange(axis[0]-HOUR,axis[-1],HOUR,dtype="int64")
    out, channel, source = protection_data(native, case, REPLAY_GATE, time, encoder)
    parent = boolean(source,"parent_active")
    signed_at_origin = boolean(source,"native_risk_off")
    admitted = False
    passed = []
    if not source.signal_ts.is_monotonic_increasing or not np.all(np.diff(source.signal_ts)==HOUR):
        raise ValueError("incomplete source model state")
    for i,active in enumerate(parent):
        if not active:
            admitted=False
        elif i and not parent[i-1]:
            admitted=not signed_at_origin[i]
        passed.append(admitted)
    np.testing.assert_array_equal(passed,boolean(source,"applied_v23"))
    forecast, proof = frozen_v23_forecasts(case.parent/"regime_training",time)
    np.testing.assert_array_equal(channel.fold,forecast["BTC"].fold)
    for btc_key,eth_key,col in (("v23Score","ethV23Score","score"),("v23Threshold","ethV23Threshold","q975")):
        np.testing.assert_array_equal(channel[col],forecast["BTC"][col])
        out[btc_key] = encoder.add(forecast["BTC"][col])
        out[eth_key] = encoder.add(forecast["ETH"][col])
    out["v23ParentRisk"] = encoder.add(boolean(channel,"parent_active"),True)
    return out, channel, proof


def btc_only_signal_data(native, case, gate, axis, encoder):
    time = np.arange(axis[0]-HOUR,axis[-1],HOUR,dtype="int64")
    out, channel, _ = protection_data(native, case, gate, time, encoder)
    training = case.parent/"training"
    manifest = json.loads((training/"manifest.json").read_text(encoding="utf8"))
    prediction_path, folds_path = training/"predictions.csv.gz", training/"folds.json"
    if (manifest["pair"] != "BTC-FDUSD" or digest(prediction_path) != manifest["predictions_sha256"]
            or digest(folds_path) != manifest["folds_sha256"]):
        raise ValueError("BTC-only forecasts or fold identity changed")
    packets = read(prediction_path)
    own = packets.loc[packets.pair.eq("BTC-FDUSD") & packets.family.eq("continuing")]
    own = own.set_index("signal_ts",verify_integrity=True).loc[time]
    folds = pd.DataFrame(json.loads(folds_path.read_text(encoding="utf8")))
    fold = folds.loc[folds.pair.eq("BTC-FDUSD") & folds.family.eq("continuing")]
    seen = fold.set_index("fold",verify_integrity=True).loc[own.fold]
    if not ((seen.forecast_start.to_numpy()<=time) & (time<seen.forecast_end_exclusive.to_numpy())
            & (seen.cal.map(lambda r:r["last_mature"]).to_numpy()<seen.forecast_start.to_numpy())
            & (seen.fit.map(lambda r:r["last_mature"]).to_numpy()<seen.cal.map(lambda r:r["first"]).to_numpy())).all():
        raise ValueError("BTC-only model timing does not match the closed hour")
    standalone = read(case/"btc_only_signals.csv.gz")
    standalone = standalone.loc[standalone.pair.eq("BTC-FDUSD") & standalone.gate_id.eq(gate)]
    standalone = standalone.set_index("signal_ts",verify_integrity=True).loc[time]
    for column in ("score","q99","fold"):
        np.testing.assert_array_equal(channel[column],own[column])
        np.testing.assert_array_equal(standalone[column],own[column])
    np.testing.assert_array_equal(own.q99,seen.q99)
    np.testing.assert_array_equal(boolean(standalone,"v23_active"),boolean(channel,"applied_v23"))
    out["v23Score"] = encoder.add(own.score)
    out["v23Threshold"] = encoder.add(own.q99)
    proof = {"v23PredictionsSHA256":manifest["predictions_sha256"], "v23FoldsSHA256":manifest["folds_sha256"],
             "btcOnlySignalsSHA256":digest(case/"btc_only_signals.csv.gz")}
    return out, channel, proof


def persistence_signal_data(native, case, decision, gate, axis, encoder):
    time = np.arange(axis[0] - HOUR, axis[-1], HOUR, dtype="int64")
    out, channel, _ = protection_data(native, case, gate, time, encoder)
    training = case.parent / "training"
    manifest_path = training / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (digest(manifest_path) != decision["training_manifest_sha256"]
            or any(digest(training / name) != h for name, h in manifest["files"].items())
            or any(digest(case / name) != h for name, h in decision["files"].items())):
        raise ValueError("Persistence study evidence identity changed")
    legacy = BTC_ONLY_STUDY / "exit_confirmation/btc_only_signals.csv.gz"
    if digest(legacy) != decision["old_signals_sha256"]:
        raise ValueError("The original BTC-only exit confirmation changed")
    prior = read(legacy)
    prior = prior.loc[prior.gate_id.eq("confirm4")].set_index("signal_ts", verify_integrity=True).loc[time]
    prediction = read(training / "predictions.csv.gz")
    own = prediction.loc[prediction.pair.eq("BTC-FDUSD") & prediction.family.eq(decision["family"])]
    own = own.set_index("signal_ts", verify_integrity=True).loc[time]
    folded = pd.DataFrame(json.loads((training / "folds.json").read_text(encoding="utf-8")))
    seen = folded.loc[folded.family.eq(decision["family"])].set_index("fold", verify_integrity=True).loc[own.fold]
    if not ((seen.start.to_numpy() <= time) & (time < seen.end.to_numpy())
            & (seen.calibration.map(lambda r: r["last_mature"]).to_numpy() < seen.start.to_numpy())
            & (seen.fit.map(lambda r: r["last_mature"]).to_numpy()
               < seen.calibration.map(lambda r: r["first"]).to_numpy())).all():
        raise ValueError("Persistence model was unavailable at the plotted hour")
    for column in ("fold", "score"):
        np.testing.assert_array_equal(channel[column], own[column])
    np.testing.assert_array_equal(channel.entry_threshold, own[decision["entry"]])
    np.testing.assert_array_equal(channel.recovery_threshold, own.q70)
    for column, input_key in (("previous_pause", "v23_active"), ("exit_confirmed", "exit_confirmed"),
                              ("confirmation_hours", "confirmation_hours"), ("support", "support")):
        np.testing.assert_array_equal(channel[column], prior[input_key])
    np.testing.assert_array_equal(boolean(channel, "applied_v23"),
                                  boolean(channel, "persistence_pause") | boolean(prior, "v23_active"))
    for key, name in (("v23WeakPause", "persistence_pause"), ("v23PreviousPause", "previous_pause"),
                      ("v23ExitConfirmed", "exit_confirmed")):
        out[key] = encoder.add(boolean(channel, name), True)
    if "entry_allowed" in channel and channel.entry_allowed.notna().all():
        out["gridEntryConfirmed"] = encoder.add(boolean(channel, "entry_allowed"), True)
    for key, values in (("v23Score", channel.score), ("v23Threshold", channel.entry_threshold),
                        ("v23RecoveryThreshold", channel.recovery_threshold),
                        ("v23ConfirmationHours", channel.confirmation_hours),
                        ("v23Support", channel.support.fillna(0.))):
        out[key] = encoder.add(values)
    return out, channel, {
        "v23TrainingSHA256": digest(manifest_path), "v23PredictionsSHA256": manifest["files"]["predictions.csv.gz"],
        "v23FoldsSHA256": manifest["files"]["folds.json"], "priorBTCOnlySignalsSHA256": digest(legacy),
    }


def recover_book(strategy, bps, variant, data, fills, market, filters, axis):
    """Independently mark all receipts against observed closes, separately for each asset."""
    quote, seed, reserve = STRATEGIES[strategy]
    out, sales = {}, []
    np.testing.assert_array_equal(data["ts"],axis)
    np.testing.assert_array_equal(fills.bar_open, fills.ts-np.where(fills.kind.eq("MAKER"),BAR,0))
    if not fills.kind.isin(["MAKER","TAKER"]).all() or not fills.side.isin(["BUY","SELL"]).all():
        raise ValueError("unknown fill kind or side")
    equity = np.full(len(axis), reserve)
    for asset in ("BTC","ETH"):
        pair = asset+"-"+quote
        candles = market[pair]
        np.testing.assert_array_equal(candles.timestamp,axis[:-1])
        prices = np.r_[candles.open.iat[0],candles.close.to_numpy()]
        np.testing.assert_array_equal(data[asset+"_price"],prices)
        step = Decimal(str(filters[pair]["step_size"]))
        initial = float((Decimal(str(seed/2/prices[0]))/step).to_integral_value(rounding=ROUND_DOWN)*step)
        own = fills.loc[fills.pair.eq(pair)].reset_index(drop=True)
        signed = np.where(own.side.eq("BUY"),1.,-1.)
        quantity_delta = signed*own.quantity.to_numpy()
        mark = (own.bar_open.to_numpy("int64")-axis[0])//BAR+1
        if len(mark) and (np.min(mark)<1 or np.max(mark)>=len(axis) or np.any(np.diff(mark)<0)):
            raise ValueError(f"unordered or out-of-window {pair} receipt")
        change, cash = np.zeros(len(axis)), np.zeros(len(axis))
        np.testing.assert_allclose(own.quantity*own.price,own.notional,rtol=1e-13,atol=1e-12)
        np.add.at(change,mark,quantity_delta)
        np.add.at(cash,mark,-signed*own.notional.to_numpy()-own.fee.to_numpy())
        balance = initial+np.cumsum(change)
        mtm = seed-initial*prices[0]+np.cumsum(cash)+balance*prices
        np.testing.assert_allclose(balance,data[asset+"_base"],rtol=0,atol=1e-10)
        np.testing.assert_allclose(mtm,data[asset+"_equity"],rtol=0,atol=1e-7)
        out[asset.lower()] = data[asset+"_base"]
        out[asset.lower()+"Equity"] = data[asset+"_equity"]
        equity += data[asset+"_equity"]
        cumulative = initial+np.cumsum(quantity_delta)
        for i in own.index[own.reason.eq("BTC_PRICE_PROTECTION")]:
            sale = own.loc[i]
            if variant!="v23" or asset!="BTC" or (sale.side,sale.kind)!=("SELL","TAKER"):
                raise ValueError("unexpected source of supplemental exit")
            before = initial if i==0 else float(cumulative[i-1])
            sales.append(dict(strategy=strategy,bps=bps,variant=variant,pair=pair,ts=int(sale.ts),
                              price=float(sale.price),qty=float(sale.quantity),fee=float(sale.fee),
                              notional=float(sale.notional),slippage=float(sale.slippage_cost),
                              ownedBefore=before,ownedAfter=float(cumulative[i]),currency=quote,
                              reason="BTC_PRICE_PROTECTION"))
    out["equity"] = equity
    out["dd"] = 100*(1-equity/np.maximum.accumulate(equity))
    return out, sales


def lifecycle_marks(strategy, bps, variant, events, fills, markets, axis):
    """Match simulated exits and restarts to the fills at their execution times."""
    keys = ["pair", "ts", "reason"]
    transitions = events.loc[events.kind.isin(["EXIT_COMPLETE", "REENTRY"])].copy()
    if (transitions.duplicated(["pair", "ts", "kind"]).any()
            or not transitions.ts.isin(axis[:-1]).all()
            or not transitions.pair.isin(markets).all()):
        raise ValueError("Invalid replay exit or recovery event")
    terminal = fills.loc[fills.kind.eq("TAKER")]
    exit_keys = transitions.loc[transitions.kind.eq("EXIT_COMPLETE"), keys]
    exits = terminal.loc[terminal.side.eq("SELL")].merge(exit_keys, on=keys, validate="many_to_one")
    reentry_buys = terminal.loc[terminal.side.eq("BUY") & terminal.reason.eq("REENTRY")]
    reentries = transitions.loc[transitions.kind.eq("REENTRY"), ["pair", "ts"]]
    if len(reentry_buys.merge(reentries, on=["pair", "ts"], validate="many_to_one")) != len(reentry_buys):
        raise ValueError("A recovery fill has no replay restart event")
    if exits.reason.eq("BTC_PRICE_PROTECTION").sum() != fills.reason.eq("BTC_PRICE_PROTECTION").sum():
        raise ValueError("A BTC v23 sell has no matching exit confirmation")
    selling = {key: frame for key, frame in exits.groupby(keys, sort=False)}
    buying = {key: frame for key, frame in reentry_buys.groupby(["pair", "ts"], sort=False)}
    marks = []
    for pair, own in transitions.groupby("pair", sort=False):
        prices = markets[pair].set_index("timestamp").open
        waiting = []
        for event in own.sort_values("ts", kind="stable").itertuples():
            ts = int(event.ts)
            exiting = event.kind == "EXIT_COMPLETE"
            receipts = selling.get((pair, ts, event.reason)) if exiting else buying.get((pair, ts))
            qty = float(receipts.quantity.sum()) if receipts is not None else 0.
            price = float(receipts.notional.sum() / qty) if qty else None
            opened = float(prices.at[ts])
            residual = float(event.dust_value) / opened if exiting else None
            if exiting and (not np.isfinite(residual) or residual < -1e-10):
                raise ValueError("Exit lacks a checked residual balance")
            mark = dict(strategy=strategy, bps=bps, variant=variant, pair=pair, ts=ts,
                        action="exit" if exiting else "recovery", qty=qty, price=price,
                        residual=max(0., residual) if exiting else None,
                        reason=event.reason if isinstance(event.reason, str) else "REENTRY", relatedTs=None)
            if exiting:
                waiting.append(mark)
            else:
                if not waiting:
                    raise ValueError("A recovery has no preceding exit in the replay")
                preceding = next((item for item in reversed(waiting) if item["qty"]), waiting[-1])
                mark["relatedTs"] = preceding["ts"]
                for item in waiting:
                    item["relatedTs"] = ts
                waiting.clear()
            marks.append(mark)
    return marks


def liquidation_identity(book_case, signal_case, gates, decision):
    frozen = book_case.parent / "live_liquidation_release"
    manifest_path = frozen / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    oci = json.loads((book_case / "oci_activation_verified.json").read_text(encoding="utf-8"))
    release = digest(manifest_path)
    if (manifest["action"] != "liquidate_owned" or manifest["source_pair"] != "BTC-FDUSD"
            or manifest["profiles"] != gates or not decision.get("grid_history")
            or manifest["files"]["research_decision.json"] != digest(signal_case / "decision.json")
            or oci["release_sha256"] != release):
        raise ValueError("Liquidation replay does not match the deployed BTC v23 release")
    for name in ("metrics.csv", "new_liquidations.csv"):
        if digest(book_case / name) != manifest["files"][name]:
            raise ValueError(f"Liquidation replay evidence changed: {name}")
    return release


def metric_rows(metrics, data, prices, fills, strategy, bps, variant, periods, axis, gate, action):
    group=metrics.loc[metrics.gate_id.eq(gate)&metrics.action.eq(action)&metrics.strategy.eq(strategy)
                      &metrics.slippage_bps.eq(bps)]
    if set(group.period)!=set(periods) or len(group)!=len(periods):
        raise ValueError("period metric coverage mismatch")
    result=[]
    for r in group.itertuples():
        lo,hi=periods[r.period].values()
        left,right=np.searchsorted(axis,[lo,hi])
        if (axis[left],axis[right])!=(lo,hi):
            raise ValueError("period outside the chart marks")
        local = data["equity"][left:right+1]
        marks = slice(left+1,right+1)
        mdd = float(np.max(100*(1-local/np.maximum.accumulate(local))))
        receipts = fills[fills.bar_open.between(lo,hi,inclusive="left")]
        exposure = float(np.mean(data["btc"][marks]*prices["btc"][marks]))
        np.testing.assert_allclose([local[0],local[-1],local[-1]-local[0],mdd,exposure,receipts.fee.sum(),
                                    receipts.slippage_cost.sum(),len(receipts),data["btcEquity"][right]-data["btcEquity"][left],
                                    data["ethEquity"][right]-data["ethEquity"][left]],
                                   [r.initial_equity,r.final_equity,r.net_pnl,r.max_drawdown_pct,r.btc_exposure_mean_quote,
                                    r.fees,r.slippage_cost,r.fills,r.btc_leg_pnl,r.eth_leg_pnl],rtol=0,atol=1e-8)
        result.append(dict(strategy=strategy,bps=bps,variant=variant,period=r.period,pnl=r.net_pnl,mdd=r.max_drawdown_pct,
                           initial=r.initial_equity,final=r.final_equity,btcExposure=r.btc_exposure_mean_quote,
                           ethExposure=float(np.mean(data["eth"][marks]*prices["eth"][marks])),
                           btcPnl=r.btc_leg_pnl,ethPnl=r.eth_leg_pnl,fees=r.fees,slippage=r.slippage_cost,fills=r.fills,
                           btcFees=r.btc_fees,btcExitQty=r.btc_ml_sold,btcExitCount=r.btc_ml_sell_fills,
                           nativeHours=r.native_hours,v23Hours=r.ml_hours,combinedHours=r.combined_hours,
                           incrementalHours=r.incremental_hours,currency=r.currency))
    return result


def build_envelope(study=None, native=NATIVE, *, btc_only=False, exit_confirmation=False,
                   persistence=None, liquidation=None):
    """Return a JSON-serializable envelope, suitable for an inline application/json script."""
    btc_only = btc_only or exit_confirmation
    study,native=Path(study or (BTC_ONLY_STUDY if btc_only else STUDY)),Path(native)
    periods=windows()
    start,end=periods["full"].values()
    axis=np.arange(start,end+BAR,BAR,dtype="int64")
    if len(axis)!=103681:
        raise ValueError("expected 360 full days with an opening mark")
    input_id = digest(native/"inputs/input_manifest.json")
    encoder=SeriesEncoder()
    review, confirmed_hours, gaps, candidate_meta = {}, None, [], {}
    strategy_signals, strategy_hourly, strategy_gates = {}, {}, {}
    if liquidation:
        liquidation = Path(liquidation)
        persistence = liquidation.parent / "grid_optimization"
    if persistence:
        case = Path(persistence)
        audit_file = case / "decision.json"
        decision = json.loads(audit_file.read_text(encoding="utf-8"))
        if decision["source_inputs_sha256"] != input_id:
            raise ValueError("Persistence replay uses a different v22 baseline")
        gate = decision["primary_gate"]
        actions = {"grid": "confirm", "dca": "pause"}
        hourly, signals, forecast_proof = persistence_signal_data(native, case, decision, gate, axis, encoder)
        confirmed_hours = decision["confirmation_hours"]
        review["october_review"] = decision["october_review"]
        gap_rows = read(case / "october_gaps.csv")
        gaps = gap_rows.loc[gap_rows.gate_id.eq(gate)].to_dict("records")
        candidate_meta = {k: decision[k] for k in ("family", "recovery_hours", "entry", "history_passed",
                                                  "november_captured", "prior_october_gap_hours",
                                                  "covered_october_gap_hours", "entry_hours")}
        if decision.get("focused"):
            candidate_meta.update(peak_drawdown_pct=decision["peak_drawdown_pct"],
                                  max_hours_since_confirmed_break=decision["max_hours_since_confirmed_break"])
        for key in ("max_weekly_return_pct", "max_rebound_pct", "fast_rebound_pct", "fast_recovery_hours"):
            if key in decision:
                candidate_meta[key] = decision[key]
        if decision.get("grid_history"):
            actions = decision["actions"]
            if actions != {"grid": "pause", "dca": "pause"}:
                raise ValueError("Grid history replay must preserve the pause-only policy")
            previous = case.parent / "trend"
            if digest(previous / "decision.json") != decision["previous_decision_sha256"]:
                raise ValueError("The reference DCA replay changed")
            dca_gate = decision["dca_gate"]
            dca_hourly, dca_signals, _ = persistence_signal_data(native, case, decision, dca_gate, axis, encoder)
            prior_dca = read(previous / "signals.csv.gz")
            prior_dca = prior_dca.loc[prior_dca.gate_id.eq(dca_gate)].set_index("signal_ts", verify_integrity=True)
            for key in ("applied_v23", "combined_risk_off", "persistence_pause"):
                np.testing.assert_array_equal(dca_signals[key], prior_dca.loc[dca_signals.index, key])
            strategy_signals["dca"], strategy_hourly["dca"], strategy_gates["dca"] = dca_signals, dca_hourly, dca_gate
            candidate_meta["grid_history_profile"] = decision["grid_profile"]
    elif btc_only:
        card = json.loads((study/"candidate_spec.json").read_text(encoding="utf8"))
        parent = study/"support_check"
        if (card["study_variant"] != "break20_q99_quick" or card["runtime_v23_market_dependencies"] != ["BTC-FDUSD"]
                or card["simulation_actions"] != {"grid":"exit_owned_btc","dca":"pause_new_btc_buys"}):
            raise ValueError("BTC-only parent candidate changed")
        case = study/"exit_confirmation" if exit_confirmation else parent
        decision = json.loads((case/"decision.json").read_text(encoding="utf8"))
        if decision["source_inputs_sha256"] != input_id or decision["protocol_sha256"] != digest(case/"protocol.json"):
            raise ValueError("BTC-only replay identity changed")
        gate = decision["primary_gate"] if exit_confirmation else card["study_variant"]
        actions = {"grid": "confirm" if exit_confirmation else "exit", "dca": "pause"}
        hourly,signals,forecast_proof = btc_only_signal_data(native,case,gate,axis,encoder)
        pred_key = "source_predictions_sha256" if exit_confirmation else "predictions_sha256"
        if decision[pred_key] != forecast_proof["v23PredictionsSHA256"]:
            raise ValueError("BTC-only replay references a different score file")
        if exit_confirmation:
            protocol = json.loads((case/"protocol.json").read_text(encoding="utf8"))
            if (protocol["primary"]["gate_id"] != gate or protocol["parent_gate"] != card["study_variant"]
                    or decision["parent_states_sha256"] != digest(parent/"btc_only_signals.csv.gz")
                    or decision["dca_action"] != actions["dca"] or decision["grid_action"] != actions["grid"]):
                raise ValueError("Exit confirmation does not use the fixed parent policy")
            confirmed = boolean(signals,"exit_confirmed")
            if np.any(confirmed & ~boolean(signals,"applied_v23")):
                raise ValueError("Exit confirmation outlasts BTC protection")
            confirmed_hours = protocol["primary"]["subsequent_closed_hours"]
            np.testing.assert_array_equal(confirmed,signals.confirmation_hours.ge(confirmed_hours))
            support = signals.support.fillna(0.0)
            np.testing.assert_array_equal(support.gt(0),boolean(signals,"applied_v23"))
            hourly["v23ExitConfirmed"] = encoder.add(confirmed,True)
            hourly["v23ConfirmationHours"] = encoder.add(signals.confirmation_hours)
            hourly["v23Support"] = encoder.add(support)
            review_start,review_end = map(local_ts,protocol["review"]["focused_break"])
            review["october_review"] = {"start":review_start, "end":review_end}
        audit_file = study/"training/independent_audit.json"
    else:
        case = study/"missed_episode_replay"
        gate = REPLAY_GATE
        actions = dict.fromkeys(STRATEGIES,"exit")
        evidence = json.loads((case/"evidence.json").read_text(encoding="utf8"))
        if (evidence["source_manifest_sha256"] != input_id
                or evidence["parent_signals_sha256"] != digest(study/"economics_regime/signals.csv.gz")):
            raise ValueError("Missed-episode replay identity changed")
        hourly,signals,forecast_proof = signal_data(native,case,axis,encoder)
        audit_file = case/"independent_audit.json"
    book_case = liquidation or case
    if liquidation:
        release = liquidation_identity(book_case, case, {"grid": gate, **strategy_gates}, decision)
        actions = dict.fromkeys(STRATEGIES, "exit")
        forecast_proof["deployedReleaseSHA256"] = release
        forecast_proof["liquidationMetricsSHA256"] = digest(book_case / "metrics.csv")
        # Older confirmation fields describe the research-only staged sell.
        # The live release follows the entire v23 protection signal directly.
        confirmed_hours = None
        for fields in (hourly, *strategy_hourly.values()):
            for name in ("v23ExitConfirmed", "v23ConfirmationHours", "v23Support"):
                fields.pop(name, None)
    metadata=dict(start=start,end=end,step=BAR,count=len(axis),timezone="Asia/Taipei",prices={},books={},
                  hourly=hourly,periods={**periods,**review},metrics=[],sales=[],pauses=[],actions=actions,
                  confirmationHours=confirmed_hours,
                  candidateLabel=("v23 清仓版" if liquidation else "BTC v23 弱势保护" if persistence else "v23 确认退出" if exit_confirmation
                                  else "BTC v23" if btc_only else "v23 漏报补充"),
                  provenance={"study":book_case.name,"gate":gate,"inputsSHA256":input_id,
                              "signalsSHA256":digest(case/"signals.csv.gz"),
                              "independentAuditSHA256":digest(audit_file), **forecast_proof})
    if persistence:
        metadata.update(octoberGaps=gaps, candidate=candidate_meta)
    if strategy_hourly:
        metadata["strategyHourly"] = strategy_hourly
    if liquidation:
        metadata["lifecycle"] = []
    filters=json.loads((native/"inputs/filters.json").read_text(encoding="utf-8"))
    metrics=read(book_case/"metrics.csv")
    for strategy,(quote,_,_) in STRATEGIES.items():
        own_signals = strategy_signals.get(strategy, signals)
        own_gate = strategy_gates.get(strategy, gate)
        markets={asset+"-"+quote:read(native/"inputs"/(asset+quote+"_5m.csv.gz"),usecols=["timestamp","open","close"])
                 for asset in ("BTC","ETH")}
        if actions[strategy] in ("pause","confirm"):
            incremental = own_signals.applied_v23 & ~own_signals.native_risk_off
            starts = own_signals.loc[incremental & ~incremental.shift(fill_value=False),"first_eligible_ts"]
            entries = starts.loc[starts.between(start,end,inclusive="left")]
            opens = markets["BTC-"+quote].set_index("timestamp").open
            metadata["pauses"].extend(dict(strategy=strategy,ts=int(t),price=float(opens.at[t])) for t in entries)
        prices={pair.split("-")[0].lower():np.r_[market.open.iat[0],market.close] for pair,market in markets.items()}
        metadata["prices"][strategy]={asset:encoder.add(path) for asset,path in prices.items()}
        metadata["books"][strategy]={}
        for bps in (2,4):
            modes={}
            for variant in ("v22","v23"):
                key, action = ("native","none") if variant=="v22" else (own_gate,"pause" if actions[strategy]=="pause" else "exit")
                path=(native/"books"/f"{strategy}_A_{bps}bps" if variant=="v22" else
                      book_case/"books"/f"{strategy}_{own_gate}_{action}_{bps}bps")
                if not liquidation and variant == "v23" and strategy in strategy_gates:
                    saved = case.parent / "trend" / "books" / path.name
                    if any(digest(path / name) != digest(saved / name)
                           for name in ("balances.npz", "fills.csv.gz", "events.csv.gz")):
                        raise ValueError("DCA replay no longer matches its archived book")
                with np.load(path/"balances.npz",allow_pickle=False) as source:
                    data=dict(source)
                fills=read(path/"fills.csv.gz")
                values, sales=recover_book(strategy,bps,variant,data,fills,markets,filters,axis)
                if liquidation:
                    events = read(path / "events.csv.gz")
                    marks = lifecycle_marks(strategy, bps, variant, events, fills, markets, axis)
                    metadata["lifecycle"].extend(marks)
                if variant == "v23":
                    buys = fills.loc[fills.pair.eq("BTC-"+quote)&fills.side.eq("BUY"),"bar_open"]
                    if own_signals.loc[(buys-BAR)//HOUR*HOUR,"applied_v23"].any() or (action=="pause" and sales):
                        raise ValueError("BTC receipt violates the replay protection action")
                for sale in sales:
                    signal_ts=(sale["ts"]-BAR)//HOUR*HOUR
                    if not bool(own_signals.at[signal_ts,"applied_v23"]) or bool(own_signals.at[signal_ts,"native_risk_off"]):
                        raise ValueError("direct sale lacked independently owned v23 authorization")
                    if actions[strategy] == "confirm" and not bool(own_signals.at[signal_ts,"exit_confirmed"]):
                        raise ValueError("direct sale preceded the Grid confirmation")
                    sale["signalTs"]=signal_ts
                # Marked equity changes every candle, while the implied cash changes only with
                # fills (plus floating-point rounding). Verify the browser's inverse bit-for-bit.
                encoded={}
                for asset in ("btc","eth"):
                    valuation=values[asset]*prices[asset]
                    residual=values[asset+"Equity"]-valuation
                    np.testing.assert_array_equal(residual+valuation,values[asset+"Equity"])
                    encoded[asset]=encoder.add(values[asset])
                    encoded[asset+"Residual"]=encoder.add(residual)
                modes[variant]=encoded
                metadata["sales"].extend(sales)
                metadata["metrics"].extend(metric_rows(metrics,values,prices,fills,strategy,bps,variant,periods,axis,key,action))
            metadata["books"][strategy][str(bps)]=modes
    metadata["sales"].sort(key=lambda s:(s["ts"],s["strategy"],s["bps"]))
    if liquidation:
        keys = ["strategy", "bps", "variant", "pair", "ts"]
        recorded = read(book_case / "new_liquidations.csv").sort_values(keys)
        derived = pd.DataFrame(metadata["sales"]).sort_values(keys)
        pd.testing.assert_frame_equal(derived[recorded.columns].reset_index(drop=True),
                                      recorded.reset_index(drop=True), check_dtype=False, check_exact=True)
        metadata["lifecycle"].sort(key=lambda row: (row["ts"], row["strategy"], row["bps"], row["variant"]))
    return encoder.finish(metadata)


def decoder_js():
    """Standalone decoder; the resulting time series are exact Float64Array/Uint8Array values."""
    return r"""
async function decodeReportData(envelope) {
  if (envelope.schema !== 'v23-replay-browser/1') throw new Error('无法识别的报告数据版本');
  const binary = atob(envelope.blob);
  const packed = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) packed[i] = binary.charCodeAt(i);
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'));
  const raw = new Uint8Array(await new Response(stream).arrayBuffer());
  if (raw.length !== envelope.byteLength) throw new Error('报告数据不完整');
  const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
  const chunks = envelope.chunks.map(([offset, count, width]) => {
    const bytes = new Uint8Array(count * width);
    for (let j = 0; j < width; j++) {
      let last = 0;
      for (let i = 0; i < count; i++) {
        last ^= raw[offset + j*count + i];
        bytes[i*width + (littleEndian ? j : width-1-j)] = last;
      }
    }
    return width === 1 ? bytes : new Float64Array(bytes.buffer);
  });
  const series = envelope.series.map(([width, length, ids]) => {
    const result = width === 1 ? new Uint8Array(length) : new Float64Array(length);
    let pos = 0;
    for (const id of ids) { result.set(chunks[id], pos); pos += chunks[id].length; }
    if (pos !== length) throw new Error('数据长度校验失败');
    return result;
  });
  function unpack(value) {
    if (value && typeof value === 'object') {
      if (!Array.isArray(value) && Object.hasOwn(value, '$')) return series[value.$];
      if (Array.isArray(value)) return value.map(unpack);
      return Object.fromEntries(Object.entries(value).map(([key,v]) => [key,unpack(v)]));
    }
    return value;
  }
  const data = unpack(envelope.meta);
  for (const [strategy,costs] of Object.entries(data.books)) {
    const prices = data.prices[strategy], reserve = strategy === 'grid' ? 20 : 0;
    for (const modes of Object.values(costs)) for (const book of Object.values(modes)) {
      const n = data.count;
      book.equity = new Float64Array(n);
      book.dd = new Float64Array(n);
      book.btcEquity = new Float64Array(n);
      book.ethEquity = new Float64Array(n);
      let peak = 0;
      for (let i = 0; i < n; i++) {
        const btc = book.btcResidual[i] + book.btc[i]*prices.btc[i];
        const eth = book.ethResidual[i] + book.eth[i]*prices.eth[i];
        const mark = (reserve + btc) + eth;
        book.btcEquity[i] = btc; book.ethEquity[i] = eth;
        book.equity[i] = mark;
        peak = Math.max(peak, mark);
        book.dd[i] = 100 * (1 - mark/peak);
      }
      delete book.btcResidual; delete book.ethResidual;
    }
  }
  return data;
}
"""
