"""Independent audit of frozen underwater-regime predictions, protective states and owned spot exposure."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import audit_v23_channel as audit
from audit_v23_channel import BAR, BASELINE, DAY, DROPS, END, FREEZE, HOUR, START, STRATEGIES, STUDY, WINDOWS

FAMILY = "underwater168h"
QUANTILES = ("q975", "q99", "q995")


def configs(variant="regime"):
    if variant == "fusion":
        return [("fusion_fixed_cross_asset", "fusion", "fixed", "cross_asset")]
    if variant == "joint":
        return [("jointstress_q90_joint_tail", "jointstress", "q90", "joint_tail")]
    return [(f"regime_{q}_{m}", "regime", q, m) for q, m in product(QUANTILES, ("plain", "cross_asset"))]


def underwater_target(bars):
    """Rebuild from raw historical highs and future closes with an anchor fixed at decision time."""
    audit.hourly_index(bars)
    close = bars.close
    high = bars.high.rolling(720).max()
    volatility = np.log(close).diff().rolling(720).std(ddof=0)
    barrier = 0.97 * high
    count = np.zeros(len(close), dtype=np.int32)
    total = np.zeros(len(close))
    for hours in range(1, 169):
        next_close = close.shift(-hours)
        count += (next_close < barrier).to_numpy(dtype=np.int32)
        if hours > 144:
            total += next_close.to_numpy()
    depth = np.log(high / close)
    drop = depth >= np.maximum(0.05, 2 * np.sqrt(24) * volatility)
    y = drop & (count >= 120) & (total / 24 < barrier)
    return y.astype(float).where(volatility.notna() & close.shift(-168).notna()).rename(FAMILY)


def regime_features_at(bars):
    high, close, volume = bars.high, bars.close, bars.volume
    peak_age = int(np.argmax(high.iloc[-720:].to_numpy()[::-1]))
    below = (close < close.rolling(200).mean()).to_numpy()
    streak = int(np.flatnonzero(~below)[-1])
    depth = np.log(high.rolling(720).max() / close).iloc[-8760:].dropna().to_numpy()
    audit.require(len(depth) >= 2160, "drawdown rank has insufficient valid history")
    lo = (depth < depth[-1]).sum()
    ties = (depth == depth[-1]).sum()
    pct_rank = (lo + (ties + 1) / 2) / len(depth)
    down = close.diff().iloc[-168:] < 0
    return {
        "hours_since_30d_peak": peak_age,
        "consecutive_hours_below_sma200": len(below) - 1 - streak,
        "drawdown_rank_365d": pct_rank,
        "down_volume_share_168h": volume.iloc[-168:][down].sum() / volume.iloc[-168:].sum(),
    }


def roc_report(y, scores, start, end):
    # Verify labels have matured by the end of the indicated period; no cross-window outcomes.
    sub = scores.loc[(scores.index >= start) & (scores.index < end) & (scores.index + 168 * HOUR <= end)]
    labels = y.loc[sub.index]
    audit.require(labels.notna().all(), "unsettled ROC target")
    pos = labels.eq(1)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    auc = None if not n1 * n0 else float((sub.rank(method="average")[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return {
        "mature_hours": len(sub),
        "positive_hours": n1,
        "negative_hours": n0,
        "positive_runs": int((pos & ~pos.shift(fill_value=False)).sum()),
        "roc_auc": auc,
        "brier": float(np.mean((sub - labels) ** 2)) if len(sub) else None,
    }


def predictive_readout(study):
    df = audit.frame(study / "regime_training/predictions.csv.gz")
    result = {}
    for pair, rows in df.groupby("pair"):
        bars = audit.frame(study / "training/market" / (pair.replace("-", "") + "_1h.csv.gz")).set_index("signal_ts")
        y = underwater_target(bars)
        scores = rows.set_index("signal_ts").score
        vol = np.log(bars.close).diff().rolling(720).std(ddof=0)
        depth = np.log(bars.high.rolling(720).max() / bars.close)
        in_regime = (depth >= np.maximum(0.05, 2 * vol * np.sqrt(24))).reindex(scores.index)
        result[pair] = {}
        for period, (a, b) in WINDOWS.items():
            report = roc_report(y, scores, a, b)
            current = roc_report(y, in_regime.astype(float), a, b)
            future = roc_report(y, scores[in_regime], a, b)
            report.update(
                known_current_drawdown_rule_auc=current["roc_auc"],
                already_in_drawdown_hours=future["mature_hours"],
                already_in_drawdown_positives=future["positive_hours"],
                already_in_drawdown_auc=future["roc_auc"],
            )
            result[pair][period] = report
    return result


def price_recovery(market):
    ema = market.close.ewm(span=200, adjust=False, min_periods=200).mean()
    above = market.close > ema
    previous_high = market.high.rolling(20).max().shift(1)
    return (above.rolling(24).sum() == 24) & (market.close > previous_high)


def independent_regime_switch(scores, eligible, recovery, q, *, both_hours=False):
    high = scores.score > scores[q]
    if both_hours:
        high &= eligible
    two = high & high.shift(fill_value=False) & scores.fold.eq(scores.fold.shift()) & eligible
    active = False
    first_eligible = None
    states = []
    for t in scores.index:
        if active and recovery.at[t]:
            active = False
            first_eligible = t + 2 * HOUR
        elif not active and two.at[t] and (first_eligible is None or t >= first_eligible):
            active = True
        states.append(active)
    return pd.Series(states, index=scores.index)


def regime_gates(study, baseline, *, joint=False):
    pred = audit.frame(study / "regime_training/predictions.csv.gz")
    signals = audit.frame(study / ("economics_joint_stress" if joint else "economics_regime") / "signals.csv.gz")
    native = (
        audit.frame(baseline / "inputs/hourly.csv.gz").query("arm == 'A'").set_index(["pair", "signal_ts"]).risk_off
    )
    market = audit.frame(study / "training/market/BTCFDUSD_1h.csv.gz").set_index("signal_ts")
    recover = price_recovery(market)
    checked = 0
    result = {}
    ranks = {}
    if joint:
        for pair in audit.PAIRS:
            h = audit.frame(study / "training/market" / (pair.replace("-", "") + "_1h.csv.gz")).set_index("signal_ts")
            drawdown = np.log(h.high.rolling(720).max() / h.close)
            ranks[pair] = drawdown.rolling(8760, min_periods=2160).rank(pct=True, method="average")
    universe = configs("joint" if joint else "regime")
    for gid, _, q, m in universe:
        for pair in audit.PAIRS if m != "cross_asset" else audit.PAIRS[:1]:
            score = pred.loc[pred.pair.eq(pair) & pred.family.eq(FAMILY)].set_index("signal_ts")
            eligible = (
                native.loc["ETH-FDUSD"].reindex(score.index).eq(True)
                if m == "cross_asset"
                else pd.Series(True, index=score.index)
            )
            if joint:
                eligible = (ranks["BTC-FDUSD"].loc[score.index] >= 0.975) & (
                    ranks["ETH-FDUSD"].loc[score.index] >= 0.975
                )
            recovery = (
                recover.loc[score.index]
                if pair == "BTC-FDUSD"
                else price_recovery(
                    audit.frame(study / "training/market/ETHFDUSD_1h.csv.gz").set_index("signal_ts")
                ).loc[score.index]
            )
            expected = independent_regime_switch(score, eligible, recovery, q, both_hours=joint)
            if joint and pair == "ETH-FDUSD":
                expected = pd.Series(False, index=score.index)
            sig = signals.loc[signals.gate_id.eq(gid) & signals.pair.eq(pair)].set_index("signal_ts")
            audit.hourly_index(sig)
            signed = score.index.intersection(native.loc[pair].index)
            np.testing.assert_array_equal(sig.index, signed)
            for k in ("q90", "score", "fold", *(QUANTILES if not joint else ())):
                np.testing.assert_array_equal(sig[k], score.loc[signed, k])
            np.testing.assert_array_equal(sig.first_eligible_ts, signed + BAR)
            np.testing.assert_array_equal(sig.confirmation_eligible, eligible.loc[signed])
            np.testing.assert_array_equal(sig.native_risk_off, native.loc[pair].loc[signed])
            if "price_recovered" in sig:
                np.testing.assert_array_equal(sig.price_recovered, recovery.loc[signed])
            np.testing.assert_array_equal(sig.v23_active, expected.loc[signed])
            active = expected.loc[signed] & (pair == "BTC-FDUSD")
            np.testing.assert_array_equal(sig.applied_v23, active)
            np.testing.assert_array_equal(sig.combined_risk_off, active | sig.native_risk_off)
            checked += len(sig)
            if pair == "BTC-FDUSD":
                result[gid] = sig.assign(incremental=active & ~sig.native_risk_off)
    audit.require(
        set(result) == {r[0] for r in universe} and checked == len(signals), "missing or unknown regime records"
    )
    return result, checked


def fusion_gates(study, baseline):
    gid = configs("fusion")[0][0]
    full = audit.frame(study / "economics_fusion/signals.csv.gz")
    s = full[full.pair.eq("BTC-FDUSD")].set_index("signal_ts")
    audit.hourly_index(s)
    audit.require(set(full.gate_id) == {gid}, "unexpected composite candidates")
    native = audit.frame(baseline / "inputs/hourly.csv.gz").query("arm=='A'").set_index(["pair", "signal_ts"]).risk_off
    g = (
        audit.frame(study / "training/predictions.csv.gz")
        .query("pair=='BTC-FDUSD' and family=='geometry'")
        .set_index("signal_ts")
    )
    r = (
        audit.frame(study / "regime_training/predictions.csv.gz")
        .query("pair=='BTC-FDUSD' and family=='underwater168h'")
        .set_index("signal_ts")
    )
    np.testing.assert_array_equal(g.index, r.index)
    passes = (g.score > g.q95) & (r.score > r.q975)
    eligible = native.loc["ETH-FDUSD"].reindex(r.index).eq(True)
    h = audit.frame(study / "training/market/BTCFDUSD_1h.csv.gz").set_index("signal_ts")
    p = pd.DataFrame({"score": passes.astype(float), "fixed": 0.5, "fold": g.fold + "|" + r.fold})
    expected = independent_regime_switch(p, eligible, price_recovery(h).loc[p.index], "fixed")
    signed = p.index.intersection(native.loc["BTC-FDUSD"].index)
    np.testing.assert_array_equal(s.index, signed)
    for k, independently_loaded in {
        "geometry_score": g.score,
        "geometry_q95": g.q95,
        "geometry_fold": g.fold,
        "underwater_score": r.score,
        "underwater_q975": r.q975,
        "underwater_fold": r.fold,
        "simultaneous_high": passes,
        "eth_native_at_confirmation": eligible,
        "price_recovered": price_recovery(h),
    }.items():
        np.testing.assert_array_equal(s[k], independently_loaded.loc[signed])
    np.testing.assert_array_equal(s.first_eligible_ts, signed + BAR)
    np.testing.assert_array_equal(s.v23_active, expected.loc[signed])
    np.testing.assert_array_equal(s.applied_v23, expected.loc[signed])
    np.testing.assert_array_equal(s.native_risk_off, native.loc["BTC-FDUSD"].loc[signed])
    np.testing.assert_array_equal(s.combined_risk_off, s.native_risk_off | expected.loc[signed])
    eth = full[full.pair.eq("ETH-FDUSD")].set_index("signal_ts")
    if len(eth):
        np.testing.assert_array_equal(eth.index, signed)
        np.testing.assert_array_equal(eth.combined_risk_off, native.loc["ETH-FDUSD"].loc[signed])
        audit.require(not eth.applied_v23.any(), "experimental ETH protection")
    audit.require(len(s) + len(eth) == len(full), "unexpected pair in fusion results")
    return {gid: s.assign(incremental=s.applied_v23 & ~s.native_risk_off)}, len(full)


def signed_flow(fills, start, stop):
    bars = fills.loc[fills.bar_open.between(start, stop, inclusive="left")]
    return float(bars.loc[bars.side.eq("BUY"), "quantity"].sum()), float(
        bars.loc[bars.side.eq("SELL"), "quantity"].sum()
    )


def leg_detail(active, data, native, fills, lot, start, stop):
    opens = np.arange(start, stop, BAR)
    src = (opens - BAR) // HOUR * HOUR
    mask = active.loc[src].to_numpy(dtype=bool)
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    chunks = (bounds[:, 1] - bounds[:, 0]) * BAR / HOUR
    cap = audit.episode_coverage(active, start, stop)
    first = cap["first_effective"]
    l, r = data["ts"].searchsorted([start, stop])
    owned = data["BTC_base"][l + 1 : r + 1]
    original = native["BTC_base"][l + 1 : r + 1]
    price = data["BTC_price"][l + 1 : r + 1]
    np.testing.assert_array_equal(price, native["BTC_price"][l + 1 : r + 1])
    delta = (original - owned) * price
    rec = {
        "effective_first_in_leg": first,
        "model_coverage_hours": cap["active_hours"],
        "captured": cap["captured"],
        "active_runs_within_leg": len(chunks),
        "longest_continuous_hours": float(max(chunks, default=0.0)),
        "candidate_mean_btc": float(owned.mean()),
        "native_mean_btc": float(original.mean()),
        "candidate_mean_exposure": float((owned * price).mean()),
        "native_mean_exposure": float((original * price).mean()),
        "mean_exposure_reduction": float(delta.mean()),
        "coverage_but_no_lower_mean": bool(mask.any() and delta.mean() <= 1e-9),
        "captured_but_no_lower_mean": bool(cap["captured"] and delta.mean() <= 1e-9),
        "active_hours_one_lot_smaller": float((mask & (original - owned >= lot * (1 - 1e-8))).sum() / 12),
        "any_active_but_never_one_lot_smaller": bool(
            mask.any() and not (mask & (original - owned >= lot * (1 - 1e-8))).any()
        ),
        "candidate_mean_exposure_while_active": float((owned[mask] * price[mask]).mean()) if mask.any() else None,
        "native_mean_exposure_while_active": float((original[mask] * price[mask]).mean()) if mask.any() else None,
        "start_owned_btc": float(data["BTC_base"][l]),
        "end_owned_btc": float(data["BTC_base"][r]),
        "start_native_btc": float(native["BTC_base"][l]),
        "end_native_btc": float(native["BTC_base"][r]),
    }
    direct = fills.loc[fills.side.eq("SELL") & fills.reason.eq("BTC_PRICE_PROTECTION")]
    leg_fills = direct.loc[direct.bar_open.between(start, stop, inclusive="left")]
    rec.update(model_sold_in_leg_btc=float(leg_fills.quantity.sum()), model_sales_in_leg=len(leg_fills))
    if first is None:
        return rec
    onsets = active.index[active & ~active.shift(fill_value=False)] + BAR
    endings = active.index[~active & active.shift(fill_value=False)] + BAR
    onset = int(onsets[onsets <= first][-1])
    off = endings[endings > first]
    end_run = int(off[0]) if len(off) and off[0] < END else None
    idx = int(data["ts"].searchsorted(max(START, onset)))
    i = int(data["ts"].searchsorted(first))
    lookback = max(START, onset - DAY)
    bought, sold = signed_flow(fills, lookback, max(START, onset))
    pre_buys, pre_sells = signed_flow(fills, start, first)
    run_sells = direct.loc[direct.bar_open.between(max(START, onset), end_run or END, inclusive="left")]
    rec.update(
        episode_effective_start=onset,
        episode_released_at=end_run,
        carried_into_leg=bool(onset < start),
        episode_open_at_end=end_run is None,
        owned_at_actual_episode_entry=float(data["BTC_base"][idx]),
        native_owned_at_actual_episode_entry=float(native["BTC_base"][idx]),
        bought_24h_before_actual_episode_btc=bought,
        sold_24h_before_actual_episode_btc=sold,
        net_accumulation_24h_before_actual_episode_btc=bought - sold,
        owned_at_first_effective_in_leg=float(data["BTC_base"][i]),
        native_owned_at_first_effective_in_leg=float(native["BTC_base"][i]),
        buys_leg_start_until_first_gate_btc=pre_buys,
        sells_leg_start_until_first_gate_btc=pre_sells,
        first_direct_model_sale_in_episode=int(run_sells.ts.min()) if len(run_sells) else None,
        episode_model_sales_btc=float(run_sells.quantity.sum()),
    )
    return rec


def exposure_diagnostics(study, baseline):
    folders = ["economics", "economics_regime", "economics_joint_stress", "economics_fusion"]
    filters = audit.json_file(baseline / "inputs/filters.json")
    rows = []
    for strategy in STRATEGIES:
        path = baseline / "books" / f"{strategy}_A_2bps"
        pair = "BTC-FDUSD" if strategy == "grid" else "BTC-USDT"
        lot = float(filters[pair]["step_size"])
        with np.load(path / "balances.npz") as f:
            native = dict(f)
        for version in folders:
            out = study / version
            signals = audit.frame(out / "signals.csv.gz")
            for gid, group in signals.loc[signals.pair.eq("BTC-FDUSD")].groupby("gate_id"):
                state = group.set_index("signal_ts").applied_v23
                for action in ("pause", "exit"):
                    book = out / "books" / f"{strategy}_{gid}_{action}_2bps"
                    with np.load(book / "balances.npz") as f:
                        data = dict(f)
                    trades = audit.frame(book / "fills.csv.gz")
                    btc = trades[trades.pair.eq(pair)]
                    for leg, (a, b) in DROPS.items():
                        fields = leg_detail(state, data, native, btc, lot, a, b)
                        acct = audit.marks(data, STRATEGIES[strategy][1], a, b)
                        ref = audit.marks(native, STRATEGIES[strategy][1], a, b)
                        rows.append(
                            dict(
                                round=version,
                                gate=gid,
                                strategy=strategy,
                                quote=pair.split("-")[1],
                                action=action,
                                leg=leg,
                                candidate_pnl=acct["net_pnl"],
                                native_pnl=ref["net_pnl"],
                                candidate_mdd_pct=acct["max_drawdown_pct"],
                                native_mdd_pct=ref["max_drawdown_pct"],
                                **fields,
                            )
                        )
    return pd.DataFrame(rows)


def historical_activity(study, folder):
    metrics = audit.frame(study / folder / "metrics.csv")
    scores = audit.frame(study / folder / "candidate_assessment.csv")
    dev = metrics.loc[metrics.period.eq("development") & metrics.slippage_bps.eq(2) & ~metrics.gate_id.eq("native")]
    inactive = dev.groupby("gate_id").incremental_hours.max().eq(0)
    void = set(inactive[inactive].index)
    bad = scores.loc[scores.gate_id.isin(void) & (scores.dev_pass | scores.locked)]
    audit.require(bad.empty, "a historically inactive gate qualified or locked")
    normal = metrics.loc[metrics.slippage_bps.eq(2) & ~metrics.gate_id.eq("native") & metrics.period.isin(WINDOWS)]
    return {
        "zero_incremental_development_gates": sorted(void),
        "zero_incremental_development_choices": int(scores.gate_id.isin(void).sum()),
        "misclassified_as_passing": len(bad),
        "incremental_protection_hours_by_window": {
            gid: {period: float(g.incremental_hours.iat[0]) for period, g in group.groupby("period")}
            for gid, group in normal.groupby("gate_id")
        },
    }


def missed_episode(study, baseline):
    folder = study / "missed_episode_replay"
    parent = "regime_q975_cross_asset"
    p = (
        audit.frame(study / "economics_regime/signals.csv.gz")
        .query("gate_id==@parent and pair=='BTC-FDUSD'")
        .set_index("signal_ts")
    )
    m = audit.frame(folder / "signals.csv.gz").set_index("signal_ts")
    np.testing.assert_array_equal(p.index, m.index)
    np.testing.assert_array_equal(p.applied_v23, m.parent_active)
    np.testing.assert_array_equal(p.native_risk_off, m.native_risk_off)
    # Left-censored active runs are not attributable. Group by edges and bind the initial native flag exactly once.
    edge = p.applied_v23.ne(p.applied_v23.shift())
    episode_idx = edge.cumsum()
    starts = p[edge & p.applied_v23 & p.applied_v23.shift().notna()]
    admitted_starts = starts.index[~starts.native_risk_off]
    admitted = p.applied_v23 & episode_idx.isin(episode_idx.loc[admitted_starts])
    np.testing.assert_array_equal(admitted, m.applied_v23)
    np.testing.assert_array_equal(p.native_risk_off | admitted, m.combined_risk_off)
    ev = audit.frame(folder / "entry_ownership.csv").set_index("signal_ts")
    np.testing.assert_array_equal(ev.index, starts.index)
    np.testing.assert_array_equal(ev.native_risk_off, starts.native_risk_off)
    np.testing.assert_array_equal(ev.applied_v23, ~starts.native_risk_off)
    audit.require(not admitted[admitted.index < FREEZE].any(), "new historical action in post-hoc subset")
    gates = {"missed_at_entry": m.assign(incremental=admitted & ~p.native_risk_off)}
    rows, _ = audit.audit_books(study, baseline, gates, subdir="missed_episode_replay", actions=("exit",))
    first = int(admitted_starts[0]) + BAR
    next_release = m.index[(m.index > first - BAR) & ~admitted]
    stop = int(next_release[0]) + BAR if len(next_release) else END
    books = {}
    for strategy, cost in product(STRATEGIES, (2, 4)):
        n = baseline / "books" / f"{strategy}_A_{cost}bps"
        v = folder / "books" / f"{strategy}_missed_at_entry_exit_{cost}bps"
        nf, vf = audit.frame(n / "fills.csv.gz"), audit.frame(v / "fills.csv.gz")
        history = nf.bar_open < FREEZE
        pd.testing.assert_frame_equal(
            nf[history].reset_index(drop=True), vf[vf.bar_open < FREEZE].reset_index(drop=True), check_exact=True
        )
        with np.load(n / "balances.npz") as native, np.load(v / "balances.npz") as variant:
            historical = native["ts"] <= FREEZE
            for field in native:
                np.testing.assert_array_equal(native[field][historical], variant[field][historical])
            btc = vf[vf.pair.str.startswith("BTC-") & vf.bar_open.between(first, stop, inclusive="left")]
            model = btc[btc.reason.eq("BTC_PRICE_PROTECTION") & btc.side.eq("SELL")]
            matches = rows.loc[rows.strategy.eq(strategy) & rows.cost.eq(cost) & rows.period.eq("november")].set_index(
                "gate_id"
            )
            books[f"{strategy}_{cost}bps"] = {
                "pre_november_identical_fills": int(history.sum()),
                "pre_november_identical_marks_including_boundary": int(historical.sum()),
                "owned_btc_before_episode": float(variant["BTC_base"][native["ts"].searchsorted(first)]),
                "episode_model_fills": [
                    dict(
                        at=int(r.ts),
                        btc=float(r.quantity),
                        execution_price=float(r.price),
                        fee=float(r.fee),
                        slippage_cost=float(r.slippage_cost),
                    )
                    for r in model.itertuples()
                ],
                "november_pnl_gain": float(
                    matches.loc["missed_at_entry", "net_pnl"] - matches.loc["native", "net_pnl"]
                ),
                "november_drawdown_improvement_pp": float(
                    matches.loc["native", "max_drawdown_pct"] - matches.loc["missed_at_entry", "max_drawdown_pct"]
                ),
            }
    return {
        "role": "post-hoc attribution, no independent historical intervention, outside candidate selection",
        "entry_risk_off_and_admission": [
            {"signal": int(t), "native_risk_off": bool(r.native_risk_off), "admitted": bool(r.applied_v23)}
            for t, r in ev.iterrows()
        ],
        "first_admitted_5m_open": first,
        "first_episode_end_or_study_end": stop,
        "historical_incremental_hours": 0,
        "books": books,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument(
        "--stage",
        choices=["training", "economics", "joint", "fusion", "attribution", "exposures", "all"],
        default="all",
    )
    parser.add_argument("--reload-device", default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cross-round-csv", type=Path)
    args = parser.parse_args()
    result = {"stage": args.stage}
    if args.stage in ("training", "all"):
        result["training"] = audit.audit_training(args.study / "regime_training", args.reload_device, regime=True)
        result["model_discrimination"] = predictive_readout(args.study)
    if args.stage in ("attribution", "all"):
        result["post_hoc_attribution"] = missed_episode(args.study, args.baseline)
    for stage, folder in (
        ("economics", "economics_regime"),
        ("joint", "economics_joint_stress"),
        ("fusion", "economics_fusion"),
    ):
        if args.stage in (stage, "all"):
            result[stage] = audit.audit_economics(
                args.study, args.baseline, variant="regime" if stage == "economics" else stage
            )
            result[stage]["incremental_activity"] = historical_activity(args.study, folder)
    if args.stage in ("exposures", "all"):
        ex = exposure_diagnostics(args.study, args.baseline)
        result["leg_exposure"] = {}
        for version, g in ex.groupby("round"):
            result["leg_exposure"][version] = {
                "leg_strategy_action_rows": len(g),
                "model_capture_rows": int(g.captured.sum()),
                "captured_without_lower_mean": int(g.captured_but_no_lower_mean.sum()),
                "any_active_but_never_one_lot_smaller": int(g.any_active_but_never_one_lot_smaller.sum()),
            }
        if args.cross_round_csv:
            ex.to_csv(args.cross_round_csv, index=False, float_format="%.17g", lineterminator="\n")
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
