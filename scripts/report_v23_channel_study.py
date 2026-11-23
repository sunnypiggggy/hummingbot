"""Export incident diagnostics and the frozen November research weights."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

import evaluate_v23_channel as study


RUNS = ("economics", "economics_regime", "economics_joint_stress", "economics_fusion")
TRAINING = ("training", "regime_training")
ATTRIBUTION = "missed_episode_replay"
SOURCE = study.base.ROOT / "results/backtests/btc_price_protection_20261122"
ROOT = study.STUDY


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def portfolio_reference(folder):
    if folder.name == ATTRIBUTION:
        return pd.Series(dict(gate_id="missed_at_entry", grid_action="exit", dca_action="exit", locked=False))
    decision = read_json(folder / "decision.json")
    choice = decision["locked_candidate"] or decision["closest_primary_development"]
    ranking = study.read_frame(folder / "candidate_assessment.csv").set_index("candidate_id", verify_integrity=True)
    return ranking.loc[choice]


def incident_holdings():
    rows = []
    cases = [("economics", "native", {"grid": "none", "dca": "none"})]
    for name in (*RUNS, ATTRIBUTION):
        case = portfolio_reference(ROOT / name)
        cases.append((name, case.gate_id, {s: case[s + "_action"] for s in ("grid", "dca")}))
    for run, gate, actions in cases:
        for strategy, action in actions.items():
            path = (SOURCE / "books" / f"{strategy}_A_2bps" if gate == "native" else
                    ROOT / run / "books" / f"{strategy}_{gate}_{action}_2bps")
            balances, fills, _ = study.base.read_book(path)
            amounts = balances["BTC_base"]
            marks = balances["BTC_price"]
            sells = fills[fills.side.eq("SELL") & fills.pair.str.startswith("BTC-")]
            first, last = balances["ts"][[0, -1]]
            if (first, last) != (study.START, study.END):
                raise ValueError("Unexpected book bounds")
            coverage = study.read_frame(ROOT / run / "coverage.csv")
            for leg in study.LEGS:
                lo, hi = study.WINDOWS[leg]
                start, stop = (lo-first)//study.BAR, (hi-first)//study.BAR
                state = coverage.loc[coverage.strategy.eq(strategy) & coverage.gate_id.eq(gate)
                                     & coverage.action.eq(action) & coverage.slippage_bps.eq(2)
                                     & coverage.leg.eq(leg) & coverage.state.eq("combined_risk_off")]
                if len(state) != 1:
                    raise ValueError(f"Missing incident evidence for {gate}/{leg}")
                exposure = amounts[start+1:stop+1] * marks[start+1:stop+1]
                local = sells[sells.bar_open.between(lo, hi, inclusive="left")]
                specific = local[local.reason.eq("BTC_PRICE_PROTECTION")]
                before = sells[(sells.bar_open < lo) & sells.reason.eq("BTC_PRICE_PROTECTION")]
                rows.append(dict(run=run, gate=gate, strategy=strategy, action=action, leg=leg,
                                 coverage_hours=state.hours.iat[0], latency_hours=state.latency_hours.iat[0],
                                 start_owned_btc=amounts[start], end_owned_btc=amounts[stop],
                                 start_value_quote=amounts[start]*marks[start], mean_value_quote=exposure.mean(),
                                 window_price_change_pct=100*(marks[stop]/marks[start]-1),
                                 all_sell_count=len(local), all_sold_btc=local.quantity.sum(),
                                 ml_sell_count=len(specific), ml_sold_btc=specific.quantity.sum(),
                                 last_prior_ml_sale=(study.base.local(int(before.bar_open.max())) if len(before) else None)))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "incident_holdings.csv", index=False, float_format="%.12g")
    return out


def historical_comparison():
    periods = ("development", "holdout", "pre_incident", "pre_nov", "jan_feb", "may_june", "november", "full")
    summary = []
    for name in RUNS:
        folder = ROOT / name
        cases = study.read_frame(folder / "candidate_assessment.csv")
        marks = study.read_frame(folder / "metrics.csv").set_index(
            ["strategy", "gate_id", "action", "slippage_bps", "period"], verify_integrity=True)
        for case in cases.to_dict("records"):
            for bps in (2, 4):
                prefix = "" if bps == 2 else "stress_"
                row = dict(run=name, candidate_id=case["candidate_id"], locked=case["locked"],
                           primary=case["primary"], slippage_bps=bps, used=case["dev_used"],
                           protected_both_drops=case[prefix+"capture_both_incremental"],
                           lowered_nov_btc_exposure_in_both=case[prefix+"november_exposure_lower"])
                for period in periods:
                    a, b = study.pair_of_rows(marks, case, bps, period)
                    row[period] = bool(a.noninferior and b.noninferior)
                row["all_history"] = bool(row["used"] and all(row[p] for p in periods[:6]))
                row["all_windows_and_incidents"] = bool(
                    row["all_history"] and row["full"] and row["november"] and row["protected_both_drops"]
                    and row["lowered_nov_btc_exposure_in_both"])
                summary.append(row)
    pd.DataFrame(summary).to_csv(ROOT / "retention_screen.csv", index=False)


def export_weights():
    manifest = {"status": "Offline research weights. Economic qualification is recorded separately for each study.",
                "timezone": "Asia/Taipei", "model_asof": "2026-11-01T00:00:00+08:00",
                "forecast_end_exclusive": study.base.local(study.END), "files_sha256": {}, "models": []}
    def add(archive, name, content):
        manifest["files_sha256"][name] = hashlib.sha256(content).hexdigest()
        archive.writestr(name, content)

    archive_path = ROOT / "v23_november_research.zip"
    sources = ("train_v23_channel.py", "v23_channel_geometry.py", "train_v23_regime.py",
               "evaluate_v23_regime.py", "evaluate_v23_channel.py", "v23_missed_episode_replay.py")
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for folder in TRAINING:
            path = ROOT / folder
            protocol = read_json(path / "protocol.json")
            for meta in ("source_manifest.json", "training_manifest.json", "protocol.json"):
                add(z, f"{folder}/{meta}", (path / meta).read_bytes())
            records = read_json(path / "folds.json")
            for record in records:
                if record["forecast_start"] != study.NOV:
                    continue
                model = record["model"]
                data = (path / model).read_bytes()
                if hashlib.sha256(data).hexdigest() != record["model_sha256"] or record["cal"]["max_mature"] >= study.NOV:
                    raise ValueError(f"November weight or calibration boundary mismatch for {model}")
                add(z, f"{folder}/{model}", data)
                manifest["models"].append(dict(**record, training_directory=folder,
                                               feature_names=protocol["feature_names"]))
        for src in sources:
            add(z, f"sources/{src}", (Path(__file__).parent / src).read_bytes())
        for run in RUNS:
            for name in ("protocol.json", "decision.json"):
                add(z, f"{run}/{name}", (ROOT / run / name).read_bytes())
        for name in ("evidence.json", "entry_ownership.csv", "independent_audit.json"):
            add(z, f"{ATTRIBUTION}/{name}", (ROOT / ATTRIBUTION / name).read_bytes())
        source_record, = [r for r in manifest["models"] if r["pair"] == "BTC-FDUSD" and r["family"] == "underwater168h"]
        card = {
            "name": "v23 BTC missed-episode research candidate",
            "status": "Retrospective replay only. No incremental pre-November episode. No prospective qualification.",
            "model": source_record["training_directory"] + "/" + source_record["model"],
            "model_sha256": source_record["model_sha256"], "feature_order": source_record["feature_names"],
            "model_fold": source_record["fold"], "entry_quantile": "q975",
            "november_fold_entry_score": source_record["q975"],
            "parent_policy": "economics_regime/protocol.json",
            "parent_gate": "regime_q975_cross_asset",
            "episode_ownership": ATTRIBUTION + "/evidence.json",
            "source": "sources/v23_missed_episode_replay.py",
            "november_weights_scope": [manifest["model_asof"], manifest["forecast_end_exclusive"]],
            "execution": "Both grid and dca exit only their own tradeable BTC at the next eligible 5-minute open. All original BTC/ETH signed gates, portfolio filters and inventory restrictions remain in effect.",
        }
        card_text = json.dumps(card, ensure_ascii=False, indent=2) + "\n"
        (ROOT / "candidate_spec.json").write_text(card_text, encoding="utf8")
        add(z, "candidate_spec.json", card_text.encode("utf8"))
        add(z, "v22_reference/input_manifest.json", (SOURCE / "inputs/input_manifest.json").read_bytes())
        add(z, "README.md", (
            "# v23 离线研究权重\n\n"
            "candidate_spec.json 标明漏报补充方案实际使用的 BTC 权重、特征顺序及本折阈值。"
            "其余七个权重属于同期对照研究。模型分数的阈值是校准分数分位。\n\n"
            "截至台北时间 2026-11-22 17:00，此方案只在一个历史波段新增过退出。"
            "组合方法在查看历史结果后确定。原签名 v22 与逐周正式授权由主仓库提供。"
            "sources 中的脚本按本研究仓库的目录结构使用。\n").encode("utf8"))
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(archive_path) as z:
        metadata = json.loads(z.read("manifest.json"))
        if z.testzip() or len(metadata["models"]) != 8 or len({r["model"] for r in metadata["models"]}) != 8:
            raise ValueError("November audit archive is incomplete")
        for name, digest in metadata["files_sha256"].items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError(f"Archive hash mismatch for {name}")


def incident_figure(run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import datetime

    case = portfolio_reference(ROOT / run)
    gate = case.gate_id
    source = study.read_frame(ROOT / run / "signals.csv.gz")
    btc = source[source.pair.eq("BTC-FDUSD") & source.gate_id.eq(gate)]
    native = study.bar_gates(btc).loc[study.NOV:]
    times = pd.to_datetime(native.index, unit="s", utc=True).tz_convert("Asia/Taipei")
    tz = datetime.timezone(datetime.timedelta(hours=8))
    lang = Path("C:/Windows/Fonts/msyh.ttc")
    if lang.exists():
        font_manager.fontManager.addfont(lang)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=lang).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, axs = plt.subplots(4, sharex=True, figsize=(11, 7.6), height_ratios=(2.2, .65, 1.45, 1.45))
    fig.subplots_adjust(left=.105, right=.976, top=.89, bottom=.10, hspace=.25)
    fig.text(.105, .959, "11 月两段下跌与 BTC 模拟持仓", fontsize=20, weight="bold")
    if run == ATTRIBUTION:
        desc = "事后归因 · 仅接管 v22 漏报的波段"
    else:
        desc = "开发期锁定候选" if case.locked else "开发期最接近门槛的诊断样例"
    caption = desc if run == ATTRIBUTION else f"{desc}　{gate}"
    fig.text(.105, .916, f"{caption}　 /　蓝色背景为两段 72 小时主跌", color="#405365", fontsize=10)
    chart_price = study.read_frame(SOURCE / "inputs/BTCFDUSD_5m.csv.gz").set_index("timestamp")
    price = chart_price.loc[native.index, "close"]
    axs[0].plot(times + pd.Timedelta(minutes=5), price, color="#263747", lw=1.3)
    axs[0].set_ylabel("BTC 价格\n（FDUSD）")
    axs[1].set_yticks([0, 1], ["v22", "v23 新增"])
    axs[1].set_ylim(-.48, 1.48)
    end = pd.to_datetime(study.END, unit="s", utc=True).tz_convert("Asia/Taipei")
    for i, (col, color) in enumerate([("native_risk_off", "#59676b"), ("incremental", "#b95321")]):
        extended = times.append(pd.DatetimeIndex([end]))
        transitions = np.diff(np.r_[0, native[col].to_numpy(dtype=int), 0])
        for first, last in zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)):
            axs[1].fill_between([extended[first], extended[last]], i-.27, i+.27, color=color, lw=0)
    for ax, strategy, unit in zip(axs[2:], ("grid", "dca"), ("FDUSD", "USDT")):
        action = case[strategy+"_action"]
        for folder, name, color in [
            (SOURCE / "books" / f"{strategy}_A_2bps", "v22", "#627e91"),
            (ROOT / run / "books" / f"{strategy}_{gate}_{action}_2bps", f"v23 {'停买' if action=='pause' else '退出'}", "#b95321")
        ]:
            with np.load(folder / "balances.npz") as book:
                ts = book["ts"]
                sel = ts >= study.NOV
                values = book["BTC_base"][sel] * book["BTC_price"][sel]
                tx = pd.to_datetime(ts[sel], unit="s", utc=True).tz_convert("Asia/Taipei")
                ax.plot(tx, values, label=name, color=color, lw=1.05)
        ax.set_ylabel(f"{strategy.upper()} 持仓\n（{unit}）")
        ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=8)
    for ax in axs:
        for label in study.LEGS:
            start, stop = pd.to_datetime(study.WINDOWS[label], unit="s", utc=True).tz_convert("Asia/Taipei")
            ax.axvspan(start, stop, color="#e0edf6", zorder=-2)
        ax.grid(axis="y", color="#e8ebed")
        ax.spines[["right", "top"]].set_visible(False)
    axs[-1].set_xlim(times.min(), end)
    axs[-1].xaxis.set_major_locator(mdates.DayLocator(interval=3, tz=tz))
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d", tz=tz))
    axs[-1].set_xlabel("台北时间")
    fig.savefig(ROOT / "november_exposure.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--illustrate", choices=(*RUNS, ATTRIBUTION), default=ATTRIBUTION)
    args = parser.parse_args()
    incident_holdings()
    historical_comparison()
    export_weights()
    incident_figure(args.illustrate)
