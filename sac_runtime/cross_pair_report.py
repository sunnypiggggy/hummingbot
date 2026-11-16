"""Read audited frozen-weight cross-market results into a separate local report."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from scripts.crypto_rl_reporting import clean_json

START = pd.Timestamp("2025-10-23T00:00:00Z")
END = pd.Timestamp("2026-10-23T00:00:00Z")
COSTS = {"base": {"fee": .001, "slippage": .0002}, "stress": {"fee": .002, "slippage": .0005}}
GROUPS = {"source_usdt": "原ETH-USDT模型", "native_fdusd": "当前ETH-FDUSD模型"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def reviewed_snapshot(root):
    root = Path(root).resolve()
    rows = read(root / "summary.json")
    protocol, financial, state, complete = (read(root / name) for name in (
        "protocol.json", "financial_audit.json", "state_audit.json", "execution_complete.json"))
    expected = {(g, s, c) for g in GROUPS for s in range(5) for c in COSTS}
    if len(rows) != 20 or {(r["model_group"], r["seed"], r["scenario"]) for r in rows} != expected:
        raise ValueError("Exactly twenty unique paired-model/seed/cost accounts required")
    if not all(a.get("passed") is True for a in (financial, state, complete)):
        raise ValueError("Execution, financial and state audits must pass before presentation")
    if (complete.get("training_performed") is not False or complete.get("protective_stop") is not False
            or complete.get("accounts") != 20 or complete.get("repeats") != 20
            or complete.get("new_daily_decisions") != 14600):
        raise ValueError("This report accepts only frozen-weight, no-protection evaluations")
    independent = read(root / "independent_replay_audit.json")
    runtime_boundary = read(root / "local_runtime_boundary.json")
    if (independent.get("passed") is not True or independent.get("accounts") != 20
            or independent.get("summary_sha256") != sha(root / "summary.json")
            or independent.get("protocol_sha256") != sha(root / "protocol.json")
            or independent.get("all_data_ethfdusd") is not True
            or independent.get("model_source_identity_and_hash_preserved") is not True
            or runtime_boundary.get("unchanged") is not True):
        raise ValueError("Independent real-price/feature replay and local runtime boundary must reconcile")
    pins = {name: sha(root / name) for name in (
        "summary.json", "protocol.json", "financial_audit.json", "state_audit.json", "execution_complete.json",
        "independent_replay_audit.json", "local_runtime_boundary.json")}
    history, months, models = [], [], []
    for row in rows:
        group, seed, cost = row["model_group"], row["seed"], row["scenario"]
        trained = "ETHUSDT" if group == "source_usdt" else "ETHFDUSD"
        if (pd.Timestamp(row["start"]) != START or pd.Timestamp(row["end_exclusive"]) != END
                or row["initial_capital"] != 200 or row.get("protective_stop") is not False
                or row.get("training_performed") is not False or row.get("risk_triggers") != 0
                or row.get("risk_locked") is not False or row.get("filters_enabled") is not True
                or row.get("trained_symbol") != trained or row.get("evaluation_symbol") != "ETHFDUSD"
                or row.get("research_only") is not True):
            raise ValueError("Cross-market identity/scope/protection mismatch: " + row["run_id"])
        case = root / "accounts" / row["run_id"]
        metadata, repeat = read(case / "metadata.json"), read(case / "repeat_audit.json")
        if (metadata.get("protective_stop") is not False or metadata.get("risk_events")
                or metadata.get("fee_rate") != COSTS[cost]["fee"]
                or metadata.get("slippage") != COSTS[cost]["slippage"] or repeat.get("passed") is not True):
            raise ValueError("Account cost/protection/repeat evidence mismatch")
        hourly = pd.read_csv(case / "equity_1h.csv.gz")
        hourly["timestamp"] = pd.to_datetime(hourly.timestamp, utc=True)
        if not pd.DatetimeIndex(hourly.timestamp).equals(pd.date_range(START, END, freq="h", inclusive="left")):
            raise ValueError("Incomplete 8760-hour equity window")
        nav = hourly.equity.to_numpy(dtype=float)
        if len(nav) != 8760 or not np.isfinite(nav).all() or (nav <= 0).any():
            raise ValueError("Invalid reviewed hourly equity")
        drawdown = nav / np.maximum.accumulate(np.r_[200., nav])[1:] - 1
        if abs(nav[-1] / 200 - 1 - row["net_return"]) > 1e-10 or abs(drawdown.min() - row["max_drawdown"]) > 1e-10:
            raise ValueError("Summary does not reconcile with complete hourly equity")
        fills = pd.read_csv(case / "fills.csv")
        if len(fills) != row["fills"] or abs(fills.fee.sum() - row["fees"]) > 1e-9:
            raise ValueError("Summary fee or fill count mismatch")
        for name in ("metadata.json", "summary.json", "repeat_audit.json", "fills.csv", "equity_1h.csv.gz", "execution.json"):
            relative = f"accounts/{row['run_id']}/{name}"
            pins[relative] = sha(case / name)
        if cost == "base":
            models.append({"model_group": group, "label": GROUPS[group], "seed": seed,
                "trained_symbol": trained, "evaluation_symbol": "ETHFDUSD",
                "model_sha256": row["model_sha256"], "research_only": True, "retrained": False})
        if seed == 0:
            history.append({"timestamp": START.isoformat(), "model_group": group, "scenario": cost,
                            "net_return_pct": 0., "drawdown_pct": 0.})
            history.extend({"timestamp": (t + pd.Timedelta(hours=1)).isoformat(), "model_group": group,
                            "scenario": cost, "net_return_pct": float(value / 200 - 1) * 100,
                            "drawdown_pct": float(dd) * 100}
                           for t, value, dd in zip(hourly.timestamp, nav, drawdown))
            monthly = pd.read_csv(case / "monthly_returns.csv")
            months.extend({**r, "model_group": group, "scenario": cost} for r in monthly.to_dict("records"))
    statistics, differences = [], []
    for group in GROUPS:
        for cost in COSTS:
            frame = pd.DataFrame([r for r in rows if r["model_group"] == group and r["scenario"] == cost])
            statistics.append({"model_group": group, "scenario": cost, "label": GROUPS[group], "seeds": 5,
                "positive_seeds": int((frame.net_return > 0).sum()), "median_return": float(frame.net_return.median()),
                "min_return": float(frame.net_return.min()), "max_return": float(frame.net_return.max()),
                "std_return": float(frame.net_return.std(ddof=1)), "median_dd": float(frame.max_drawdown.median()),
                "worst_dd": float(frame.max_drawdown.min())})
    for seed in range(5):
        for cost in COSTS:
            source = next(r for r in rows if (r["model_group"], r["seed"], r["scenario"]) == ("source_usdt", seed, cost))
            native = next(r for r in rows if (r["model_group"], r["seed"], r["scenario"]) == ("native_fdusd", seed, cost))
            differences.append({"seed": seed, "scenario": cost, "source_return": source["net_return"],
                "native_return": native["net_return"], "source_dd": source["max_drawdown"],
                "native_dd": native["max_drawdown"], "return_difference_pp": (source["net_return"] - native["net_return"]) * 100,
                "drawdown_reduction_pp": (abs(native["max_drawdown"]) - abs(source["max_drawdown"])) * 100})
    common = {"label": "原ETH-USDT冻结SAC权重与当前ETH-FDUSD权重，在相同真实ETH-FDUSD市场的配对研究", "classification": "modeled",
        "timezone": "UTC", "period": {"start": START.isoformat(), "end": END.isoformat()},
        "metricDefinitions": [
            {"label": "扣费收益", "definition": "每独立200 FDUSD账户的期末现金加ETH市值/200-1；已扣模拟taker费用及不利滑点。", "componentIds": ["cp-primary", "cp-paired", "cp-return", "cp-stats"]},
            {"label": "最大回撤", "definition": "含初始200 FDUSD，使用全部8760个小时收盘权益相对历史高点的最大跌幅；表内显示绝对值。", "componentIds": ["cp-primary", "cp-paired", "cp-dd", "cp-stats"]},
            {"label": "收益变化", "definition": "同seed同成本的原USDT模型在FDUSD上的收益减当前FDUSD模型收益，以百分点表示。", "componentIds": ["cp-paired"]}],
        "caveats": ["这不是旧ETH-USDT回测收益；两模型均在真实ETH-FDUSD行情上重新评估。",
            "只加载冻结模型推理，未重新训练或年度挑seed；seed0为预定主对照。",
            "主成本单边手续费0.10%、滑点0.02%；压力0.20%、0.05%。不是maker免手续费成交研究。",
            "每账户独立200 FDUSD，保留最小订单/数量取整、最高95%币仓、5%现金目标；无10%硬保护，SAC自身买卖仍保留。",
            "迁移模型仍标为ETH-USDT训练，仅为研究用途；不是通过改名获得ETH-FDUSD实盘授权。",
            "当前过滤器作为明确历史研究假设，未完整重建历史规则。市场此前已被观察，这不是新盲测。",
            "未修改交易容器配置、未启用实盘或部署OCI。"]}
    queries = {}
    def query(identity, data, files, method):
        source = deepcopy(common)
        source.update(files=[str(root / name) for name in files],
                      fileHashes={str(root / name): sha(root / name) for name in files}, executedAt=financial.get("at"))
        queries[identity] = {"rows": clean_json(data), "source": source, "methods": [{"language": "text", "code": method}]}
    query("account_summary", rows, ["summary.json", "financial_audit.json"], "Twenty fresh paired accounts: two frozen model families × seeds0..4 × base/stress, each independently200FDUSD and each repeated. Same ETHFDUSD observations and execution ledger.")
    query("paired_comparison", differences, ["summary.json"], "Exact same seed and cost comparisons. Return delta in percentage points = transferred USDT policy minus nativeFDUSD policy. No annual winner selection.")
    query("seed_statistics", statistics, ["summary.json"], "Five fixed seeds per model family/cost; descriptive median, range, sample standard deviation, positive-seed count. Same market, not independent market samples.")
    query("equity_history", history, [f"accounts/{g}_seed0_{c}/equity_1h.csv.gz" for g in GROUPS for c in COSTS], "Predeclaredseed0 only. All8760hourly closes plus initial200 used. Values plotted at actual completed hour end; drawdown recomputed from entire hourly path.")
    query("monthly_returns", months, [f"accounts/{g}_seed0_{c}/monthly_returns.csv" for g in GROUPS for c in COSTS], "Saved compound monthly equity returns for fixedseed0; first and last months are partial within the fixed365-daywindow.")
    query("model_identity", models, ["protocol.json", "summary.json"], "Original trained-symbol identity and SHA-256 remain unchanged. Different evaluation symbol explicitly marked research-only; no checkpoint identity rewrite or training.")
    query("audit_evidence", [{"item": "实际账户及各自重复", "count": 20, "passed": True},
          {"item": "财务账本独立核验", "count": 20, "passed": financial["passed"]},
          {"item": "冻结权重、无保护及状态核验", "count": 20, "passed": state["passed"]},
          {"item": "独立真实FDUSD价格及13项特征回读", "count": 20, "passed": independent["passed"]}],
          ["financial_audit.json", "state_audit.json", "execution_complete.json", "independent_replay_audit.json", "local_runtime_boundary.json"],
          "Require completed execution/financial/state audits plus independent replay:175200 actualFDUSD hourly valuations,7300 observations,3423 fills. Independent summary/protocol hashes must match current files. Runtime boundary unchanged. Report independently rereads hourly return,MDD,fees,fillcounts.")
    snapshot = {"surface": "report", "status": "reviewed", "buildStatus": "complete",
        "title": "ETH-FDUSD：原USDT SAC模型与当前模型的365天对照", "generatedAt": datetime.now(timezone.utc).isoformat(),
        "filters": [], "queries": queries, "report": {"asOf": "2026-10-22", "scope": "eth_usdt_sac_on_fdusd_365d",
            "studyConfig": protocol, "protectiveStop": False, "trainingPerformed": False,
            "researchOnly": True, "defaultStopped": True, "makerAnnualValidated": False, "liveAuthorization": False}}
    return snapshot, {"input_sha256": pins, "root": str(root), "accounts": 20, "repeats": 20,
                      "financial_audit": financial, "state_audit": state, "execution_complete": complete,
                      "independent_replay_audit": independent, "local_runtime_boundary": runtime_boundary}


def build_report(root, *, build_mode="wsl", wsl_node=None):
    from scripts.btceth_rl_report_app import DataRuntime, host_path
    root = Path(root).resolve()
    snapshot, inputs = reviewed_snapshot(root)
    destination = root / "report"
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / "reviewed_snapshot.json", snapshot)
    write(destination / "report_input_manifest.json", inputs)
    project = destination / "report_app"
    owner = project / ".cross-pair-authoring.json"
    if project.exists() and not owner.exists():
        raise FileExistsError("Preserve unrelated report authoring directory")
    if owner.exists():
        for name, expected in read(owner)["authored_sha256"].items():
            if sha(project / name) != expected:
                raise RuntimeError("Preserve edited report: " + name)
    runtime = DataRuntime(build_mode=build_mode, wsl_node=wsl_node)
    prep = (runtime.run("data-app.mjs", "prepare", "--project-dir", project, cwd=destination) if project.exists() else
            runtime.run("prepare-data-app.mjs", "--surface", "report", "--output", project,
                        "--snapshot", destination / "reviewed_snapshot.json", cwd=destination))
    if "src/content/" not in (project / "AGENTS.md").read_text(encoding="utf-8"):
        raise RuntimeError("Unexpected Data authoring boundary")
    docs = prep["documentation"]
    host_path(docs["entryPoint"]).read_text(encoding="utf-8")
    for name in ("narrative/reports.md", "charts/charts.md", "tables/tables.md", "controls/controls.md", "sources/sources.md"):
        (host_path(docs["referenceRoot"]) / name).read_text(encoding="utf-8")
    prepared = read(project / "src/data.json")
    snapshot["id"] = prepared["id"]
    if "legacyPresentationTitle" in prepared:
        snapshot["legacyPresentationTitle"] = prepared["legacyPresentationTitle"]
    write(project / "src/data.json", snapshot)
    targets = {Path(__file__).with_suffix(".jsx"): project / "src/content/report/ReportContent.jsx",
               Path(__file__).with_suffix(".css"): project / "src/content/report/cross-pair-report.css"}
    for source, target in targets.items():
        shutil.copyfile(source, target)
    write(owner, {"scope": "cross-pair-365d", "authored_sha256": {p.relative_to(project).as_posix(): sha(p) for p in targets.values()}})
    build = runtime.run("data-app.mjs", "build", "--project-dir", project, "--separate-data", cwd=destination)
    exported = project / ".data-app-offline/exports/cross-pair-365d.html"
    export = runtime.run("data-app.mjs", "export-html", "--project-dir", project, "--output", exported, cwd=destination)
    shutil.copyfile(exported, destination / "report.html")
    receipt = {"built": True, "published": False, "html_path": str(destination / "report.html"),
        "html_sha256": sha(destination / "report.html"), "preview_path": str(project / "dist/index.html"),
        "reviewed_sha256": sha(destination / "reviewed_snapshot.json"), "build": build, "export": export}
    write(destination / "report_build.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--build-mode", choices=("native", "wsl"), default="wsl")
    parser.add_argument("--wsl-node")
    args = parser.parse_args()
    print(json.dumps(build_report(args.root, build_mode=args.build_mode, wsl_node=args.wsl_node), ensure_ascii=False))
