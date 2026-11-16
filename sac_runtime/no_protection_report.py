"""Build a separate, audited 365-day report; never edits earlier results or runtime."""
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


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def reviewed_snapshot(root, original_root):
    root, original_root = Path(root).resolve(), Path(original_root).resolve()
    rows = read(root / "summary.json")
    protocol, financial, state, complete = (read(root / name) for name in (
        "protocol.json", "financial_audit.json", "state_audit.json", "execution_complete.json"))
    if len(rows) != 10 or {(r["seed"], r["scenario"]) for r in rows} != {(s, c) for s in range(5) for c in COSTS}:
        raise ValueError("Exactly ten unique five-seed/cost no-protection accounts required")
    if not financial.get("passed") or not state.get("passed"):
        raise ValueError("Financial and unchanged-model/state audits must pass before presentation")
    if (complete.get("passed") is not True or complete.get("accounts") != 10 or complete.get("repeats") != 10
            or complete.get("new_daily_decisions") != 7300 or complete.get("training_performed") is not False
            or complete.get("protective_stop") is not False or complete.get("original_inputs_unchanged") is not True):
        raise ValueError("The ten fresh accounts and ten365-day repeats must actually be complete")
    pins = {name: sha(root / name) for name in ("summary.json", "protocol.json", "financial_audit.json", "state_audit.json", "execution_complete.json")}
    history, months = [], []
    for row in rows:
        if (pd.Timestamp(row["start"]) != START or pd.Timestamp(row["end_exclusive"]) != END
                or row["initial_capital"] != 200 or row.get("protective_stop") is not False
                or row.get("training_performed") is not False or row.get("risk_triggers") != 0
                or row.get("risk_locked") is not False or row.get("filters_enabled") is not True
                or row.get("variant") != "filters_no_protection"):
            raise ValueError("Scope/date/capital/protection identity mismatch: " + row["run_id"])
        case = root / "accounts" / row["run_id"]
        metadata, repeat = read(case / "metadata.json"), read(case / "repeat_audit.json")
        if metadata.get("protective_stop") is not False or metadata.get("risk_events"):
            raise ValueError("Protected execution cannot appear in the new main comparison")
        if metadata.get("fee_rate") != COSTS[row["scenario"]]["fee"] or metadata.get("slippage") != COSTS[row["scenario"]]["slippage"]:
            raise ValueError("Cost schedule differs from the approved taker research")
        if repeat.get("passed") is not True:
            raise ValueError("Each rerun must have a matching independent repeat")
        hourly = pd.read_csv(case / "equity_1h.csv.gz")
        hourly["timestamp"] = pd.to_datetime(hourly.timestamp, utc=True)
        expected = pd.date_range(START, END, freq="h", inclusive="left")
        if not pd.DatetimeIndex(hourly.timestamp).equals(expected) or len(hourly) != 8760:
            raise ValueError("Incomplete hourly equity window")
        nav = hourly.equity.to_numpy(dtype=float)
        if not np.isfinite(nav).all() or (nav <= 0).any():
            raise ValueError("Invalid reviewed hourly equity")
        drawdown = nav / np.maximum.accumulate(np.r_[200., nav])[1:] - 1
        if abs(nav[-1] / 200 - 1 - row["net_return"]) > 1e-10 or abs(drawdown.min() - row["max_drawdown"]) > 1e-10:
            raise ValueError("Summary does not reconcile with full hourly equity")
        fills = pd.read_csv(case / "fills.csv")
        if len(fills) != row["fills"] or abs(fills.fee.sum() - row["fees"]) > 1e-9:
            raise ValueError("Summary fee or fill count mismatch")
        for name in ("metadata.json", "summary.json", "repeat_audit.json", "fills.csv", "equity_1h.csv.gz"):
            relative = f"accounts/{row['run_id']}/{name}"
            pins[relative] = sha(case / name)
        if row["seed"] == 0:
            history.append({"timestamp": START.isoformat(), "scenario": row["scenario"], "net_return_pct": 0., "drawdown_pct": 0.})
            history.extend({"timestamp": (t + pd.Timedelta(hours=1)).isoformat(), "scenario": row["scenario"],
                            "net_return_pct": float(value / 200 - 1) * 100, "drawdown_pct": float(dd) * 100}
                           for t, value, dd in zip(hourly.timestamp, nav, drawdown))
            monthly = pd.read_csv(case / "monthly_returns.csv")
            months.extend({**r, "scenario": row["scenario"]} for r in monthly.to_dict("records"))
    old_rows = [r for r in read(original_root / "summary.json") if r.get("cohort") == "historical"
                and r.get("phase") == "evaluation" and r.get("variant") == "filters_protection10"]
    if len(old_rows) != 10:
        raise ValueError("Explicit old protected comparison requires ten original accounts")
    old = []
    for previous in old_rows:
        new = next(r for r in rows if (r["seed"], r["scenario"]) == (previous["seed"], previous["scenario"]))
        old.append({"seed": new["seed"], "scenario": new["scenario"], "new_return": new["net_return"],
                    "new_dd": new["max_drawdown"], "old_return": previous["net_return"], "old_dd": previous["max_drawdown"],
                    "return_difference_pp": (new["net_return"] - previous["net_return"]) * 100,
                    "old_risk_triggers": previous["risk_triggers"], "historical_reference": True,
                    "old_run_id": previous["run_id"], "old_source_sha256": sha(original_root / "accounts" / previous["run_id"] / "summary.json")})
    stats = []
    for cost in COSTS:
        group = pd.DataFrame([r for r in rows if r["scenario"] == cost])
        stats.append({"scenario": cost, "seeds": 5, "positive_seeds": int((group.net_return > 0).sum()),
                      "median_return": float(group.net_return.median()), "min_return": float(group.net_return.min()),
                      "max_return": float(group.net_return.max()), "std_return": float(group.net_return.std(ddof=1)),
                      "median_dd": float(group.max_drawdown.median()), "worst_dd": float(group.max_drawdown.min())})
    common = {"label": "真实ETH-FDUSD历史、原冻结SAC模型、无10%保护的独立200 FDUSD回测", "classification": "modeled",
        "timezone": "UTC", "period": {"start": START.isoformat(), "end": END.isoformat()},
        "metricDefinitions": [{"label": "扣费收益", "definition": "期末现金加ETH市值除以独立初始200 FDUSD减1；已扣模拟taker费用及滑点。", "componentIds": ["np-main", "np-return", "np-stats", "np-old"]},
            {"label": "最大回撤", "definition": "包括初始200 FDUSD，以8760个完整小时收盘权益对历史高点的跌幅计算；表中展示绝对跌幅。", "componentIds": ["np-main", "np-dd", "np-stats", "np-old"]}],
        "caveats": ["这不是maker全年收益，模拟成交按taker成本处理。", "主成本单边手续费0.10%、不利滑点0.02%；压力成本0.20%、0.05%。",
                    "仅移除回测中的10%净值保护与触发锁定；SAC自身减仓/退出和最小订单过滤器保留。", "未重训或更换seed；seed0在原训练前固定。",
                    "历史过滤器使用明确声明的当前规则假设，未完整重建历史过滤器。", "模型及365天市场此前已被研究观察，此次重跑不是新的盲测。",
                    "未修改本地交易容器的10%保护设置；容器保持STOPPED，未部署OCI、未发送实盘订单。"]}
    queries = {}
    def query(identity, data, files, method, *, original=False):
        source = deepcopy(common)
        base = original_root if original else root
        source.update(files=[str(base / name) for name in files], fileHashes={str(base / name): sha(base / name) for name in files},
                      executedAt=financial.get("at", complete.get("at")), evidenceKind="historical-reference" if original else "new-rerun")
        queries[identity] = {"rows": clean_json(data), "source": source, "methods": [{"language": "text", "code": method}]}
    query("account_summary", rows, ["summary.json", "financial_audit.json"], "Ten newly executed independent accounts: seeds0..4 × base/stress; protectionFalse; no retraining; exact365UTCdays. Summary matches fills and all8760hourlyvaluations.")
    query("seed_statistics", stats, ["summary.json"], "Five predeclared seeds; descriptive median/range/std and positive count, denominator5; not independent market samples.")
    query("equity_history", history, [f"accounts/historical_evaluation_seed0_{cost}_filters_no_protection/equity_1h.csv.gz" for cost in COSTS], "Fixedseed0; every hourly close displayed at its actual hour end; drawdown uses initial200 and all completed hourly values.")
    query("monthly_returns", months, [f"accounts/historical_evaluation_seed0_{cost}_filters_no_protection/monthly_returns.csv" for cost in COSTS], "Saved compound monthly equity returns; boundary October months are partial according to the fixed365daywindow.")
    query("old_protected_comparison", old, ["summary.json"], "Historical protected account results only; not rerun in this study. Matched same seed,cost,model,marketwindow. Percentage-point difference=new no-protection return minus old protected return.", original=True)
    query("audit_evidence", [{"item": "新执行账户及独立重复", "count": 10, "passed": True},
          {"item": "逐笔财务核验", "count": 10, "passed": financial["passed"]},
          {"item": "模型、状态与规则核验", "count": 10, "passed": state["passed"]}],
          ["financial_audit.json", "state_audit.json", "execution_complete.json"], "Require explicit completed successful financial and state audits. Incomplete artifacts fail report generation; no placeholder success.")
    snapshot = {"surface": "report", "status": "reviewed", "buildStatus": "complete", "title": "ETH-FDUSD SAC：取消10%保护后的365天回测",
        "generatedAt": datetime.now(timezone.utc).isoformat(), "filters": [], "queries": queries,
        "report": {"asOf": "2026-10-22", "scope": "eth_fdusd_sac_no_protection_365d", "studyConfig": protocol,
                   "protectiveStop": False, "trainingPerformed": False, "defaultStopped": True, "makerAnnualValidated": False, "liveAuthorization": False}}
    return snapshot, {"new_input_sha256": pins, "old_summary_sha256": sha(original_root / "summary.json"),
                      "original_root": str(original_root), "new_root": str(root), "counts": {"accounts": 10, "repeats": 10},
                      "financial_audit": financial, "state_audit": state}


def build_report(root, original_root, *, build_mode="wsl", wsl_node=None):
    from scripts.btceth_rl_report_app import DataRuntime, host_path
    root = Path(root).resolve()
    snapshot, inputs = reviewed_snapshot(root, original_root)
    destination = root / "report"
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / "reviewed_snapshot.json", snapshot)
    write(destination / "report_input_manifest.json", inputs)
    project = destination / "report_app"
    owner = project / ".no-protection-authoring.json"
    if project.exists() and not owner.exists():
        raise FileExistsError("Preserve unrelated report authoring directory")
    if owner.exists():
        for name, expected in read(owner)["authored_sha256"].items():
            if sha(project / name) != expected:
                raise RuntimeError("Preserve edited presentation: " + name)
    runtime = DataRuntime(build_mode=build_mode, wsl_node=wsl_node)
    prep = (runtime.run("data-app.mjs", "prepare", "--project-dir", project, cwd=destination) if project.exists() else
            runtime.run("prepare-data-app.mjs", "--surface", "report", "--output", project,
                        "--snapshot", destination / "reviewed_snapshot.json", cwd=destination))
    if "src/content/" not in (project / "AGENTS.md").read_text(encoding="utf-8"):
        raise RuntimeError("Unexpected Data authoring boundary")
    docs = prep["documentation"]
    host_path(docs["entryPoint"]).read_text(encoding="utf-8")
    refs = host_path(docs["referenceRoot"])
    for name in ("narrative/reports.md", "charts/charts.md", "tables/tables.md", "controls/controls.md", "sources/sources.md"):
        (refs / name).read_text(encoding="utf-8")
    prepared = read(project / "src/data.json")
    snapshot["id"] = prepared["id"]
    if "legacyPresentationTitle" in prepared:
        snapshot["legacyPresentationTitle"] = prepared["legacyPresentationTitle"]
    write(project / "src/data.json", snapshot)
    targets = {Path(__file__).with_suffix(".jsx"): project / "src/content/report/ReportContent.jsx",
               Path(__file__).with_suffix(".css"): project / "src/content/report/no-protection-report.css"}
    for source, target in targets.items():
        shutil.copyfile(source, target)
    write(owner, {"scope": "no-protection-365d", "authored_sha256": {p.relative_to(project).as_posix(): sha(p) for p in targets.values()}})
    build = runtime.run("data-app.mjs", "build", "--project-dir", project, "--separate-data", cwd=destination)
    exported = project / ".data-app-offline/exports/no-protection-365d.html"
    export = runtime.run("data-app.mjs", "export-html", "--project-dir", project, "--output", exported, cwd=destination)
    shutil.copyfile(exported, destination / "report.html")
    receipt = {"rendered": True, "published": False, "html_path": str(destination / "report.html"),
               "html_sha256": sha(destination / "report.html"), "preview_path": str(project / "dist/index.html"),
               "reviewed_sha256": sha(destination / "reviewed_snapshot.json"), "build": build, "export": export}
    write(destination / "report_build.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--original-root", type=Path, default=Path("results/backtests/eth_fdusd_sac_200_20261031"))
    parser.add_argument("--build-mode", choices=("native", "wsl"), default="wsl")
    parser.add_argument("--wsl-node")
    args = parser.parse_args()
    print(json.dumps(build_report(args.root, args.original_root, build_mode=args.build_mode, wsl_node=args.wsl_node), ensure_ascii=False))
