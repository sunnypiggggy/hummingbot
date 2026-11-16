"""Reviewed report for one explicitly selected frozen SAC policy; no inference."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from sac_runtime.data import sha
from scripts.crypto_rl_reporting import clean_json


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def reviewed_snapshot(root):
    root = Path(root).resolve()
    protocol, complete = read(root / "protocol.json"), read(root / "execution_complete.json")
    independent = read(root / "independent_financial_audit.json")
    summaries = read(root / "summary.json")
    if isinstance(summaries, dict):
        summaries = summaries["rows"]
    if len(summaries) != 38 or not complete.get("passed") or not independent.get("passed"):
        raise ValueError("All 38 completed and independently audited cases are required")
    for receipt in (complete, independent):
        if (receipt["protocol_sha256"] != sha(root/"protocol.json") or
                receipt["summary_sha256"] != sha(root/"summary.json")):
            raise ValueError("Audit must identify these exact protocol and summary bytes")
    if independent["baseline_summary_sha256"] != sha(root/"baseline_summary.json"):
        raise ValueError("Audited baseline inputs changed")
    baselines = read(root / "baseline_summary.json")
    if isinstance(baselines, dict):
        baselines = baselines["rows"]
    cases = {c.get("id", c.get("run_id")): c for c in protocol["cases"]}
    if len(cases) != 38 or {r.get("run_id", r.get("id")) for r in summaries} != set(cases) or len(baselines) != 76:
        raise ValueError("The frozen case matrix must contain exactly 38 distinct cases")
    evidence = ["protocol.json", "execution_complete.json", "summary.json", "baseline_summary.json", "independent_financial_audit.json"]
    rows, history, months, rolling = [], [], [], []
    for summary in summaries:
        identity = summary.get("run_id", summary.get("id"))
        case = cases[identity]
        folder = root / "accounts" / identity
        capital = float(case["capital"])
        start, end = pd.Timestamp(case["start"]), pd.Timestamp(case["end_exclusive"])
        hourly = pd.read_csv(folder / "equity_1h.csv.gz", float_precision="round_trip")
        hourly["timestamp"] = pd.to_datetime(hourly.timestamp, utc=True)
        expected = pd.date_range(start, end, freq="h", inclusive="left")
        if not pd.DatetimeIndex(hourly.timestamp).equals(expected):
            raise ValueError("Incomplete account: " + identity)
        nav = hourly.equity.to_numpy(dtype=float)
        dd = nav / np.maximum.accumulate(np.r_[capital, nav])[1:] - 1
        if not np.isfinite(nav).all() or (nav <= 0).any():
            raise ValueError("Invalid positive NAV: " + identity)
        if abs(nav[-1]/capital-1-summary["net_return"]) > 1e-10 or abs(dd.min()-summary["max_drawdown"]) > 1e-10:
            raise ValueError("Summary and curve disagree: " + identity)
        window = case.get("window", identity.split("__")[1] if "__" in identity else case.get("period_role"))
        matching = [b for b in baselines if b.get("case_id", b.get("parent_run_id", b.get("source_run_id"))) == identity]
        hold = next((b for b in matching if b.get("strategy", b.get("baseline")) in ("buy_hold95", "hold95", "buy_hold_95")), None)
        if hold is None:
            raise ValueError("Missing cost-matched 95% buy-and-hold baseline: " + identity)
        row = dict(summary, run_id=identity, symbol=case["symbol"], quote="FDUSD" if case["symbol"].endswith("FDUSD") else "USDT",
                   window=window, scenario=case["scenario"], capital=capital, days=(end-start).days,
                   period_role=case["period_role"], start=start.isoformat(), end_exclusive=end.isoformat(),
                   date_range=start.strftime("%Y-%m-%d")+" → "+end.strftime("%Y-%m-%d"),
                   hold_return=hold["net_return"], hold_dd=hold["max_drawdown"], excess_return=summary["net_return"]-hold["net_return"])
        rows.append(row)
        evidence.extend([f"accounts/{identity}/equity_1h.csv.gz", f"accounts/{identity}/repeat_audit.json"])
        if capital != 200 or case["symbol"] == "BTCUSDT":
            continue
        boundary = pd.read_csv(folder / "boundary_equity.csv", float_precision="round_trip")
        boundary["timestamp"] = pd.to_datetime(boundary.timestamp, utc=True)
        if not pd.DatetimeIndex(boundary.timestamp).equals(pd.date_range(start, end, freq="D")):
            raise ValueError("Incomplete daily boundaries: " + identity)
        if abs(boundary.equity.iloc[0]-capital)>1e-10 or abs(boundary.equity.iloc[-1]-nav[-1])>1e-10:
            raise ValueError("Initial/final daily NAV mismatch")
        # Day-end curves, but drawdowns retain each day's final full-hour running peak.
        running_peak = np.maximum.accumulate(np.r_[capital, nav])[1:]
        for index, item in enumerate(boundary.itertuples(index=False)):
            point_dd = 0. if index == 0 else float(item.equity/running_peak[index*24-1]-1)
            history.append({"run_id": identity, "symbol": case["symbol"], "window": window, "scenario": case["scenario"],
                            "timestamp": item.timestamp.isoformat(), "equity": item.equity,
                            "return_pct": (item.equity/capital-1)*100, "drawdown_pct": point_dd*100})
        monthly = pd.read_csv(folder / "monthly_returns.csv")
        if abs(np.prod(1+monthly["return"])-1-summary["net_return"])>1e-9:
            raise ValueError("Monthly returns do not reconcile")
        for item in monthly.to_dict("records"):
            months.append(dict(item, row_id=identity+"_"+str(item["month"]), run_id=identity, symbol=case["symbol"], window=window, scenario=case["scenario"]))
        if window == "extended":
            # A slice inherits the original account inventory/DD. It is not a reset-policy backtest.
            for day in range(90, len(boundary)):
                begin = day-90
                segment = nav[begin*24:day*24]
                initial = float(boundary.equity.iloc[begin])
                segment_dd = segment / np.maximum.accumulate(np.r_[initial, segment])[1:] - 1
                rolling.append({"run_id": identity, "symbol": case["symbol"], "scenario": case["scenario"],
                                "start": boundary.timestamp.iloc[begin].isoformat(), "end_exclusive": boundary.timestamp.iloc[day].isoformat(),
                                "return": boundary.equity.iloc[day]/initial-1, "max_drawdown": float(segment_dd.min())})
    common = {"kind": "local-research", "title": "冻结ETHUSDT SAC seed3扩大历史测试", "population": "One fixed previously selected policy, 38 independent account configurations, each deterministic model run repeated",
              "timeRange": "UTC [2025-01-01,2026-10-31); individual case boundaries are explicit",
              "metricDefinitions": [
                  {"label": "扣成本收益", "definition": "期末现金和真实币仓市值/独立期初资金−1；已扣场景手续费和不利滑点，不强制期末平仓。", "componentIds": ["ex-main", "ex-cost", "ex-transfer", "ex-capital", "ex-return", "ex-months", "ex-rolling"]},
                  {"label": "最大回撤", "definition": "含期初资金和所有小时收盘估值的历史高点跌幅；表内显示绝对值。日线展示可能略过小时谷值。", "componentIds": ["ex-main", "ex-cost", "ex-transfer", "ex-capital", "ex-dd", "ex-rolling"]},
                  {"label": "滚动90天", "definition": "从668天连续账户路径切片，继承既有仓位和模型状态；相互重叠，不是独立重置或独立市场样本。", "componentIds": ["ex-rolling"]}],
              "caveats": ["seed3由已观察年度收益选中，本轮不重训且不再按扩测结果选其他seed。验证及原测试均已被观察，不能称新盲测。",
                          "模型实际形成于2026-10-30；新增8天是历史窗口扩展，大部分早于模型形成，不能称实时前瞻。",
                          "零手续费为条件假设。假设00UTC卖/01UTC买全额成交，不含maker排队和未成交率，不能推定真实maker年收益。",
                          "不同quote分别记账，禁止将USDT和FDUSD余额相加。BTC是原ETH模型跨资产探索，模型身份不变。",
                          "不相加重叠窗口收益。8天只报区间收益/回撤，不以CAGR或Sharpe推断长期表现。",
                          "绝大多数账户200，各两份10000资金对照明确单列；所有账户无10%保护，现货最高95%目标币仓。"]}
    queries = {}
    def query(key, items, method, paths=None):
        source = deepcopy(common)
        selected = list(dict.fromkeys(paths or evidence[:5]))
        source.update(files=[str(root/p) for p in selected], fileHashes={str(root/p): sha(root/p) for p in selected})
        queries[key] = {"rows": clean_json(items), "source": source, "methods": [{"language": "text", "code": method}]}
    query("account_summary", rows, "38 frozen cases; all use the original ETHUSDT SAC seed3 tensors. Cost-matched hold95 excess is a difference in simple returns, not a combined quote-currency portfolio.")
    query("equity_history", history, "Initial capital plus all daily boundary NAVs. Return computed from original capital, DD from running full-hour peak; headline MDD independently recomputed from all hours.", evidence)
    query("monthly_returns", months, "Compound calendar-month returns reconciled to each complete case, with partial boundary months labeled by the case window.")
    query("rolling90", rolling, "Every complete 90-day subwindow of the same continuous668-day path; cumulative return and local hourly MDD, no model reset. Overlapping windows are descriptive, not independent trials.")
    query("audit_evidence", [{"item": "冻结账户", "count": 38, "passed": True}, {"item": "完整确定性复跑", "count": 38, "passed": True}, {"item": "独立价格与账本核验", "count": 38, "passed": True}], "Execution receipt and independent financial replay must both pass; original 365-day FDUSD four-cost financial fingerprints must match.")
    return {"surface": "report", "status": "reviewed", "buildStatus": "complete", "title": "SAC seed3：扩大测试后是否仍然有效", "generatedAt": datetime.now(timezone.utc).isoformat(), "filters": [], "queries": queries,
            "report": {"asOf": "2026-10-30", "scope": "eth_sac_seed3_expanded_20261101", "studyConfig": protocol, "researchOnly": True, "trainingPerformed": False, "makerAnnualValidated": False}}, {"accounts": 38, "protocol_sha256": sha(root/"protocol.json"), "summary_sha256": sha(root/"summary.json"), "independent_audit_sha256": sha(root/"independent_financial_audit.json")}


def build_report(root, *, build_mode="wsl", wsl_node=None):
    from scripts.btceth_rl_report_app import DataRuntime, host_path
    root = Path(root).resolve()
    snapshot, inputs = reviewed_snapshot(root)
    destination = root / "report"
    destination.mkdir(parents=True, exist_ok=True)
    write(destination/"reviewed_snapshot.json", snapshot)
    write(destination/"report_input_manifest.json", inputs)
    project = destination/"report_app"
    owner = project/".expanded-authoring.json"
    if project.exists() and not owner.exists():
        raise FileExistsError("Preserve unrelated report source")
    if owner.exists():
        for name, expected in read(owner)["authored_sha256"].items():
            if sha(project/name) != expected:
                raise RuntimeError("Preserve independently edited report: "+name)
    runtime = DataRuntime(build_mode=build_mode, wsl_node=wsl_node)
    prep = (runtime.run("data-app.mjs", "prepare", "--project-dir", project, cwd=destination) if project.exists() else
            runtime.run("prepare-data-app.mjs", "--surface", "report", "--output", project, "--snapshot", destination/"reviewed_snapshot.json", cwd=destination))
    if "src/content/" not in (project/"AGENTS.md").read_text(encoding="utf-8"):
        raise RuntimeError("Unexpected Data authoring boundary")
    docs = prep["documentation"]
    host_path(docs["entryPoint"]).read_text(encoding="utf-8")
    for name in ("narrative/reports.md", "charts/charts.md", "tables/tables.md", "controls/controls.md", "sources/sources.md"):
        (host_path(docs["referenceRoot"])/name).read_text(encoding="utf-8")
    prepared = read(project/"src/data.json")
    snapshot["id"] = prepared["id"]
    if "legacyPresentationTitle" in prepared:
        snapshot["legacyPresentationTitle"] = prepared["legacyPresentationTitle"]
    write(project/"src/data.json", snapshot)
    targets = {Path(__file__).with_suffix(".jsx"): project/"src/content/report/ReportContent.jsx", Path(__file__).with_suffix(".css"): project/"src/content/report/expanded-report.css"}
    for source, target in targets.items():
        shutil.copyfile(source, target)
    write(owner, {"scope": "expanded-seed3", "authored_sha256": {p.relative_to(project).as_posix(): sha(p) for p in targets.values()}})
    build = runtime.run("data-app.mjs", "build", "--project-dir", project, "--separate-data", cwd=destination)
    exported = project/".data-app-offline/exports/seed3-expanded.html"
    export = runtime.run("data-app.mjs", "export-html", "--project-dir", project, "--output", exported, cwd=destination)
    shutil.copyfile(exported, destination/"report.html")
    receipt = {"built": True, "published": False, "html_path": str(destination/"report.html"), "html_sha256": sha(destination/"report.html"), "build": build, "export": export}
    write(destination/"report_build.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--build-mode", choices=("native", "wsl"), default="wsl")
    parser.add_argument("--wsl-node")
    args = parser.parse_args()
    print(json.dumps(build_report(args.root, build_mode=args.build_mode, wsl_node=args.wsl_node), ensure_ascii=False))
