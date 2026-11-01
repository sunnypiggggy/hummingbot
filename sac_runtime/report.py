"""Audit-gated, local, offline-capable ETHFDUSD SAC report. Never publishes."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from sac_runtime.data import now, sha, write_json
from sac_runtime.report_audit import financial_readback, read, runtime_action_audit
from scripts.crypto_rl_reporting import clean_json


def reviewed_snapshot(root):
    root = Path(root)
    rows, history, monthly, models, audit = financial_readback(root)
    frame = pd.DataFrame(rows)
    statistics = []
    for key, group in frame.groupby(["cohort", "phase", "scenario", "variant"], sort=True):
        if len(group) != 5 or set(group.seed) != set(range(5)):
            raise ValueError("Every stability comparison requires all five predeclared seeds")
        statistics.append(dict(zip(("cohort", "phase", "scenario", "variant"), key)) | {
            "median_return": float(group.net_return.median()), "min_return": float(group.net_return.min()),
            "max_return": float(group.net_return.max()), "std_return": float(group.net_return.std(ddof=1)),
            "median_dd": float(group.max_drawdown.median()), "worst_dd": float(group.max_drawdown.min()),
            "positive_seeds": int((group.net_return>0).sum()), "seeds": 5})
    pins = dict(audit["input_sha256"])
    pins["financial_audit.json"] = sha(root / "financial_audit.json")
    runtime = read(root / "runtime_action_audit.json") if (root / "runtime_action_audit.json").exists() else None
    if runtime:
        pins["runtime_action_audit.json"] = sha(root / "runtime_action_audit.json")
    audit_rows = [{"audit": "120账户现金/库存/费用独立重放", "passed": True,
                   "accounts": 120, "repeat_audits": 120, "models": 10, "checks": audit["checks"]},
                  {"audit": "实际评估观测/边界CPU与GPU动作核验", "passed": bool(runtime and runtime["passed"]),
                   "accounts": None, "repeat_audits": None, "models": runtime["models"] if runtime else None,
                   "checks": sum(r["actual_evaluation_observations"]+3 for r in runtime["records"]) if runtime else None}]
    common = {"label": "独立200 FDUSD的ETH-FDUSD SAC训练与保守成交研究", "classification": "modeled",
        "timezone": "UTC", "period": {"start": "2024-02-21", "end": "2026-10-31"},
        "caveats": ["原365天市场已被观察，不是新的盲测市场。", "种子差异是同一市场历史上的训练波动。",
            "所有财务收益来自taker研究，未以K线触价冒充maker成交。", "使用当前最小订单过滤器作历史研究假设，未完整重建历史过滤器。",
            "保护按小时收盘触发、下一小时开盘执行；与容器实时监控不同，10%不是保证最大损失。",
            "研究费用与滑点非账户历史实际费率；实盘maker零费用须单独核实。", "未授权实盘，容器默认停单。"],
        "metricDefinitions": [
            {"label": "扣费收益", "definition": "已扣模拟成交费用与不利滑点的期末现金加ETH市值/200-1。", "componentIds": ["fdusd-primary","fdusd-details","fdusd-curve"]},
            {"label": "最大回撤", "definition": "包含初始200 FDUSD的历史高点，按完整小时收盘权益计算；展示其跌幅绝对值。", "componentIds": ["fdusd-primary","fdusd-details","fdusd-seeds"]},
            {"label": "净清算收益", "definition": "另估计期末ETH按相同费用与滑点全部退出后的收益，实际账本不强制期末清仓。"},
            {"label": "盈利种子", "definition": "五个预先固定种子中扣费收益大于零的数量；固定分母5。"}],
        "evidenceFlow": [{"title": "真实ETH-FDUSD市场", "detail": "公开现货归档逐个校验SHA，缺口仅REST补取，未拼接USDT市场或插值。"},
            {"title": "冻结训练边界", "detail": "历史与近期两套固定划分、原SAC参数、每套5种子，seed0在训练前固定为主模型。"},
            {"title": "财务重放", "detail": "120账户各重复一次，逐笔现金、ETH及费用独立计算，图表与汇总重新对账。"}]}
    queries = {}
    def query(identity, data, files, method):
        source = deepcopy(common)
        source.update(files=files, fileHashes={name: pins[name] for name in files if name in pins}, executedAt=audit["at"])
        queries[identity] = {"rows": clean_json(data), "source": source,
                             "methods": [{"language": "text", "code": method}]}
    query("account_summary", rows, ["summary.json", "protocol.json"], "120 independent accounts, each200 FDUSD; saved fills and hourly equity independently reconciled; fixedseed0, not an evaluation winner.")
    query("seed_statistics", statistics, ["summary.json"], "Exact five-seed descriptive median/min/max/std; maximal drawdown remains negative in source and displays absolute loss magnitude.")
    query("equity_history", history, ["summary.json", "financial_audit.json"], "Only fixedseed0 daily display points; drawdown derived from all hourly valuations, not recomputed on daily points.")
    query("monthly_returns", monthly, ["summary.json", "financial_audit.json"], "Compound consecutive month-end cash-plus-holdings equity in each account; partial months use actual window.")
    query("training_records", models, ["protocol.json", *[f"models/{m['cohort']}/seed{m['seed']}/record.json" for m in models]], "10 fresh native SAC models; actual32768 steps,32256 update rounds; full train/validation/evaluation separation; primaryrecentseed0.")
    query("audit_evidence", audit_rows, ["financial_audit.json", "runtime_action_audit.json"], "Numerical audit and real-trading authorization are separate; maker annual results remain unavailable without historical queue evidence.")
    query("protocol", [{"historical_train_end": "2025-04-23", "historical_eval_start": "2025-10-23", "historical_eval_end": "2026-10-23",
                         "recent_train_end": "2026-05-01", "recent_eval_start": "2026-08-01", "recent_eval_end": "2026-10-31",
                         "primary_seed": 0, "capital_fdusd": 200, "maker_annual_return": None}], ["protocol.json"], "Fixed UTC [start,end) boundaries; no post-evaluation refit or automatic weekly retraining.")
    snapshot = {"surface": "report", "status": "reviewed", "buildStatus": "complete",
        "title": "ETH-FDUSD SAC：200 FDUSD的收益、回撤与种子稳定性", "generatedAt": now(), "filters": [],
        "queries": queries, "report": {"asOf": "2026-10-30", "scope": "eth_fdusd_sac_200",
            "studyConfig": read(root / "protocol.json"), "defaultStopped": True,
            "makerAnnualValidated": False, "liveAuthorization": False}}
    write_json(root / "reviewed_snapshot.json", clean_json(snapshot))
    pd.DataFrame(statistics).to_csv(root / "seed_statistics.csv", index=False, float_format="%.17g")
    return snapshot, audit


def build_report(root, *, render=None, dataset_dir=None, build_mode="native", wsl_node=None):
    root = Path(root).resolve()
    dataset_dir = Path(dataset_dir) if dataset_dir else root.parent / "data"
    if not (root / "runtime_action_audit.json").exists() and dataset_dir.exists():
        runtime_action_audit(root, dataset_dir)
    snapshot, audit = reviewed_snapshot(root)
    if render is None:
        render = os.name == "nt"
    if not render:
        return {"reviewed_snapshot": str(root / "reviewed_snapshot.json"), "rendered": False,
                "reason": "HTML export uses the installed Windows Data runtime; source evidence complete"}
    from scripts.btceth_rl_report_app import DataRuntime, host_path
    destination = root / "report"
    project = destination / "report_app"
    owner = project / ".eth-fdusd-authoring.json"
    if project.exists() and not owner.exists():
        raise FileExistsError("Unowned report project must be preserved")
    if owner.exists():
        for name, expected in read(owner).get("authored_sha256", {}).items():
            if sha(project / name) != expected:
                raise RuntimeError("Preserve user presentation edit: " + name)
    destination.mkdir(parents=True, exist_ok=True)
    runtime = DataRuntime(build_mode=build_mode, wsl_node=wsl_node)
    prep = (runtime.run("data-app.mjs", "prepare", "--project-dir", project, cwd=destination) if project.exists() else
            runtime.run("prepare-data-app.mjs", "--surface", "report", "--output", project,
                        "--snapshot", root / "reviewed_snapshot.json", cwd=destination))
    agents = (project / "AGENTS.md").read_text(encoding="utf-8")
    if "src/content/" not in agents:
        raise RuntimeError("Unexpected Data starter authoring boundaries")
    docs = prep["documentation"]
    host_path(docs["entryPoint"]).read_text(encoding="utf-8")
    reference = host_path(docs.get("referenceRoot", str(runtime.plugin / "docs/components")))
    for name in ("narrative/reports.md", "charts/charts.md", "tables/tables.md", "controls/controls.md", "sources/sources.md"):
        (reference / name).read_text(encoding="utf-8")
    prepared = read(project / "src/data.json")
    snapshot["id"] = prepared["id"]
    if "legacyPresentationTitle" in prepared:
        snapshot["legacyPresentationTitle"] = prepared["legacyPresentationTitle"]
    write_json(project / "src/data.json", snapshot)
    content = project / "src/content/report"
    targets = {Path(__file__).with_suffix(".jsx"): content / "ReportContent.jsx",
               Path(__file__).with_suffix(".css"): content / "eth-fdusd-sac-report.css"}
    for source, target in targets.items():
        shutil.copyfile(source, target)
    write_json(owner, {"scope": "eth_fdusd_sac_200", "authored_sha256": {
        target.relative_to(project).as_posix(): sha(target) for target in targets.values()}})
    build = runtime.run("data-app.mjs", "build", "--project-dir", project, "--separate-data", cwd=destination)
    exported = project / ".data-app-offline/exports/eth-fdusd-sac.html"
    export = runtime.run("data-app.mjs", "export-html", "--project-dir", project, "--output", exported, cwd=destination)
    shutil.copyfile(exported, destination / "report.html")
    result = {"rendered": True, "html_path": str(destination / "report.html"),
              "preview_path": str(project / "dist/index.html"), "html_sha256": sha(destination / "report.html"),
              "build": build, "export": export, "published": False, "audit_at": audit["at"]}
    write_json(destination / "report_build.json", result)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--build-mode", choices=("native", "wsl"), default="native")
    parser.add_argument("--wsl-node")
    args = parser.parse_args()
    print(json.dumps(build_report(args.root, build_mode=args.build_mode, wsl_node=args.wsl_node), ensure_ascii=False))
