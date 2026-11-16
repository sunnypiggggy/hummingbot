"""Audited fee-zero sensitivity report; no claim of historical maker execution."""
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
COSTS = {
    "original_base": {"fee": .001, "slippage": .0002},
    "zero_fee_base": {"fee": 0., "slippage": .0002},
    "original_stress": {"fee": .002, "slippage": .0005},
    "zero_fee_stress": {"fee": 0., "slippage": .0005},
}
PAIRS = {"base": ("original_base", "zero_fee_base"), "stress": ("original_stress", "zero_fee_stress")}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def reviewed_snapshot(root):
    root = Path(root).resolve()
    rows = read(root / "summary.json")
    protocol, financial, state, complete = (read(root / name) for name in (
        "protocol.json", "financial_audit.json", "state_audit.json", "execution_complete.json"))
    if len(rows) != 20 or {(r["seed"], r["scenario"]) for r in rows} != {(s, c) for s in range(5) for c in COSTS}:
        raise ValueError("Exactly twenty unique seed/fee-sensitivity accounts required")
    if not all(a.get("passed") is True for a in (financial, state, complete)):
        raise ValueError("Execution, financial and state audits must pass before presentation")
    if (complete.get("training_performed") is not False or complete.get("protective_stop") is not False
            or complete.get("accounts") != 20 or complete.get("repeats") != 20
            or complete.get("new_daily_decisions") != 14600
            or protocol.get("only_fee_changed") is not True
            or protocol.get("maker_annual_validated") is not False
            or protocol.get("maker_annual_return") is not None):
        raise ValueError("Require unprotected, frozen-weight fee-only sensitivity; never a maker annual claim")
    independent = read(root / "independent_zero_fee_audit.json")
    boundary = read(root / "local_runtime_boundary.json")
    if (independent.get("passed") is not True or independent.get("accounts") != 20
            or independent.get("summary_sha256") != sha(root / "summary.json")
            or independent.get("protocol_sha256") != sha(root / "protocol.json")
            or independent.get("all_data_ethfdusd") is not True
            or independent.get("model_source_identity_and_hash_preserved") is not True
            or boundary.get("unchanged") is not True):
        raise ValueError("Independent real-price replay and unchanged local runtime must reconcile")
    pins = {name: sha(root / name) for name in (
        "summary.json", "protocol.json", "financial_audit.json", "state_audit.json", "execution_complete.json",
        "independent_zero_fee_audit.json", "local_runtime_boundary.json")}
    history, months, models = [], [], []
    for row in rows:
        seed, scenario = row["seed"], row["scenario"]
        if (pd.Timestamp(row["start"]) != START or pd.Timestamp(row["end_exclusive"]) != END
                or row["initial_capital"] != 200 or row.get("protective_stop") is not False
                or row.get("training_performed") is not False or row.get("risk_triggers") != 0
                or row.get("risk_locked") is not False or row.get("filters_enabled") is not True
                or row.get("trained_symbol") != "ETHUSDT" or row.get("evaluation_symbol") != "ETHFDUSD"
                or row.get("research_only") is not True or row.get("model_group") != "source_usdt"):
            raise ValueError("Frozen original-model/account scope mismatch: " + row["run_id"])
        case = root / "accounts" / row["run_id"]
        metadata, repeat = read(case / "metadata.json"), read(case / "repeat_audit.json")
        if (metadata.get("protective_stop") is not False or metadata.get("risk_events")
                or metadata.get("fee_rate") != COSTS[scenario]["fee"]
                or metadata.get("slippage") != COSTS[scenario]["slippage"] or repeat.get("passed") is not True):
            raise ValueError("Account costs, protection or repetition evidence differs")
        hourly = pd.read_csv(case / "equity_1h.csv.gz")
        hourly["timestamp"] = pd.to_datetime(hourly.timestamp, utc=True)
        if not pd.DatetimeIndex(hourly.timestamp).equals(pd.date_range(START, END, freq="h", inclusive="left")):
            raise ValueError("Incomplete 8760-hour equity window")
        nav = hourly.equity.to_numpy(dtype=float)
        if len(nav) != 8760 or not np.isfinite(nav).all() or (nav <= 0).any():
            raise ValueError("Invalid reviewed hourly equity")
        drawdown = nav / np.maximum.accumulate(np.r_[200., nav])[1:] - 1
        if abs(nav[-1] / 200 - 1 - row["net_return"]) > 1e-10 or abs(drawdown.min() - row["max_drawdown"]) > 1e-10:
            raise ValueError("Summary does not reconcile with hourly return and drawdown")
        fills = pd.read_csv(case / "fills.csv")
        if len(fills) != row["fills"] or abs(fills.fee.sum() - row["fees"]) > 1e-9:
            raise ValueError("Fee sum or fill count does not reconcile")
        if scenario.startswith("zero_fee") and (row["fees"] != 0 or not fills.fee.eq(0).all()):
            raise ValueError("Fee-zero scenario contains a nonzero fee")
        for name in ("metadata.json", "summary.json", "repeat_audit.json", "fills.csv", "equity_1h.csv.gz", "execution.json"):
            pins[f"accounts/{row['run_id']}/{name}"] = sha(case / name)
        if scenario == "original_base":
            models.append({"seed": seed, "trained_symbol": "ETHUSDT", "evaluation_symbol": "ETHFDUSD",
                "model_sha256": row["model_sha256"], "research_only": True, "retrained": False})
        if seed == 0:
            history.append({"timestamp": START.isoformat(), "scenario": scenario, "net_return_pct": 0., "drawdown_pct": 0.})
            history.extend({"timestamp": (t + pd.Timedelta(hours=1)).isoformat(), "scenario": scenario,
                "net_return_pct": float(value / 200 - 1) * 100, "drawdown_pct": float(dd) * 100}
                for t, value, dd in zip(hourly.timestamp, nav, drawdown))
            months.extend({**r, "scenario": scenario} for r in pd.read_csv(case / "monthly_returns.csv").to_dict("records"))
    statistics, differences = [], []
    for scenario in COSTS:
        frame = pd.DataFrame([r for r in rows if r["scenario"] == scenario])
        statistics.append({"scenario": scenario, "seeds": 5,
            "positive_seeds": int((frame.net_return > 0).sum()), "median_return": float(frame.net_return.median()),
            "min_return": float(frame.net_return.min()), "max_return": float(frame.net_return.max()),
            "std_return": float(frame.net_return.std(ddof=1)), "median_dd": float(frame.max_drawdown.median()),
            "worst_dd": float(frame.max_drawdown.min())})
    for seed in range(5):
        for band, (old_id, new_id) in PAIRS.items():
            old = next(r for r in rows if r["seed"] == seed and r["scenario"] == old_id)
            new = next(r for r in rows if r["seed"] == seed and r["scenario"] == new_id)
            if old["model_sha256"] != new["model_sha256"]:
                raise ValueError("Fee pairs must reuse the exact same frozen model")
            differences.append({"seed": seed, "band": band, "original_return": old["net_return"],
                "zero_return": new["net_return"], "original_dd": old["max_drawdown"], "zero_dd": new["max_drawdown"],
                "return_difference_pp": (new["net_return"] - old["net_return"]) * 100,
                "drawdown_reduction_pp": (abs(old["max_drawdown"]) - abs(new["max_drawdown"])) * 100})
    limits = [
        {"metric": "真实maker全年收益", "value": None, "status": "未验证", "reason": "缺少全年盘口、排队与实际限价订单成交证据"},
        {"metric": "真实maker挂单成交率", "value": None, "status": "未知", "reason": "本研究沿用原假设全额成交，未建真实排队模型"},
        {"metric": "真实maker未成交余量", "value": None, "status": "未知", "reason": "不能从K线触价推断限价单全部成交"},
        {"metric": "账户有效maker费率", "value": None, "status": "未查询", "reason": "手续费0为本次情景假设，未使用账户私有接口"},
    ]
    common = {"label": "原ETH-USDT冻结SAC权重在真实ETH-FDUSD上的零手续费敏感性重算", "classification": "modeled",
        "timezone": "UTC", "period": {"start": START.isoformat(), "end": END.isoformat()},
        "externalReferences": [{"title": "Binance官方现货费用说明", "url": "https://developers.binance.com/en/docs/products/spot/faqs/commission_faq",
            "supports": "标准、特殊与税费需合并核算；有效账户费率须查询确认。该文档不证明本账户或全年maker费率为0。", "approvedForReport": True}],
        "metricDefinitions": [
            {"label": "扣成本收益", "definition": "每独立200 FDUSD账户的期末现金加ETH市值/200-1；扣除相应情景手续费和不利滑点。", "componentIds": ["zf-primary", "zf-paired", "zf-return", "zf-stats"]},
            {"label": "最大回撤", "definition": "包括初始200 FDUSD，按8760个完整小时收盘权益相对历史高点的最大跌幅计算；表中展示绝对值。", "componentIds": ["zf-primary", "zf-paired", "zf-dd", "zf-stats"]},
            {"label": "收益变化", "definition": "同模型seed、同滑点下零手续费情景收益减原手续费情景收益，以百分点表示。", "componentIds": ["zf-paired"]}],
        "caveats": ["本报告是条件费用敏感性，不是经过全年maker订单排队及成交率验证的收益。",
            "只有手续费变为0；沿用原00UTC卖、01UTC买的假设全额成交及不利滑点。",
            "零手续费主情景保留0.02%不利滑点；零手续费压力情景保留0.05%。",
            "每个情景都重新执行冻结模型与账户反馈，未静态加回旧手续费。",
            "未重新训练、未按年度最高收益挑seed；seed0是预定主对照。",
            "200 FDUSD、最高95%目标币仓、最低5%现金、最小订单与数量取整保留，无10%强制保护。",
            "手续费0仅是用户设定的研究假设，未确认账户有效maker费率。",
            "模型仍保留ETHUSDT训练身份；评估全部使用真实ETHFDUSD行情，不是新的市场盲测。",
            "未发送真实订单、未启用交易或部署OCI；本地容器继续停单。"]}
    queries = {}
    def query(identity, data, files, method):
        source = deepcopy(common)
        source.update(files=[str(root / name) for name in files], fileHashes={str(root / name): sha(root / name) for name in files}, executedAt=financial.get("at"))
        queries[identity] = {"rows": clean_json(data), "source": source, "methods": [{"language": "text", "code": method}]}
    query("account_summary", rows, ["summary.json", "financial_audit.json"], "Five frozen ETHUSDT SAC models, four prespecified fee/slippage pairs, twenty fresh independent200FDUSD accounts, each repeated. Only fee changes within each matched slippage band.")
    query("paired_comparison", differences, ["summary.json"], "Same model/seed and slippage matched. Zero-fee minus original-fee return in percentage points; drawdown reduction=absolute original MDD minus absolute fee-zero MDD. No best-seed selection.")
    query("seed_statistics", statistics, ["summary.json"], "Five fixed seeds per cost condition; descriptive median/range/sample standard deviation/profitable count; same historical market, not independent market samples.")
    query("equity_history", history, [f"accounts/source_usdt_seed0_{c}/equity_1h.csv.gz" for c in COSTS], "Every completed hourly equity value plus initial200 for fixedseed0; mark displayed at actual hour end. Same original fill-timing model, fee-only sensitivity.")
    query("monthly_returns", months, [f"accounts/source_usdt_seed0_{c}/monthly_returns.csv" for c in COSTS], "Compound monthly equity returns for fixedseed0; October boundary months are partial according to the fixed365-daywindow.")
    query("model_identity", models, ["protocol.json", "summary.json"], "Original ETHUSDT trained-symbol identity and SHA-256 preserved; evaluate exclusively realETHFDUSD. No refitting or checkpoint export.")
    query("maker_limits", limits, ["protocol.json"], "Unknown maker annual return, queue priority, actual fill rate and residual quantities remain null, never substituted by zero or K-line-touch execution. Fee0 is conditional, not verified account commission.")
    query("audit_evidence", [{"item": "实际账户及各自独立重复", "count": 20, "passed": True},
        {"item": "财务账本与费用核验", "count": 20, "passed": financial["passed"]},
        {"item": "冻结权重、无保护及状态核验", "count": 20, "passed": state["passed"]},
        {"item": "独立真实价格与账户反馈回读", "count": 20, "passed": independent["passed"]}],
        ["financial_audit.json", "state_audit.json", "execution_complete.json", "independent_zero_fee_audit.json", "local_runtime_boundary.json"],
        "Require20 actualaccounts/20repeats, complete365days, frozen-model and fee-only contract, exact summary/protocolhashes, independent price/account feedback replay and unchanged localruntime. Report rereads complete hourlyreturn,MDD,fees and fillcounts.")
    snapshot = {"surface": "report", "status": "reviewed", "buildStatus": "complete", "title": "ETH-FDUSD：原SAC模型的零手续费敏感性",
        "generatedAt": datetime.now(timezone.utc).isoformat(), "filters": [], "queries": queries,
        "report": {"asOf": "2026-10-22", "scope": "eth_usdt_sac_fdusd_zero_fee_365d", "studyConfig": protocol,
            "protectiveStop": False, "trainingPerformed": False, "researchOnly": True, "defaultStopped": True,
            "makerAnnualValidated": False, "makerAnnualReturn": None, "liveAuthorization": False}}
    return snapshot, {"input_sha256": pins, "root": str(root), "accounts": 20, "repeats": 20,
        "financial_audit": financial, "state_audit": state, "execution_complete": complete,
        "independent_zero_fee_audit": independent, "local_runtime_boundary": boundary}



def build_report(root, *, build_mode="wsl", wsl_node=None):
    from scripts.btceth_rl_report_app import DataRuntime, host_path
    root = Path(root).resolve()
    snapshot, inputs = reviewed_snapshot(root)
    destination = root / "report"
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / "reviewed_snapshot.json", snapshot)
    write(destination / "report_input_manifest.json", inputs)
    project = destination / "report_app"
    owner = project / ".zero-fee-authoring.json"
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
               Path(__file__).with_suffix(".css"): project / "src/content/report/zero-fee-report.css"}
    for source, target in targets.items():
        shutil.copyfile(source, target)
    write(owner, {"scope": "zero-fee-365d", "authored_sha256": {p.relative_to(project).as_posix(): sha(p) for p in targets.values()}})
    build = runtime.run("data-app.mjs", "build", "--project-dir", project, "--separate-data", cwd=destination)
    exported = project / ".data-app-offline/exports/zero-fee-365d.html"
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
