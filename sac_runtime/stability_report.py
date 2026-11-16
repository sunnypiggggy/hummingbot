"""Build a separate source-backed ETH RL stability report with the official SDK.

Draft builds retain explicit pending states. Final export requires the completed
independent historical/extension audit and the actual bounded maker-pilot
receipt. No research input or earlier report is ever overwritten.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import statistics


LABELS = {"sac": "原SAC", "modsac0": "ModSAC · 熵0", "modsac_p025": "ModSAC · 熵+0.25",
          "modsac_p05": "ModSAC · 熵+0.5", "modsac_p1": "ModSAC · 熵+1"}
SHORT = {"sac": "原SAC", "modsac0": "Mod0", "modsac_p025": "Mod+0.25", "modsac_p05": "Mod+0.5", "modsac_p1": "Mod+1"}
PROTOCOL_SHA = "31953ad1ba23e02862003c71f17355d4e8f583c6f616dc19dc31a13b77612a3e"
WSL_NODE = "/mnt/c/Users/sunny/.cache/codex-research-tools/btceth-rl-20261029/node-v24.19.0-linux-x64/bin/node"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def quantile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    before = int(position)
    after = min(before + 1, len(ordered) - 1)
    return ordered[before] + (ordered[after] - ordered[before]) * (position - before)


def reviewed_snapshot(root, *, final=False, final_audit=None):
    root = Path(root).resolve()
    inputs = {}

    def load(relative, expected=None):
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Report inputs must belong to this new study")
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError("Source changed: " + str(relative))
        inputs[str(path)] = digest
        return read(path)

    protocol = load("protocol.json", PROTOCOL_SHA)
    receipt = load("protocol_receipt.json")
    if receipt["sha256"] != PROTOCOL_SHA or protocol["source_study"] == str(root):
        raise ValueError("Wrong immutable study identity")
    historical_receipt = load("historical/analysis_receipt.json")
    if not historical_receipt["passed"] or historical_receipt["research_protocol_sha256"] != PROTOCOL_SHA:
        raise ValueError("Accepted historical analysis required")
    for name, expected in historical_receipt["outputs"].items():
        if sha(root / "historical" / name) != expected["sha256"]:
            raise ValueError("Historical result changed after the receipt: " + name)
    historical_audit = load("independent_historical_audit.json")
    if (historical_audit.get("passed") is not True or historical_audit["protocol_sha256"] != PROTOCOL_SHA
            or historical_audit["historical"]["accounts_independently_rebuilt"] != 300):
        raise ValueError("Independent historical audit must bind all300 original accounts")
    accounts = load("historical/account_metrics.json")
    groups = load("historical/group_statistics.json")
    periods = load("historical/period_returns.json")
    period_groups = load("historical/period_group_statistics.json")
    definitions = load("historical/definitions.json")
    historical_manifest = load("historical/source_manifest.json")
    if len(accounts) != 300 or len(groups) != 10 or len(periods) != 5400 or len(period_groups) != 180:
        raise ValueError("Complete150-model/300-account calendar diagnostics required")
    expected = {(g, s, c) for g in LABELS for s in range(30) for c in ("base", "stress")}
    if {(x["group"], x["seed"], x["cost"]) for x in accounts} != expected:
        raise ValueError("Historical population must retain all groups and seeds")
    flat_groups = []
    for group in groups:
        flat = {k: v for k, v in group.items() if k != "metrics"}
        flat.update(label=LABELS[group["group"]], short=SHORT[group["group"]], key=group["group"] + ":" + group["cost"])
        for field, values in group["metrics"].items():
            flat.update({field + "_" + stat: value for stat, value in values.items()})
        flat["longest_underwater_days_median"] = flat["longest_underwater_hours_median"] / 24
        flat["longest_underwater_days_p90"] = flat["longest_underwater_hours_p90"] / 24
        flat["longest_underwater_days_max"] = flat["longest_underwater_hours_max"] / 24
        flat_groups.append(flat)
    display_accounts = [{**x, "label": LABELS[x["group"]], "short": SHORT[x["group"]],
                         "return_pct": x["net_return"] * 100,
                         "drawdown_pct": x["hourly_mdd"] * 100,
                         "underwater_days": x["longest_underwater_hours"] / 24} for x in accounts]
    display_period_groups = []
    for row in period_groups:
        flat = {k: v for k, v in row.items() if k != "returns"}
        flat.update({"return_" + k: v for k, v in row["returns"].items()})
        flat.update(label=LABELS[row["group"]], short=SHORT[row["group"]], key=f"{row['group']}:{row['cost']}:{row['period_type']}:{row['period']}")
        display_period_groups.append(flat)

    extension_accounts, extension_groups, extension_meta = [], [], {"status": "pending", "accounts": None, "days": 2}
    extension_file = root / "forward_replay/summary.json"
    if extension_file.is_file():
        raw = load("forward_replay/summary.json")
        if (len(raw) != 300 or {(x["group"], x["seed"], x["scenario"]) for x in raw} != expected
                or any(x["days"] != 2 or x["observed_hours"] != 48 or x["untouched_forward_test"] is not False for x in raw)):
            raise ValueError("Short replay must retain300 complete2day accounts and its retrospective identity")
        if any(x.get(name) is not None for x in raw for name in ("cagr", "sharpe_daily", "calmar")):
            raise ValueError("Do not annualize the two-day replay")
        extension_accounts = [{**x, "label": LABELS[x["group"]], "short": SHORT[x["group"]]} for x in raw]
        for group in LABELS:
            for cost in ("base", "stress"):
                rows = [x for x in raw if x["group"] == group and x["scenario"] == cost]
                returns = [x["net_return"] for x in rows]
                extension_groups.append({"key": group + ":" + cost, "group": group, "label": LABELS[group], "cost": cost,
                                         "seeds": 30, "days": 2, "return_median": statistics.median(returns),
                                         "return_p10": quantile(returns, .1), "return_min": min(returns),
                                         "drawdown_median": statistics.median(abs(x["max_drawdown"]) for x in rows),
                                         "drawdown_max": max(abs(x["max_drawdown"]) for x in rows),
                                         "positive_seeds": sum(x > 0 for x in returns),
                                         "zero_fill_seeds": sum(x["fills"] == 0 for x in rows),
                                         "cash_only_seeds": sum(x["cash_only"] for x in rows),
                                         "average_exposure_median": statistics.median(x["average_exposure"] for x in rows),
                                         "fills_median": statistics.median(x["fills"] for x in rows)})
        for name in ("forward_replay/protocol.json", "forward_replay/execution_complete.json", "forward_data/manifest.json"):
            if (root / name).exists():
                load(name)
        extension_meta = {"status": "completed_retrospective_replay", "accounts": 300, "days": 2,
                          "start": "2026-11-03T00:00:00Z", "end_exclusive": "2026-11-05T00:00:00Z",
                          "prospective": False, "annualized": False}

    maker = {"status": "pending", "passed": None, "mature_daily_decisions": None,
             "eligible_intents": None, "simulated_orders": None, "simulated_fills": None,
             "intent_completion_rate": None, "quantity_completion_rate": None,
             "net_return": None, "max_drawdown": None, "elapsed_seconds": None,
             "counts": {}, "future_continuous_runner_started": False}
    if (root / "maker_pilot/receipt.json").is_file():
        maker = load("maker_pilot/receipt.json")
        if maker["protocol_sha256"] != PROTOCOL_SHA or maker["future_continuous_runner_started"] is not False:
            raise ValueError("Maker pilot identity or scope differs")
        if any(maker.get(key) is not None for key in ("net_return", "max_drawdown", "intent_completion_rate", "quantity_completion_rate")):
            raise ValueError("A no-decision market pilot cannot establish trading performance")
        if any(maker[key] != 0 for key in ("mature_daily_decisions", "eligible_intents", "simulated_orders", "simulated_fills", "private_requests", "real_orders")):
            raise ValueError("Unexpected strategy decisions or orders in the transport-only pilot")
        event = root / "maker_pilot" / maker["events_path"] if maker.get("events_path") else None
        if event is not None:
            if not event.resolve().is_relative_to(root / "maker_pilot") or sha(event) != maker["events_sha256"]:
                raise ValueError("Raw public-event capture changed")
            inputs[str(event.resolve())] = maker["events_sha256"]
        for name in ("maker_pilot/frozen_models.json", "maker_pilot/market_preflight.json"):
            if (root / name).exists():
                load(name)
        maker = {**maker, "status": "transport_passed_no_trading_evidence" if maker["passed"] else "transport_failed_no_trading_evidence"}

    audit_rows = [{"stage": "historical", "label": "年度路径及下尾独立复算", "passed": True,
                   "scope": "300账户，现金／库存、小时回撤、月季连续切片", "completed_at": historical_audit["computed_at_utc"]}]
    audit_files = ["independent_historical_audit.json"]
    maker_limitations = []
    if final:
        final_audit = Path(final_audit).resolve() if final_audit else root / "independent_all_audit.json"
        if not final_audit.is_relative_to(root):
            raise ValueError("Final audit must belong to this new study")
        audited = load(final_audit.relative_to(root))
        if (audited.get("passed") is not True or audited.get("stage") != "all" or audited["protocol_sha256"] != PROTOCOL_SHA
                or not audited["historical"]["passed"] or not audited["extension"]["passed"]
                or not audited["maker_pilot"]["passed"]):
            raise ValueError("Final independent full economic audit required before export")
        if extension_meta["status"] == "pending" or maker["status"] == "pending":
            raise ValueError("Actual short replay and bounded capture receipts required before final export")
        audit_rows.append({"stage": "extension", "label": "两日追溯路径独立复算", "passed": True,
                           "scope": "完整数据与300账户核验；不年化", "completed_at": audited["computed_at_utc"]})
        maker_audit = audited["maker_pilot"]
        if (maker_audit["pilot_receipt_sha256"] != inputs[str(root / "maker_pilot/receipt.json")]
                or maker_audit["event_file_sha256"] != maker["events_sha256"]):
            raise ValueError("Actual maker capture must match the independent full audit")
        audit_rows.append({"stage": "maker", "label": "Maker公开事件独立重放", "passed": True,
                           "scope": str(maker_audit["public_events_replayed"]) + "个原始事件；没有策略决策或收益", "completed_at": audited["computed_at_utc"]})
        audit_files.append(final_audit.relative_to(root).as_posix())
        if maker_audit.get("source_start_hash_recorded") is False:
            maker_limitations.append("采集器保留源码与结束回执SHA一致，但未单独记录进程启动时源码SHA；原始事件、盘口与计数结果已经独立重放核对。")

    common = {"kind": "local-research", "label": "ETH RL frozen-model stability research",
              "files": [str(root / "protocol.json"), str(root / "historical/analysis_receipt.json"), str(root / "independent_historical_audit.json")],
              "fileHashes": {}, "timeRange": "Annual already-observed UTC[2025-10-23,2026-10-23); separate2-day retrospective UTC[2026-11-03,2026-11-05); bounded120s transport capture has no mature decisions.",
              "metricDefinitions": [
                  {"label": "seed下尾", "definition": definitions["return_seed_lower_tail_mean_3of30"]},
                  {"label": "最大回撤与水下期", "definition": definitions["hourly_mdd"] + " " + definitions["longest_underwater_hours"]},
                  {"label": "连续账户与空仓", "definition": definitions["account_continuity"] + " " + definitions["idle_hour_fraction"]},
                  {"label": "费用", "definition": "主成本单边手续费0.10%＋不利滑点0.02%；压力0.20%＋0.05%。仅Maker采集研究假设免佣，账户实际费率未核验。"}],
              "caveats": ["同一历史年度30seed不是30个独立市场，也不是未来盈利概率。", "低波动需同时查看实际币仓、空仓时间和成交活跃度。",
                          "月／季为原连续账户切片，不重启本金，不在seed间拼接曲线；月度中位数不能复利成中位数账户。",
                          "Nov3–5为模型冻结后的事后历史回放，不是本研究实时前向；每个账户重新从10000USDT现金初始化、不结转旧年度库存。仅2日，不年化或推断稳定盈利。",
                          "120秒仅公开行情获取链路预检，没有启动日线策略引擎或后台30天运行；成交率、收益、回撤未知。",
                          "原ETH-USDT模型跨到ETH-FDUSD仅限研究，不表示该模型获实盘授权；本研究无重训、实盘或部署。"]}
    common["caveats"].extend(maker_limitations)
    common["fileHashes"] = {p: inputs[p] for p in common["files"]}
    queries = {}

    def query(name, rows, relative_files, method):
        source = deepcopy(common)
        for relative in relative_files:
            path = str((root / relative).resolve())
            if path not in inputs:
                raise ValueError("Unverified query source: " + path)
            if path not in source["files"]:
                source["files"].append(path)
            source["fileHashes"][path] = inputs[path]
        queries[name] = {"rows": rows, "source": source, "methods": [{"language": "text", "code": method}]}

    query("historical_accounts", display_accounts, ["historical/account_metrics.json", "historical/source_manifest.json"],
          "All300 original annual accounts, all5groups and30seeds, both cost scenarios; risk durations reconstructed on actual hour-close timestamps without inference or state resets.")
    query("historical_groups", flat_groups, ["historical/group_statistics.json", "historical/definitions.json"],
          "Ten complete30seed group/cost distributions. Linear quantiles; sampleSD(ddof1); lower-tail mean is three lowest seed returns, not market CVaR. Nested statistics flattened without changing values.")
    query("historical_period_groups", display_period_groups, ["historical/period_group_statistics.json", "historical/period_returns.json"],
          "Each calendar month/quarter summary uses all30 original continuous-account slices. First/last partial periods labelled; no regime classification or stitched median strategy.")
    query("historical_period_accounts", periods, ["historical/period_returns.json"], "Full5400 original continuous-account month/quarter slices retained for inspection.")
    query("protocol", [protocol], ["protocol.json", "protocol_receipt.json"], "Immutable research protocol; no fitting, seed selection, private orders or deployment.")
    query("extension_accounts", extension_accounts, ["forward_replay/summary.json"] if extension_accounts else ["protocol.json"],
          "Separate complete2day retrospective closed-loop replay of all150 fixed policies under two cost scenarios; all300 records retained. No annualization.")
    query("extension_groups", extension_groups, ["forward_replay/summary.json"] if extension_groups else ["protocol.json"],
          "Per group/cost30seed median/P10/min, actual hourly MDD, no-fill count and exposure for the two-day replay only. Missing pending data remains absent, not zero.")
    query("extension_status", [extension_meta], ["forward_replay/summary.json"] if extension_accounts else ["protocol.json"], "Actual replay readiness and retrospective period identity.")
    query("maker_pilot", [maker], ["maker_pilot/receipt.json"] if maker["status"] != "pending" else ["protocol.json"],
          "Bounded real public-event transport preflight only. Zero mature daily decisions/eligible intents are not successes; fill rates and strategy ROI/MDD remain null. No continuous runner was started.")
    query("audit_status", audit_rows, audit_files, "Completed independent standard-library audit stages only; source scope excludes unverified future observations.")
    status_rows = [{"key": "historical", "label": "历史稳定性诊断", "status": "completed", "accounts": 300},
                   {"key": "extension", "label": "两日冻结后追溯", "status": extension_meta["status"], "accounts": extension_meta["accounts"]},
                   {"key": "maker", "label": "Maker公开行情采集预检", "status": maker["status"], "accounts": None}]
    query("research_status", status_rows, ["protocol.json"], "Bounded task stages; pending does not imply zero performance or an active future trading process.")
    snapshot = {"surface": "report", "status": "reviewed", "buildStatus": "complete" if final else "creating",
                "title": "SAC年度中位盈利，仍可能数月未创新高", "generatedAt": datetime.now(timezone.utc).isoformat(),
                "filters": [], "queries": queries,
                "report": {"scope": "eth_rl_stability_forward_20261105", "researchOnly": True}}
    return snapshot, {"files": inputs, "historical_source_files": len(historical_manifest["files"]),
                      "historical_models": 150, "historical_accounts": 300, "extension_accounts": len(extension_accounts),
                      "final": final, "source_protocol_sha256": PROTOCOL_SHA,
                      "report_sources": {str(Path(__file__).resolve()): sha(__file__),
                                         str(Path(__file__).with_suffix(".jsx").resolve()): sha(Path(__file__).with_suffix(".jsx")),
                                         str(Path(__file__).with_suffix(".css").resolve()): sha(Path(__file__).with_suffix(".css"))}}


def build_report(root, *, final=False, final_audit=None, wsl_node=WSL_NODE):
    from scripts.btceth_rl_report_app import DataRuntime, host_path
    root = Path(root).resolve()
    snapshot, evidence = reviewed_snapshot(root, final=final, final_audit=final_audit)
    destination = root / "report"
    destination.mkdir(exist_ok=True)
    manifest = destination / "report_input_manifest.json"
    write(manifest, evidence)
    for query in snapshot["queries"].values():
        query["source"]["files"].append(str(manifest))
        query["source"]["fileHashes"][str(manifest)] = sha(manifest)
    write(destination / "reviewed_snapshot.json", snapshot)
    project = destination / "report_app"
    owner = project / ".stability-report-authoring.json"
    if project.exists() and not owner.exists():
        raise FileExistsError("Preserve unrelated report project")
    if owner.exists() and any(sha(project / name) != digest for name, digest in read(owner)["authored_sha256"].items()):
        raise ValueError("Preserve independent edits in the new report project")
    runtime = DataRuntime(build_mode="wsl", wsl_node=wsl_node)
    prepared = (runtime.run("data-app.mjs", "prepare", "--project-dir", project, cwd=destination) if project.exists() else
                runtime.run("prepare-data-app.mjs", "--surface", "report", "--output", project,
                            "--snapshot", destination / "reviewed_snapshot.json", cwd=destination))
    if "src/content/" not in (project / "AGENTS.md").read_text(encoding="utf-8"):
        raise ValueError("Unexpected official SDK authoring boundary")
    # Resolve current public component references through the official helper.
    host_path(prepared["documentation"]["entryPoint"]).read_text(encoding="utf-8")
    for topic in ("narrative/reports.md", "charts/charts.md", "tables/tables.md", "controls/controls.md", "sources/sources.md"):
        (host_path(prepared["documentation"]["referenceRoot"]) / topic).read_text(encoding="utf-8")
    data = read(project / "src/data.json")
    snapshot["id"] = data["id"]
    if "legacyPresentationTitle" in data:
        snapshot["legacyPresentationTitle"] = data["legacyPresentationTitle"]
    write(project / "src/data.json", snapshot)
    targets = {Path(__file__).with_suffix(".jsx"): project / "src/content/report/ReportContent.jsx",
               Path(__file__).with_suffix(".css"): project / "src/content/report/stability-report.css"}
    for source, target in targets.items():
        shutil.copyfile(source, target)
    write(owner, {"authored_sha256": {p.relative_to(project).as_posix(): sha(p) for p in targets.values()}})
    check = runtime.run("data-app.mjs", "check", "--project-dir", project, "--json", cwd=destination)
    built = runtime.run("data-app.mjs", "build", "--project-dir", project, "--separate-data", cwd=destination)
    result = {"built": True, "final": final, "published": False, "check": check, "build": built}
    if final:
        exported = runtime.run("data-app.mjs", "export-html", "--project-dir", project,
                               "--output", project / ".data-app-offline/exports/stability.html", cwd=destination)
        shutil.copyfile(project / ".data-app-offline/exports/stability.html", destination / "report.html")
        result.update(export=exported, html_sha256=sha(destination / "report.html"))
    write(destination / ("report_build.json" if final else "draft_build.json"), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--wsl-node", default=WSL_NODE)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--final-audit", type=Path)
    args = parser.parse_args()
    print(json.dumps(build_report(args.root, final=args.final, final_audit=args.final_audit,
                                  wsl_node=args.wsl_node), ensure_ascii=False))


if __name__ == "__main__":
    main()
