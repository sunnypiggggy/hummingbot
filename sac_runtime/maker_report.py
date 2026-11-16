"""Evidence-backed presentation of conditional maker replays; no market access."""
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
from sac_runtime.expanded_report import read, write
from scripts.crypto_rl_reporting import clean_json

MODEL_SHA = "d442fe44211b90f4fa08291da01efac4180358d77e7be25ce26c25189fb70569"
OLD = Path(__file__).resolve().parents[1]/"results/backtests/eth_usdt_sac_fdusd_zero_fee_365d_20261101/accounts/source_usdt_seed3_zero_fee_base"


def _rows(value):
    return value if isinstance(value,list) else value["rows"]


def reviewed_snapshot(root):
    root = Path(root).resolve()
    prespec = read(root/"prespecification.json")
    bbo_risk = read(root/"real_book_results_decimal_v3/observed_bbo_risk.json")
    if (not bbo_risk["passed"] or bbo_risk["protocol_sha256"]!=sha(root/"real_book_results_decimal_v3/protocol.json") or
            bbo_risk.get("numeric_version")!="integer-lot-cent-micro-fdusd-v3" or
            bbo_risk.get("independent_audit_sha256")!=sha(root/"real_book_results_decimal_v3/independent_maker_audit.json")):
        raise ValueError("Observed-BBO risk marks must match this exact sample protocol")
    bid_metrics = {r["case_id"]:r for r in bbo_risk["rows"]}
    annual, real, curves, audits, intents = [], [], [], [], []
    files = [root/"prespecification.json"]
    for scope, name, count in (("annual_proxy","annual_results_decimal_v3",7),("real_book_samples","real_book_results_decimal_v3",12)):
        directory = root/name
        protocol = read(directory/"protocol.json")
        complete = read(directory/"execution_complete.json")
        audit = read(directory/"independent_maker_audit.json")
        activation = read(directory/"independent_maker_activation_audit.json")
        summary = _rows(read(directory/"summary.json"))
        if not complete.get("passed") or not audit.get("passed") or not activation.get("passed") or len(summary)!=count:
            raise ValueError("Complete real execution and independent audit are mandatory: "+scope)
        if audit["protocol_sha256"]!=sha(directory/"protocol.json") or audit["summary_sha256"]!=sha(directory/"summary.json"):
            raise ValueError("Independent evidence must identify these exact results")
        if (activation["protocol_sha256"]!=sha(directory/"protocol.json") or activation["summary_sha256"]!=sha(directory/"summary.json") or
                activation["independent_audit_sha256"]!=sha(directory/"independent_maker_audit.json")):
            raise ValueError("Post-only arrival audit must identify these exact results and independent audit")
        files.extend(directory/p for p in ("protocol.json","execution_complete.json","independent_maker_audit.json","independent_maker_activation_audit.json","summary.json"))
        for source in summary:
            row = dict(source)
            identity = row.get("case_id",row.get("run_id",row.get("id")))
            row.update(case_id=identity,scope=scope)
            folder = directory/"cases"/identity
            case_complete = read(folder/"case_complete.json")
            required_files = ("summary.json","repeat_audit.json","execution.json","hourly.csv.gz","intents.json","fingerprints.json")
            if not case_complete["passed"] or case_complete["case_id"]!=identity:
                raise ValueError("Case completion receipt does not match the selected account")
            if any(case_complete["files_sha256"][name]!=sha(folder/name) for name in required_files):
                raise ValueError("Local report inputs changed since their actual execution")
            repeat = read(folder/"repeat_audit.json")
            execution = read(folder/"execution.json")
            case_audit = [entry for entry in audit["cases"] if entry["case"]==identity]
            if len(case_audit)!=1 or read(folder/"fingerprints.json")["result"]!=case_audit[0]["result_canonical_sha256"]:
                raise ValueError("This case must be bound to its independently audited canonical result")
            if (not repeat.get("passed") or repeat.get("passes")!=2 or not repeat.get("canonical_full_result_equal") or
                    repeat["fingerprints"]!=repeat["repeat_fingerprints"]):
                raise ValueError("Each case requires two actually equal causal executions")
            if (execution["training_performed"] is not False or execution["model_sha256"]!=MODEL_SHA or
                    execution["original_identity_before"]!=execution["original_identity_after"] or
                    execution["learner_counters_before"]!=execution["learner_counters_after"]):
                raise ValueError("Frozen model identity and learner state must remain unchanged")
            if (row.get("model_sha256")!=MODEL_SHA or row["initial_capital"]!=200 or row["fees"]!=0 or
                    row["protective_stop"] is not False or row["real_exchange_orders"]!=0 or
                    row.get("numeric_version")!="integer-lot-cent-micro-fdusd-v3"):
                raise ValueError("Frozen model, budget, fee or isolated-mode boundary changed")
            marks = pd.read_csv(folder/"hourly.csv.gz",float_precision="round_trip")
            stamps = pd.to_datetime(marks.timestamp,utc=True)
            expected = pd.date_range(row["start"],row["end_exclusive"],freq="h",inclusive="left")
            if not pd.DatetimeIndex(stamps).equals(expected):
                raise ValueError("Incomplete hourly NAV")
            nav = marks.equity.to_numpy(dtype=float)
            dd = nav/np.maximum.accumulate(np.r_[200.,nav])[1:]-1
            if abs(nav[-1]/200-1-row["net_return"])>1e-10 or abs(dd.min()-row["max_drawdown"])>1e-10:
                raise ValueError("Headline does not reconcile to all hourly values")
            eligible = [i for i in read(folder/"intents.json") if i["eligible"]]
            if len(eligible)!=row["intent_count"]:
                raise ValueError("Execution-rate denominator changed")
            row["complete_intents_24h"] = sum(i["unfilled_at_expiry_lots"]==0 for i in eligible)
            row["any_fill_intents"] = sum(i["filled_lots"]>0 for i in eligible)
            row["incomplete_intents_24h"] = sum(i["unfilled_at_expiry_lots"]>0 for i in eligible)
            row["reference_residual_under5_intents"] = sum(0<i["unfilled_at_expiry_lots"]*i["reference2_ticks"]<10_000_000 for i in eligible)
            row["reference_residual_at_least5_intents"] = sum(i["unfilled_at_expiry_lots"]*i["reference2_ticks"]>=10_000_000 for i in eligible)
            row["date"] = row["start"][:10]
            for intent in eligible:
                intents.append(dict(intent,scope=scope,case_id=identity))
            if scope=="annual_proxy":
                annual.append(row)
                curves.append({"case_id":identity,"series":"Maker条件模拟(%)","timestamp":pd.Timestamp(row["start"]).isoformat(),"return_pct":0.,"drawdown_pct":0.})
                for index in range(23,len(nav),24):
                    curves.append({"case_id":identity,"series":"Maker条件模拟(%)","timestamp":(stamps.iloc[index]+pd.Timedelta(hours=1)).isoformat(),"return_pct":(nav[index]/200-1)*100,"drawdown_pct":dd[index]*100})
            else:
                risk = bid_metrics[identity]
                if risk["result_file_sha256"]!=sha(folder/"result.json.gz"):
                    raise ValueError("Supplemental BBO risk refers to different simulated holdings")
                row["bbo_bid_max_drawdown"] = risk["bid_max_drawdown"]
                row["spread_update_median_bps"] = risk["spread_update_median_bps"]
                real.append(row)
            files.extend([folder/"case_complete.json",*[folder/name for name in required_files]])
        audits.append({"scope":scope,"accounts":len(summary),"passed":True,"evidence":str(directory/"independent_maker_audit.json")})
    labels = {x["id"]:x["label"] for x in prespec["annual_proxy_scenarios"]}
    for row in annual:
        key = row.get("scenario_id",row["case_id"])
        if key.startswith("annual_"):
            key = key.removeprefix("annual_")
        row["scenario_id"] = key
        row["label"] = labels[key]
    if {r["scenario_id"] for r in annual} != set(labels):
        raise ValueError("All prespecified scenarios, including adverse ones, must be present")
    if {r["date"] for r in real} != set(prespec["real_book_sampling_rule"]["requested_days"]):
        raise ValueError("Twelve separate sample days are required; no silent date substitution")
    reference = read(OLD/"summary.json")
    if (reference["model_sha256"]!=MODEL_SHA or reference["initial_capital"]!=200 or
            reference["scenario"]!="zero_fee_base" or reference["protective_stop"] is not False):
        raise ValueError("Original full-fill reference changed")
    old = pd.read_csv(OLD/"equity_1h.csv.gz",float_precision="round_trip")
    nav = old.equity.to_numpy(dtype=float)
    dd = nav/np.maximum.accumulate(np.r_[200.,nav])[1:]-1
    if abs(nav[-1]/200-1-reference["net_return"])>1e-10 or abs(dd.min()-reference["max_drawdown"])>1e-10:
        raise ValueError("Reused full-fill reference does not reconcile to its equity")
    old_stamps = pd.to_datetime(old.timestamp,utc=True)
    reference_curves = [{"case_id":"reference","series":"旧即时成交对照(%)","timestamp":reference["start"],"return_pct":0.,"drawdown_pct":0.}]
    reference_curves += [{"case_id":"reference","series":"旧即时成交对照(%)","timestamp":(old_stamps.iloc[i]+pd.Timedelta(hours=1)).isoformat(),"return_pct":(nav[i]/200-1)*100,"drawdown_pct":dd[i]*100} for i in range(23,len(nav),24)]
    files += [OLD/"summary.json",OLD/"equity_1h.csv.gz"]
    files.append(root/"real_book_results_decimal_v3/observed_bbo_risk.json")
    sample_intents = [i for i in intents if i["scope"]=="real_book_samples"]
    total = sum(i["planned_lots"]*i["reference2_ticks"] for i in sample_intents)
    unfilled = sum(i["unfilled_at_expiry_lots"]*i["reference2_ticks"] for i in sample_intents)
    pooled = [{"sample_days":12,"eligible_intents":len(sample_intents),"any_fill_intents":sum(i["filled_lots"]>0 for i in sample_intents),
               "completed_intents_24h":sum(i["unfilled_at_expiry_lots"]==0 for i in sample_intents),
               "complete_rate_24h":sum(i["unfilled_at_expiry_lots"]==0 for i in sample_intents)/len(sample_intents) if sample_intents else None,
               "decision_notional_fill_rate_24h":1-unfilled/total if total else None,
               "sample_days_without_eligible_intents":sum(r["intent_count"]==0 for r in real)}]
    common = {"kind":"local-research","label":"ETH-FDUSD frozen SAC seed3 maker simulation","population":"7 full-year trade-proxy scenarios and12 separate observed-BBO day samples; original200FDUSD cash per account, no shared balances",
              "timeRange":"UTC [2025-10-23,2026-10-23) annual scenarios; twelve month-start sample dates are explicit",
              "metricDefinitions":[
                  {"label":"24小时意图完整完成率","definition":"到下一次日线判断前，按精确整数lot计数，已成交数量完全达到固定每日计划数量的可执行意图数/全部可执行意图。撤改子单不增加分母；没有意图时为未知，不报100%。","componentIds":["mk-annual","mk-real","mk-pooled","mk-summary"]},
                  {"label":"24小时金额完成率","definition":"以各意图决策参考价折算，24小时内成交数量金额之和/可执行计划数量金额之和。不是成交子单数百分比。","componentIds":["mk-annual","mk-real","mk-pooled"]},
                  {"label":"扣成本收益","definition":"模拟期末自有现金+ETH按真实小时收盘估值，除初始200FDUSD减1。假设maker手续费0，成交价为模拟限价，不再叠加taker滑点。","componentIds":["mk-annual","mk-real","mk-return","mk-wallet"]},
                  {"label":"最大回撤","definition":"表内1h回撤包含初始200与所有小时收盘NAV，用于旧口径比较；事件回撤逐真实成交打印价标记，单列且不喂入模型。日曲线可能略过小时谷值。","componentIds":["mk-annual","mk-real","mk-dd"]},
                  {"label":"买一估值回撤","definition":"已审计模拟持仓在每次实际观测BBO的bid价格估值，按接收时钟与trade-before-book同刻顺序匹配现金/库存后计算峰谷跌幅。不改变模型、订单或成交；不是保证可执行的清算值。","componentIds":["mk-real"]}],
              "caveats":["全年无实际BBO/MBO排队数据，报价由过去成交价显式生成；全年收益和成交率是条件模拟，非真实maker已验证结果，也不是保证下界。",
                          "采用v3精确数量/金额账本修正浮点尾差；先前v2模拟保留为数值诊断，不作为最终maker结果。",
                          "十二个日样本使用实际捕获L2重建买一/卖一和逐笔成交，但FIFO队列仍未知，严格穿价与参与率仍是模拟假设。",
                          "日样本各自从200现金开始，不拼接、不复利成年收益；每日只判断一次，通常仅能提供买入样本，不能据此宣称卖出执行已校准。",
                          "maker手续费0按用户研究条件，未查询私有账户有效费率；不调用订单、账户或凭证接口，不模拟其他机器人的STP干扰。",
                          "最小新单5FDUSD、数量步长0.0001ETH、价格步长0.01FDUSD及延迟均为冻结模拟参数，未宣称已验证全年历史过滤器变更。",
                          "收益含期末ETH按小时收盘价估值；未执行期末强制清仓，可实现净清算值尚未验证。",
                          "原ETHUSDT身份与权重保留，未重训。seed3在观察原年度成绩后指定，本轮不构成新盲测。",
                          "没有10%保护；部分成交、未成交、取消确认期间成交和期末未终态均保留。"]}
    queries = {}
    files = list(dict.fromkeys(files))
    def query(identity,rows,method):
        source = deepcopy(common)
        source.update(files=[str(p) for p in files],fileHashes={str(p):sha(p) for p in files},
                      references=[{"title":"Binance官方公开现货数据","url":"https://github.com/binance/binance-public-data","approvedForReport":True},
                                  {"title":"Tardis CSV来源与公开月首日规则","url":"https://docs.tardis.dev/downloadable-csv-files/overview","approvedForReport":True},
                                  {"title":"队列模型和回放假设的边界","url":"https://hftbacktest.readthedocs.io/en/latest/order_fill.html","approvedForReport":True}])
        queries[identity] = {"rows":clean_json(rows),"source":source,"methods":[{"language":"text","code":method}]}
    query("annual_scenarios",annual,"Every fixed source policy re-inferred from its own maker cash, inventory and hourly drawdown. Seven prespecified quote/participation/latency/reprice scenarios, all reported; no OHLC-touch fills.")
    query("real_book_samples",sorted(real,key=lambda r:r["date"]),"Twelve separate complete UTC capture days, each independent200 cash, actual quote and trade rows merged by local receipt time. At midnight without an observed fresh quote, fixed daily plan sizing uses the previous completed-hour close; actual limit placement still waits for a fresh received BBO. No forced trades, no concatenation across monthly gaps.")
    query("pooled_sample_execution",pooled,"Pool actual eligible-intent numerators and denominators; money weighting at each fixed intent reference price. Do not average per-day rates or combine day profits into annual returns.")
    query("equity_history",curves+reference_curves,"Initial cash plus every completed daily boundary for maker scenarios and the exact reused full-fill reference. Table MDD uses full hourly observations; displayed daily DD retains the full-hour running highwater.")
    query("reference_history",reference_curves,"Previously completed and audited same-model, same-year, same200FDUSD full-fill zero-fee/.02% adverse-slippage reference. Reused reference, not a new maker run.")
    query("reference_summary",[reference],"Original financial result retained unchanged; full-fill execution differs from the new passive limit simulations.")
    query("audit_evidence",audits,"Require actual execution, exact independent repeated results, immutable model hashes/counters and raw-source financial/order/feature audit for each scope.")
    return {"surface":"report","status":"reviewed","buildStatus":"complete","title":"ETH-FDUSD maker模拟：成交率、收益和回撤","generatedAt":datetime.now(timezone.utc).isoformat(),"filters":[],"queries":queries,
            "report":{"asOf":"2026-10-22","scope":"eth_sac_seed3_maker_20261101","researchOnly":True,"trainingPerformed":False,"protectiveStop":False,"realOrders":0,"makerAnnualValidated":False}}, {"files":{str(p):sha(p) for p in files},"annual_cases":7,"real_book_sample_days":12}


def build_report(root, *, wsl_node):
    from scripts.btceth_rl_report_app import DataRuntime,host_path
    root = Path(root).resolve()
    snapshot,inputs = reviewed_snapshot(root)
    dest = root/"report"
    dest.mkdir(parents=True,exist_ok=True)
    write(dest/"reviewed_snapshot.json",snapshot)
    write(dest/"report_input_manifest.json",inputs)
    project = dest/"report_app"
    owner = project/".maker-authoring.json"
    if project.exists() and not owner.exists():
        raise FileExistsError("Preserve unrelated report source")
    if owner.exists():
        for name,expected in read(owner)["authored_sha256"].items():
            if sha(project/name)!=expected:
                raise RuntimeError("Preserve independent report edits")
    runtime = DataRuntime(build_mode="wsl",wsl_node=wsl_node)
    prep = (runtime.run("data-app.mjs","prepare","--project-dir",project,cwd=dest) if project.exists() else
            runtime.run("prepare-data-app.mjs","--surface","report","--output",project,"--snapshot",dest/"reviewed_snapshot.json",cwd=dest))
    if "src/content/" not in (project/"AGENTS.md").read_text(encoding="utf-8"):
        raise RuntimeError("Unexpected authoring boundary")
    docs = prep["documentation"]
    host_path(docs["entryPoint"]).read_text(encoding="utf-8")
    for name in ("narrative/reports.md","charts/charts.md","tables/tables.md","controls/controls.md","sources/sources.md"):
        (host_path(docs["referenceRoot"])/name).read_text(encoding="utf-8")
    prepared = read(project/"src/data.json")
    snapshot["id"] = prepared["id"]
    if "legacyPresentationTitle" in prepared:
        snapshot["legacyPresentationTitle"] = prepared["legacyPresentationTitle"]
    write(project/"src/data.json",snapshot)
    targets = {Path(__file__).with_suffix(".jsx"):project/"src/content/report/ReportContent.jsx",Path(__file__).with_suffix(".css"):project/"src/content/report/maker-report.css"}
    for source,target in targets.items():
        shutil.copyfile(source,target)
    write(owner,{"authored_sha256":{p.relative_to(project).as_posix():sha(p) for p in targets.values()}})
    check = runtime.run("data-app.mjs","check","--project-dir",project,"--json",cwd=dest)
    build = runtime.run("data-app.mjs","build","--project-dir",project,"--separate-data",cwd=dest)
    export = runtime.run("data-app.mjs","export-html","--project-dir",project,"--output",project/".data-app-offline/exports/maker.html",cwd=dest)
    shutil.copyfile(project/".data-app-offline/exports/maker.html",dest/"report.html")
    receipt = {"built":True,"published":False,"html_path":str(dest/"report.html"),"html_sha256":sha(dest/"report.html"),"check":check,"build":build,"export":export}
    write(dest/"report_build.json",receipt)
    return receipt


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--wsl-node",required=True)
    args = parser.parse_args()
    print(json.dumps(build_report(args.root,wsl_node=args.wsl_node),ensure_ascii=False))
