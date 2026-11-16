import React, {useState} from "react";
import {DataComponent, DataTable, Dropdown, EvidenceChart, ReportSection, RichNarrative, useDataApp} from "../../data-app-public.jsx";
import "./no-protection-report.css";

const pct=v=>typeof v==="number"?`${v>0?"+":""}${(v*100).toFixed(2)}%`:"—";
const dd=v=>typeof v==="number"?`${Math.abs(v*100).toFixed(2)}%`:"—";
const cash=v=>typeof v==="number"?v.toFixed(2):"—";
const pp=v=>typeof v==="number"?`${v>0?"+":""}${v.toFixed(2)}个百分点`:"—";

export function ReportContent(){
  const {appTitle,reviewedPeriodRows}=useDataApp();
  const q=id=>reviewedPeriodRows(id,{period:"history"});
  const accounts=q("account_summary"),stats=q("seed_statistics"),history=q("equity_history"),old=q("old_protected_comparison"),months=q("monthly_returns");
  const [cost,setCost]=useState("base");
  const paired=[0,1,2,3,4].map(seed=>{
    const a=accounts.find(r=>r.seed===seed&&r.scenario==="base"),b=accounts.find(r=>r.seed===seed&&r.scenario==="stress");
    return {seed,base_return:a.net_return,base_dd:a.max_drawdown,base_fees:a.fees,base_fills:a.fills,stress_return:b.net_return,stress_dd:b.max_drawdown,stress_fees:b.fees,stress_fills:b.fills};
  });
  const primary=accounts.find(r=>r.seed===0&&r.scenario==="base"),base=stats.find(r=>r.scenario==="base");
  const curve=history.filter(r=>r.scenario===cost),comparison=old.filter(r=>r.scenario===cost),monthly=months.filter(r=>r.scenario===cost);
  return <article className="report-content no-protection-report">
    <header className="report-hero"><h1>{appTitle}</h1><RichNarrative id="np-byline" value="ETH-FDUSD · 每账户200 FDUSD · 2025-10-23至2026-10-23 UTC · 原冻结模型，未重训"/></header>
    <ReportSection id="np-overview" title="结果概览" queryId="account_summary" sourceRows={accounts}>
      <RichNarrative id="np-summary-copy" value={`固定seed 0取消10%保护后，主成本扣费收益 **${pct(primary.net_return)}**，最大回撤 **${dd(primary.max_drawdown)}**，全年成交${primary.fills}笔，手续费${cash(primary.fees)} FDUSD。\n\n五个预先固定seed中，主成本盈利 **${base.positive_seeds}/5**；收益中位数${pct(base.median_return)}，范围${pct(base.min_return)}至${pct(base.max_return)}。seed用于观察训练随机性，未按全年最高收益换模型。`}/>
    </ReportSection>
    <DataComponent id="np-main" title="本次无10%保护：五个seed逐一对比" queryId="account_summary" sourceRows={accounts} displayRows={paired} kind="table">
      <DataTable rows={paired} rowKey="seed" searchable={false} caption="主成本：单边手续费0.10%＋不利滑点0.02%；压力：0.20%＋0.05%。每行同一冻结模型，两份独立200 FDUSD账户。" columns={[{field:"seed",label:"seed"},{field:"base_return",label:"主成本收益",renderCell:pct},{field:"base_dd",label:"主成本回撤",renderCell:dd},{field:"base_fees",label:"主费用FDUSD",renderCell:cash},{field:"base_fills",label:"主成交数"},{field:"stress_return",label:"压力收益",renderCell:pct},{field:"stress_dd",label:"压力回撤",renderCell:dd},{field:"stress_fees",label:"压力费用FDUSD",renderCell:cash},{field:"stress_fills",label:"压力成交数"}]}/>
    </DataComponent>
    <RichNarrative id="np-execution-note" value="**这次仅取消回测的10%净值保护及触发锁定，SAC自己的减仓与退出仍保留。** 最小订单、数量取整、最高95%目标币仓及5%现金目标保持原规则。所有收益均为保守taker成交研究，**不是maker全年收益**。本地交易容器继续STOPPED，容器的10%保护配置未改动。"/>
    <div className="np-controls"><Dropdown label="下方曲线、月份与旧版对照成本" showLabel value={cost} choices={["base","stress"]} choiceLabels={{base:"主成本：0.10%手续费＋0.02%滑点",stress:"压力：0.20%手续费＋0.05%滑点"}} onChange={setCost}/></div>
    <EvidenceChart id="np-return" title="固定seed 0：全年累计扣费收益" queryId="equity_history" sourceRows={curve} rows={curve} height={330} spec={{type:"line",x:"timestamp",y:"net_return_pct",fields:["net_return_pct"],stackable:false,valueDecimals:2,yLabel:"扣费收益（%）",colors:{net_return_pct:"#2563eb"}}}/>
    <EvidenceChart id="np-dd" title="固定seed 0：按完整小时权益计算的回撤" queryId="equity_history" sourceRows={curve} rows={curve} height={300} spec={{type:"line",x:"timestamp",y:"drawdown_pct",fields:["drawdown_pct"],stackable:false,valueDecimals:2,yLabel:"相对历史高点（%）",colors:{drawdown_pct:"#b45309"}}}/>
    <DataComponent id="np-stats" title="五个seed的稳定性" queryId="seed_statistics" sourceRows={stats} displayRows={stats} kind="table"><DataTable rows={stats} rowKey="scenario" searchable={false} caption="同一段市场上的五次训练差异，不能当成五份独立市场验证。" columns={[{field:"scenario",label:"成本",renderCell:v=>v==="base"?"主成本":"压力成本"},{field:"median_return",label:"收益中位数",renderCell:pct},{field:"min_return",label:"最差收益",renderCell:pct},{field:"max_return",label:"最好收益",renderCell:pct},{field:"std_return",label:"收益标准差",renderCell:dd},{field:"worst_dd",label:"最深回撤",renderCell:dd},{field:"positive_seeds",label:"盈利seed",renderCell:v=>`${v}/5`}]}/></DataComponent>
    <DataComponent id="np-months" title="固定seed 0：月度扣费收益" queryId="monthly_returns" sourceRows={monthly} displayRows={monthly} kind="table"><DataTable rows={monthly} rowKey="month" searchable={false} caption="首尾10月仅包含固定365天窗口内的日期。" columns={[{field:"month",label:"月份"},{field:"return",label:"月收益",renderCell:pct}]}/></DataComponent>
    <ReportSection id="np-old-heading" title="旧10%保护版：历史对照，不是本次重跑" queryId="old_protected_comparison" sourceRows={comparison}><RichNarrative id="np-old-copy" value="下面另列旧研究中相同365天、相同seed及成本的10%保护结果。新报告主表和曲线始终只显示本次无保护账户；历史保护版文件、模型及报告均未改动。"/></ReportSection>
    <DataComponent id="np-old" title="同seed比较：取消保护后的变化" queryId="old_protected_comparison" sourceRows={comparison} displayRows={comparison} kind="table"><DataTable rows={comparison} rowKey="seed" searchable={false} columns={[{field:"seed",label:"seed"},{field:"new_return",label:"本次无保护收益",renderCell:pct},{field:"old_return",label:"旧保护版收益",renderCell:pct},{field:"return_difference_pp",label:"收益变化",renderCell:pp},{field:"new_dd",label:"本次无保护回撤",renderCell:dd},{field:"old_dd",label:"旧保护版回撤",renderCell:dd},{field:"old_risk_triggers",label:"旧版保护触发数"}]}/></DataComponent>
    <ReportSection id="np-method" title="回测口径与证据边界" queryId="audit_evidence" sourceRows={q("audit_evidence")}><RichNarrative id="np-method-copy" value="使用原历史组五份ETH-FDUSD SAC模型，训练截止2025-04-23，验证截止2025-10-23；未重训、未追加选参。评估窗口为[2025-10-23 00:00，2026-10-23 00:00)UTC，共365个完整日。每个账户独立200 FDUSD，无杠杆、无借币。信号按已完成日线，00UTC减仓、01UTC加仓。最大回撤含初始本金并检查全部8760个小时收盘。研究手续费和滑点不是账户历史实际费率；过滤器为已声明的当前规则历史研究假设。期末保留真实模拟持仓估值，不强制清仓。相同市场已被观察，此次结果不构成新的盲测或实盘授权。"/></ReportSection>
    <DataComponent id="np-audit" title="本次重跑与重复核验" queryId="audit_evidence" sourceRows={q("audit_evidence")} displayRows={q("audit_evidence")} kind="table"><DataTable rows={q("audit_evidence")} rowKey="item" searchable={false} columns={[{field:"item",label:"核验"},{field:"count",label:"账户数"},{field:"passed",label:"结果",renderCell:v=>v?"通过":"未完成"}]}/></DataComponent>
  </article>;
}
