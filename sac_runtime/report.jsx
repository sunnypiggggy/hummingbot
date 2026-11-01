import React, {useState} from "react";
import {DataComponent, DataTable, Dropdown, EvidenceChart, ReportSection, RichNarrative, useDataApp} from "../../data-app-public.jsx";
import "./eth-fdusd-sac-report.css";

const pct=v=>typeof v==="number"?`${v>0?"+":""}${(v*100).toFixed(2)}%`:"—";
const dd=v=>typeof v==="number"?`${Math.abs(v*100).toFixed(2)}%`:"—";
const cash=v=>typeof v==="number"?v.toFixed(2):"—";
const VARIANTS={legacy_fractional:"原小数数量对照",filters:"加入最小订单",filters_protection10:"最小订单＋10%保护"};
const COHORTS={historical:"原365天对照",recent:"近期候选验证"};

export function ReportContent(){
  const {appTitle,reviewedPeriodRows}=useDataApp();
  const q=id=>reviewedPeriodRows(id,{period:"history"});
  const summary=q("account_summary"),seeds=q("seed_statistics"),history=q("equity_history"),months=q("monthly_returns"),training=q("training_records"),audits=q("audit_evidence");
  const [cohort,setCohort]=useState("recent"),[phase,setPhase]=useState("evaluation"),[cost,setCost]=useState("base"),[metric,setMetric]=useState("net_return");
  const scope=r=>r.cohort===cohort&&r.phase===phase;
  const primary=summary.filter(r=>scope(r)&&r.seed===0);
  const pairs=Object.entries(VARIANTS).map(([variant,label])=>{
    const base=primary.find(r=>r.variant===variant&&r.scenario==="base"),stress=primary.find(r=>r.variant===variant&&r.scenario==="stress");
    return {variant,label,base_return:base?.net_return,base_dd:base?.max_drawdown,stress_return:stress?.net_return,stress_dd:stress?.max_drawdown,fees:base?.fees,locked:base?.risk_locked};
  });
  const stat=seeds.filter(r=>scope(r)&&r.scenario===cost);
  const ids=new Set(primary.filter(r=>r.scenario===cost).map(r=>r.run_id));
  const curveSource=history.filter(r=>ids.has(r.run_id));
  const plot=new Map();
  curveSource.forEach(r=>{const date=r.timestamp.replace(" ","T");if(!plot.has(date))plot.set(date,{timestamp:date});plot.get(date)[`${VARIANTS[r.variant]}（%）`]=r[metric]*100;});
  const fields=Object.values(VARIANTS).map(v=>`${v}（%）`);
  const selected=primary.find(r=>r.scenario==="base"&&r.variant==="filters_protection10");
  const monthRows=months.filter(r=>r.run_id===selected?.run_id);
  const details=summary.filter(r=>scope(r)&&r.scenario===cost);
  const summaryText=selected?`## 结果概览\n\n**${COHORTS[cohort]}，${phase==="evaluation"?"评估集":"验证集"}，固定 seed 0。** 加入最小订单与10%保护后，主成本扣费收益为 **${pct(selected.net_return)}**，最大小时回撤 **${dd(selected.max_drawdown)}**，期末权益 **${cash(selected.final_equity)} FDUSD**。\n\n全部10份模型均从真实ETH-FDUSD行情独立训练，每个账户200 FDUSD。下表把原规则、最小订单和10%保护的影响直接并列。seed 0在训练前已固定，其他四份用于观察随机性，未按评估收益更换模型。`:"完整评估尚不可用。";
  return <article className="report-content eth-fdusd-sac-report">
    <header className="report-hero"><h1>{appTitle}</h1><RichNarrative id="fdusd-deck" value="ETH-FDUSD · SAC · 独立200 FDUSD · 容器默认停单 · 未授权实盘"/></header>
    <div className="fdusd-controls"><Dropdown label="研究窗口" showLabel value={cohort} choices={["historical","recent"]} choiceLabels={COHORTS} onChange={setCohort}/><Dropdown label="数据阶段" showLabel value={phase} choices={["validation","evaluation"]} choiceLabels={{validation:"验证集",evaluation:"评估集"}} onChange={setPhase}/></div>
    <ReportSection id="fdusd-overview" title="结果概览" queryId="account_summary" sourceRows={primary} showHeading={false}><RichNarrative id="fdusd-overview-copy" value={summaryText}/></ReportSection>
    <DataComponent id="fdusd-primary" title="固定seed 0：扣费收益和最大回撤直接对比" queryId="account_summary" sourceRows={primary} displayRows={pairs} kind="table"><DataTable rows={pairs} rowKey="variant" searchable={false} caption="收益已扣研究手续费和滑点；两档成本使用相同冻结模型，各账户独立200 FDUSD" columns={[{field:"label",label:"规则"},{field:"base_return",label:"主成本收益",renderCell:pct},{field:"base_dd",label:"主成本回撤",renderCell:dd},{field:"stress_return",label:"压力收益",renderCell:pct},{field:"stress_dd",label:"压力回撤",renderCell:dd},{field:"fees",label:"主成本费用FDUSD",renderCell:cash},{field:"locked",label:"曾触发保护",renderCell:v=>v?"是":"否"}]}/></DataComponent>
    <RichNarrative id="fdusd-execution-limit" value="**以上均为保守taker成交研究，不是maker全年收益。** 主成本单边手续费0.10%、不利滑点0.02%；压力成本0.20%、0.05%。缺少历史排队证据，未把K线触价当成maker成交。历史数量过滤器未完整重建，最小订单使用已明确列出的当前规则假设。保护版采用小时收盘判断、下一小时开盘退出；容器使用实时行情，不能视为相同精度或保证最终回撤≤10%。"/>
    <div className="fdusd-controls"><Dropdown label="图表及种子成本" showLabel value={cost} choices={["base","stress"]} choiceLabels={{base:"主成本",stress:"压力成本"}} onChange={setCost}/><Dropdown label="曲线指标" showLabel value={metric} choices={["net_return","drawdown"]} choiceLabels={{net_return:"累计扣费收益",drawdown:"回撤"}} onChange={setMetric}/></div>
    <EvidenceChart id="fdusd-curve" title={`固定seed 0 · ${metric==="net_return"?"累计扣费收益":"日末回撤"}`} queryId="equity_history" sourceRows={curveSource} rows={[...plot.values()].sort((a,b)=>a.timestamp.localeCompare(b.timestamp))} spec={{type:"line",x:"timestamp",y:fields[0],fields,stackable:false,valueDecimals:2,yLabel:"百分比（%）",colors:{[fields[0]]:"#64748b",[fields[1]]:"#2563eb",[fields[2]]:"#087f5b"}}} height={340}/>
    <DataComponent id="fdusd-seeds" title="五个seed：收益分散程度与回撤" queryId="seed_statistics" sourceRows={stat} displayRows={stat} kind="table"><DataTable rows={stat} rowKey="variant" searchable={false} caption="五个种子描述同一市场上的训练差异，不是五份独立行情样本" columns={[{field:"variant",label:"规则",renderCell:v=>VARIANTS[v]},{field:"median_return",label:"收益中位数",renderCell:pct},{field:"min_return",label:"最差收益",renderCell:pct},{field:"max_return",label:"最好收益",renderCell:pct},{field:"std_return",label:"收益标准差",renderCell:dd},{field:"median_dd",label:"回撤中位数",renderCell:dd},{field:"worst_dd",label:"最差回撤",renderCell:dd},{field:"positive_seeds",label:"盈利种子",renderCell:v=>`${v}/5`}]}/></DataComponent>
    <DataComponent id="fdusd-details" title="各seed明细" queryId="account_summary" sourceRows={details} displayRows={details} kind="table"><DataTable rows={details} rowKey="run_id" columns={[{field:"variant",label:"规则",renderCell:v=>VARIANTS[v]},{field:"seed",label:"seed"},{field:"net_return",label:"扣费收益",renderCell:pct},{field:"max_drawdown",label:"最大回撤",renderCell:dd},{field:"fees",label:"费用FDUSD",renderCell:cash},{field:"fills",label:"成交笔数"},{field:"skipped_orders",label:"不足最小订单"},{field:"net_liquidation_return",label:"净清算收益",renderCell:pct}]}/></DataComponent>
    <DataComponent id="fdusd-months" title="保护版seed 0：主成本月度收益" queryId="monthly_returns" sourceRows={monthRows} displayRows={monthRows} kind="table"><DataTable rows={monthRows} rowKey="month" searchable={false} columns={[{field:"month",label:"月份"},{field:"return",label:"月收益",renderCell:pct}]}/></DataComponent>
    <ReportSection id="fdusd-method" title="模型与证据边界" queryId="protocol" sourceRows={q("protocol")}><RichNarrative id="fdusd-method-copy" value="原365天评估：2025-10-23至2026-10-23；训练截止2025-04-23，验证截止2025-10-23。近期评估：2026-08-01至2026-10-31；训练截止2026-05-01，验证截止2026-08-01。全部UTC、左闭右开，先取200天完整真实ETH-FDUSD预热。SAC固定gamma 0.995、128×128网络、学习率0.0003、32,768步；13项因果输入，单币独立账本，无组合或五模型平均。该市场历史已被研究观察，不能称为新的盲测市场。评估后不重新训练再冒称同一已验证制品。"/></ReportSection>
    <DataComponent id="fdusd-training" title="10份实际训练记录" queryId="training_records" sourceRows={training} displayRows={training} kind="table"><DataTable rows={training} rowKey="model_sha256" columns={[{field:"cohort",label:"窗口",renderCell:v=>COHORTS[v]},{field:"seed",label:"seed"},{field:"steps",label:"实际步数",renderCell:v=>v.toLocaleString("en-US")},{field:"updates",label:"梯度更新",renderCell:v=>v.toLocaleString("en-US")},{field:"train_end",label:"训练截止"},{field:"cpu_gpu_max_error",label:"CPU/GPU动作误差",renderCell:v=>v.toExponential(2)}]}/></DataComponent>
    <DataComponent id="fdusd-audits" title="财务与可复现核验" queryId="audit_evidence" sourceRows={audits} displayRows={audits} kind="table"><DataTable rows={audits} rowKey="audit" searchable={false} columns={[{field:"audit",label:"核验"},{field:"passed",label:"结果",renderCell:v=>v?"通过":"未完成"},{field:"accounts",label:"账户"},{field:"repeat_audits",label:"重复运行"},{field:"models",label:"模型"},{field:"checks",label:"检查数"}]}/></DataComponent>
  </article>;
}
