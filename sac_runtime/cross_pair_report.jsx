import React, {useState} from "react";
import {DataComponent, DataTable, Dropdown, EvidenceChart, ReportSection, RichNarrative, useDataApp} from "../../data-app-public.jsx";
import "./cross-pair-report.css";

const pct=v=>typeof v==="number"?`${v>0?"+":""}${(v*100).toFixed(2)}%`:"—";
const dd=v=>typeof v==="number"?`${Math.abs(v*100).toFixed(2)}%`:"—";
const cash=v=>typeof v==="number"?v.toFixed(2):"—";
const pp=v=>typeof v==="number"?`${v>0?"+":""}${v.toFixed(2)}个百分点`:"—";
const label=g=>g==="source_usdt"?"原USDT模型 → FDUSD":"当前FDUSD模型";
const costLabel=c=>c==="base"?"主成本":"压力成本";
const SERIES=["原USDT模型(%)","当前FDUSD模型(%)"];
const COLORS={"原USDT模型(%)":"#2563eb","当前FDUSD模型(%)":"#b45309"};

function wideCurves(rows,field){
  const grouped=new Map();
  rows.forEach(r=>{
    if(!grouped.has(r.timestamp))grouped.set(r.timestamp,{timestamp:r.timestamp});
    grouped.get(r.timestamp)[r.model_group==="source_usdt"?SERIES[0]:SERIES[1]]=r[field];
  });
  return [...grouped.values()].sort((a,b)=>a.timestamp.localeCompare(b.timestamp));
}

export function ReportContent(){
  const {appTitle,reviewedPeriodRows}=useDataApp();
  const q=id=>reviewedPeriodRows(id,{period:"history"});
  const accounts=q("account_summary"),stats=q("seed_statistics"),history=q("equity_history"),pairs=q("paired_comparison"),months=q("monthly_returns");
  const [cost,setCost]=useState("base");
  const source=accounts.find(r=>r.model_group==="source_usdt"&&r.seed===0&&r.scenario==="base");
  const native=accounts.find(r=>r.model_group==="native_fdusd"&&r.seed===0&&r.scenario==="base");
  const sourceStats=stats.find(r=>r.model_group==="source_usdt"&&r.scenario==="base");
  const nativeStats=stats.find(r=>r.model_group==="native_fdusd"&&r.scenario==="base");
  const primary=accounts.filter(r=>r.seed===0).sort((a,b)=>a.scenario.localeCompare(b.scenario)||b.model_group.localeCompare(a.model_group));
  const currentPairs=pairs.filter(r=>r.scenario===cost);
  const curveSource=history.filter(r=>r.scenario===cost);
  const returnRows=wideCurves(curveSource,"net_return_pct"),drawdownRows=wideCurves(curveSource,"drawdown_pct");
  const monthlySource=months.filter(r=>r.scenario===cost),monthly=new Map();
  monthlySource.forEach(r=>{
    if(!monthly.has(r.month))monthly.set(r.month,{month:r.month});
    monthly.get(r.month)[r.model_group==="source_usdt"?"source_return":"native_return"]=r.return;
  });
  return <article className="report-content cross-pair-report">
    <header className="report-hero"><h1>{appTitle}</h1><RichNarrative id="cp-byline" value="两组均交易ETH-FDUSD · 每账户200 FDUSD · 2025-10-23至2026-10-23 UTC · 冻结权重，无重训、无10%保护"/></header>
    <ReportSection id="cp-overview" title="结果概览" queryId="account_summary" sourceRows={accounts}>
      <RichNarrative id="cp-summary" value={`预先固定的seed 0：原ETH-USDT模型迁移到ETH-FDUSD后，主成本扣费收益 **${pct(source.net_return)}**、最大回撤 **${dd(source.max_drawdown)}**；当前ETH-FDUSD模型为 **${pct(native.net_return)}**、**${dd(native.max_drawdown)}**。迁移模型的收益变化为${pp((source.net_return-native.net_return)*100)}。\n\n五个固定seed中，原USDT模型主成本盈利 **${sourceStats.positive_seeds}/5**，收益中位数${pct(sourceStats.median_return)}；当前FDUSD模型盈利 **${nativeStats.positive_seeds}/5**，中位数${pct(nativeStats.median_return)}。两组均未按年度最高收益更换seed。`}/>
    </ReportSection>
    <DataComponent id="cp-primary" title="固定seed 0：直接比较扣费收益与最大回撤" queryId="account_summary" sourceRows={accounts.filter(r=>r.seed===0)} displayRows={primary} kind="table">
      <DataTable rows={primary} rowKey="run_id" searchable={false} caption="主成本：单边手续费0.10%＋不利滑点0.02%；压力：0.20%＋0.05%。期末资金含现金及ETH市值，未强制平仓。" columns={[
        {field:"model_group",label:"冻结模型",renderCell:label},{field:"scenario",label:"成本",renderCell:costLabel},
        {field:"net_return",label:"扣费收益",renderCell:pct},{field:"max_drawdown",label:"最大回撤",renderCell:dd},
        {field:"final_equity",label:"期末FDUSD",renderCell:cash},{field:"fees",label:"手续费FDUSD",renderCell:cash},
        {field:"fills",label:"成交数"}]}/>
    </DataComponent>
    <RichNarrative id="cp-execution-note" value="**此处是两份模型在相同ETH-FDUSD市场上的新对照，不是把旧ETH-USDT收益搬过来。** 原USDT模型的训练身份与文件哈希保持原样；本次只做跨交易对推理研究。两组均使用同样的订单过滤器及保守taker费用，**不是maker免手续费收益**。"/>
    <div className="cp-controls"><Dropdown label="下方曲线、配对与月度比较的成本" showLabel value={cost} choices={["base","stress"]} choiceLabels={{base:"主成本：0.10%手续费＋0.02%滑点",stress:"压力：0.20%手续费＋0.05%滑点"}} onChange={setCost}/></div>
    <EvidenceChart id="cp-return" title="固定seed 0：两模型全年累计扣费收益" queryId="equity_history" sourceRows={curveSource} rows={returnRows} height={350} spec={{type:"line",x:"timestamp",y:SERIES[0],fields:SERIES,stackable:false,valueDecimals:2,yLabel:"扣费收益（%）",colors:COLORS}}/>
    <EvidenceChart id="cp-dd" title="固定seed 0：两模型相对历史高点的回撤" queryId="equity_history" sourceRows={curveSource} rows={drawdownRows} height={320} spec={{type:"line",x:"timestamp",y:SERIES[0],fields:SERIES,stackable:false,valueDecimals:2,yLabel:"回撤（%）",colors:COLORS}}/>
    <DataComponent id="cp-paired" title="五个seed配对：原USDT模型迁移后与当前模型比较" queryId="paired_comparison" sourceRows={currentPairs} displayRows={currentPairs} kind="table"><DataTable rows={currentPairs} rowKey="seed" searchable={false} caption="收益变化=原USDT模型迁移收益−当前FDUSD模型收益；回撤减少为正表示迁移模型回撤更小。" columns={[
      {field:"seed",label:"seed"},{field:"source_return",label:"原USDT模型收益",renderCell:pct},
      {field:"native_return",label:"当前FDUSD模型收益",renderCell:pct},{field:"return_difference_pp",label:"收益变化",renderCell:pp},
      {field:"source_dd",label:"原USDT模型回撤",renderCell:dd},{field:"native_dd",label:"当前FDUSD模型回撤",renderCell:dd},
      {field:"drawdown_reduction_pp",label:"回撤减少",renderCell:pp}]}/></DataComponent>
    <DataComponent id="cp-stats" title="五个seed的收益与回撤稳定性" queryId="seed_statistics" sourceRows={stats} displayRows={stats.map(r=>({...r,id:`${r.model_group}-${r.scenario}`}))} kind="table"><DataTable rows={stats.map(r=>({...r,id:`${r.model_group}-${r.scenario}`}))} rowKey="id" searchable={false} caption="同一市场历史上的训练随机性差异；每组固定5个seed，不是五份独立市场验证。" columns={[
      {field:"model_group",label:"模型",renderCell:label},{field:"scenario",label:"成本",renderCell:costLabel},
      {field:"median_return",label:"收益中位数",renderCell:pct},{field:"min_return",label:"最差收益",renderCell:pct},
      {field:"max_return",label:"最好收益",renderCell:pct},{field:"std_return",label:"收益标准差",renderCell:dd},
      {field:"median_dd",label:"回撤中位数",renderCell:dd},{field:"worst_dd",label:"最深回撤",renderCell:dd},
      {field:"positive_seeds",label:"盈利seed",renderCell:v=>`${v}/5`}]}/></DataComponent>
    <DataComponent id="cp-months" title="固定seed 0：月度扣费收益" queryId="monthly_returns" sourceRows={monthlySource} displayRows={[...monthly.values()]} kind="table"><DataTable rows={[...monthly.values()]} rowKey="month" searchable={false} caption="首尾10月为固定365天内的部分月份。" columns={[{field:"month",label:"月份"},{field:"source_return",label:"原USDT模型",renderCell:pct},{field:"native_return",label:"当前FDUSD模型",renderCell:pct}]}/></DataComponent>
    <ReportSection id="cp-method" title="冻结模型与回测口径" queryId="model_identity" sourceRows={q("model_identity")}>
      <RichNarrative id="cp-method-copy" value="原ETH-USDT模型训练区间为[2020-01-01，2025-01-01)，当前ETH-FDUSD历史模型为[2024-02-21，2025-04-23)。本次直接读取两组各5个原始检查点，未训练、未更新权重，预定seed0为主对照。只替换评估市场及独立账户，13项特征全部由真实ETH-FDUSD行情按原公式因果计算，不混入USDT价格。\n\n两组均为[2025-10-23 00:00，2026-10-23 00:00)UTC的365个完整日、独立200 FDUSD、无借币及杠杆。已完成日线决策，00UTC减仓、01UTC加仓；最高95%目标币仓、最低5%现金、2.5%调仓带宽。保留最小订单及数量取整，取消研究中的10%强制退出与锁定，SAC自己的减仓和退出仍执行。\n\n收益已扣模拟taker费用及不利滑点；最大回撤含初始本金并使用全部8760小时收盘权益。该365天此前已被观察，迁移结果不构成新的盲测或实盘有效性证明。本地交易容器继续停单，生产风控配置未因研究变更。"/>
    </ReportSection>
    <DataComponent id="cp-models" title="模型来源：训练交易对与评估交易对分别记录" queryId="model_identity" sourceRows={q("model_identity")} displayRows={q("model_identity").map(r=>({...r,id:`${r.model_group}-${r.seed}`}))} kind="table"><DataTable rows={q("model_identity").map(r=>({...r,id:`${r.model_group}-${r.seed}`}))} rowKey="id" searchable={false} columns={[
      {field:"model_group",label:"模型",renderCell:label},{field:"seed",label:"seed"},{field:"trained_symbol",label:"训练交易对"},
      {field:"evaluation_symbol",label:"本次交易对"},{field:"model_sha256",label:"原权重SHA-256",renderCell:v=>v.slice(0,16)+"…"},
      {field:"retrained",label:"本次重训",renderCell:v=>v?"是":"否"}]}/></DataComponent>
    <DataComponent id="cp-audit" title="实际执行与独立核验" queryId="audit_evidence" sourceRows={q("audit_evidence")} displayRows={q("audit_evidence")} kind="table"><DataTable rows={q("audit_evidence")} rowKey="item" searchable={false} columns={[{field:"item",label:"核验"},{field:"count",label:"账户数"},{field:"passed",label:"结果",renderCell:v=>v?"通过":"未完成"}]}/></DataComponent>
  </article>;
}
