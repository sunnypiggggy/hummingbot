import React, {useState} from "react";
import {DataComponent, DataTable, Dropdown, EvidenceChart, ReportSection, RichNarrative, useDataApp} from "../../data-app-public.jsx";
import "./zero-fee-report.css";

const pct=v=>typeof v==="number"?(v>0?"+":"")+(v*100).toFixed(2)+"%":"—";
const dd=v=>typeof v==="number"?Math.abs(v*100).toFixed(2)+"%":"—";
const cash=v=>typeof v==="number"?v.toFixed(2):"—";
const pp=v=>typeof v==="number"?(v>0?"+":"")+v.toFixed(2)+"个百分点":"—";
const ORDER=["original_base","zero_fee_base","original_stress","zero_fee_stress"];
const LABELS={original_base:"原手续费：0.10%",zero_fee_base:"零手续费情景：0%",original_stress:"原压力手续费：0.20%",zero_fee_stress:"零手续费压力情景：0%"};
const SLIPS={original_base:"0.02%",zero_fee_base:"0.02%",original_stress:"0.05%",zero_fee_stress:"0.05%"};
const SERIES=["原手续费(%)","零手续费情景(%)"];
const COLORS={"原手续费(%)":"#b45309","零手续费情景(%)":"#2563eb"};
const scenarioForBand=band=>band==="base"?["original_base","zero_fee_base"]:["original_stress","zero_fee_stress"];

function wideCurves(rows,field){
  const grouped=new Map();
  rows.forEach(r=>{
    if(!grouped.has(r.timestamp))grouped.set(r.timestamp,{timestamp:r.timestamp});
    grouped.get(r.timestamp)[r.scenario.startsWith("zero_fee")?SERIES[1]:SERIES[0]]=r[field];
  });
  return [...grouped.values()].sort((a,b)=>a.timestamp.localeCompare(b.timestamp));
}

export function ReportContent(){
  const {appTitle,reviewedPeriodRows}=useDataApp();
  const q=id=>reviewedPeriodRows(id,{period:"history"});
  const accounts=q("account_summary"),stats=q("seed_statistics"),history=q("equity_history"),pairs=q("paired_comparison"),months=q("monthly_returns");
  const [band,setBand]=useState("base");
  const get=c=>accounts.find(r=>r.seed===0&&r.scenario===c);
  const original=get("original_base"),zero=get("zero_fee_base"),stressOriginal=get("original_stress"),stressZero=get("zero_fee_stress");
  const primary=accounts.filter(r=>r.seed===0).sort((a,b)=>ORDER.indexOf(a.scenario)-ORDER.indexOf(b.scenario)).map(r=>({...r,slippage_label:SLIPS[r.scenario]}));
  const selected=scenarioForBand(band),curveSource=history.filter(r=>selected.includes(r.scenario));
  const currentPairs=pairs.filter(r=>r.band===band);
  const monthlySource=months.filter(r=>selected.includes(r.scenario)),monthly=new Map();
  monthlySource.forEach(r=>{
    if(!monthly.has(r.month))monthly.set(r.month,{month:r.month});
    monthly.get(r.month)[r.scenario.startsWith("zero_fee")?"zero_return":"original_return"]=r.return;
  });
  const originalStats=stats.find(r=>r.scenario==="original_base"),zeroStats=stats.find(r=>r.scenario==="zero_fee_base");
  return <article className="report-content zero-fee-report">
    <header className="report-hero"><h1>{appTitle}</h1><RichNarrative id="zf-byline" value="原ETH-USDT SAC冻结权重 · ETH-FDUSD · 每账户200 FDUSD · 原365天 · 无重训、无10%保护"/></header>
    <ReportSection id="zf-overview" title="结果概览" queryId="account_summary" sourceRows={accounts}>
      <RichNarrative id="zf-summary" value={"保留原假设全额成交和**0.02%不利滑点**，固定seed0的手续费由0.10%改为0后，扣成本收益从 **"+pct(original.net_return)+"** 变为 **"+pct(zero.net_return)+"**，最大回撤从 **"+dd(original.max_drawdown)+"** 变为 **"+dd(zero.max_drawdown)+"**。\n\n保留0.05%不利滑点的压力情景，收益从"+pct(stressOriginal.net_return)+"变为"+pct(stressZero.net_return)+"。上述是**零手续费条件测算**；全年maker挂单成交率与排队证据缺失，不能据此认定真实maker收益。"}/>
    </ReportSection>
    <DataComponent id="zf-primary" title="固定seed0：只改手续费后的收益与回撤" queryId="account_summary" sourceRows={accounts.filter(r=>r.seed===0)} displayRows={primary} kind="table">
      <DataTable rows={primary} rowKey="run_id" searchable={false} caption="各行重新执行模型与账户反馈，不是把原手续费静态加回。期末资金含现金和ETH市值，未强制平仓。" columns={[
        {field:"scenario",label:"费用情景",renderCell:v=>LABELS[v]},
        {field:"slippage_label",label:"保留滑点"},
        {field:"net_return",label:"扣成本收益",renderCell:pct},{field:"max_drawdown",label:"最大回撤",renderCell:dd},
        {field:"final_equity",label:"期末FDUSD",renderCell:cash},{field:"fees",label:"手续费FDUSD",renderCell:cash},{field:"fills",label:"成交数"}]}/>
    </DataComponent>
    <RichNarrative id="zf-interpretation" value={"5个预先固定seed中，原主费用情景盈利"+originalStats.positive_seeds+"/5，收益中位数"+pct(originalStats.median_return)+"；零手续费主情景盈利"+zeroStats.positive_seeds+"/5，中位数"+pct(zeroStats.median_return)+"。seed0仍是预定主对照，未按全年收益选择其他seed。"}/>
    <div className="zf-controls"><Dropdown label="下方曲线、配对与月度表的滑点情景" showLabel value={band} choices={["base","stress"]} choiceLabels={{base:"保留0.02%滑点：原0.10%费 vs 零手续费",stress:"保留0.05%滑点：原0.20%费 vs 零手续费"}} onChange={setBand}/></div>
    <EvidenceChart id="zf-return" title="固定seed0：原手续费与零手续费的全年收益" queryId="equity_history" sourceRows={curveSource} rows={wideCurves(curveSource,"net_return_pct")} height={350} spec={{type:"line",x:"timestamp",y:SERIES[0],fields:SERIES,stackable:false,valueDecimals:2,yLabel:"扣成本收益（%）",colors:COLORS}}/>
    <EvidenceChart id="zf-dd" title="固定seed0：原手续费与零手续费的回撤" queryId="equity_history" sourceRows={curveSource} rows={wideCurves(curveSource,"drawdown_pct")} height={320} spec={{type:"line",x:"timestamp",y:SERIES[0],fields:SERIES,stackable:false,valueDecimals:2,yLabel:"相对历史高点（%）",colors:COLORS}}/>
    <DataComponent id="zf-paired" title="五个seed：同权重、同滑点逐一配对" queryId="paired_comparison" sourceRows={currentPairs} displayRows={currentPairs} kind="table"><DataTable rows={currentPairs} rowKey="seed" searchable={false} caption="收益变化=零手续费收益−原手续费收益；回撤减少为正表示零手续费情景回撤较小。" columns={[
      {field:"seed",label:"seed"},{field:"original_return",label:"原手续费收益",renderCell:pct},{field:"zero_return",label:"零手续费收益",renderCell:pct},
      {field:"return_difference_pp",label:"收益变化",renderCell:pp},{field:"original_dd",label:"原最大回撤",renderCell:dd},{field:"zero_dd",label:"零费最大回撤",renderCell:dd},{field:"drawdown_reduction_pp",label:"回撤减少",renderCell:pp}]}/></DataComponent>
    <DataComponent id="zf-stats" title="五个seed的收益与回撤分布" queryId="seed_statistics" sourceRows={stats} displayRows={stats} kind="table"><DataTable rows={stats} rowKey="scenario" searchable={false} caption="同一市场历史上的训练随机性差异，每组固定5个seed；不是五份独立市场验证。" columns={[
      {field:"scenario",label:"情景",renderCell:v=>LABELS[v]},{field:"median_return",label:"收益中位数",renderCell:pct},{field:"min_return",label:"最差收益",renderCell:pct},{field:"max_return",label:"最好收益",renderCell:pct},
      {field:"std_return",label:"收益标准差",renderCell:dd},{field:"median_dd",label:"回撤中位数",renderCell:dd},{field:"worst_dd",label:"最深回撤",renderCell:dd},{field:"positive_seeds",label:"盈利seed",renderCell:v=>v+"/5"}]}/></DataComponent>
    <DataComponent id="zf-months" title="固定seed0：月度扣成本收益" queryId="monthly_returns" sourceRows={monthlySource} displayRows={[...monthly.values()]} kind="table"><DataTable rows={[...monthly.values()]} rowKey="month" searchable={false} caption="首尾10月为固定365天内的部分月份。" columns={[
      {field:"month",label:"月份"},{field:"original_return",label:"原手续费",renderCell:pct},{field:"zero_return",label:"零手续费情景",renderCell:pct}]}/></DataComponent>
    <ReportSection id="zf-method" title="这项测算回答费用影响，真实maker成交仍需验证" queryId="maker_limits" sourceRows={q("maker_limits")}>
      <RichNarrative id="zf-method-copy" value="本轮只把普通成交的手续费设为0，保留原模型、行情、200 FDUSD本金、订单过滤器、数量取整、调仓规则、00UTC卖出及01UTC买入的假设全额成交。主情景仍扣0.02%不利滑点，压力情景仍扣0.05%。每个情景重新计算账户、13项输入和模型动作，因此交易次数和持仓路径可能变化。\n\n真实LIMIT_MAKER订单需要等待成交，可能部分成交或未成交。缺少全年盘口与排队证据时，不能把K线触价视为确定成交，也不能把本报告结果当作真实maker全年收益。手续费0是用户设定的研究假设，未查询账户实际maker费率。[Binance官方费用说明](https://developers.binance.com/en/docs/products/spot/faqs/commission_faq)区分标准、特殊与税费，实盘有效费率仍须另行核实。"/>
    </ReportSection>
    <DataComponent id="zf-limits" title="不能由零手续费测算推定的maker指标" queryId="maker_limits" sourceRows={q("maker_limits")} displayRows={q("maker_limits")} kind="table"><DataTable rows={q("maker_limits")} rowKey="metric" searchable={false} columns={[
      {field:"metric",label:"指标"},{field:"status",label:"当前证据"},{field:"reason",label:"原因"}]}/></DataComponent>
    <ReportSection id="zf-scope" title="模型与研究边界" queryId="model_identity" sourceRows={q("model_identity")}><RichNarrative id="zf-scope-copy" value="使用原ETH-USDT SAC（gamma=0.995）seed0–4的冻结权重，训练区间[2020-01-01，2025-01-01)，未重训、未改训练身份。所有评估行情、执行价格与估值来自真实ETH-FDUSD，窗口为[2025-10-23 00:00，2026-10-23 00:00)UTC。每日已完成日线决策，最高95%币仓、最低5%现金、2.5%调仓带宽，无杠杆或借币，无10%强制退出与锁定，SAC自身买卖保留。最大回撤含初始本金和全部8760小时收盘权益。\n\n该365天此前已被研究观察，不是新盲测。原模型和旧报告未改，交易容器继续停单，运行风控配置未因研究变更；未发送真实订单或部署OCI。"/></ReportSection>
    <DataComponent id="zf-models" title="原模型身份与文件核验" queryId="model_identity" sourceRows={q("model_identity")} displayRows={q("model_identity")} kind="table"><DataTable rows={q("model_identity")} rowKey="seed" searchable={false} columns={[
      {field:"seed",label:"seed"},{field:"trained_symbol",label:"训练交易对"},{field:"evaluation_symbol",label:"评估交易对"},{field:"model_sha256",label:"原权重SHA-256",renderCell:v=>v.slice(0,16)+"…"},{field:"retrained",label:"本次重训",renderCell:v=>v?"是":"否"}]}/></DataComponent>
    <DataComponent id="zf-audit" title="实际执行及独立核验" queryId="audit_evidence" sourceRows={q("audit_evidence")} displayRows={q("audit_evidence")} kind="table"><DataTable rows={q("audit_evidence")} rowKey="item" searchable={false} columns={[
      {field:"item",label:"核验"},{field:"count",label:"账户数"},{field:"passed",label:"结果",renderCell:v=>v?"通过":"未完成"}]}/></DataComponent>
  </article>;
}
