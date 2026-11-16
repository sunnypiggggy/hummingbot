import React,{useState} from "react";
import {chartConfigEntries,DataComponent,DataTable,Dropdown,EvidenceChart,ReportSection,RichNarrative,useDataApp} from "../../data-app-public.jsx";
import "./distributional-rl-report.css";

const ALG={sac:"原SAC",dsact:"DSAC-T",redq:"REDQ"};
const SHORT={sac:"原SAC",dsact:"DSAC-T",redq:"REDQ"};
const COST={base:"主成本",stress:"压力成本"};
const pct=v=>typeof v==="number"?(v>0?"+":"")+(100*v).toFixed(2)+"%":"等待核验";
const magnitude=v=>typeof v==="number"?(100*v).toFixed(2)+"%":"等待核验";
const num=v=>typeof v==="number"?v.toLocaleString("en-US",{maximumFractionDigits:1}):"尚无记录";
const days=v=>typeof v==="number"?v.toFixed(1)+"天":"等待核验";
const count=v=>typeof v==="number"?v+"/30":"等待核验";
const seconds=v=>typeof v==="number"?(v/60).toFixed(1)+"分钟":"尚无记录";

function Comparison({rows,id,title,queryId}){
 return <DataComponent id={id} title={title} queryId={queryId} sourceRows={rows} displayRows={rows} kind="table"><DataTable rows={rows} rowKey="key" searchable={false} columns={[
  {field:"label",label:"模型组"},{field:"return_median",label:"收益中位数",renderCell:pct},
  {field:"drawdown_median",label:"回撤中位数",renderCell:magnitude},
  {field:"return_sample_std",label:"seed收益标准差",renderCell:magnitude},
  {field:"return_p10",label:"较差端P10收益",renderCell:pct},
  {field:"drawdown_max",label:"最坏最大回撤",renderCell:magnitude},{field:"positive_seeds",label:"盈利seed",renderCell:count},
  {field:"return_p05",label:"较差端P05收益",renderCell:pct},
  {field:"return_bottom3_mean",label:"最差3份平均收益",renderCell:pct},{field:"return_min",label:"最差单seed收益",renderCell:pct}
 ]} caption="每组固定30个seed，各自10,000 USDT独立账户；收益已经扣费。较差端分位和最差3份均值描述训练随机性的下尾，不能解释成未来盈利概率。"/></DataComponent>;
}

export function ReportContent(){
 const {appTitle,reviewedPeriodRows}=useDataApp(),q=id=>reviewedPeriodRows(id,{period:"history"});
 const status=q("research_status")[0],profiles=q("profiles"),progress=q("progress"),audits=q("audit_status"),models=q("training_models");
 const [cost,setCost]=useState("base"),[window,setWindow]=useState("evaluation"),[kind,setKind]=useState("month"),[group,setGroup]=useState("sac");
 if(!status)return <article className="report-content distributional-rl-report"><h1>研究来源尚未加载</h1></article>;
 const groups=q(window+"_groups").filter(r=>r.cost===cost),accounts=q(window+"_accounts").filter(r=>r.cost===cost);
 const available=status.annual_ready&&groups.length===3&&accounts.length===90;
 const calendar=q(window+"_calendar").filter(r=>r.cost===cost&&r.period_type===kind);
 const selected=accounts.filter(r=>r.group===group);
 const annualBase=q("evaluation_groups").filter(r=>r.cost==="base");
 const initialCopy=status.annual_ready&&annualBase.length===3?"原365天、主成本下，三组扣费收益中位数分别为："+annualBase.map(r=>r.label+" **"+pct(r.return_median)+"**（P10 **"+pct(r.return_p10)+"**，回撤中位数 **"+magnitude(r.drawdown_median)+"**）").join("；")+"。\n\n每组保留全部30seed。下尾、回撤、仓位和成交共同描述这次训练结果，不能从最高收益seed认定一种算法胜出。":"本轮比较**原SAC、DSAC-T及REDQ**，包含60份新模型与30份复用原模型。**当前仅展示训练与核验进度，金融结果等待最终独立审计通过。** 验证集审计通过也不会提前刊出收益，缺失收益与回撤保持空缺。";
 const mainCopy=available?"在"+(window==="evaluation"?"原365天历史对照":"隔离验证窗口")+"、"+COST[cost]+"下，三组各保留30个独立账户。收益中位数、P10/P05、最差3份和最大回撤来自完整分布；相同市场上的seed差异不能解释成未来市场的盈利概率。":"完整金融结果须等最终独立审计与三组30seed就绪后才显示。";
 const calendarMap=new Map();
 calendar.forEach(r=>{if(!calendarMap.has(r.period))calendarMap.set(r.period,{period:r.period,complete_days:r.complete_days,partial:r.partial_calendar_period?"部分月份／季度":"完整月份／季度"});calendarMap.get(r.period)[r.group]=r.return_median;});
 const calendarRows=[...calendarMap.values()].sort((a,b)=>a.period.localeCompare(b.period));
 const [heatmap]=calendar.length?chartConfigEntries({id:"distributional-rl-calendar",title:COST[cost]+"：每"+(kind==="month"?"月":"季度")+"收益的30seed中位数",rows:calendar,spec:{type:"heatmap",x:"period",y:"short",value:"return_pct",xLabel:"UTC日历切片",yLabel:"模型组",yOrder:Object.values(SHORT),showValues:true,missingValues:"gap",valueFormat:{style:"decimal",maximumFractionDigits:1}}}):[];
 const resources=Object.keys(ALG).map(g=>{const r=models.filter(m=>m.group===g),valid=(key)=>r.map(x=>x[key]).filter(x=>typeof x==="number"),median=key=>{const a=valid(key).sort((x,y)=>x-y);return a.length?a.length%2?a[(a.length-1)/2]:(a[a.length/2-1]+a[a.length/2])/2:null;};return {group:g,label:ALG[g],models:r.length,environment_steps:median("environment_steps"),gradient_update_rounds:median("gradient_update_rounds"),critic_optimizer_steps:median("critic_optimizer_steps"),actor_optimizer_steps:median("actor_optimizer_steps"),individual_critic_optimizer_steps:median("individual_critic_optimizer_steps"),elapsed_seconds:median("elapsed_seconds"),stored_network_parameters:median("stored_network_parameters")};});
 return <article className="report-content distributional-rl-report">
  <header className="report-hero"><h1>{appTitle}</h1><p>ETH-USDT · 每个模型独立10,000 USDT · 研究回测</p></header>
  <ReportSection id="distributional-rl-executive-summary" title="主要结论" queryId="research_status" queryIds={["research_status","evaluation_groups"]} sourceRowsByQuery={{research_status:[status],evaluation_groups:q("evaluation_groups")}}>
   <RichNarrative id="distributional-rl-executive-copy" value={initialCopy+"\n\n这一年 **[2025-10-23,2026-10-23) UTC** 已在前期研究中观察，属于历史对照，不是新的未触碰测试集。30个seed共享同一市场，反映训练随机性，不能证明实盘可靠盈利。"}/>
  </ReportSection>
  {!status.annual_ready&&<div className="rl-pending"><RichNarrative id="distributional-rl-pending-copy" value={"已记录完成模型 **"+num(status.completed_models)+"/90**。进度实际采集时间：**"+(status.progress_collected_at_utc||"尚无完整采集记录")+"**；研究状态更新时间：**"+(status.updated_at_utc||"尚无记录")+"**。本页是采集时点的快照，刷新页面不会推进训练或触发交易。"}/></div>}
  {!status.annual_ready&&<DataComponent id="distributional-rl-progress" title="实际训练进度" queryId="progress" sourceRows={progress} displayRows={progress} kind="table"><DataTable rows={progress} rowKey="group" searchable={false} columns={[{field:"label",label:"模型组"},{field:"completed_models",label:"已完成模型",renderCell:count},{field:"models_with_progress",label:"有未完成进度记录",renderCell:num},{field:"recorded_environment_steps",label:"已记录环境步",renderCell:num},{field:"latest_record_at_utc",label:"最新训练记录UTC",renderCell:v=>v||"尚无记录"},{field:"status",label:"状态"}]} caption="JSONL取最新完整记录；正在写入的末尾半行不当作完成。Sources保留采集原文SHA与采集时间。进度可能处于训练、存盘或核验阶段，不代表已经完成财务验证。"/></DataComponent>}
  <div className="rl-controls"><Dropdown label="比较窗口" showLabel value={window} choices={["evaluation","validation"]} choiceLabels={{evaluation:"原365天历史对照",validation:"训练后验证集"}} onChange={setWindow}/><Dropdown label="成交成本" showLabel value={cost} choices={["base","stress"]} choiceLabels={COST} onChange={setCost}/></div>
  <RichNarrative id="distributional-rl-cost-copy" value={cost==="base"?"主成本：买卖每边分别计 **0.10%手续费＋0.02%不利滑点**。":"压力成本：买卖每边分别计 **0.20%手续费＋0.05%不利滑点**。模型保持不变，重新回放账户。"}/>
  {available?<>
   <ReportSection id="distributional-rl-comparison-summary" title={window==="evaluation"?"全年收益与稳定性直接比较":"验证集收益与稳定性"} queryId={window+"_groups"} sourceRows={groups}><RichNarrative id="distributional-rl-comparison-copy" value={mainCopy}/></ReportSection>
   <Comparison id="distributional-rl-core-comparison" title={COST[cost]+"：完整30seed收益与回撤"} rows={groups} queryId={window+"_groups"}/>
   <div className="rl-charts">
    <EvidenceChart id="distributional-rl-return-distribution" title="收益分布：每个seed都保留" queryId={window+"_accounts"} sourceRows={accounts} rows={accounts} height={350} spec={{type:"boxPlot",x:"short",y:"return_pct",yLabel:"扣费收益（%）",whiskers:"tukey"}}/>
    <EvidenceChart id="distributional-rl-water-distribution" title="最长未创新高时间" queryId={window+"_accounts"} sourceRows={accounts} rows={accounts} height={350} spec={{type:"boxPlot",x:"short",y:"underwater_days",yLabel:"最长水下期（天）",whiskers:"tukey"}}/>
   </div>
   <RichNarrative id="distributional-rl-distribution-copy" value={"箱线图描述本窗口30个实际结果，包含极端seed，不是未来收益的置信区间。最长水下期从最近净值高点持续到恢复或期末；期末仍未恢复时，只记录已观察时长。"}/>
   <DataComponent id="distributional-rl-stability-activity" title="种子差异、持仓与成交一起看" queryId={window+"_groups"} sourceRows={groups} displayRows={groups} kind="table"><DataTable rows={groups} rowKey="key" searchable={false} columns={[
    {field:"label",label:"模型组"},{field:"return_sample_std",label:"seed收益标准差",renderCell:magnitude},{field:"return_iqr",label:"收益中间50%跨度",renderCell:magnitude},
    {field:"underwater_days_median",label:"最长水下期中位数",renderCell:days},{field:"underwater_fraction_median",label:"水下小时占比中位数",renderCell:magnitude},{field:"underwater_days_max",label:"最长水下期最坏值",renderCell:days},
    {field:"worst_rolling30d_return_min",label:"最差连续30日收益",renderCell:pct},{field:"average_exposure_median",label:"平均币仓中位数",renderCell:magnitude},
    {field:"active_days_median",label:"成交活跃日中位数",renderCell:num},{field:"zero_fill_seeds",label:"零成交seed",renderCell:count}
   ]} caption="收益标准差与中间50%跨度越小，表示本窗口内训练结果更集中；长期持现金也可能降低回撤，需要结合仓位和活跃度解释。"/></DataComponent>
   <DataComponent id="distributional-rl-fees" title="成本和换手" queryId={window+"_groups"} sourceRows={groups} displayRows={groups} kind="table"><DataTable rows={groups} rowKey="key" searchable={false} columns={[{field:"label",label:"模型组"},{field:"fees_median",label:"手续费中位数（USDT）",renderCell:num},{field:"turnover_median",label:"成交额/初始资金中位数",renderCell:num},{field:"fills_median",label:"成交笔数中位数",renderCell:num},{field:"all_cash_hours_median",label:"全现金小时中位数",renderCell:num}]} caption="手续费与滑点均已从收益扣除；本表手续费只计交易手续费，滑点反映在成交价格中。"/></DataComponent>
   <div className="rl-controls"><Dropdown label="原连续账户切片" showLabel value={kind} choices={["month","quarter"]} choiceLabels={{month:"逐月",quarter:"逐季度"}} onChange={setKind}/></div>
   {heatmap&&<EvidenceChart id={heatmap.id} title={heatmap.title} spec={heatmap.spec} rows={calendar} queryId={window+"_calendar"} sourceRows={calendar} height={330}/>}
   <RichNarrative id="distributional-rl-calendar-copy" value={"每格先从原连续账户计算该月／季度收益，再取30个seed中位数。没有重置本金或切换seed；不同格子的中位数可能来自不同模型，不能复利成一条可交易策略。首尾按实际覆盖天数保留部分月份／季度。"}/>
   <DataComponent id="distributional-rl-calendar-exact" title="月季收益准确数值" queryId={window+"_calendar"} sourceRows={calendar} displayRows={calendarRows} kind="table"><DataTable rows={calendarRows} rowKey="period" searchable={false} columns={[{field:"period",label:"UTC期间"},{field:"complete_days",label:"完整日数"},...Object.keys(ALG).map(g=>({field:g,label:SHORT[g],renderCell:pct})),{field:"partial",label:"覆盖范围"}]}/></DataComponent>
   <details><summary>查看全部seed的收益、回撤和持仓</summary><div className="rl-controls"><Dropdown label="逐seed模型组" showLabel value={group} choices={Object.keys(ALG)} choiceLabels={ALG} onChange={setGroup}/></div><DataComponent id="distributional-rl-seed-detail" title={ALG[group]+" · "+COST[cost]} queryId={window+"_accounts"} sourceRows={selected} displayRows={selected} kind="table"><DataTable rows={selected} rowKey="run_id" searchable columns={[{field:"seed",label:"seed"},{field:"net_return",label:"扣费收益",renderCell:pct},{field:"drawdown",label:"最大回撤",renderCell:magnitude},{field:"underwater_days",label:"最长水下期",renderCell:days},{field:"average_exposure",label:"平均币仓",renderCell:magnitude},{field:"active_days",label:"成交活跃日",renderCell:num},{field:"fills",label:"成交笔数",renderCell:num},{field:"fees",label:"手续费（USDT）",renderCell:num}]}/></DataComponent></details>
  </>:<ReportSection id="distributional-rl-waiting-results" title="财务结果仍在等待核验" queryId="audit_status" sourceRows={audits}><RichNarrative id="distributional-rl-waiting-copy" value={window==="evaluation"?"当前没有可展示的完整年度结果。报告只有在最终独立审计通过，并确认协议、90份模型与180个年度账户的哈希一致后，才读取年度财务汇总。":"验证集金融结果与年度结果一并等待最终独立审计通过。缺失收益与回撤保持空缺，不补成0。"}/></ReportSection>}
  <details open={!status.annual_ready}><summary>三组实现和实际计算量</summary>
   <DataComponent id="distributional-rl-implementations" title="每组具体改变了什么" queryId="profiles" sourceRows={profiles} displayRows={profiles} kind="table"><DataTable rows={profiles} rowKey="group" searchable={false} columns={[{field:"label",label:"模型组"},{field:"implementation",label:"实现与适配边界"},{field:"target_environment_steps",label:"固定环境步",renderCell:num},{field:"planned_joint_critic_steps",label:"计划critic/joint-Q轮",renderCell:num},{field:"planned_actor_steps",label:"计划actor步",renderCell:num},{field:"planned_individual_critic_steps",label:"计划10Q总步",renderCell:num}]} caption="所有新组使用预先固定配方，不根据本次验证或年度结果搜索参数。DSAC-T与REDQ均保留对应关键机制，研究共享参数不等同作者默认配方。共同环境步不代表等计算预算。"/></DataComponent>
   <DataComponent id="distributional-rl-capacity" title="相同环境步，不代表相同更新量或网络容量" queryId="training_models" sourceRows={models} displayRows={resources} kind="table"><DataTable rows={resources} rowKey="group" searchable={false} columns={[{field:"label",label:"模型组"},{field:"models",label:"已记录模型数",renderCell:count},{field:"environment_steps",label:"实际环境步中位数",renderCell:num},{field:"gradient_update_rounds",label:"更新轮数中位数",renderCell:num},{field:"critic_optimizer_steps",label:"critic/joint-Q轮中位数",renderCell:num},{field:"individual_critic_optimizer_steps",label:"10个Q总优化器步中位数",renderCell:num},{field:"actor_optimizer_steps",label:"actor优化器步中位数",renderCell:num},{field:"elapsed_seconds",label:"单模型耗时中位数",renderCell:seconds},{field:"stored_network_parameters",label:"含目标/快照的参数中位数",renderCell:num}]} caption="实际计数来自execution与manifest，不用计划数填补缺失。REDQ每轮joint-Q同时更新10个独立Q；645,120轮对应6,451,200个Q优化器步，DSAC-T计划32,256轮critic与16,128步actor。共同32,768环境步不是等计算预算。参数合计包含目标及快照网络，不是单个actor或critic大小；命名别名可重叠。原模型的缺失容量或耗时保持未知，不把复制耗时当训练耗时。"/></DataComponent>
  </details>
  <details><summary>研究口径、审计与来源</summary>
   <ReportSection id="distributional-rl-methodology" title="固定模型，保留全部seed" queryId="research_status" queryIds={["research_status","profiles"]} sourceRowsByQuery={{research_status:[status],profiles:profiles}}><RichNarrative id="distributional-rl-methodology-copy" value={"训练区间[2020-01-01,2025-01-01)，验证[2025-01-01,2025-10-23)，年度对照[2025-10-23,2026-10-23)，均UTC、左闭右开。各模型固定32,768环境步；同seed训练日历与原SAC对齐。没有按周重训、没有挑seed、没有按收益更换checkpoint。验证用于隔离、数值与账本核验，不以收益筛除模型。\n\n13项因果输入、每日一次目标仓位，最高95%币仓、2.5个百分点调仓带宽，UTC00点减仓、01点加仓。每个账户10,000 USDT，不与其他seed或币种合并资金；无杠杆、无10%保护。期末保留实际ETH市值，不强制平仓。\n\nCPU/GPU数学一致性与完整checkpoint验证说明实现可复核，不保证市场预测有效。图表与表格的Sources保留当前快照、实际审计和文件哈希。"}/></ReportSection>
   <DataComponent id="distributional-rl-audit-status" title="独立核验状态" queryId="audit_status" sourceRows={audits} displayRows={audits} kind="table"><DataTable rows={audits} rowKey="phase" searchable={false} columns={[{field:"label",label:"核验项"},{field:"passed",label:"状态",renderCell:v=>v===true?"通过":v===false?"未通过":"等待"},{field:"detail",label:"实际核验记录"}]}/></DataComponent>
  </details>
 </article>;
}
