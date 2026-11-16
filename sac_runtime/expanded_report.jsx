import React, {useState} from "react";
import {DataComponent, DataTable, Dropdown, EvidenceChart, ReportSection, RichNarrative, useDataApp} from "../../data-app-public.jsx";
import "./expanded-report.css";

const pct=v=>typeof v==="number"?(v>0?"+":"")+(v*100).toFixed(2)+"%":"—";
const dd=v=>typeof v==="number"?Math.abs(v*100).toFixed(2)+"%":"—";
const cash=v=>typeof v==="number"?v.toFixed(2):"—";
const LABELS={zero_fee_base:"手续费0 · 滑点0.02%",zero_fee_stress:"手续费0 · 滑点0.05%",original_base:"手续费0.10% · 滑点0.02%",original_stress:"手续费0.20% · 滑点0.05%"};
const WINDOWS={original365:"原365天",prevalidation:"此前295天（验证复查）",extended:"连续668天",extension8:"新增8天"};
const PERIODS={original365:"2025-10-23 → 2026-10-23",prevalidation:"2025-01-01 → 2025-10-23",extended:"2025-01-01 → 2026-10-31",extension8:"2026-10-23 → 2026-10-31"};
const COLUMNS=[{field:"symbol",label:"交易对"},{field:"net_return",label:"扣成本收益",renderCell:pct},{field:"max_drawdown",label:"最大回撤",renderCell:dd},{field:"hold_return",label:"95%持有收益",renderCell:pct},{field:"hold_dd",label:"95%持有回撤",renderCell:dd},{field:"excess_return",label:"超过持有",renderCell:v=>typeof v==="number"?(v*100).toFixed(2)+"个百分点":"—"},{field:"fills",label:"成交数"}];
function curves(rows,field){const map=new Map();rows.forEach(r=>{if(!map.has(r.timestamp))map.set(r.timestamp,{timestamp:r.timestamp});map.get(r.timestamp)[r.symbol+"(%)"]=r[field]});return [...map.values()].sort((a,b)=>a.timestamp.localeCompare(b.timestamp));}

export function ReportContent(){
  const {appTitle,reviewedPeriodRows}=useDataApp();
  const q=id=>reviewedPeriodRows(id,{period:"history"});
  const all=q("account_summary"),history=q("equity_history"),monthly=q("monthly_returns"),rolling=q("rolling90");
  const [cost,setCost]=useState("zero_fee_base"),[window,setWindow]=useState("extended");
  const selected=all.filter(r=>r.capital===200&&r.symbol!=="BTCUSDT"&&r.scenario===cost);
  const ordered=["original365","prevalidation","extended","extension8"].flatMap(w=>selected.filter(r=>r.window===w).sort((a,b)=>a.symbol.localeCompare(b.symbol)));
  const fd=all.find(r=>r.symbol==="ETHFDUSD"&&r.capital===200&&r.window==="original365"&&r.scenario==="zero_fee_base");
  const long=all.filter(r=>r.symbol!=="BTCUSDT"&&r.capital===200&&r.window==="extended"&&r.scenario==="zero_fee_base");
  const longPaid=all.find(r=>r.symbol==="ETHFDUSD"&&r.capital===200&&r.window==="extended"&&r.scenario==="original_base");
  const btcZero=all.find(r=>r.symbol==="BTCUSDT"&&r.scenario==="zero_fee_base"),btcPaid=all.find(r=>r.symbol==="BTCUSDT"&&r.scenario==="original_base");
  const priorUsdt=all.find(r=>r.symbol==="ETHUSDT"&&r.capital===200&&r.window==="prevalidation"&&r.scenario==="zero_fee_base");
  const original=all.filter(r=>r.symbol==="ETHFDUSD"&&r.capital===200&&r.window==="original365");
  const curveSource=history.filter(r=>r.scenario===cost&&r.window===window),series=["ETHFDUSD(%)","ETHUSDT(%)"],colors={"ETHFDUSD(%)":"#2563eb","ETHUSDT(%)":"#b45309"};
  const rollSource=rolling.filter(r=>r.scenario===cost),rollStats=["ETHFDUSD","ETHUSDT"].map(symbol=>{const rows=rollSource.filter(r=>r.symbol===symbol),returns=rows.map(r=>r.return).sort((a,b)=>a-b);return {symbol,count:rows.length,positive:rows.filter(r=>r.return>0).length,median:returns.length%2?returns[(returns.length-1)/2]:(returns[returns.length/2-1]+returns[returns.length/2])/2,min:returns[0],max:returns.at(-1),worst_dd:Math.min(...rows.map(r=>r.max_drawdown))}});
  const monthSource=monthly.filter(r=>r.scenario===cost&&r.window==="extended"),monthMap=new Map();
  monthSource.forEach(r=>{if(!monthMap.has(r.month))monthMap.set(r.month,{month:r.month});monthMap.get(r.month)[r.symbol]=r.return});
  const monthRows=[...monthMap.values()].sort((a,b)=>a.month.localeCompare(b.month));
  return <article className="report-content expanded-report">
    <header className="report-hero"><h1>{appTitle}</h1><p>ETH-USDT SAC · gamma 0.995 · 固定seed 3原权重 · 不重训 · 各账户独立现货交易</p></header>
    <ReportSection id="ex-overview" title="主要结论" queryId="account_summary" sourceRows={all}>
      <RichNarrative id="ex-summary" value={"固定原模型扩大到668天后，零手续费、0.02%滑点下，"+long.map(r=>r.symbol+"收益 **"+pct(r.net_return)+"**、最大回撤 **"+dd(r.max_drawdown)+"**").join("；")+"。ETH-FDUSD改为单边0.10%手续费后，收益仍为 **"+pct(longPaid.net_return)+"**、回撤 **"+dd(longPaid.max_drawdown)+"**。\n\nBTC跨资产迁移明显较弱：原365天零手续费收益"+pct(btcZero.net_return)+"，单边0.10%手续费后为 **"+pct(btcPaid.net_return)+"**。新增8天两个ETH账户均未成交、区间收益0%，近期证据仍很短。\n\n原ETH-FDUSD 365天的 **"+pct(fd.net_return)+"** 已逐笔复现。本轮38个模型账户各完整复跑一次，没有重训。seed3由用户根据已观察年度收益指定，本轮属于扩大历史范围后的稳健性复查，不能视为新的独立盲测。"}/>
    </ReportSection>
    <div className="ex-controls"><Dropdown label="费用情景（控制窗口表、曲线、月度与滚动诊断）" showLabel value={cost} choices={Object.keys(LABELS)} choiceLabels={LABELS} onChange={setCost}/></div>
    <DataComponent id="ex-main" title="同一模型在不同时间范围的结果" queryId="account_summary" sourceRows={selected} displayRows={ordered} kind="table"><DataTable rows={ordered} rowKey="run_id" searchable={false} caption="每行独立从200现金启动；日期均UTC左闭右开。USDT、FDUSD各自核算，不合并余额。各窗口长度不同，收益率不直接年化比较。" columns={[{field:"window",label:"窗口 / UTC日期",renderCell:v=><span className="ex-window"><b>{WINDOWS[v]}</b><small>{PERIODS[v]}</small></span>},...COLUMNS]}/></DataComponent>
    <ReportSection id="ex-tradeoff" title="收益并非每段都领先持有" queryId="account_summary" sourceRows={all.filter(r=>r.run_id===priorUsdt.run_id)}><RichNarrative id="ex-tradeoff-copy" value={"此前295天，ETH-USDT零手续费收益"+pct(priorUsdt.net_return)+"，低于95%持有的"+pct(priorUsdt.hold_return)+"；模型最大回撤"+dd(priorUsdt.max_drawdown)+"，持有回撤"+dd(priorUsdt.hold_dd)+"。这份模型的优势也体现在减少下跌暴露，不能理解为每个时间段收益都更高。"}/></ReportSection>
    <DataComponent id="ex-cost" title="原365天：免费与收费的差距" queryId="account_summary" sourceRows={original} displayRows={original} kind="table"><DataTable rows={original} rowKey="run_id" searchable={false} caption="同ETH-FDUSD、200 FDUSD、冻结权重；每个费用情景重新闭环推理，不能静态加回手续费。" columns={[{field:"scenario",label:"费用假设",renderCell:v=>LABELS[v]},...COLUMNS.filter(c=>c.field!=="symbol"),{field:"fees",label:"手续费FDUSD",renderCell:cash}]}/></DataComponent>
    <div className="ex-controls"><Dropdown label="曲线窗口" showLabel value={window} choices={Object.keys(WINDOWS)} choiceLabels={WINDOWS} onChange={setWindow}/></div>
    <EvidenceChart id="ex-return" title="两种ETH报价市场的扣成本收益" queryId="equity_history" sourceRows={curveSource} rows={curves(curveSource,"return_pct")} height={340} spec={{type:"line",x:"timestamp",y:series[0],fields:series,stackable:false,valueDecimals:2,yLabel:"累计收益（%）",colors}}/>
    <EvidenceChart id="ex-dd" title="从各自历史高点回落多少" queryId="equity_history" sourceRows={curveSource} rows={curves(curveSource,"drawdown_pct")} height={300} spec={{type:"line",x:"timestamp",y:series[0],fields:series,stackable:false,valueDecimals:2,yLabel:"回撤（%）",colors}}/>
    <p className="ex-note">曲线显示每日边界值；表内最大回撤使用全部小时估值，可能深于日线曲线。最高95%为目标仓位，价格波动可使实际比例短时略高。</p>
    <DataComponent id="ex-rolling" title="连续账户的滚动90天诊断" queryId="rolling90" sourceRows={rollSource} displayRows={rollStats} kind="table"><DataTable rows={rollStats} rowKey="symbol" searchable={false} caption="668天路径切出579个重叠90天窗口，继承当时币仓及模型状态；不是579次独立测试，不据此计算独立样本置信度。" columns={[{field:"symbol",label:"交易对"},{field:"count",label:"窗口数"},{field:"positive",label:"盈利窗口"},{field:"median",label:"收益中位数",renderCell:pct},{field:"min",label:"最差90天",renderCell:pct},{field:"max",label:"最好90天",renderCell:pct},{field:"worst_dd",label:"最深区间回撤",renderCell:dd}]}/></DataComponent>
    <DataComponent id="ex-months" title="668天连续账户的月度收益" queryId="monthly_returns" sourceRows={monthSource} displayRows={monthRows} kind="table"><DataTable rows={monthRows} rowKey="month" searchable={false} caption="2026年10月仅包含截至10月30日的完整数据，是部分月份。" columns={[{field:"month",label:"月份"},{field:"ETHFDUSD",label:"ETH-FDUSD",renderCell:pct},{field:"ETHUSDT",label:"ETH-USDT",renderCell:pct}]}/></DataComponent>
    <DataComponent id="ex-transfer" title="跨资产探索：原ETH模型直接用于BTC" queryId="account_summary" sourceRows={all.filter(r=>r.symbol==="BTCUSDT")} displayRows={all.filter(r=>r.symbol==="BTCUSDT")} kind="table"><DataTable rows={all.filter(r=>r.symbol==="BTCUSDT")} rowKey="run_id" searchable={false} caption="BTC账户200 USDT、原365天；没有重新训练BTC模型，模型身份仍为ETHUSDT，不应因一次迁移盈利就授权实盘。" columns={[{field:"scenario",label:"费用假设",renderCell:v=>LABELS[v]},...COLUMNS]}/></DataComponent>
    <DataComponent id="ex-capital" title="资金规模与最小订单影响" queryId="account_summary" sourceRows={all.filter(r=>r.window==="original365"&&r.scenario==="zero_fee_base"&&r.symbol!=="BTCUSDT")} displayRows={all.filter(r=>r.window==="original365"&&r.scenario==="zero_fee_base"&&r.symbol!=="BTCUSDT").sort((a,b)=>a.symbol.localeCompare(b.symbol)||a.capital-b.capital)} kind="table"><DataTable rows={all.filter(r=>r.window==="original365"&&r.scenario==="zero_fee_base"&&r.symbol!=="BTCUSDT").sort((a,b)=>a.symbol.localeCompare(b.symbol)||a.capital-b.capital)} rowKey="run_id" searchable={false} caption="仅这两份额外对照使用10,000本金；主实验继续200。分别持有本交易对现金，资金规模不代表实盘预算变更。" columns={[{field:"capital",label:"本金",renderCell:cash},...COLUMNS]}/></DataComponent>
    <ReportSection id="ex-method" title="如何理解这些结果" queryId="account_summary" sourceRows={all}><RichNarrative id="ex-method-copy" value={"训练输入截至2024-12-31；此前295天曾用于验证选参，原365天和seed排名也已被观察。连续668天是一次不重置账户的路径，和两个独立账户的收益相加不同。新增8天不年化，模型实际形成于2026-10-30，因此该历史扩展不能冒充实时前瞻。\n\n模型和13项因果输入公式不变，每日使用已完成日线；00UTC卖、01UTC买，现货最高95%目标币仓、2.5个百分点调仓带宽、最小订单和数量取整，无10%硬保护。零手续费是研究条件，仍扣不利滑点；缺少历史盘口排队证据，不把假设全额成交当作真实maker成交率或maker年收益。\n\n不同市场使用自身真实行情及独立现金账本，无行情拼接、借币或跨策略库存。全部测试仅研究用途，没有重新训练、启用容器或发送真实订单。"}/></ReportSection>
    <DataComponent id="ex-audit" title="执行与核验" queryId="audit_evidence" sourceRows={q("audit_evidence")} displayRows={q("audit_evidence")} kind="table"><DataTable rows={q("audit_evidence")} rowKey="item" searchable={false} columns={[{field:"item",label:"核验"},{field:"count",label:"账户数"},{field:"passed",label:"结果",renderCell:v=>v?"通过":"未完成"}]}/></DataComponent>
  </article>;
}
