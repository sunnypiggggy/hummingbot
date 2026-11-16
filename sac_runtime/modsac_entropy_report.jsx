import React,{useState} from "react";
import {DataComponent,DataTable,Dropdown,EvidenceChart,ReportSection,RichNarrative,useDataApp} from "../../data-app-public.jsx";
import "./modsac-entropy-report.css";

const pct=v=>typeof v==="number"?(v>0?"+":"")+(v*100).toFixed(Math.abs(v)>0&&Math.abs(v)<.0001?5:2)+"%":"—";
const dd=v=>typeof v==="number"?Math.abs(v*100).toFixed(2)+"%":"—";
const pp=v=>typeof v==="number"?(v>0?"+":"")+(v*100).toFixed(2)+"个百分点":"—";
const spread=v=>typeof v==="number"?(v*100).toFixed(2)+"个百分点":"—";
const integer=v=>Number(v).toLocaleString("en-US",{maximumFractionDigits:0});
const ALG={sac:"原SAC",modsac0:"ModSAC · 目标熵0",modsac_m1:"ModSAC · 目标熵−1"};
const COST={base:"主成本",stress:"压力成本"};
const COLORS={"原SAC":"#2563eb","ModSAC · 目标熵0":"#8b5cf6","ModSAC · 目标熵−1":"#ea580c","原SAC(%)":"#2563eb","ModSAC · 目标熵0(%)":"#8b5cf6","ModSAC · 目标熵−1(%)":"#ea580c"};

function Stats({id,title,rows,showCost=false}){
 const shown=rows.map(r=>({...r,algorithm_label:ALG[r.algorithm],range:pct(r.q1_return)+" ～ "+pct(r.q3_return),profits:r.positive_seeds+"/30",idle:r.zero_trade_seeds+"/30"})).sort((a,b)=>Object.keys(COST).indexOf(a.scenario)-Object.keys(COST).indexOf(b.scenario)||Object.keys(ALG).indexOf(a.algorithm)-Object.keys(ALG).indexOf(b.algorithm));
 const columns=[...(showCost?[{field:"scenario",label:"成本",renderCell:v=>COST[v]}]:[]),{field:"algorithm_label",label:"算法"},{field:"median_return",label:"收益中位数",renderCell:pct},{field:"range",label:"中间50%收益"},{field:"median_drawdown",label:"回撤中位数",renderCell:dd},{field:"worst_drawdown",label:"最差回撤",renderCell:dd},{field:"profits",label:"盈利seed"},{field:"idle",label:"零成交seed"}];
 return <DataComponent id={id} title={title} queryId="seed_statistics" sourceRows={rows} displayRows={shown} kind="table"><DataTable rows={shown} rowKey="key" searchable={false} columns={columns} caption="每组均保留seed0–29。收益、回撤分别取分布中位数；每份模型各有独立10,000 USDT，不是组合账户。"/></DataComponent>;
}
function wide(rows,field){const m=new Map();rows.forEach(r=>{if(!m.has(r.timestamp))m.set(r.timestamp,{timestamp:r.timestamp});m.get(r.timestamp)[r.series]=r[field]});return [...m.values()].sort((a,b)=>a.timestamp.localeCompare(b.timestamp));}

export function ReportContent(){
 const {appTitle,reviewedPeriodRows}=useDataApp(),q=id=>reviewedPeriodRows(id,{period:"history"});
 const stats=q("seed_statistics"),accounts=q("account_summary"),pairs=q("matched_seeds"),history=q("equity_history"),protocol=q("protocol")[0];
 const [cost,setCost]=useState("base"),[seed,setSeed]=useState("0"),[metric,setMetric]=useState("return_pct");
 const annual=stats.filter(r=>r.window_id==="evaluation"),base=annual.filter(r=>r.scenario==="base");
 const s=base.find(r=>r.algorithm==="sac"),z=base.find(r=>r.algorithm==="modsac0"),m=base.find(r=>r.algorithm==="modsac_m1");
 if(!protocol||!s||!z||!m||annual.length!==6)return <article className="report-content"><h1>三组完整对照尚未就绪</h1><p>需要三组各30个seed、完整费用场景及独立核验。</p></article>;
 const selectedStats=annual.filter(r=>r.scenario===cost),scatter=accounts.filter(r=>r.scenario===cost&&r.window_id==="evaluation");
 const selectedPairs=pairs.filter(r=>r.scenario===cost&&r.window_id==="evaluation");
 const curveSource=history.filter(r=>r.scenario===cost&&String(r.seed)===seed),curveRows=wide(curveSource,metric);
 const months=q("monthly_returns").filter(r=>r.scenario===cost&&String(r.seed)===seed),monthMap=new Map();
 months.forEach(r=>{if(!monthMap.has(r.month))monthMap.set(r.month,{month:r.month});monthMap.get(r.month)[r.algorithm]=r.net_return});
 const monthRows=[...monthMap.values()].sort((a,b)=>a.month.localeCompare(b.month));
 const improvement=m.median_return>z.median_return?"目标熵−1的收益中位数高于目标熵0。":m.median_return<z.median_return?"目标熵−1的收益中位数低于目标熵0。":"两版ModSAC的收益中位数相同。";
 const risk=m.median_drawdown<=z.median_drawdown&&m.worst_drawdown<=z.worst_drawdown?"回撤中位数和最差回撤均未恶化。":"回撤仍有取舍，需同时看典型模型与最差seed。";
 const stability=m.iqr_return>z.iqr_return?"收益四分位距扩大，不能认为seed稳定性改善。":"收益四分位距未扩大；还需结合亏损尾部、盈利seed和实际持仓。";
 const idle=m.zero_trade_seeds>0?" 目标熵−1有"+m.zero_trade_seeds+"个seed全年零成交，低回撤不能直接当作主动交易能力改善。":"";
 const diagnosis=m.zero_trade_seeds>=15?"**目标熵−1的ModSAC主要持有现金，不能把低回撤和低seed波动当作稳定盈利。**\n\n":"";
 const temperatures=q("temperature_diagnostics"),upper=temperatures.filter(r=>r.final_alpha_log===2).length;
 return <article className="report-content modsac-entropy-report">
  <header className="report-hero"><h1>{appTitle}</h1><p>ETH-USDT · 各自10,000 USDT · 2025-10-23～2026-10-23 UTC · 无10%保护 · 仅研究</p></header>
  <ReportSection id="entropy-main-findings" title="主要结论" queryId="seed_statistics" sourceRows={base}><RichNarrative id="entropy-lede" value={diagnosis+"主成本下，三组扣费收益中位数为：原SAC **"+pct(s.median_return)+"**、ModSAC目标熵0 **"+pct(z.median_return)+"**、ModSAC目标熵−1 **"+pct(m.median_return)+"**。两版ModSAC相差 **"+pp(m.median_return-z.median_return)+"**；回撤中位数由 **"+dd(z.median_drawdown)+"** 变为 **"+dd(m.median_drawdown)+"**。\n\n"+improvement+risk+stability+idle+" 三组均保留全部30个seed，不根据年度收益挑选模型。"}/></ReportSection>
  <p className="usdt-note">本轮仅新训练目标熵−1的30份ModSAC。原SAC和目标熵0的ModSAC各30份原模型及已审计回放按原样复用。较低回撤需结合持仓比例判断，三组均未合并为组合。</p>
  <Stats id="entropy-base" title="主成本：单边手续费0.10%＋不利滑点0.02%" rows={base}/>
  <Stats id="entropy-stress" title="压力成本：单边手续费0.20%＋不利滑点0.05%" rows={annual.filter(r=>r.scenario==="stress")}/>
  <div className="usdt-controls"><Dropdown label="明细与曲线的成本" showLabel value={cost} choices={["base","stress"]} choiceLabels={COST} onChange={setCost}/></div>
  <EvidenceChart id="entropy-scatter" title={COST[cost]+"：90份模型的收益与回撤"} queryId="account_summary" sourceRows={scatter} rows={scatter} height={370} spec={{type:"scatter",x:"drawdown_pct",y:"return_pct",series:"algorithm_label",xLabel:"小时最大回撤（%）",yLabel:"年度扣费收益（%）",colors:COLORS}}/>
  <DataComponent id="entropy-stability" title="seed稳定性、亏损尾部与持仓" queryId="seed_statistics" sourceRows={selectedStats} displayRows={selectedStats} kind="table"><DataTable rows={selectedStats} rowKey="key" searchable={false} caption="标准差与四分位距单位为百分点。同一年30份训练结果不等于30个独立未来市场。" columns={[{field:"algorithm",label:"算法",renderCell:v=>ALG[v]},{field:"mean_return",label:"收益均值",renderCell:pct},{field:"std_return",label:"收益标准差",renderCell:spread},{field:"iqr_return",label:"收益四分位距",renderCell:spread},{field:"p10_return",label:"收益P10",renderCell:pct},{field:"min_return",label:"最低收益",renderCell:pct},{field:"negative_seeds",label:"亏损seed"},{field:"zero_trade_seeds",label:"零交易seed"},{field:"median_average_exposure",label:"平均币仓中位数",renderCell:dd}]}/></DataComponent>
  <DataComponent id="entropy-paired" title="同seed三组逐一比较" queryId="matched_seeds" sourceRows={selectedPairs} displayRows={selectedPairs} kind="table"><DataTable rows={selectedPairs} rowKey="key" searchable columns={[{field:"seed",label:"seed"},{field:"sac_return",label:"原SAC收益",renderCell:pct},{field:"modsac0_return",label:"Mod0收益",renderCell:pct},{field:"modsac_m1_return",label:"Mod−1收益",renderCell:pct},{field:"sac_drawdown",label:"原SAC回撤",renderCell:dd},{field:"modsac0_drawdown",label:"Mod0回撤",renderCell:dd},{field:"modsac_m1_drawdown",label:"Mod−1回撤",renderCell:dd},{field:"entropy_return_difference",label:"Mod−1减Mod0收益",renderCell:pp}]}/></DataComponent>
  <div className="usdt-controls"><Dropdown label="实际模型曲线seed" showLabel value={seed} choices={Array.from({length:30},(_,i)=>String(i))} onChange={setSeed}/><Dropdown label="曲线指标" showLabel value={metric} choices={["return_pct","drawdown_pct"]} choiceLabels={{return_pct:"累计扣费收益",drawdown_pct:"距小时高点回撤"}} onChange={setMetric}/></div>
  <EvidenceChart id="entropy-curves" title={"seed "+seed+" · "+COST[cost]+" · 三个独立账户"} queryId="equity_history" sourceRows={curveSource} rows={curveRows} height={340} spec={{type:"line",x:"timestamp",y:"原SAC(%)",fields:["原SAC(%)","ModSAC · 目标熵0(%)","ModSAC · 目标熵−1(%)"],stackable:false,valueDecimals:2,yLabel:metric==="return_pct"?"累计扣费收益（%）":"小时高点回撤（%）",colors:COLORS}}/>
  <p className="usdt-note">每条曲线来自一份真实模型。图中显示日末边界，最大回撤按全部小时核算；期末ETH保留市值，没有强制卖出。</p>
  <details><summary>查看当前seed的月度收益</summary><DataComponent id="entropy-months" title="月度收益" queryId="monthly_returns" sourceRows={months} displayRows={monthRows} kind="table"><DataTable rows={monthRows} rowKey="month" searchable={false} caption="首尾10月按实际部分月份核算。" columns={[{field:"month",label:"UTC月份"},{field:"sac",label:"原SAC",renderCell:pct},{field:"modsac0",label:"Mod0",renderCell:pct},{field:"modsac_m1",label:"Mod−1",renderCell:pct}]}/></DataComponent></details>
  <Stats id="entropy-validation" title="验证期单列：本轮不用于调参或选seed" rows={stats.filter(r=>r.window_id==="validation")} showCost/>
  <ReportSection id="entropy-temperature-result" title="新模型的温度系数均达到原生上限" queryId="temperature_diagnostics" sourceRows={temperatures}><RichNarrative id="entropy-temperature-result-copy" value={"**"+upper+"/30**份新模型最终logα达到原生上限2，对应α约7.389。α是熵正则系数，不是交易资金或币仓比例。原生裁剪范围保持不变，完整更新及裁剪次数可在下方查看。\n\n结合年度零成交数量和实际持仓，这次参数改动没有形成稳定盈利的交易行为。"}/></ReportSection>
  <details><summary>查看新模型的温度更新与原生裁剪记录</summary><DataComponent id="entropy-temperature" title="目标熵−1的实际温度参数" queryId="temperature_diagnostics" sourceRows={q("temperature_diagnostics")} displayRows={q("temperature_diagnostics")} kind="table"><DataTable rows={q("temperature_diagnostics")} rowKey="seed" searchable caption="仅列本轮新30份Mod−1的实际记录。α是熵正则系数，原生logα裁剪范围−16至2保持不变；没有为旧模型补造同级诊断。" columns={[{field:"seed",label:"seed"},{field:"updates",label:"真实温度更新",renderCell:integer},{field:"final_alpha_log",label:"最终logα",renderCell:v=>v.toFixed(6)},{field:"final_alpha",label:"最终α",renderCell:v=>v.toFixed(6)},{field:"upper_clamp_touches",label:"上界触达",renderCell:integer},{field:"lower_clamp_touches",label:"下界触达",renderCell:integer},{field:"clamp_changes",label:"裁剪改变次数",renderCell:integer}]}/></DataComponent></details>
  <ReportSection id="entropy-method" title="只改变ModSAC目标熵的数值" queryId="protocol" sourceRows={[protocol]}><RichNarrative id="entropy-method-copy" value={"训练区间[2020-01-01,2025-01-01)，验证区间[2025-01-01,2025-10-23)，年度评估[2025-10-23,2026-10-23)，均为UTC左闭右开。沿用同一ETH-USDT历史数据、完整32日训练片段、13项因果输入及固定特征尺度。\n\n两版ModSAC仅目标熵数值从0变为−1。共同配置保持学习率0.0003、gamma0.995、网络128×128、batch128、经验池100,000、预热512、软更新0.005、误差EMA0.995、训练32,768环境步。原生8Q头、GELU ActorFixSAC、自适应策略更新、梯度裁剪及原熵损失公式保持不变。目标熵−1实际进入温度更新，并核验保存/恢复后的真实值。\n\nElegantRL采用logα×(目标熵−logπ)，原SB3 SAC采用−logα×(logπ＋目标熵)。因此两框架都填−1不代表数学上的熵目标完全相同；这轮是ModSAC内部的一项数值消融，不能把差异单独解释为与SB3对齐。 对一维tanh动作[-1,1]，最大微分熵为ln2≈0.693 nat；原生公式T=−1的平衡要求熵为1 nat，目标不可达，会持续推高温度系数。这与本次30份新模型达到原生上限一致。\n\n沿用最高95%币仓、最低5%现金、2.5个百分点调仓带宽、00UTC减仓／01UTC加仓及原fractional数量规则，不增加10%保护。参数和seed集合预先固定，不合并训练验证、不按本年度收益调参；该年度已被观察，不是新的盲测。\n\n按本次要求，研究进程绑定77个可用CPU，数值库每进程1线程，回放与独审worker上限77；实际并发峰值以运行证据为准。30份新训练分到两张V100，不改变每模型训练预算。本轮不接入私有交易接口，不部署或开启实盘。"}/></ReportSection>
  <ReportSection id="entropy-numerics" title="推理兼容边界与历史失败记录" queryId="numeric_acceptance" sourceRows={q("numeric_acceptance")}><RichNarrative id="entropy-numeric-copy" value={"三组统一使用原FP32权重的CPU64确定性推理副本，输入输出仍为FP32。沿用预先固定的实际仓位目标误差门与独立数学计算核验。原始GPU32 raw动作检查另列，旧目标熵0的seed29原失败保持原样，不被新实验改写。有限训练样本的兼容检查不证明所有未来状态或GPU部署的交易路径完全等价。"}/></ReportSection>
  <DataComponent id="entropy-audit" title="独立核验与复现证据" queryId="audit_evidence" sourceRows={q("audit_evidence")} displayRows={q("audit_evidence")} kind="table"><DataTable rows={q("audit_evidence")} rowKey="scope" searchable={false} columns={[{field:"scope",label:"核验范围"},{field:"result",label:"结果"}]}/></DataComponent>
 </article>;
}
