import React,{useState} from "react";
import {DataComponent,DataTable,Dropdown,EvidenceChart,ReportSection,RichNarrative,useDataApp} from "../../data-app-public.jsx";
import "./modsac-entropy-positive-report.css";

const ALG={sac:"原SAC",modsac0:"ModSAC · 目标熵0",modsac_p025:"ModSAC · 目标熵+0.25",modsac_p05:"ModSAC · 目标熵+0.5",modsac_p1:"ModSAC · 目标熵+1"};
const SHORT={sac:"原SAC",modsac0:"Mod0",modsac_p025:"Mod+0.25",modsac_p05:"Mod+0.5",modsac_p1:"Mod+1"};
const COST={base:"主成本",stress:"压力成本"};
const pct=v=>typeof v==="number"?(v>0?"+":"")+(100*v).toFixed(Math.abs(v)>0&&Math.abs(v)<.0001?5:2)+"%":"—";
const dd=v=>typeof v==="number"?Math.abs(100*v).toFixed(2)+"%":"—";
const pp=v=>typeof v==="number"?(v>0?"+":"")+(100*v).toFixed(2)+"个百分点":"—";
const spread=v=>typeof v==="number"?(100*v).toFixed(2)+"个百分点":"—";
const integer=v=>Number(v).toLocaleString("en-US",{maximumFractionDigits:0});
const COLORS={"原SAC":"#2563eb","ModSAC · 目标熵0":"#8b5cf6","ModSAC · 目标熵+0.25":"#0891b2","ModSAC · 目标熵+0.5":"#d97706","ModSAC · 目标熵+1":"#db2777",
 "原SAC(%)":"#2563eb","ModSAC · 目标熵0(%)":"#8b5cf6","ModSAC · 目标熵+0.25(%)":"#0891b2","ModSAC · 目标熵+0.5(%)":"#d97706","ModSAC · 目标熵+1(%)":"#db2777"};

function Stats({id,title,rows,showCost=false}){
 const shown=rows.map(r=>({...r,range:pct(r.q1_return)+" ～ "+pct(r.q3_return),profits:r.positive_seeds+"/30",idle:r.zero_trade_seeds+"/30"})).sort((a,b)=>Object.keys(COST).indexOf(a.scenario)-Object.keys(COST).indexOf(b.scenario)||Object.keys(ALG).indexOf(a.algorithm)-Object.keys(ALG).indexOf(b.algorithm));
 return <DataComponent id={id} title={title} queryId="seed_statistics" sourceRows={rows} displayRows={shown} kind="table"><DataTable rows={shown} rowKey="key" searchable={false} columns={[...(showCost?[{field:"scenario",label:"成本",renderCell:v=>COST[v]}]:[]),{field:"algorithm_label",label:"算法"},{field:"median_return",label:"收益中位数",renderCell:pct},{field:"range",label:"中间50%收益"},{field:"median_drawdown",label:"回撤中位数",renderCell:dd},{field:"worst_drawdown",label:"最差回撤",renderCell:dd},{field:"profits",label:"盈利seed"},{field:"idle",label:"零成交seed"}]} caption="每行含全部30个seed。收益和回撤分别取分布中位数，每份模型独立10,000 USDT；没有合成组合账户。"/></DataComponent>;
}
function wide(rows,field){const data=new Map();rows.forEach(r=>{if(!data.has(r.timestamp))data.set(r.timestamp,{timestamp:r.timestamp});data.get(r.timestamp)[r.series]=r[field];});return [...data.values()].sort((a,b)=>a.timestamp.localeCompare(b.timestamp));}

export function ReportContent(){
 const {appTitle,reviewedPeriodRows}=useDataApp(),q=id=>reviewedPeriodRows(id,{period:"history"});
 const stats=q("seed_statistics"),accounts=q("account_summary"),selection=q("selection_contract")[0],ranks=q("validation_selection"),temperatures=q("temperature_diagnostics");
 const [cost,setCost]=useState("base"),[seed,setSeed]=useState("0"),[metric,setMetric]=useState("return_pct"),[pairedMetric,setPairedMetric]=useState("return");
 const annual=stats.filter(r=>r.window_id==="evaluation"),base=annual.filter(r=>r.scenario==="base");
 const s=base.find(r=>r.algorithm==="sac"),z=base.find(r=>r.algorithm==="modsac0"),selected=base.find(r=>r.algorithm===selection?.selected_group);
 if(!selection||!s||!z||!selected||annual.length!==10||ranks.length!==4)return <article className="report-content"><h1>完整对照尚未就绪</h1><p>需要五组各30个seed、验证集选择记录及完整独立核验。</p></article>;
 const chosen=ALG[selection.selected_group],chosenVal=ranks.find(r=>r.group===selection.selected_group);
 if(!chosenVal)return <article className="report-content"><h1>验证选择记录缺失</h1><p>需要核对已冻结的参数选择。</p></article>;
 const selectedStats=annual.filter(r=>r.scenario===cost),scatter=accounts.filter(r=>r.window_id==="evaluation"&&r.scenario===cost);
 const scatterDisplay=scatter.map(r=>({...r,"收益(%)":r.return_pct,"回撤(%)":r.drawdown_pct}));
 const pairs=q("matched_seeds").filter(r=>r.window_id==="evaluation"&&r.scenario===cost);
 const curveSource=q("equity_history").filter(r=>r.scenario===cost&&String(r.seed)===seed),curveRows=wide(curveSource,metric);
 const months=q("monthly_returns").filter(r=>r.scenario===cost&&String(r.seed)===seed),monthMap=new Map();
 months.forEach(r=>{if(!monthMap.has(r.month))monthMap.set(r.month,{month:r.month});monthMap.get(r.month)[r.algorithm]=r.net_return;});
 const monthRows=[...monthMap.values()].sort((a,b)=>a.month.localeCompare(b.month));
 const tempSummary=Object.keys(ALG).filter(g=>!['sac','modsac0'].includes(g)).map(g=>{const rows=temperatures.filter(r=>r.group===g),sorted=rows.map(r=>r.final_alpha).sort((a,b)=>a-b);return {group:g,models:rows.length,alpha_median:(sorted[14]+sorted[15])/2,upper_final:rows.filter(r=>r.final_alpha_log===2).length,lower_final:rows.filter(r=>r.final_alpha_log===-16).length,upper_ever:rows.filter(r=>r.upper_clamp_touches>0).length,lower_ever:rows.filter(r=>r.lower_clamp_touches>0).length};});
 const idle=selected.zero_trade_seeds?" 其中"+selected.zero_trade_seeds+"/30个seed全年没有成交，低波动还需结合实际持仓解释。":"";
 const topNew=base.filter(r=>!['sac','modsac0'].includes(r.algorithm)).sort((a,b)=>b.median_return-a.median_return)[0];
 return <article className="report-content modsac-entropy-report">
  <header className="report-hero"><h1>{appTitle}</h1><p>ETH-USDT · 各自10,000 USDT · 2025-10-23～2026-10-23 UTC · 无10%保护 · 仅研究</p></header>
  <ReportSection id="positive-summary" title="主要结论" queryId="seed_statistics" queryIds={["seed_statistics","selection_contract"]} sourceRowsByQuery={{seed_statistics:base,selection_contract:[selection]}}><RichNarrative id="positive-summary-copy" value={"主成本下，原SAC年度收益中位数为 **"+pct(s.median_return)+"**、回撤中位数 **"+dd(s.median_drawdown)+"**，三个新增目标值的收益中位数均未超过它。\n\n新增组中，"+ALG[topNew.algorithm]+"的收益中位数最高，为 **"+pct(topNew.median_return)+"**，高于ModSAC目标熵0的 **"+pct(z.median_return)+"**；其最差回撤为 **"+dd(topNew.worst_drawdown)+"**，目标熵0为 **"+dd(z.worst_drawdown)+"**。\n\n验证集按预设规则在四组ModSAC中选出 **"+chosen+"**（验证收益中位数"+pct(chosenVal.net_return_median)+"、回撤中位数"+dd(chosenVal.drawdown_median)+"）。该设置年度收益中位数为 **"+pct(selected.median_return)+"**、回撤中位数 **"+dd(selected.median_drawdown)+"**，验证期的排名优势未延续到本年度。"+idle+" 本轮保留已冻结选择，不根据年度结果重挑参数或seed。"}/></ReportSection>

  <Stats id="positive-base" title="365天主成本：单边手续费0.10%＋不利滑点0.02%" rows={base}/>
  <Stats id="positive-stress" title="365天压力成本：单边手续费0.20%＋不利滑点0.05%" rows={annual.filter(r=>r.scenario==="stress")}/>
  <DataComponent id="positive-validation-ranking" title="验证集选参：仅比较四组ModSAC，SAC作为对照" queryId="validation_selection" sourceRows={ranks} displayRows={ranks} kind="table"><DataTable rows={ranks} rowKey="group" searchable={false} columns={[{field:"rank",label:"验证排名"},{field:"group",label:"参数组",renderCell:v=>ALG[v]},{field:"net_return_median",label:"收益中位数",renderCell:pct},{field:"drawdown_median",label:"回撤中位数",renderCell:dd},{field:"net_return_p10",label:"收益P10",renderCell:pct},{field:"pareto",label:"是否被同时超越",renderCell:v=>v?"否":"是"}]} caption="验证期2025-01-01～2025-10-23 UTC；主成本、全部30个seed。先按收益中位数排序，并列时依次比较回撤中位数、收益P10和目标值。“同时超越”指另一参数收益不低、回撤不大且至少一项更好。P10表示较差端10%位置的收益。"/></DataComponent>
  <RichNarrative id="positive-selection-note" value={"验证排名已在新模型年度回测前保存并核验。全部候选与seed仍完整展示，没有按全年表现重新选参或挑seed。该365天已被历史实验观察，不能视为全新的盲测。"}/>

  <div className="usdt-controls"><Dropdown label="以下明细与曲线的成本" showLabel value={cost} choices={["base","stress"]} choiceLabels={COST} onChange={setCost}/></div>
  <div className="positive-charts">
   <EvidenceChart id="positive-return-distribution" title={COST[cost]+"：30个seed的扣费收益分布"} queryId="account_summary" sourceRows={scatter} rows={scatterDisplay} height={350} spec={{type:"boxPlot",x:"algorithm_short",y:"收益(%)",yLabel:"年度扣费收益（%）",whiskers:"tukey"}}/>
   <EvidenceChart id="positive-dd-distribution" title={COST[cost]+"：30个seed的最大回撤分布"} queryId="account_summary" sourceRows={scatter} rows={scatterDisplay} height={350} spec={{type:"boxPlot",x:"algorithm_short",y:"回撤(%)",yLabel:"小时最大回撤（%）",whiskers:"tukey"}}/>
  </div>
  <EvidenceChart id="positive-scatter" title={COST[cost]+"：150份独立模型的收益与回撤"} queryId="account_summary" sourceRows={scatter} rows={scatterDisplay} height={380} spec={{type:"scatter",x:"回撤(%)",y:"收益(%)",series:"algorithm_label",xLabel:"小时最大回撤（%）",yLabel:"年度扣费收益（%）",colors:COLORS}}/>

  <DataComponent id="positive-stability" title="稳定性：分散程度、亏损尾部及持仓" queryId="seed_statistics" sourceRows={selectedStats} displayRows={selectedStats} kind="table"><DataTable rows={selectedStats} rowKey="key" searchable={false} columns={[{field:"algorithm",label:"算法",renderCell:v=>ALG[v]},{field:"mean_return",label:"收益均值",renderCell:pct},{field:"std_return",label:"收益标准差",renderCell:spread},{field:"iqr_return",label:"中间50%收益跨度",renderCell:spread},{field:"p10_return",label:"收益P10",renderCell:pct},{field:"min_return",label:"最低收益",renderCell:pct},{field:"negative_seeds",label:"亏损seed"},{field:"zero_trade_seeds",label:"零成交seed"},{field:"median_average_exposure",label:"平均币仓中位数",renderCell:dd}]} caption="标准差与四分位距越小仅表示本年seed差异较小，还需看收益、亏损尾部和实际持仓；30个seed不等于30个独立市场。"/></DataComponent>

  <details><summary>查看全部30个seed的逐项对照</summary><div className="usdt-controls"><Dropdown label="逐seed比较指标" showLabel value={pairedMetric} choices={["return","drawdown"]} choiceLabels={{return:"扣费收益",drawdown:"最大回撤"}} onChange={setPairedMetric}/></div><DataComponent id="positive-paired" title="同seed五组对照" queryId="matched_seeds" sourceRows={pairs} displayRows={pairs} kind="table"><DataTable rows={pairs} rowKey="key" searchable columns={[{field:"seed",label:"seed"},...Object.keys(ALG).map(g=>({field:g+"_"+pairedMetric,label:SHORT[g],renderCell:pairedMetric==="return"?pct:dd}))]}/></DataComponent></details>
  <div className="usdt-controls"><Dropdown label="实际模型曲线seed" showLabel value={seed} choices={Array.from({length:30},(_,i)=>String(i))} onChange={setSeed}/><Dropdown label="曲线指标" showLabel value={metric} choices={["return_pct","drawdown_pct"]} choiceLabels={{return_pct:"累计扣费收益",drawdown_pct:"距小时高点回撤"}} onChange={setMetric}/></div>
  <EvidenceChart id="positive-curves" title={"seed "+seed+" · "+COST[cost]+" · 五个独立账户"} queryId="equity_history" sourceRows={curveSource} rows={curveRows} height={360} spec={{type:"line",x:"timestamp",y:"原SAC(%)",fields:Object.values(ALG).map(v=>v+"(%)"),stackable:false,valueDecimals:2,yLabel:metric==="return_pct"?"累计扣费收益（%）":"小时高点回撤（%）",colors:COLORS}}/>
  <RichNarrative id="positive-curve-note" value={"每条曲线来自一份真实模型，默认seed0。图中显示日末边界，最大回撤按全部小时核算；期末ETH保留市值，没有强制卖出。没有绘制虚构的收益中位数账户。"}/>
  <details><summary>查看当前seed月度收益</summary><DataComponent id="positive-months" title="月度扣费收益" queryId="monthly_returns" sourceRows={months} displayRows={monthRows} kind="table"><DataTable rows={monthRows} rowKey="month" searchable={false} columns={[{field:"month",label:"UTC月份"},...Object.keys(ALG).map(g=>({field:g,label:SHORT[g],renderCell:pct}))]} caption="首尾10月按实际部分月份核算。"/></DataComponent></details>

  <details><summary>查看验证期五组完整结果及压力成本</summary><Stats id="positive-validation-all" title="验证期：2025-01-01～2025-10-23 UTC" rows={stats.filter(r=>r.window_id==="validation")} showCost/></details>
  <DataComponent id="positive-temperature-summary" title="新增模型的温度参数是否触及边界" queryId="temperature_diagnostics" sourceRows={temperatures} displayRows={tempSummary} kind="table"><DataTable rows={tempSummary} rowKey="group" searchable={false} columns={[{field:"group",label:"参数组",renderCell:v=>ALG[v]},{field:"alpha_median",label:"最终α中位数",renderCell:v=>v.toFixed(6)},{field:"upper_final",label:"最终触上限模型数"},{field:"lower_final",label:"最终触下限模型数"},{field:"upper_ever",label:"曾触上限模型数"},{field:"lower_ever",label:"曾触下限模型数"}]} caption="各组30份，仅列本轮新模型真实记录；α是训练中的熵正则系数，不是币仓比例。原生logα范围−16至2保持不变。"/></DataComponent>
  <details><summary>查看90份模型的温度更新记录</summary><DataComponent id="positive-temperature-detail" title="真实温度更新与裁剪" queryId="temperature_diagnostics" sourceRows={temperatures} displayRows={temperatures} kind="table"><DataTable rows={temperatures} rowKey="key" searchable columns={[{field:"group",label:"参数组",renderCell:v=>SHORT[v]},{field:"seed",label:"seed"},{field:"updates",label:"温度更新",renderCell:integer},{field:"final_alpha",label:"最终α",renderCell:v=>v.toFixed(6)},{field:"upper_clamp_touches",label:"上限触达次数",renderCell:integer},{field:"lower_clamp_touches",label:"下限触达次数",renderCell:integer},{field:"clamp_changes",label:"实际裁剪次数",renderCell:integer}]}/></DataComponent></details>

  <details><summary>回测方法、训练参数及复现证据</summary>
   <ReportSection id="positive-method" title="仅改变ModSAC目标熵" queryId="protocol" sourceRows={q("protocol")}><RichNarrative id="positive-method-copy" value={"训练区间[2020-01-01,2025-01-01)，验证区间[2025-01-01,2025-10-23)，年度评估[2025-10-23,2026-10-23)，均为UTC左闭右开。使用同一ETH-USDT数据、完整32日训练片段、13项因果输入和固定特征尺度，不合并训练验证。\n\n仅新训练目标熵+0.25、+0.5、+1，各seed0–29。旧SAC与ModSAC0共60份模型、240份账户结果按原样复用并核验。共同配置为学习率0.0003、gamma0.995、网络128×128、batch128、经验池100,000、预热512、软更新0.005、误差EMA0.995、32,768环境步。保留原生8Q头、GELU ActorFixSAC、自适应策略更新和梯度裁剪。所有模型只用主成本训练，压力成本使用同一权重重放、不另训。\n\n保留ElegantRL原生温度损失logα×(T−logπ)，实际熵目标为−T。因此原生+1仅在熵目标上对应SB3的−1，不能视为两套算法完全相同。\n\n目标币仓最高95%、目标现金至少5%、2.5个百分点调仓带宽，00UTC减仓、01UTC加仓；沿用原fractional数量规则，不添加交易所最小订单过滤或10%保护。这是保守手续费/滑点模拟，不是maker排队成交模拟。\n\n使用77个CPU亲和范围、数值库每进程1线程和双V100独立训练队列；实际并发与设备证据保留。没有私有交易请求、真实订单或部署。"}/></ReportSection>
   <ReportSection id="positive-numerics" title="推理核验边界" queryId="numeric_acceptance" sourceRows={q("numeric_acceptance")}><RichNarrative id="positive-numerics-copy" value={"五组统一使用原FP32权重的CPU64确定性推理副本，输入输出仍为FP32。实际仓位目标误差门1.9e−6、独立数学核验2e−12沿用预先冻结口径。原始GPU32动作检查单列，旧ModSAC0 seed29的原始失败保留。有限训练样本的兼容检查不证明所有未来状态的交易路径完全等价。"}/></ReportSection>
   <DataComponent id="positive-audit" title="独立核验与复现证据" queryId="audit_evidence" sourceRows={q("audit_evidence")} displayRows={q("audit_evidence")} kind="table"><DataTable rows={q("audit_evidence")} rowKey="scope" searchable={false} columns={[{field:"scope",label:"核验范围"},{field:"result",label:"结果"}]}/></DataComponent>
  </details>
 </article>;
}
