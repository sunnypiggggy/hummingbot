import React,{useState} from "react";
import {DataComponent,DataTable,Dropdown,EvidenceChart,ReportSection,RichNarrative,useDataApp} from "../../data-app-public.jsx";
import "./modsac-usdt-report.css";

const pct=v=>typeof v==="number"?(v>0?"+":"")+(v*100).toFixed(2)+"%":"—";
const dd=v=>typeof v==="number"?Math.abs(v*100).toFixed(2)+"%":"—";
const pp=v=>typeof v==="number"?(v>0?"+":"")+(v*100).toFixed(2)+"个百分点":"—";
const integer=v=>Number(v).toLocaleString("en-US",{maximumFractionDigits:0});
const spread=v=>typeof v==="number"?(v*100).toFixed(2)+"个百分点":"—";
const ALG={sac:"原SAC",modsac:"新ModSAC"},COST={base:"主成本",stress:"压力成本"};
const MARKET={ethusdt10000:"ETH-USDT · 独立10,000 USDT",ethfdusd200_transfer:"ETH-FDUSD迁移 · 独立200 FDUSD"};
const COLORS={"原SAC":"#2563eb","新ModSAC":"#8b5cf6","原SAC(%)":"#2563eb","新ModSAC(%)":"#8b5cf6"};

function Stats({id,title,rows,showCost=false}){
 const shown=rows.map(r=>({...r,algorithm_label:ALG[r.algorithm],range:pct(r.q1_return)+" ～ "+pct(r.q3_return),profits:r.positive_seeds+"/30"}));
 const columns=[...(showCost?[{field:"scenario",label:"成本",renderCell:v=>COST[v]}]:[]),{field:"algorithm_label",label:"算法"},{field:"median_return",label:"收益中位数",renderCell:pct},{field:"range",label:"中间50%收益"},{field:"median_drawdown",label:"回撤中位数",renderCell:dd},{field:"worst_drawdown",label:"最差回撤",renderCell:dd},{field:"profits",label:"盈利seed"}];
 return <DataComponent id={id} title={title} queryId="seed_statistics" sourceRows={rows} displayRows={shown} kind="table"><DataTable rows={shown} rowKey="key" searchable={false} columns={columns} caption="全部固定seed0–29均保留。收益与回撤分别取分布中位数，不代表合并账户；两算法资金独立。"/></DataComponent>;
}

function wide(rows,field){const m=new Map();rows.forEach(r=>{if(!m.has(r.timestamp))m.set(r.timestamp,{timestamp:r.timestamp});m.get(r.timestamp)[r.series]=r[field]});return [...m.values()].sort((a,b)=>a.timestamp.localeCompare(b.timestamp));}

export function ReportContent(){
 const {appTitle,reviewedPeriodRows}=useDataApp(),q=id=>reviewedPeriodRows(id,{period:"history"});
 const stats=q("seed_statistics"),accounts=q("account_summary"),pairs=q("matched_seeds"),history=q("equity_history"),protocol=q("protocol")[0];
 const [market,setMarket]=useState("ethusdt10000"),[cost,setCost]=useState("base"),[seed,setSeed]=useState("0"),[metric,setMetric]=useState("return_pct");
 const primary=stats.filter(r=>r.market==="ethusdt10000"&&r.window_id==="evaluation");
 const a=primary.find(r=>r.algorithm==="sac"&&r.scenario==="base"),b=primary.find(r=>r.algorithm==="modsac"&&r.scenario==="base");
 if(!protocol||!a||!b||primary.length!==4)return <article className="report-content"><h1>完整对照尚未就绪</h1><p>需要30份新ModSAC、30份原SAC及全部360账户独立核验。</p></article>;
 const selectedStats=stats.filter(r=>r.market===market&&r.scenario===cost&&r.window_id==="evaluation");
 const scatter=accounts.filter(r=>r.market===market&&r.scenario===cost&&r.window_id==="evaluation");
 const selectedPairs=pairs.filter(r=>r.market===market&&r.scenario===cost&&r.window_id==="evaluation");
 const curveSource=history.filter(r=>r.market===market&&r.scenario===cost&&String(r.seed)===seed),curveRows=wide(curveSource,metric);
 const transfer=stats.filter(r=>r.market==="ethfdusd200_transfer"&&r.window_id==="evaluation");
 const transferBaseS=transfer.find(r=>r.algorithm==="sac"&&r.scenario==="base"),transferBaseM=transfer.find(r=>r.algorithm==="modsac"&&r.scenario==="base"),transferStressM=transfer.find(r=>r.algorithm==="modsac"&&r.scenario==="stress");
 if(!transferBaseS||!transferBaseM||!transferStressM)return <article className="report-content"><h1>FDUSD迁移对照不完整</h1><p>需要两算法各30份固定模型及完整成本场景。</p></article>;
 const seed3=accounts.filter(r=>r.market==="ethfdusd200_transfer"&&r.window_id==="evaluation"&&r.seed===3);
 const months=q("monthly_returns").filter(r=>r.market===market&&r.scenario===cost&&String(r.seed)===seed);
 const monthMap=new Map();months.forEach(r=>{if(!monthMap.has(r.month))monthMap.set(r.month,{month:r.month});monthMap.get(r.month)[r.algorithm]=r.net_return});
 const monthRows=[...monthMap.values()].sort((x,y)=>x.month.localeCompare(y.month));
 const validation=stats.filter(r=>r.market==="ethusdt10000"&&r.window_id==="validation");
 const improvement=b.median_return>a.median_return?"新ModSAC的收益中位数更高。":b.median_return<a.median_return?"新ModSAC的收益中位数低于原SAC。":"两组收益中位数相同。";
 const risk=b.median_drawdown<=a.median_drawdown&&b.worst_drawdown<=a.worst_drawdown?"回撤中位数和最差回撤未恶化。":"回撤仍存在取舍，需同时看中位数与最差seed。";
 const spreadConclusion=b.iqr_return>a.iqr_return?"新ModSAC收益四分位距更大，不能认为seed差异已解决。":"新ModSAC的收益四分位距未扩大；仍需结合尾部亏损与交易活跃度。";
 const profit=b.median_return<=0?"新ModSAC收益中位数仍未盈利。":"";
 const cash=b.zero_trade_seeds>0?"其中"+b.zero_trade_seeds+"个ModSAC全年零成交，这些结果需与主动交易能力分开看。":"";
 return <article className="report-content modsac-usdt-report">
  <header className="report-hero"><h1>{appTitle}</h1><p>原365天：2025-10-23～2026-10-23 UTC · 无10%保护 · 固定参数 · 仅研究</p></header>
  <ReportSection id="usdt-main-findings" title="主要结论" queryId="seed_statistics" sourceRows={primary}><RichNarrative id="usdt-lede" value={"ETH-USDT各自10,000 USDT、主成本下，原SAC收益中位数 **"+pct(a.median_return)+"**，新ModSAC **"+pct(b.median_return)+"**，相差 **"+pp(b.median_return-a.median_return)+"**；最大回撤中位数分别为 **"+dd(a.median_drawdown)+"** 与 **"+dd(b.median_drawdown)+"**。\n\n"+improvement+risk+spreadConclusion+profit+cash+" 全部30个seed均保留，不按年度结果选最好模型。"}/></ReportSection>
  <p className="usdt-note">本轮仅新训练30份ModSAC；原SAC的30份历史ETH-USDT权重保持原样，重新按统一接口回放。主测试采用原10,000 USDT及fractional数量规则。主成本下，平均币仓占比的seed中位数为原SAC {dd(a.median_average_exposure)}、ModSAC {dd(b.median_average_exposure)}；较低回撤同时伴随较少市场敞口。</p>
  <Stats id="usdt-primary-base" title="主测试 · 单边0.10%手续费＋0.02%滑点" rows={primary.filter(r=>r.scenario==="base")}/>
  <Stats id="usdt-primary-stress" title="主测试压力成本 · 单边0.20%手续费＋0.05%滑点" rows={primary.filter(r=>r.scenario==="stress")}/>
  <div className="usdt-controls"><Dropdown label="明细与曲线的交易口径" showLabel value={market} choices={Object.keys(MARKET)} choiceLabels={MARKET} onChange={setMarket}/><Dropdown label="成本" showLabel value={cost} choices={["base","stress"]} choiceLabels={COST} onChange={setCost}/></div>
  <EvidenceChart id="usdt-scatter" title={MARKET[market]+" · "+COST[cost]+"：每点是一份模型"} queryId="account_summary" sourceRows={scatter} rows={scatter} height={370} spec={{type:"scatter",x:"drawdown_pct",y:"return_pct",series:"algorithm_label",xLabel:"小时最大回撤（%）",yLabel:"年度扣费收益（%）",colors:COLORS}}/>
  <DataComponent id="usdt-stability" title="seed稳定性与尾部风险" queryId="seed_statistics" sourceRows={selectedStats} displayRows={selectedStats} kind="table"><DataTable rows={selectedStats} rowKey="key" searchable={false} caption="P10与标准差描述同一年中的训练随机性，不能当未来收益概率。零交易与平均仓位同时检查。" columns={[{field:"algorithm",label:"算法",renderCell:v=>ALG[v]},{field:"std_return",label:"收益标准差",renderCell:spread},{field:"iqr_return",label:"收益四分位距",renderCell:spread},{field:"p10_return",label:"收益P10",renderCell:pct},{field:"min_return",label:"最低收益",renderCell:pct},{field:"negative_seeds",label:"亏损seed"},{field:"zero_trade_seeds",label:"零交易seed"},{field:"median_average_exposure",label:"平均币仓中位数",renderCell:dd}]}/></DataComponent>
  <DataComponent id="usdt-paired" title="全部30个seed逐一对照" queryId="matched_seeds" sourceRows={selectedPairs} displayRows={selectedPairs} kind="table"><DataTable rows={selectedPairs} rowKey="key" searchable columns={[{field:"seed",label:"seed"},{field:"sac_return",label:"原SAC收益",renderCell:pct},{field:"modsac_return",label:"ModSAC收益",renderCell:pct},{field:"sac_drawdown",label:"原SAC回撤",renderCell:dd},{field:"modsac_drawdown",label:"ModSAC回撤",renderCell:dd},{field:"return_difference",label:"收益差",renderCell:pp}]}/></DataComponent>
  <div className="usdt-controls"><Dropdown label="实际模型曲线seed" showLabel value={seed} choices={Array.from({length:30},(_,i)=>String(i))} onChange={setSeed}/><Dropdown label="曲线指标" showLabel value={metric} choices={["return_pct","drawdown_pct"]} choiceLabels={{return_pct:"累计扣费收益",drawdown_pct:"距小时高点回撤"}} onChange={setMetric}/></div>
  <EvidenceChart id="usdt-curves" title={MARKET[market]+" · seed "+seed+" · "+COST[cost]} queryId="equity_history" sourceRows={curveSource} rows={curveRows} height={340} spec={{type:"line",x:"timestamp",y:"原SAC(%)",fields:["原SAC(%)","新ModSAC(%)"],stackable:false,valueDecimals:2,yLabel:metric==="return_pct"?"累计扣费收益（%）":"小时高点回撤（%）",colors:COLORS}}/>
  <p className="usdt-note">每条线是一份真实模型的独立模拟账户。日末曲线不替代全部小时最大回撤；期末ETH保留市值，不强制清仓。</p>
  <details><summary>查看当前模型的月度收益</summary><DataComponent id="usdt-months" title="月度收益" queryId="monthly_returns" sourceRows={months} displayRows={monthRows} kind="table"><DataTable rows={monthRows} rowKey="month" searchable={false} caption="首尾10月均按实际部分月份统计。" columns={[{field:"month",label:"UTC月份"},{field:"sac",label:"原SAC",renderCell:pct},{field:"modsac",label:"新ModSAC",renderCell:pct}]}/></DataComponent></details>
  <Stats id="usdt-transfer" title="副测试：原权重迁移ETH-FDUSD，每份独立200 FDUSD" rows={transfer} showCost/>
  <ReportSection id="usdt-transfer-risk" title="FDUSD迁移仍存在明显尾部风险" queryId="seed_statistics" sourceRows={transfer}><RichNarrative id="usdt-transfer-risk-copy" value={"副测试主成本下，ModSAC的最差最大回撤为 **"+dd(transferBaseM.worst_drawdown)+"**，原SAC为 **"+dd(transferBaseS.worst_drawdown)+"**。ModSAC较低的回撤中位数没有消除最差seed的风险。压力成本下，其收益中位数为 **"+pct(transferStressM.median_return)+"**，均值为 **"+pct(transferStressM.mean_return)+"**；需同时检查亏损尾部。"}/></ReportSection>
  <p className="usdt-note">两组都保持ETH-USDT训练身份，迁移时不重新训练；仅这组启用5 FDUSD最低金额与0.0001 ETH数量取整。该表与主测试分开核算，不混合USDT和FDUSD资金。</p>
  <DataComponent id="usdt-seed3-reference" title="标注的seed 3：在ETH-FDUSD上的直接对照" queryId="account_summary" sourceRows={seed3} displayRows={seed3} kind="table"><DataTable rows={seed3} rowKey="run_id" searchable={false} caption="标注的+26.09%来自旧SAC seed3、200 FDUSD与主成本；此处保留同一权重身份重放，再与新ModSAC seed3比较。该seed不代表整体优胜者。" columns={[{field:"algorithm",label:"模型",renderCell:v=>ALG[v]},{field:"scenario",label:"成本",renderCell:v=>COST[v]},{field:"net_return",label:"扣费收益",renderCell:pct},{field:"max_drawdown",label:"最大回撤",renderCell:dd},{field:"fills",label:"成交笔数",renderCell:integer}]}/></DataComponent>
  <Stats id="usdt-validation" title="验证期单列：不用于本轮调参或选seed" rows={validation} showCost/>
  <DataComponent id="usdt-adaptive" title="新ModSAC的实际自适应更新记录" queryId="adaptive_updates" sourceRows={q("adaptive_updates")} displayRows={q("adaptive_updates")} kind="table"><DataTable rows={q("adaptive_updates")} rowKey="seed" searchable columns={[{field:"seed",label:"seed"},{field:"critic_updates",label:"估值更新",renderCell:integer},{field:"actor_updates",label:"策略更新",renderCell:integer},{field:"actor_skips",label:"跳过策略更新",renderCell:integer},{field:"actor_ratio",label:"策略/估值比例",renderCell:dd},{field:"lambda_min",label:"可靠系数最低",renderCell:v=>v.toFixed(6)},{field:"lambda_max",label:"可靠系数最高",renderCell:v=>v.toFixed(6)}]}/></DataComponent>
  <ReportSection id="usdt-method" title="相同配置与ModSAC固有差异" queryId="protocol" sourceRows={[protocol]}><RichNarrative id="usdt-method-copy" value={"训练区间2020-01-01至2025-01-01；验证期随后至2025-10-23；年度评估随后365天。全部UTC左闭右开。旧行情缺口保持缺失，只按完整市场与因果特征筛选32日训练片段，不插值、不按盈亏删样本。\n\n共同固定参数：学习率0.0003、gamma0.995、128×128网络、batch128、经验池100,000、预热512步、目标网络软更新0.005、训练32,768环境步。沿用13项因果输入、固定尺度与clip±10，回撤奖励惩罚0.25、最高95%目标币仓、最低5%现金、2.5个百分点调仓带宽、00UTC减仓／01UTC加仓。主测试保持原fractional数量，无10%硬保护。\n\n按用户明确选择，ModSAC保留原生目标熵0；旧SB3 SAC为−1。ModSAC还保留8个共享Q头、GELU ActorFixSAC、梯度裁剪3与损失EMA驱动的策略更新门，误差平滑系数固定0.995。共同配置对齐不代表整个算法完全相同，收益差不能单独归因EMA。\n\n新入口只隔离适配训练环境身份，使用真实ETH-USDT与10,000 USDT；原冻结学习源码、更新预算及Replay公式保持原样。两算法均从原FP32权重的FP64副本确定性推理，输入输出仍为FP32；独立检查实际动作与财务账本。\n\n本轮没有超参数搜索、年度选seed或训练验证合并。该年度已在历史研究中观察过，不是新的盲测。全部研究只使用公开行情和本地账本，不发送实盘订单。"}/></ReportSection>
  <ReportSection id="usdt-numerical-revision" title="推理兼容验收发生过一次指标修订" queryId="numerical_revision" sourceRows={q("numerical_revision")}><RichNarrative id="usdt-numerical-copy" value={"原始GPU32与CPU64推理的raw动作门为2×10⁻⁶，59份通过，ModSAC seed29仍失败：一个训练样本差约2.094×10⁻⁶，但两者均为负动作，实际目标均为0% ETH、100%现金。原失败与原流程停止记录完整保留。\n\n在完整验证期及年度回放之前，新版本对全部60份模型各65个既有训练样本，统一改用实际仓位目标误差验收，阈值为0.95×2×10⁻⁶＝1.9×10⁻⁶；60份均通过，高精度推理另与独立数学计算核对。训练、权重、seed与CPU64回测推理没有改变。此项更改是验收指标修订，不能声称原raw门全通过，也不证明所有未来状态或GPU32部署的交易路径等价。\n\nseed29在原失败前未持久化原工作进程、设备及起止时间，这些字段保持未知；完整32,768步训练事实由保存的模型、优化器、经验池与更新记录核验，没有补训或猜填。"}/></ReportSection>
  <DataComponent id="usdt-audit" title="独立核验" queryId="audit_evidence" sourceRows={q("audit_evidence")} displayRows={q("audit_evidence")} kind="table"><DataTable rows={q("audit_evidence")} rowKey="scope" searchable={false} columns={[{field:"scope",label:"核验范围"},{field:"passed",label:"结果",renderCell:v=>v?"通过":"原失败保留"}]}/></DataComponent>
 </article>;
}
