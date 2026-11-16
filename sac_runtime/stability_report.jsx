import React,{useState} from "react";
import {chartConfigEntries,DataComponent,DataTable,Dropdown,EvidenceChart,ReportSection,RichNarrative,useDataApp} from "../../data-app-public.jsx";
import "./stability-report.css";

const ALG={sac:"原SAC",modsac0:"ModSAC · 熵0",modsac_p025:"ModSAC · 熵+0.25",modsac_p05:"ModSAC · 熵+0.5",modsac_p1:"ModSAC · 熵+1"};
const SHORT={sac:"原SAC",modsac0:"Mod0",modsac_p025:"Mod+0.25",modsac_p05:"Mod+0.5",modsac_p1:"Mod+1"};
const COST={base:"主成本",stress:"压力成本"};
const pct=v=>typeof v==="number"?(v>0?"+":"")+(100*v).toFixed(2)+"%":"尚不可评价";
const magnitude=v=>typeof v==="number"?(100*v).toFixed(2)+"%":"尚不可评价";
const days=v=>typeof v==="number"?v.toFixed(1)+"天":"—";
const num=v=>typeof v==="number"?v.toLocaleString("en-US",{maximumFractionDigits:1}):"—";
const count=v=>typeof v==="number"?v+"/30":"—";

function CompareTable({rows,id,title}){
 return <DataComponent id={id} title={title} queryId="historical_groups" sourceRows={rows} displayRows={rows} kind="table"><DataTable rows={rows} rowKey="key" searchable={false} columns={[
  {field:"label",label:"模型组"},{field:"net_return_median",label:"收益中位数",renderCell:pct},
  {field:"net_return_p10",label:"较差端P10收益",renderCell:pct},{field:"net_return_p05",label:"较差端P05收益",renderCell:pct},
  {field:"return_seed_lower_tail_mean_3of30",label:"最差3个seed平均收益",renderCell:pct},
  {field:"net_return_min",label:"最低收益",renderCell:pct},{field:"hourly_mdd_max",label:"最坏最大回撤",renderCell:magnitude},
  {field:"positive_seeds",label:"盈利seed",renderCell:count}
 ]} caption="每行完整保留30个seed，各自10,000 USDT。P10／P05是这30份年度结果的较差端分位位置；最差3份平均收益描述训练随机性下尾，不是未来市场风险或实盘盈利概率。"/></DataComponent>;
}

export function ReportContent(){
 const {appTitle,reviewedPeriodRows}=useDataApp(),q=id=>reviewedPeriodRows(id,{period:"history"});
 const groups=q("historical_groups"),accounts=q("historical_accounts"),periodGroups=q("historical_period_groups"),periodAccounts=q("historical_period_accounts");
 const extension=q("extension_groups"),extensionStatus=q("extension_status")[0],maker=q("maker_pilot")[0];
 const [cost,setCost]=useState("base"),[periodType,setPeriodType]=useState("month"),[selectedGroup,setSelectedGroup]=useState("sac");
 const base=groups.filter(r=>r.cost==="base"),stress=groups.filter(r=>r.cost==="stress");
 const sac=base.find(r=>r.group==="sac"),sacStress=stress.find(r=>r.group==="sac");
 if(!sac||!sacStress||groups.length!==10||accounts.length!==300||!extensionStatus||!maker)return <article className="report-content"><h1>稳定性诊断尚未就绪</h1><p>完整历史账户与来源核验尚未加载。</p></article>;
 const current=groups.filter(r=>r.cost===cost),points=accounts.filter(r=>r.cost===cost);
 const periodSource=periodGroups.filter(r=>r.cost===cost&&r.period_type===periodType);
 const periodCells=periodSource.map(r=>({...r,return_pct:r.return_median*100}));
 const [calendarChart]=chartConfigEntries({id:"stability-calendar-heatmap",title:COST[cost]+"：各"+(periodType==="month"?"月":"季度")+"收益的30seed中位数",rows:periodCells,spec:{type:"heatmap",x:"period",y:"short",value:"return_pct",xLabel:"UTC日历切片",yLabel:"模型组",yOrder:Object.values(SHORT),showValues:true,missingValues:"gap",valueFormat:{style:"decimal",maximumFractionDigits:1}}});
 const periodMap=new Map();
 periodSource.forEach(r=>{if(!periodMap.has(r.period))periodMap.set(r.period,{period:r.period,complete_days:r.complete_days,partial:r.partial_calendar_period?"部分月份／季度":"完整月份／季度"});periodMap.get(r.period)[r.group]=r.return_median;});
 const calendarRows=[...periodMap.values()].sort((a,b)=>a.period.localeCompare(b.period));
 const extensionRows=extension.filter(r=>r.cost===cost),extensionReady=extensionStatus.status!=="pending";
 const selected=points.filter(r=>r.group===selectedGroup);
 const makerReady=maker.status!=="pending",makerCounts=maker.counts||{};
 const makerDisplay=[{scope:"公开行情采集",value:makerReady?(maker.passed?"预检通过":"预检未通过"):"待完成"},
  {scope:"实际采集时长",value:makerReady?num(maker.elapsed_seconds)+"秒":"待完成"},
  {scope:"收到深度／成交事件",value:makerReady?num(makerCounts.depthUpdate)+" / "+num(makerCounts.aggTrade):"待完成"},
  {scope:"成熟日线决策／可成交调仓意图",value:makerReady?num(maker.mature_daily_decisions)+" / "+num(maker.eligible_intents):"待完成"},
  {scope:"模拟订单／模拟成交",value:makerReady?num(maker.simulated_orders)+" / "+num(maker.simulated_fills):"待完成"},
  {scope:"成交率／策略收益／最大回撤",value:"尚不可评价"},
  {scope:"持续运行策略引擎",value:makerReady?"未启动":"待完成"},
  {scope:"实际交易所订单",value:makerReady?String(maker.real_orders):"待完成"}];
 const maturityText=makerReady?"本次只完成 **"+num(maker.elapsed_seconds)+"秒公开行情链路预检**，成熟日线决策与可成交调仓意图均为0。成交率、收益和回撤均未知；没有启动日线策略引擎或后台30天运行。":"Maker公开行情采集及核验待完成，尚无前向策略业绩。";
 return <article className="report-content stability-report">
  <header className="report-hero"><h1>{appTitle}</h1><p>ETH-USDT历史稳定性 · 150份冻结模型 · 独立10,000 USDT账户 · 研究与模拟</p></header>
  <ReportSection id="stability-summary" title="主要结论" queryId="historical_groups" queryIds={["historical_groups","extension_status","maker_pilot"]} sourceRowsByQuery={{historical_groups:[sac,sacStress],extension_status:[extensionStatus],maker_pilot:[maker]}}>
   <RichNarrative id="stability-summary-copy" value={"原SAC在已观察365天、主成本下的收益中位数为 **"+pct(sac.net_return_median)+"**，但较差端P10仅 **"+pct(sac.net_return_p10)+"**，最差3个seed平均收益为 **"+pct(sac.return_seed_lower_tail_mean_3of30)+"**。同一年换seed的结果仍有明显差异，27/30盈利不能解释成实盘有90%的盈利概率。\n\n各SAC seed的最长未创新高时间，中位数为 **"+days(sac.longest_underwater_days_median)+"**；压力成本下增加至 **"+days(sacStress.longest_underwater_days_median)+"**。年度盈利可以伴随数月的水下期，回撤幅度与等待恢复时间需要同时评估。\n\n"+(extensionReady?"新增两日冻结后追溯中，各组收益与回撤中位数均为0，多数seed全程持有现金，尚不足以判断市场适应性。":"新增两日冻结后追溯仍待完成，历史诊断不能代替这一检查。")+" "+maturityText}/>
  </ReportSection>

  <div className="stability-controls"><Dropdown label="以下对比的成本" showLabel value={cost} choices={["base","stress"]} choiceLabels={COST} onChange={setCost}/></div>
  <RichNarrative id="stability-cost-copy" value={cost==="base"?"主成本：每次买入和卖出分别计 **0.10%手续费＋0.02%不利滑点**。以下年度与两日追溯均沿用这一成交口径。":"压力成本：每次买入和卖出分别计 **0.20%手续费＋0.05%不利滑点**。使用同一原模型重新回放账户，未重新训练。"}/>
  <CompareTable id="stability-annual-tail" title={COST[cost]+"：全年收益下尾与最坏回撤"} rows={current}/>
  <div className="stability-chart-grid">
   <EvidenceChart id="stability-return-box" title={COST[cost]+"：全部30个seed的年度收益分布"} queryId="historical_accounts" sourceRows={points} rows={points} height={340} spec={{type:"boxPlot",x:"short",y:"return_pct",yLabel:"年度扣费收益（%）",whiskers:"tukey"}}/>
   <EvidenceChart id="stability-underwater-box" title={COST[cost]+"：最长未创新高时间的seed分布"} queryId="historical_accounts" sourceRows={points} rows={points} height={340} spec={{type:"boxPlot",x:"short",y:"underwater_days",yLabel:"最长水下期（天）",whiskers:"tukey"}}/>
  </div>
  <RichNarrative id="stability-box-copy" value={"箱线图展示每组30份实际结果的分布与离群值，不是未来收益的置信区间。水下期按小时收盘估值，从最近高点计到恢复或期末；期末仍未恢复的区间按已观察时长记录。"}/>

  <DataComponent id="stability-duration-activity" title="低回撤还需结合持仓、空仓和恢复时间解释" queryId="historical_groups" sourceRows={current} displayRows={current} kind="table"><DataTable rows={current} rowKey="key" searchable={false} columns={[
   {field:"label",label:"模型组"},{field:"longest_underwater_days_median",label:"最长水下期中位数",renderCell:days},
   {field:"longest_underwater_days_p90",label:"最长水下期P90",renderCell:days},{field:"longest_negative_daily_streak_max",label:"最多连续亏损日",renderCell:num},
   {field:"worst_rolling30_return_min",label:"最坏30日收益",renderCell:pct},{field:"average_exposure_median",label:"平均币仓中位数",renderCell:magnitude},
   {field:"idle_hour_fraction_median",label:"空仓小时比例中位数",renderCell:magnitude},{field:"active_fill_days_median",label:"成交活跃日中位数",renderCell:num},
   {field:"fills_median",label:"成交笔数中位数",renderCell:num}
  ]} caption="币仓／空仓比例、活跃日和成交笔数先在每个账户内计算，再取30个seed中位数。最长水下期和最长连续亏损日是不同指标；平仓后不交易也可能长期未恢复此前高点。"/></DataComponent>

  <div className="stability-controls"><Dropdown label="连续账户的日历切片" showLabel value={periodType} choices={["month","quarter"]} choiceLabels={{month:"逐月",quarter:"逐季度"}} onChange={setPeriodType}/></div>
  <EvidenceChart id={calendarChart.id} title={calendarChart.title} spec={calendarChart.spec} rows={periodCells} queryId="historical_period_groups" sourceRows={periodSource} height={320}/>
  <RichNarrative id="stability-calendar-copy" value={"每个格子来自原连续账户的该月／季度收益，再对30个seed取中位数。没有重置本金或更换seed，也没有将日历阶段命名为牛市／熊市。各期中位数对应的模型可能不同，不能把格子收益复利成一条可交易账户。首尾月份及季度按实际覆盖天数计算。"}/>
  <DataComponent id="stability-calendar-table" title="日历切片的准确收益" queryId="historical_period_groups" sourceRows={periodSource} displayRows={calendarRows} kind="table"><DataTable rows={calendarRows} rowKey="period" searchable={false} columns={[{field:"period",label:"UTC期间"},{field:"complete_days",label:"实际完整日"},...Object.keys(ALG).map(g=>({field:g,label:SHORT[g],renderCell:pct})),{field:"partial",label:"覆盖范围"}]} caption="与上图同口径：每格为30seed收益中位数。"/></DataComponent>

  <ReportSection id="stability-short-window" title="两日冻结后追溯：多数模型没有交易，零回撤尚不能说明稳定" queryId="extension_status" queryIds={["extension_status","extension_groups"]} sourceRowsByQuery={{extension_status:[extensionStatus],extension_groups:extensionRows}}>
   <RichNarrative id="stability-short-copy" value={extensionReady?"使用Nov3–5，即 **[2026-11-03 00:00,2026-11-05 00:00) UTC** 两个完整日，在模型冻结后进行历史回放。每个模型都重新从 **10,000 USDT现金** 初始化，没有结转原年度持仓；这也不是本次研究启动后真实运行的前向模拟。\n\n五组收益与回撤中位数均为0，主要因为多数seed两天全程持有现金。原SAC为 **22/30** 个，其余ModSAC组为25–28/30个。这个短窗口只能检查冻结模型能否在新数据上重放与执行，不能年化或认定稳定盈利。":"两日追溯尚未完成；对应收益、回撤与成交数据保持缺失，没有补成0。"}/>
  </ReportSection>
  {extensionReady&&<DataComponent id="stability-short-table" title={COST[cost]+"：两日独立期初账户结果"} queryId="extension_groups" sourceRows={extensionRows} displayRows={extensionRows} kind="table"><DataTable rows={extensionRows} rowKey="key" searchable={false} columns={[
   {field:"label",label:"模型组"},{field:"return_median",label:"两日收益中位数",renderCell:pct},{field:"return_p10",label:"两日收益P10",renderCell:pct},
   {field:"return_min",label:"最低两日收益",renderCell:pct},{field:"drawdown_max",label:"最坏最大回撤",renderCell:magnitude},
   {field:"cash_only_seeds",label:"全程持现金seed",renderCell:count},{field:"positive_seeds",label:"盈利seed",renderCell:count},
   {field:"fills_median",label:"成交笔数中位数",renderCell:num}
  ]} caption="5组×30个seed×两种成本，共300份两日账户。该表没有年化收益、Sharpe或Calmar。"/></DataComponent>}

  <ReportSection id="stability-maker" title="Maker前向验证：目前只有采集预检，没有策略业绩" queryId="maker_pilot" sourceRows={[maker]}>
   <RichNarrative id="stability-maker-copy" value={maturityText+"\n\n拟研究的执行市场为ETH-FDUSD，每个原ETH-USDT SAC模型对应独立200 FDUSD模拟资金，预先指定seed0为主候选，其余seed用于稳定性对照。Maker免佣仍为研究假设，账户实际费率与真实排队优先级均未核验。"}/>
  </ReportSection>
  <DataComponent id="stability-maker-status" title="实际观测与尚未形成的交易证据" queryId="maker_pilot" sourceRows={[maker]} displayRows={makerDisplay} kind="table"><DataTable rows={makerDisplay} rowKey="scope" searchable={false} columns={[{field:"scope",label:"检查项"},{field:"value",label:"本次证据"}]} caption="采集链路通过仅说明这120秒内收到可核查公开事件，不能替代调仓、订单生命周期、排队与未成交路径验证。分母为0时成交率保持未知。"/></DataComponent>
  {makerReady&&<RichNarrative id="stability-maker-time" value={"实际采集结束于 **"+maker.finished_at_utc+"**。预检之后首个可能的UTC日线判断时点为 **"+maker.first_possible_daily_decision_utc+"**，仍须在该时刻满足数据与运行条件；本次没有补做过去的决策。协议中的30天是后续建议观察期限，目前没有后台策略任务。"}/>}

  <ReportSection id="stability-meaning" title="这些证据目前支持什么" queryId="historical_groups" queryIds={["historical_groups","extension_status","maker_pilot"]} sourceRowsByQuery={{historical_groups:current,extension_status:[extensionStatus],maker_pilot:[maker]}}>
   <RichNarrative id="stability-meaning-copy" value={"在本次比较的原SAC与四组ModSAC中，原SAC保留了较好的年度收益分布，但水下时间长、较差seed仍亏损，费用压力还会削弱收益下尾。当前证据适合继续把它作为研究对照，尚不能确认它在实盘中可靠盈利。\n\n下一项能增加可信度的证据，是在参数、模型与规则冻结后，实际运行日线决策与完整模拟订单生命周期，累计新的有效调仓机会，记录目标与实际仓位偏差、未成交余量和恢复路径。新的数据应按真实发生时间保留；没有调仓机会的时间不能当成交验证。"}/>
  </ReportSection>

  <details><summary>查看全部30个seed的年度诊断</summary>
   <div className="stability-controls"><Dropdown label="逐seed模型组" showLabel value={selectedGroup} choices={Object.keys(ALG)} choiceLabels={ALG} onChange={setSelectedGroup}/></div>
   <DataComponent id="stability-seed-detail" title={ALG[selectedGroup]+" · "+COST[cost]} queryId="historical_accounts" sourceRows={selected} displayRows={selected} kind="table"><DataTable rows={selected} rowKey="run_id" searchable columns={[
    {field:"seed",label:"seed"},{field:"net_return",label:"年度收益",renderCell:pct},{field:"hourly_mdd",label:"最大回撤",renderCell:magnitude},
    {field:"underwater_days",label:"最长水下期",renderCell:days},{field:"longest_underwater_end_censored",label:"最长水下期末是否仍未恢复",renderCell:v=>v?"是":"否"},
    {field:"worst_rolling30_return",label:"最差30日收益",renderCell:pct},{field:"average_exposure",label:"平均币仓",renderCell:magnitude},
    {field:"idle_full_days",label:"完整空仓日",renderCell:num},{field:"active_fill_days",label:"成交活跃日",renderCell:num},{field:"fills",label:"成交笔数",renderCell:num}
   ]}/></DataComponent>
  </details>
  <details><summary>研究口径与可复查来源</summary>
   <ReportSection id="stability-method" title="原账户连续复算，保留研究边界" queryId="protocol" sourceRows={q("protocol")}>
    <RichNarrative id="stability-method-copy" value={"年度诊断使用[2025-10-23,2026-10-23) UTC的300份既有账户：原SAC、ModSAC目标熵0／+0.25／+0.5／+1，各seed0–29及两种成本。最大回撤包含初始10,000 USDT及全部小时估值；持仓期末保留市值，没有强制卖出。最长水下期从最近高点持续到恢复或观测截止，期末未恢复采用右删失。\n\n日历月／季从原连续账户切片，逐笔现金与归属ETH、各期复利与全年收益已核对。全空仓模型、亏损模型与极端结果均保留。没有重训、调参、挑seed或更改10%保护；沿用原无保护口径。\n\n两日追溯为独立期初现金账户，不与年度账户拼接。Maker部分只有公开事件传输预检，尚无日线策略执行与成交分母。每块图表／表格的Sources均保留协议、原结果、独立审计及文件哈希。"}/>
   </ReportSection>
   <DataComponent id="stability-audit" title="已经完成的独立经济核验" queryId="audit_status" sourceRows={q("audit_status")} displayRows={q("audit_status")} kind="table"><DataTable rows={q("audit_status")} rowKey="stage" searchable={false} columns={[{field:"label",label:"核验"},{field:"passed",label:"状态",renderCell:v=>v?"通过":"未通过"},{field:"scope",label:"覆盖范围"},{field:"completed_at",label:"UTC核验时间"}]}/></DataComponent>
   <RichNarrative id="stability-scope-copy" value={"这些结果只比较本研究的SAC与四组ModSAC，不能用于认定所有强化学习算法中哪种最稳定。所有30个seed共享同一市场历史，训练结果的分散程度不代表未来市场收益概率。"}/>
  </details>
 </article>;
}
