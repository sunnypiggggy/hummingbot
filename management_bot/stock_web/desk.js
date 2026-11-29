"use strict";
const $ = (id) => document.getElementById(id);
const pages = {holdings:"持仓", trade:"交易", strategy:"策略交易", orders:"订单"};
const labels = {
  LIVE:"LIVE 实盘", SHADOW:"SHADOW 只读", BUY:"买入", SELL:"卖出",
  MARKET:"市价", LIMIT:"限价", RTH:"盘中", "24H":"24 小时", CLOSED:"休市", MARKET_CLOSED:"休市", MARKET_OPEN:"盘中",
  PRE_MARKET:"盘前", POST_MARKET:"盘后", OVERNIGHT:"夜盘", READY:"待确认", PREVIEW_ONLY:"只读预检",
  WAITING_ANCHOR:"等候首个合资格盘口", WAITING:"等待触发", BUYING:"买入中", EXITING:"止盈卖出中",
  RECONCILING:"待核对", UNKNOWN:"待核对", PAUSED:"已暂停", COMPLETED:"本轮已完成", QUEUED:"已排队",
  ACCEPTED:"已受理", SUBMITTED:"已提交", WORKING:"已挂单", OPEN:"已挂单", PARTIAL:"部分成交",
  PARTIALLY_FILLED:"部分成交", FILLED:"已成交", CANCELED:"已撤销", CANCELLED:"已撤销",
  EXPIRED:"已到期", REJECTED:"已拒绝", SKIPPED:"已跳过", PREPARED:"准备提交", SUBMITTING:"提交中",
  order:"普通委托", session_order:"限价委托", session_round:"单轮策略", round_stop:"停止本轮新增买入",
  round_resume:"继续等待", round_close:"强制平仓", session_cancel:"撤销剩余委托", cancel_schedule:"撤销排队计划", pause:"撤销委托",
  session_round_early_take_profit:"启用或恢复止盈挂单", session_round_cancel_take_profit:"撤销止盈余量",
  reduce:"减仓", close:"平仓", position:"买入并设置退出", adopt:"库存转入"
};
const text = (v) => v == null || v === "" ? "—" : String(v);
const label = (v) => labels[v] || text(v);
function intentState(action,state){
  if(state==="FILLED"&&action==="session_round_early_take_profit")return "挂单设置已生效";
  if(state==="FILLED"&&action==="session_round_cancel_take_profit")return "原卖单已成交";
  return label(state);
}
const finite = (v) => v != null && v !== "" && Number.isFinite(Number(v));
const decimal = (v, places=2) => finite(v) ? Number(v).toLocaleString("en-US",{minimumFractionDigits:places,maximumFractionDigits:places}) : "—";
const shares = (v) => finite(v) ? Number(v).toLocaleString("en-US",{maximumFractionDigits:9, useGrouping:false}) : "—";
const signed = (v) => (Number(v)>0?"+":"")+decimal(v);
const asPrice = (v) => finite(v) ? decimal(v)+" / 股" : "—";
function when(v) {
  if (!v) return "—";
  const d = finite(v) ? new Date(Number(v)*(Number(v)<1e11?1000:1)) : new Date(v);
  return Number.isFinite(d.valueOf()) ? d.toLocaleString("zh-CN",{timeZone:"Asia/Taipei",hour12:false})+" 台北" : "—";
}
function collection(value) {
  if (Array.isArray(value)) return value;
  if (!value || typeof value !== "object") return [];
  for (const k of ["items","rows","orders","trades","data"]) if (value[k] != null) return collection(value[k]);
  return [];
}
function el(tag, cls, ...children) {
  const e=document.createElement(tag);
  if(cls)e.className=cls;
  for(const child of children)if(child!=null)e.append(child);
  return e;
}
function svg(tag, attributes, content) {
  const e=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [k,v] of Object.entries(attributes))e.setAttribute(k,v);
  if(content!=null)e.textContent=content;
  return e;
}
function row(...children){return el("div","row",...children);}
function hint(s){return el("p","hint",s);}
function detail(pairs){
  const list=el("dl","kv");
  for(const [k,v] of pairs)list.append(el("dt","",k),el("dd","",text(v)));
  return list;
}
function btn(title, fn, cls="", disabled=false) {
  const b=el("button",cls,title); b.type="button"; b.disabled=disabled;
  b.onclick=async()=>{
    if(b.disabled)return;
    b.disabled=true;
    try{await fn();}catch(err){showError(err);}finally{b.disabled=disabled;}
  };
  return b;
}
function choice(title, options, selected, onChange, cls="") {
  const group=el("div","choices "+cls);
  for(const {value,name,sub,disabled} of options){
    const b=btn(name,()=>onChange(value),"",Boolean(disabled));
    if(sub!=null)b.append(el("small","",sub));
    b.setAttribute("aria-pressed",String(value===selected));b.dataset.value=value;group.append(b);
  }
  return el("div","group",el("p","group-label",title),group);
}
function choices(values, fmt=String){return values.map(value=>({value,name:fmt(value)}));}
function safeLink(url, title){
  try{
    const u=new URL(url);
    if(u.protocol!=="https:"||!/(^|\.)(tradingview\.com|tipranks\.com|nasdaq\.com|nasdaqtrader\.com)$/.test(u.hostname))return null;
    const a=el("a","",title);a.href=u.href;a.target="_blank";a.rel="noopener noreferrer";
    a.addEventListener("click",event=>{
      const tg=window.Telegram?.WebApp;
      if(!tg?.initData||typeof tg.openLink!=="function"||event.metaKey||event.ctrlKey||event.shiftKey||event.altKey)return;
      try{tg.openLink(u.href);event.preventDefault();}catch{/* The standard link remains available. */}
    });
    return a;
  }catch{return null;}
}
const sheet=$("sheet");
let session=sessionStorage.getItem("stockSession")||"", health={}, port=null, roundData=[], ticket=null, editor=null;
let tab=Object.hasOwn(pages,location.hash.slice(1))?location.hash.slice(1):"holdings";
let pageVersion=0, sheetVersion=0, selectedRound=null, orderKind="all", orderSelection=null, tradeFilter="全部", equityWindow="24h", editingStrategy=false;
let viewReceipt=null, returnDraft=null, confirmBusy=false;
let riskNotice="", statusError="", syncingStatus=false, loadingPage=false;
const permissionReasons={
  reconcile_only:"只读对账中，实盘提交暂缓",
  live_permission_disabled:"Runtime 实盘授权未开启或未通过核实",
  external_activity:"有账户成交归属待核实，新增买入和普通卖出暂缓",
  order_reconciliation:"成交待核对，暂缓新增买入和普通卖出",
  wallet_unavailable:"资金钱包待核实，新增买入和普通卖出暂缓"
};
const roundDispatch={ON_TRIGGER:"逐档触发",PARALLEL_LIMITS:"全档限价预挂"};
const takeProfitTiming={ON_TOUCH:"达到目标后挂单",AFTER_BUYS:"买入结束后提前挂单"};
const takeProfitStates={WAITING:"等待挂单",PENDING_RECONCILIATION:"提交待核对",OPEN:"已挂单",PARTIALLY_FILLED:"部分成交",PAUSED:"已暂停",COMPLETED:"已完成"};
const strategy={symbol:"",session:"RTH",buy_dispatch:"PARALLEL_LIMITS",first_drop:2,first_amount:100,
  spacing:3,adds:2,add_amount:50,take_mode:"NET",take_value:10,take_profit_timing:"AFTER_BUYS"};
function showError(err){
  const message=err?.message||String(err);
  if(sheet.open){const target=$("sheetBody");target.querySelector(".error")?.remove();target.prepend(el("p","error",message));}
  else $("notice").textContent=message;
}
async function api(route,body){
  const options={method:body?"POST":"GET",headers:{},cache:"no-store",credentials:"same-origin",referrerPolicy:"no-referrer"};
  if(session)options.headers.Authorization="Bearer "+session;
  if(body){options.headers["Content-Type"]="application/json";options.body=JSON.stringify(body);}
  const response=await fetch("./api/"+route,options);
  const data=await response.json().catch(()=>({}));
  if(!response.ok)throw Object.assign(Error(data.error||"暂时无法读取数据（"+response.status+"）"),{status:response.status});
  return data;
}
function openSheet(title,body,actions=[]){
  $("sheetTitle").textContent=title;$("sheetBody").replaceChildren(body);$("sheetFoot").replaceChildren(...actions);
  if(!sheet.open)sheet.showModal();
}
function closeSheet(){sheet.close();}
sheet.addEventListener("close",()=>{sheetVersion++;ticket=null;viewReceipt=null;returnDraft=null;confirmBusy=false;});
$("close").onclick=closeSheet;
function walletCode(a){return String(a.wallet_symbol||a.symbol||"—").replace(/^EQ_/,"");}
function tradeCode(a){return a.trade_symbol===undefined?a.symbol:a.trade_symbol;}
function positionForTrade(symbol){
  const positions=(port.positions||[]).filter(p=>validPrice(p.total)&&tradeCode(p)===symbol);
  return positions.find(p=>p.symbol===symbol)||positions[0];
}
function stockId(a){return el("div","",el("strong","identity",walletCode(a)),el("p","muted",a.name||""));}
function marketPhase(v){return v==="PUBLIC_DATA_ONLY"?"时段未知":label(v);}
function liveBlock(){
  if(health.reconcile_only)return permissionReasons.reconcile_only;
  if(!health.telegram_live_enabled)return "Telegram 实盘提交权限关闭";
  if(!health.live_authorized||!health.economic_requests_enabled)return permissionReasons.live_permission_disabled;
  return "";
}
function actionBlock(permission){
  const gate=health.trade_permissions?.[permission];
  if(gate)return gate.allowed===true?"":permissionReasons[gate.reason]||"实盘交易状态待核实";
  if(health.new_risk_enabled===true)return "";
  if(health.external_activity_latched)return permissionReasons.external_activity;
  if(health.account_positions_status==="unavailable")return permissionReasons.wallet_unavailable;
  if(health.new_risk_enabled===false)return permissionReasons.order_reconciliation;
  return "实盘交易状态待核实";
}
function healthRow(resetNotice=false){
  const m=health.runtime_mode;
  $("mode").className="badge"+(m==="LIVE"?" live":"");
  $("mode").textContent=m&&!statusError?label(m):"权限未知";
  $("market").textContent="市场 "+marketPhase(health.market_phase||port?.market_phase);
  const message=statusError||(m==="SHADOW"?"当前为只读预检":m==="LIVE"?
    liveBlock()||actionBlock("new_buy")||actionBlock("ordinary_sell"):"交易权限待核实");
  const notice=$("notice");
  if(resetNotice||!notice.textContent||notice.textContent===riskNotice){
    if(notice.textContent!==message)notice.textContent=message;
    riskNotice=message;
  }
  updateConfirmation();
}
function confirmationBlock(v){
  if(statusError)return statusError;
  if(v.expires&&Number(v.expires)<=Date.now()/1000)return "预检已过期，请返回修改后重新预检。";
  if(v.mode!==health.runtime_mode)return "交易模式已变化，请重新预检";
  if(v.mode!=="LIVE")return "当前模式只允许预检";
  const block=liveBlock();
  if(block)return block;
  const order=["order","session_order"].includes(v.action);
  if(["position","session_round","round_resume","adopt"].includes(v.action)||order&&v.payload?.side==="BUY")
    return actionBlock("new_buy");
  return order&&v.payload?.wallet_sell===true?actionBlock("ordinary_sell"):"";
}
function updateConfirmation(){
  if(!sheet.open||!viewReceipt?.can_confirm)return;
  const confirm=$("sheetFoot").querySelector("[data-confirm-intent]"), detail=$("sheetBody").querySelector("[data-confirm-block]");
  if(!confirm||!detail)return;
  const reason=confirmationBlock(viewReceipt);
  detail.hidden=!reason;
  if(detail.textContent!==reason)detail.textContent=reason;
  confirm.disabled=confirmBusy||Boolean(reason);
}
function gauge(rating){
  const g=svg("svg",{class:"gauge",viewBox:"0 0 88 47",role:"img","aria-label":"分析师评级 "+rating});
  const stages=["强烈卖出","卖出","中性","买入","强烈买入"],colors=["#e2793f","#e9ae40","#afbbb5","#41a18b","#086e5a"];
  const pt=(ang,r=38)=>[44+r*Math.cos(ang),43-r*Math.sin(ang)];
  for(let i=0;i<5;i++){const a=pt(Math.PI-(i+.05)*Math.PI/5),b=pt(Math.PI-(i+.95)*Math.PI/5);
    g.append(svg("path",{d:"M"+a+" A38 38 0 0 1 "+b,stroke:colors[i]}));}
  const at=stages.indexOf(rating);if(at!==-1){const [x,y]=pt(Math.PI-(at+.5)*Math.PI/5,29);g.append(svg("line",{x1:44,y1:43,x2:x,y2:y}));}
  return g;
}
const tradingViewOrigin="https://www.tradingview-widget.com";
const tradingViewFrames=new WeakMap();
const collapsedTradingViewPanels=new Map();
window.addEventListener("message",event=>{
  if(event.origin===tradingViewOrigin&&event.source){
    tradingViewFrames.get(event.source)?.(event.data?.name);
  }
});
function technicalAnalysis(symbol){
  const stage=el("div","technical-stage loading");
  const status=el("p","hint");status.setAttribute("role","status");
  const retry=btn("重试",()=>load());
  const link=safeLink("https://www.tradingview.com/symbols/"+symbol.replace(":","-")+"/technicals/","打开 TradingView 原页 ↗");
  const panel=el("details","technical",el("summary","","TradingView 技术分析"),
    stage,status,el("div","technical-links",link,retry));
  let frame,timer,ready=false;
  function clear(){
    collapsedTradingViewPanels.delete(panel);
    window.clearTimeout(timer);
    if(frame?.contentWindow)tradingViewFrames.delete(frame.contentWindow);
    frame?.remove();
    frame=null;
    ready=false;
  }
  function load(){
    clear();
    stage.classList.add("loading");
    status.hidden=false;
    status.textContent="正在加载技术指标…";
    retry.hidden=true;
    // The remote document keeps its own origin for the vendor WebSocket.
    // No TradingView script runs inside the authenticated Stock Desk document.
    const next=el("iframe","tv");
    next.title=symbol+" TradingView 技术分析";
    next.setAttribute("sandbox","allow-scripts allow-same-origin");
    next.referrerPolicy="no-referrer";
    const url=new URL("/embed-widget/technical-analysis/?locale=zh_CN",tradingViewOrigin);
    url.hash=encodeURIComponent(JSON.stringify({
      symbol,interval:"1D",showIntervalTabs:true,width:"100%",height:400,
      displayMode:"single",colorTheme:"light",isTransparent:true
    }));
    next.src=url.href;
    function unavailable(){
      if(frame!==next)return;
      clear();
      status.hidden=false;
      status.textContent="技术指标暂未载入，可打开原页查看。";
      retry.hidden=false;
    }
    frame=next;
    stage.append(frame);
    tradingViewFrames.set(frame.contentWindow,name=>{
      if(name==="tv-widget-no-data"){unavailable();return;}
      if(name!=="tv-widget-ready")return;
      window.clearTimeout(timer);
      ready=true;
      stage.classList.remove("loading");
      status.hidden=true;
    });
    frame.addEventListener("error",unavailable,{once:true});
    timer=window.setTimeout(unavailable,25000);
  }
  panel.addEventListener("toggle",()=>{
    if(panel.open){
      collapsedTradingViewPanels.delete(panel);
      if(!frame)load();
      return;
    }
    if(!ready||!panel.isConnected){clear();return;}
    // Keep the most recently collapsed widgets mounted in their own origin.
    for(const [other,dispose] of collapsedTradingViewPanels)if(!other.isConnected)dispose();
    collapsedTradingViewPanels.set(panel,clear);
    if(collapsedTradingViewPanels.size>2){
      const disposeOldest=collapsedTradingViewPanels.values().next().value;
      disposeOldest();
    }
  });
  return panel;
}
function research(a){
  const info=a.analyst, root=el("div","stack");
  if(info?.rating && info.source && info.as_of){
    const block=el("div","rating",gauge(info.rating),el("div","",el("p","muted","分析师评级"),el("strong","",info.rating)),
      el("div","",el("p","muted","一年平均目标价"),el("strong","",decimal(info.target)+" USD")));
    const evidence=[];
    if(finite(info.coverage))evidence.push(["评级 / 目标价覆盖人数",text(info.coverage)+" / "+text(info.target_coverage)+" 人"]);
    if(finite(info.low)&&finite(info.high))evidence.push(["目标价区间",decimal(info.low)+" – "+decimal(info.high)]);
    if(validPrice(info.reference_close))evidence.push(["参考收盘价",decimal(info.reference_close)]);
    if(finite(info.upside_pct))evidence.push(["较参考收盘",signed(info.upside_pct)+"%"]);
    const d=el("details","rating-details",el("summary","",el("span","",info.source+" · "+info.as_of+" 采集"),
      el("span","rating-toggle","评级详情",el("span","rating-chevron","⌄"))),evidence.length?detail(evidence):null,
      safeLink(info.url,"打开预测来源 ↗"));
    root.append(block,d);
  }else root.append(hint("分析师评级 · 暂无已核实数据"));
  const symbol=a.tradingview_symbol;
  if(/^(NASDAQ|NYSE|AMEX):[A-Z0-9][A-Z0-9.-]{0,14}$/.test(symbol||"")){
    root.append(technicalAnalysis(symbol));
  }else root.append(hint("TradingView · 暂无已核实的证券代码"));
  return root;
}
const equityRanges={"4h":4*3600,"24h":24*3600,"7d":7*24*3600};
const equityAxisTime=new Intl.DateTimeFormat("zh-CN",{
  timeZone:"Asia/Taipei",month:"numeric",day:"numeric",hour:"2-digit",minute:"2-digit",hourCycle:"h23"
});
function equityPlot(account){
  const end=Number(account.history_end_ms)||Date.now();
  const span=(Number(account.window_seconds)||equityRanges[equityWindow])*1000;
  const start=end-span;
  const byTime=new Map();
  for(const p of collection(account.history)){
    if(!finite(p?.equity)||!finite(p.at_ms))continue;
    const at=Number(p.at_ms);
    if(at>=start&&at<=end)byTime.set(at,{at,value:Number(p.equity),segment:p.segment,basis:p.basis});
  }
  const points=[...byTime.values()].sort((a,b)=>a.at-b.at);
  if(!points.length)return hint("所选区间暂无已核实的权益采样。");
  const gapLimit=2*(Number(account.history_bucket_ms)||Math.max(60000,Math.floor(span/168)));
  const segments=[];
  const latest=points.at(-1);
  let hasGap=points[0].at-start>gapLimit||end-latest.at>gapLimit;
  for(const [i,point] of points.entries()){
    const previous=points[i-1];
    if(!previous){segments.push([point]);continue;}
    const declared=previous.segment!=null&&point.segment!=null;
    const gap=point.at-previous.at>gapLimit;
    if(gap||(declared&&previous.segment!==point.segment)||previous.basis!==point.basis){
      if(gap||previous.basis===point.basis)hasGap=true;
      segments.push([point]);
    }else segments.at(-1).push(point);
  }
  const values=points.map(p=>p.value),low=Math.min(...values),high=Math.max(...values);
  const x=p=>3+294*(p.at-start)/span;
  const y=p=>high===low?34:60-52*(p.value-low)/(high-low);
  const plot=svg("svg",{class:"equity-plot",viewBox:"0 0 300 68",preserveAspectRatio:"none",role:"img",
    "aria-label":"账户总权益采样走势，单位 USDC"});
  for(const segment of segments){
    const cls=segment[0].basis==="MID"?"equity-sample midpoint":"equity-sample";
    if(segment.length>1)plot.append(svg("polyline",{class:cls,
      points:segment.map(p=>x(p)+","+y(p)).join(" "),"vector-effect":"non-scaling-stroke"}));
    if(segment.length===1||segment.at(-1)===latest){
      const last=segment.at(-1);
      plot.append(svg("circle",{class:cls,cx:x(last),cy:y(last),r:2.6}));
    }
  }
  const kinds=new Set(points.map(p=>p.basis));
  const basis=kinds.has("MID")?(kinds.has("BID")?"历史中间价 / 新样本买一":"中间价估值"):"";
  const note=["已采样 "+points.length+" 点",points.length===1?"单个采样点":null,
    hasGap?"采样有缺口":null,basis].filter(Boolean).join(" · ");
  return el("figure","equity-figure",el("div","equity-series",plot,
    el("div","equity-scale",el("small","",decimal(high)),high===low?null:el("small","",decimal(low)))),
    el("div","equity-time",el("small","",equityAxisTime.format(start)),el("small","",equityAxisTime.format(end)+" 台北")),
    el("figcaption","hint",note));
}
const holdingChange = new Intl.NumberFormat("en-US",{
  minimumFractionDigits:2,maximumFractionDigits:2,signDisplay:"exceptZero"
});
const scopedCost=position=>validPrice(position?.cost_basis_shares)&&validPrice(position?.cost_unverified_shares);
function positionMetrics(position){
  const {mark_price:price,mark_kind:kind,mark_at_ms:observed,market_value:value,
    unrealized_pnl:pnl,unrealized_pnl_pct:percent}=position;
  const priceKnown=validPrice(price), valueKnown=finite(value), pnlKnown=finite(pnl);
  const pnlText=pnlKnown?holdingChange.format(Number(pnl)):"—";
  const tone=pnlText.startsWith("+")?"positive":pnlText.startsWith("-")?"negative":"";
  const metrics=el("dl","position-metrics");
  metrics.setAttribute("aria-label","本标的估值");
  const priceLabel=priceKnown&&kind==="CLOSE"?"参考收盘":"现价";
  const reference=position.mark_symbol&&position.mark_symbol!==position.symbol?position.mark_symbol+" ":"";
  const basis=priceKnown&&kind==="BID"?reference+"买一 · 每股":priceKnown?"每股":"暂无报价";
  const timestamp=priceKnown&&validPrice(observed)?el("small","position-time",when(observed)):null;
  metrics.append(
    el("div","",el("dt","",priceLabel),el("dd","",decimal(priceKnown?price:null),
      priceKnown?el("small","position-unit","USDC"):null),el("small","position-note",basis),timestamp),
    el("div","",el("dt","","持仓总权益"),el("dd","",decimal(value),
      valueKnown?el("small","position-unit","USDC"):null)),
    el("div","",el("dt","","未实现盈亏"),el("dd",tone,pnlText,
      pnlKnown?el("small","position-unit","USDC"):null),
      el("small",finite(percent)?"position-note "+tone:"position-note",
        finite(percent)?holdingChange.format(Number(percent))+"%":!priceKnown?"缺少报价":
          !validPrice(position.average_cost)?"成本待核实":"收益率未知"),
      pnlKnown&&scopedCost(position)?el("small","position-note","仅计核实股数"):null)
  );
  return metrics;
}
function renderHoldings(){
  const container=el("div","stack"),fresh=port.status==="fresh";
  const range=el("select","range-select");range.setAttribute("aria-label","权益区间");
  for(const [key,name] of [["4h","4 小时"],["24h","24 小时"],["7d","7 日"]]){
    const o=el("option","",name);o.value=key;range.append(o);
  }
  range.value=equityWindow;range.onchange=()=>{equityWindow=range.value;void refreshPage(false);};
  const valuationNote=finite(port.equity)?(port.equity_at_ms?"估值更新 "+when(port.equity_at_ms):null):"当前权益估值待核实";
  const changeNote=finite(port.window_equity_change)?signed(port.window_equity_change)+" USDC":
    port.window_baseline_status==="different_valuation_basis"?"估值口径切换，暂不比较":
    "区间起点或当前估值不足";
  const chart=el("section","panel dark",row(el("h3","","账户总权益"),range),
    el("p","hero-value",decimal(port.equity),el("small","","USDC")),valuationNote?hint(valuationNote):null,
    equityPlot(port),detail([["持仓市值",decimal(port.positions_market_value)+" USDC"],["区间权益变动",changeNote]]));
  const cash=el("section","panel",el("h3","","可用于下单"),
    el("p","hero-value",decimal(fresh?port.cash_available:null),el("small","","USDC")),
    detail([["资金钱包总额",decimal(fresh?port.cash_wallet_total:null)+" USDC"],
      ["资金钱包可用",decimal(fresh?port.cash_wallet_available:null)+" USDC"],
      ["买单预留",decimal(fresh?port.cash_reserved:null)+" USDC"],["资金钱包更新",when(port.observed_at_ms)]]));
  container.append(el("div","summary",chart,cash),el("h3","section-title","我的持仓"));
  const rows=el("div","cards");
  if(!fresh)rows.append(el("p","empty","资金钱包暂不可用，持仓待核实。"));
  else if(!port.positions?.length)rows.append(el("p","empty","资金钱包暂无美股持仓。"));
  else for(const a of port.positions){
    const identity=stockId(a);
    const symbol=tradeCode(a);
    if(symbol&&a.wallet_symbol&&walletCode(a)!==symbol)identity.append(hint("交易代码 "+symbol));
    const item=port.catalog?.find(c=>c.symbol===symbol)||{};
    const sellable=finite(a.manual_sellable)?Number(a.manual_sellable):null;
    const canSell=Boolean(symbol)&&sellable>0;
    const sell=btn("卖出",()=>openTicket(symbol,"SELL"),"sell",!canSell);
    let sellNote=null;
    if(!canSell){
      const reason=a.sell_block_reason||(sellable===null?"可卖股数待核实":
        finite(a.available)&&Number(a.available)===0?"币安钱包暂无可用股数":
        Number(a.strategy_held)>0?"可卖股数已被策略或委托占用":"暂无未预留的股数");
      sellNote=el("p","holding-sell-note",reason);
      sellNote.id="holding-sell-"+a.symbol;
      sell.setAttribute("aria-describedby",sellNote.id);
    }
    const strategy=Number(a.strategy_held)>0?el("p","holding-allocation","策略占用 "+shares(a.strategy_held)+" 股"):null;
    rows.append(el("article","stock",row(identity,el("b","",shares(a.total)+" 股")),
      positionMetrics(a),
      detail([[a.cost_source==="BINANCE_FILLS"?"平均持仓成本（含买费）":"平均持仓成本",
        finite(a.average_cost)?asPrice(a.average_cost):"成本待核实"],
        ...(scopedCost(a)?[["成本核实范围",shares(a.cost_basis_shares)+" 股 · "+shares(a.cost_unverified_shares)+" 股待核实"]]:[]),
        ...(canSell?[["可卖",shares(sellable)+" 股"]]:[])]),
      strategy,research({...item,...a}),el("div","holding-actions",el("div","actions",
        btn("补仓",()=>openTicket(symbol,"BUY"),"buy",item.buyable!==true),sell),sellNote)));
  }
  container.append(rows);return container;
}
function renderCatalog(){
  const card=el("div","stack");const catalog=port.catalog||[];
  card.append(choice("标的",choices(["全部","个股","ETF"]),tradeFilter,(v)=>{tradeFilter=v;paint();}));
  for(const a of catalog.filter(a=>tradeFilter==="全部"||((a.kind||a.type||"").toUpperCase()==="ETF")=== (tradeFilter==="ETF"))){
    const held=positionForTrade(a.symbol);
    card.append(el("article","catalog-row",row(stockId(a),el("span","badge",a.buyable!==true?"仅观察":a.overnight_supported===true?"支持 24 小时":a.overnight_supported===false?"盘中":"时段待核实")),
      research(a),el("div","actions",btn(held?"补仓":"买入",()=>openTicket(a.symbol,"BUY"),"buy",a.buyable!==true),
      held?btn("卖出",()=>openTicket(a.symbol,"SELL"),"sell",!finite(held.manual_sellable)||Number(held.manual_sellable)<=0):null)));
  }
  if(!catalog.length)card.append(el("p","empty","暂无可用交易目录"));return card;
}
function openTicket(symbol,side){
  viewReceipt=null;returnDraft=null;
  ticket={symbol,side,session:"RTH",kind:"MARKET",offset:0,preset:null,snapshot:null};return fetchTicket();
}
async function fetchTicket(){
  if(!ticket)return;
  const version=++sheetVersion, draft=ticket; draft.snapshot=null;
  openSheet(label(draft.side)+" "+draft.symbol,hint("正在读取盘口、资金与股数…"));
  const query=new URLSearchParams({symbol:draft.symbol,session:draft.session,side:draft.side,kind:draft.kind,offset:draft.offset});
  try{
    const result=await api("ticket?"+query);
    if(version!==sheetVersion||draft!==ticket||!sheet.open)return;
    draft.snapshot=result;paintTicket();
  }catch(e){if(version===sheetVersion)openSheet(label(draft.side)+" "+draft.symbol,el("p","error",e.message),[btn("重新读取",fetchTicket)]);}
}
function paintTicket(){
  const d=ticket, t=d.snapshot,buy=d.side==="BUY";
  const held=positionForTrade(d.symbol);
  const a=port.catalog?.find(a=>a.symbol===d.symbol)||held||{};
  const body=el("div","");
  body.append(choice("交易时段",[{value:"RTH",name:"盘中"},{value:"24H",name:"24 小时",disabled:a.overnight_supported===false}],d.session,v=>{
    d.session=v;if(v==="24H")d.kind="LIMIT";return fetchTicket();
  }),choice("订单类型",[{value:"MARKET",name:"市价",disabled:d.session==="24H"},{value:"LIMIT",name:"限价"}],d.kind,v=>{
    d.kind=v;d.offset=0;return fetchTicket();
  }));
  if(a.overnight_supported===false)body.append(hint("本标的不支持夜盘。"));
  if(d.session==="24H")body.append(hint("市价单仅在盘中执行。确认后以首个合资格"+(buy?"卖一":"买一")+"锁定限价。"));
  if(d.kind==="LIMIT"){
    const base=buy?t.ask:t.bid;
    const opts=[-5,-3,-2,-1,0,1,2,3,5].map(value=>{
      const indicative=t.offsets?.[value]??(finite(base)?Number(base)*(100+value)/100:null);
      return {value,name:value?(value>0?"+":"")+value+"%":"现价",sub:finite(indicative)?decimal(indicative)+" USDC":"待报价"};
    });
    body.append(choice("每股限价偏移 · 参考",opts,d.offset,value=>{d.offset=value;return fetchTicket();},"prices"));
  }
  body.append(detail([["市场时段",marketPhase(t.phase)],["买一 / 卖一",decimal(t.bid)+" / "+decimal(t.ask)],["盘口时间",when(t.quote_at_ms)],
    ["预计激活",t.eligible_at_ms?when(t.eligible_at_ms):t.trading_date||t.reason||"等候合资格时段"]]));
  if(t.reason)body.append(hint(t.reason));
  const presetChoice=(title,buttons)=>{
    if(!buttons.length)return;
    body.append(choice(title,buttons.map(o=>({value:String(o.key),name:o.key==="MAX"?(buy?"最大可买":"全部可卖"):o.label||String(o.key),
      sub:finite(o.amount)?(buy?decimal(o.amount)+" USDC":shares(o.amount)+" 股"):"—",disabled:o.enabled!==true})),d.preset,v=>{d.preset=v;paintTicket();}));
    for(const reason of new Set(buttons.filter(o=>o.enabled!==true&&o.reason).map(o=>o.reason)))body.append(hint(reason));
  };
  const options=Array.isArray(t.options)?t.options:[];
  if(!buy)body.append(hint(finite(t.sellable)?"可卖 "+shares(t.sellable)+" 股":"可卖股数待核实"));
  presetChoice(buy?"投入比例":"卖出比例",options.filter(o=>String(o.key).endsWith("%")||o.key==="MAX"));
  if(buy)presetChoice("固定金额 · USDC",options.filter(o=>/^\d+$/.test(String(o.key))));
  const selected=options.find(o=>String(o.key)===d.preset&&o.enabled===true), available=buy?t.cash_available:t.sellable;
  if(selected){
    const allocated=buy?selected.amount:selected.shares??selected.amount;
    if(finite(allocated)&&Number(available)>0){
      const bar=el("progress","");bar.max=Number(available);bar.value=Number(allocated);bar.setAttribute("aria-label",buy?"本次使用资金":"本次卖出股数");body.append(bar);
    }
    const costShares=held&&Object.hasOwn(held,"cost_basis_shares")?held.cost_basis_shares:held?.total;
    const averageAfter=buy&&validPrice(held?.average_cost)&&validPrice(costShares)&&validPrice(selected.shares)
      &&finite(selected.principal)&&finite(selected.fee)
      ?(Number(costShares)*Number(held.average_cost)+Number(selected.principal)+Number(selected.fee))/(Number(costShares)+Number(selected.shares)):null;
    body.append(el("p","progress-caption",buy?"买后可用 "+decimal(selected.remaining)+" USDC":"卖后可用 "+shares(selected.remaining)+" 股"),
      detail([["预计本金",decimal(selected.principal)+" USDC"],["预计股数",shares(selected.shares)+" 股"],["预计费用",decimal(selected.fee)+" USDC"],
        ...(d.kind==="LIMIT"?[["参考限价",asPrice(t.indicative_price)]]:[]),
        ...(buy&&held?[[scopedCost(held)?"预计买后平均成本（仅计核实股数）":"预计买后平均成本",
          validPrice(averageAfter)?asPrice(averageAfter):"待成本与报价核实"]]:[])]));
  }
  const start=btn("预检"+label(d.side),()=>prepare({action:"desk_order",mode:health.runtime_mode,symbol:d.symbol,side:d.side,session:d.session,
    kind:d.kind,offset:d.offset,preset:d.preset},()=>fetchTicket()),"primary",!selected);
  openSheet(label(d.side)+" "+d.symbol,body,[start]);
}
async function prepare(form,back=null){
  const version=++sheetVersion;
  const intent=await api("preview",{...form,mode:health.runtime_mode});
  if(version!==sheetVersion)return;
  returnDraft=back;receipt(intent);
}
async function queryIntent(id,pendingProof=false){
  const version=++sheetVersion;
  openSheet("查询订单状态",hint("正在按原编号查询…"));
  try{const result=await api("intents/"+encodeURIComponent(id));
    if(version===sheetVersion&&sheet.open){
      receipt(result);
      if(pendingProof&&!terminalRoundStates.includes(result.state))
        $("sheetBody").prepend(orderWarning("状态待核对 · 已保存回执"));
    }
  }catch(err){if(version===sheetVersion)openSheet("查询订单状态",el("div","",hint("意向编号 "+id),hint(err.message)),
    [btn("按原编号重查",()=>queryIntent(id,pendingProof))]);}
}
function receipt(v){
  viewReceipt=v;
  if(v.action==="session_round"&&!["READY","PREVIEW_ONLY","EXPIRED"].includes(v.state)){
    openRoundReceipt(v);
    return;
  }
  const p=v.payload||{}, pre=v.preview||{}, r=v.result||{}, raw=pre.target_terms||pre.request||p;
  const terms=p.target?raw:p,est=pre.estimate||{},desk=pre.desk;
  const force=v.action==="round_close";
  const body=el("div","stack",row(el("strong","identity",text(terms.symbol||r.symbol||pre.symbol)),el("span","badge",intentState(v.action,v.state))),
    detail([["交易模式",label(v.mode)],["操作",label(v.action)],["意向编号",v.id],["确认截止",when(v.expires)]]));
  const pairs=[];
  if(desk?.ticket && desk.option){
    const t=desk.ticket,o=desk.option;
    pairs.push(["方案",label(t.session)+" · "+label(t.kind)+" · "+text(o.label||o.key)],
      [t.side==="BUY"?"含费预算":"卖出股数",t.side==="BUY"?decimal(o.amount)+" USDC":shares(o.shares??o.amount)+" 股"],
      ["预检参考价",asPrice(t.indicative_price)],["预计本金",decimal(o.principal)+" USDC"],["预检预计费用",decimal(o.fee)+" USDC"],
      ["预计激活",t.eligible_at_ms?when(t.eligible_at_ms):t.trading_date||t.reason||"等候合资格时段"]);
  }
  if(terms.side)pairs.push(["方向",label(terms.side)]);
  if(terms.session||pre.target_session)pairs.push(["交易时段",label(terms.session||pre.target_session)]);
  if(terms.order_type||terms.kind)pairs.push(["委托类型",label(terms.order_type||terms.kind)]);
  if(terms.quote_budget!=null)pairs.push(["买入预算",decimal(terms.quote_budget)+" USDC"]);
  if(terms.shares!=null||terms.amount!=null)pairs.push(["委托股数",shares(terms.shares??terms.amount)+" 股"]);
  if(terms.offset_pct!=null)pairs.push(["首个合格对手价偏移",text(terms.offset_pct)+"%"]);
  if(terms.price!=null||pre.indicative_price!=null||est.price!=null)pairs.push(["每股价格",asPrice(terms.price??pre.indicative_price??est.price)]);
  if(est.quantity!=null)pairs.push(["预计股数",shares(est.quantity)+" 股"]);
  if(est.fee!=null)pairs.push(["预计费用",decimal(est.fee)+" USDC"]);
  if(terms.first_drop!=null){
    const parallel=terms.buy_dispatch==="PARALLEL_LIMITS";
    const budget=pre.total_budget??roundBuyBudget(terms);
    pairs.push(...roundDispatchDetails(terms,budget),
      ["首买",(parallel?"限价低于基准 ":"跌 ")+terms.first_drop+"% · "+terms.first_amount+" USDC"],
      ["补仓",(parallel?"限价每档再低 ":"每跌 ")+terms.spacing+" 个百分点 · "+terms.add_amount+" USDC · 最多 "+terms.adds+" 次"],
      ["止盈",terms.take_mode==="NET"?"净赚 "+terms.take_value+" USDC":"含费均价上涨 "+terms.take_value+"%"]);
    if(v.action==="session_round"){
      pairs.push(["止盈挂单时机",takeProfitTiming[terms.take_profit_timing??"ON_TOUCH"]]);
      if(terms.take_profit_timing==="AFTER_BUYS")body.append(hint("买入结束且对账通过后，在首个合资格时段按目标限价挂出本轮剩余股数，当交易日有效。"));
    }
    if(parallel&&v.action==="session_round"){
      pairs.push(["排队条件","确认后锁定首个合资格卖一。资金与交易规则核对通过后，合资格买入限价单按整组排队。"]);
    }
  }
  if(p.target)pairs.push(["原编号",p.target]);
  if(r.state)pairs.push(["执行状态",label(r.state)]);
  if(r.locked_price)pairs.push(["锁定限价",asPrice(r.locked_price)]);
  if(r.quantity)pairs.push(["委托股数",shares(r.quantity)+" 股"]);
  if(r.cumulative_base!=null)pairs.push(["已成交",shares(r.cumulative_base)+" 股"]);
  if(finite(r.quantity)&&finite(r.cumulative_base))pairs.push(["剩余",shares(Math.max(0,Number(r.quantity)-Number(r.cumulative_base)))+" 股"]);
  if(r.exchange_order_id)pairs.push(["币安委托号",r.exchange_order_id]);
  if(v.action==="session_round_early_take_profit"){
    pairs.push(["变更",pre.mode==="RESUME"?"恢复止盈挂单":"启用提前挂止盈单"],
      ["本轮核实股数",shares(pre.shares)+" 股"],["止盈目标",asPrice(pre.target)]);
    if(pre.session)pairs.push(["交易时段",label(pre.session)]);
    if(pre.take_profit_timing)pairs.push(["止盈挂单时机",takeProfitTiming[pre.take_profit_timing]]);
    if(v.can_confirm)body.append(hint("确认后沿用本轮止盈条件，在合资格时段可提交实盘限价卖单。"));
  }else if(v.action==="session_round_cancel_take_profit"){
    pairs.push(["本次撤销的止盈委托",p.child_id]);
    if(v.can_confirm)body.append(hint("确认后撤销该笔卖单余量。核实原单终态后，需再次确认才可恢复挂单。"));
  }else if(force){
    const round=r.id?r:pre;
    const estimate=round.projection?.accounting_verified===false?null:(round.projection?.qty??round.qty);
    pairs.push(["本轮待卖股数",finite(estimate)?shares(estimate)+" 股":"待核对"]);
    if(v.can_confirm)body.append(hint("确认后停止补仓，核清本轮挂单，再按合资格盘口限价卖出本轮剩余股数。撤单期间的新成交计入最终股数，休市或缺少报价时等待。"));
  }
  pairs.push(...takeProfitDetails(r.projection));
  if(v.action==="session_round_early_take_profit"&&v.state==="READY"){
    pairs.push(...estimatedExitDetails(pre.estimated_exit,pre));
  }else if(r.state!=="COMPLETED"){
    pairs.push(...estimatedExitDetails(r.projection?.estimated_exit,r.projection));
  }
  if(pairs.length)body.append(detail(pairs));
  if(v.action==="session_round"&&pre.projection)body.append(renderProjection(pre.projection,true,null,false,terms));
  if(r.reason||pre.reason)body.append(hint(r.reason||pre.reason));
  for(const f of v.fills||[])body.append(hint(label(f.side)+" · "+shares(f.quantity)+" 股 · 费用 "+decimal(f.fees)+" USDC"));
  const opts=[];
  if(force&&v.state==="READY")opts.push(btn("取消",closeSheet));
  else if(returnDraft&&["READY","PREVIEW_ONLY","EXPIRED"].includes(v.state))opts.push(btn("返回修改",returnDraft));
  if(v.can_confirm&&v.state==="READY"){
    const block=hint("");block.dataset.confirmBlock="";body.append(block);
    const confirm=el("button",force?"sell":"primary",force?"确认强制平仓":"确认"+label(v.mode)+" · "+label(v.action));
    confirm.type="button";confirm.dataset.confirmIntent="";
    confirm.onclick=async()=>{
      if(confirmBusy)return;
      if(confirmationBlock(v)){updateConfirmation();return;}
      confirmBusy=true;const version=++sheetVersion;const id=v.id;returnDraft=null;
      openSheet("提交确认",hint("正在按意向编号 "+id+" 提交…"));
      try{
        const result=await api("confirm",{id});
        if(sheetVersion===version&&sheet.open){
          if(v.action==="session_round"){selectedRound=id;editingStrategy=false;}
          receipt(result);void refreshPage(false);
        }
      }catch(err){
        if(sheetVersion===version&&sheet.open)openSheet("提交结果待核对",el("div","stack",hint("意向编号 "+id),hint(err.message)),[btn("查询订单状态",()=>queryIntent(id),"primary")]);
      }finally{confirmBusy=false;updateConfirmation();}
    };opts.push(confirm);
  }else if(v.state==="EXPIRED"&&returnDraft)body.append(hint("预检已过期，请返回修改后重新预检。"));
  else if(v.state==="PREVIEW_ONLY")body.append(hint("当前模式只允许预检。"));
  if(!v.can_confirm)opts.push(btn("查询订单状态",()=>queryIntent(v.id)));
  if(p.target&&["session_round_early_take_profit","session_round_cancel_take_profit"].includes(v.action))
    opts.push(btn("查看本轮策略",()=>{selectedRound=p.target;editingStrategy=false;closeSheet();return navigate("strategy");}));
  if(v.action==="session_order"&&["ACCEPTED","QUEUED","PARTIAL"].includes(v.state))opts.push(btn("撤销余量",()=>prepare({action:"session_cancel",target:v.id})));
  openSheet(label(v.action)+(v.can_confirm?" · 复核":" · 回执"),body,opts);
  updateConfirmation();
}

const stage=(i)=>Number(i)===0?"首买":"补仓 "+i;
const validPrice=(v)=>finite(v)&&Number(v)>0;
function roundBuyBudget(terms){
  const count=Number(terms.adds);
  return finite(terms.first_amount)&&finite(terms.adds)&&(count===0||finite(terms.add_amount))?
    Number(terms.first_amount)+(count===0?0:count*Number(terms.add_amount)):null;
}
function roundDispatchDetails(terms,budget=roundBuyBudget(terms)){
  const mode=terms.buy_dispatch;
  if(!Object.hasOwn(roundDispatch,mode))return [];
  return [["买入方式",roundDispatch[mode]],
    ...(mode==="PARALLEL_LIMITS"&&finite(budget)?[["整组含费预留上限",decimal(budget)+" USDC"]]:[])];
}
function roundCostDetails(p){
  const verified=p?.accounting_verified===true;
  const bought=verified&&Array.isArray(p.levels)&&p.levels.length?
    p.levels.filter(r=>r.basis==="ACTUAL"&&finite(r.filled_qty)).reduce((sum,r)=>sum+Number(r.filled_qty),0):null;
  const cost=verified?p.buy_cost:null;
  const average=validPrice(bought)&&validPrice(cost)?Number(cost)/bought:null;
  return [["已核实买入",finite(bought)?shares(bought)+" 股":"待核对"],
    ["本轮含费买入",finite(cost)?decimal(cost)+" USDC":"待核对"],
    ["本轮买入均价",asPrice(average)]];
}
function takeProfitDetails(p){
  const order=p?.take_profit_order;
  if(!Object.hasOwn(takeProfitStates,order?.state))return [];
  const metrics=[[p.force_close?"平仓卖单":"止盈卖单",takeProfitStates[order.state]]];
  if(["OPEN","PARTIALLY_FILLED"].includes(order.state)&&validPrice(order.limit_price)){
    metrics.push(["实际挂单限价",asPrice(order.limit_price)]);
    if(finite(order.filled_qty))metrics.push(["止盈已成",shares(order.filled_qty)+" 股"]);
    if(finite(order.remaining_qty))metrics.push(["卖单剩余",shares(order.remaining_qty)+" 股"]);
  }
  if(validPrice(order.unsellable_qty))metrics.push(["未达到最小下单要求",shares(order.unsellable_qty)+" 股"]);
  if(order.reason&&order.reason!==p.reason)metrics.push(["卖单状态说明",order.reason]);
  return metrics;
}
function estimatedExitDetails(estimate, evidence, simulated=false){
  if(!estimate||!["net","fee"].every(key=>finite(estimate[key]))||
    !["TARGET","ORDER_LIMIT"].includes(estimate.basis))return [];
  const remaining=validPrice(evidence?.sale_net)||validPrice(evidence?.take_profit_order?.filled_qty);
  const basis=simulated?"假设可执行买档均按预估成交":estimate.basis==="ORDER_LIMIT"?"按已挂限价":"按目标价";
  return [[remaining?"预计剩余卖出到账":"预计卖出到账",moneyUSDC(estimate.net)],
    ["预计卖出手续费",moneyUSDC(estimate.fee)],
    ...(finite(estimate.round_profit)?[["预计本轮净收益",moneyUSDC(estimate.round_profit)]]:[]),["估算依据",basis]];
}
function takeProfitControls(r){
  if(health.runtime_mode!=="LIVE"||!r.id||r.state==="COMPLETED"||r.force_close)return [];
  const p=r.projection||{}, order=p.take_profit_order;
  const confirmed=!p.take_profit_paused&&order?.id&&["OPEN","PARTIALLY_FILLED"].includes(order.state);
  const actions=[];
  if(confirmed)actions.push(btn("撤销止盈余量",()=>prepare({action:"session_round_cancel_take_profit",target:r.id})));
  const enable=r.early_take_profit_action;
  if(enable==="MIGRATE"||enable==="RESUME")actions.push(btn(enable==="RESUME"?"恢复止盈挂单":"启用提前挂止盈单",
    ()=>prepare({action:"session_round_early_take_profit",target:r.id})));
  return actions;
}
function freshRoundQuote(at){
  const age=Date.now()-Number(at);
  return finite(at)&&age>=-2000&&age<=10000;
}
function distanceTo(price, from){
  if(!validPrice(price)||!validPrice(from))return "—";
  const diff=Number(price)-Number(from);
  return signed(diff)+" USDC（"+signed(100*diff/Number(from))+"%）";
}
function distanceBand(p,bid,ask){
  const markers=[];
  function add(side,title,price,from){
    if(!validPrice(price)||!validPrice(from))return;
    const buy=side==="buy";
    const difference=buy?Number(from)-Number(price):Number(price)-Number(from);
    const percent=difference/Number(from)*100;
    const message=difference===0?(buy?"已到档价 · 0%":"已到目标 · 0%"):difference<0?(buy?"已低于档价 · 0%":"已高于目标 · 0%"):
      "还需"+(buy?"跌 ":"涨 ")+(percent<.01?"<0.01":decimal(percent))+"%";
    markers.push({side,title,message});
  }
  if(p.next)add("buy","距下档 · "+stage(p.next.index),p.next.price,ask);
  if(validPrice(p.qty))add("sell","距目标卖价",p.target,bid);
  return markers;
}

function flightStages(p,round,preview){
  const levels=Array.isArray(p.levels)?p.levels:[];
  const terminal=terminalRoundStates.includes(round?.state);
  const outgoing=round?.exiting||p.force_close||round?.state==="EXITING";
  const working=!preview&&!terminal&&!outgoing&&Array.isArray(round?.children)?
    round.children.find(c=>c.side==="BUY"&&finite(c.level)&&!terminalRoundStates.includes(c.state)):null;
  const workingIndex=working?.level??levels.find(r=>r.status==="OPEN")?.index;
  const nextIndex=workingIndex??p.next?.index;
  const active=preview||terminal?null:outgoing?"exit":finite(nextIndex)?Number(nextIndex):
    validPrice(p.qty)?"exit":levels.length?0:null;
  const gates=levels.map((r,i)=>{
    const index=Number(r.index??i), previous=levels[i-1], current=index===active;
    const upper=current?p.target:previous?.status==="PARTIAL"?null:previous?.target;
    const lower=current&&working&&validPrice(working.price)?working.price:
      current&&index===Number(p.next?.index)?p.next.price:r.buy_price;
    return {index,name:stage(index),upper,lower:r.status==="SKIPPED"?null:lower,current,
      estimate:preview||!current&&previous?.basis==="ESTIMATE",status:preview?null:r.status};
  });
  const last=levels.at(-1);
  const exitCurrent=active==="exit";
  if(exitCurrent||validPrice(last?.target)||validPrice(p.target)||validPrice(p.locked_exit_price)){
    const exitLimit=exitCurrent&&!validPrice(p.target)&&validPrice(p.locked_exit_price);
    gates.push({index:"exit",name:p.force_close?"退出":"仅等止盈",current:exitCurrent,
      upper:exitLimit?p.locked_exit_price:exitCurrent||terminal?p.target:last?.target,
      upperLabel:exitLimit?"已挂卖单限价":"止盈价",estimate:preview||!exitCurrent&&last?.basis==="ESTIMATE"});
  }
  return {gates,terminal};
}

function renderFlightProjection(p,round=null,preview=false){
  const figure=el("figure","flight-chart",el("figcaption","",el("strong","","补仓与止盈飞行图"),el("small","","USDC / 股")));
  figure.setAttribute("aria-label","补仓与止盈飞行图");
  if(!preview&&p.accounting_verified!==true){figure.append(hint("成交待核对，暂不显示执行价位。"));return figure;}
  const {gates,terminal}=flightStages(p,round,preview);
  const lowerLabel=round?.buy_dispatch==="PARALLEL_LIMITS"?"买入限价":"买入触发价";
  const bid=!preview&&!terminal&&p.eligible===true&&freshRoundQuote(p.quote_at_ms)&&validPrice(p.bid)?Number(p.bid):null;
  const prices=[...gates.flatMap(g=>[g.upper,g.lower]),bid].filter(validPrice).map(Number);
  if(!gates.length||!prices.length){figure.append(hint(preview?"等待参考盘口生成档位。":"等待合资格盘口确定档位。"));return figure;}
  const low=Math.min(...prices),high=Math.max(...prices),pace=Math.max((high-low)*.17,high*.004,.01);
  const bottom=Math.max(0,low-pace),top=high+pace, y=price=>100*(top-Number(price))/(top-bottom);
  const axis=el("div","flight-axis"), field=el("div","flight-field"), columns=el("div","flight-columns");
  const headings=el("div","flight-headings");
  columns.style.setProperty("--flight-count",gates.length);
  headings.style.setProperty("--flight-count",gates.length);
  for(let i=1;i<=4;i++){
    const pos=i*20;
    const tick=el("span","",decimal(top-pos*(top-bottom)/100));
    const line=el("div","flight-gridline");
    for(const node of [tick,line])node.style.top=pos+"%";
    axis.append(tick);field.append(line);
  }
  axis.setAttribute("aria-hidden","true");
  function addBar(host,gate,key){
    if(!validPrice(gate[key]))return;
    const up=key==="upper",value=decimal(gate[key]);
    const bar=el("div",up?"flight-upper":"flight-lower",el("span","",value));
    bar.style.setProperty("--edge",y(gate[key])+"%");
    bar.dataset.price=String(gate[key]);
    bar.title=(up?gate.upperLabel||"止盈价":lowerLabel)+" "+value+" USDC / 股"+(up&&gate.estimate?" · 预估":"");
    host.append(bar);
  }
  for(const [i,gate] of gates.entries()){
    const column=el("div","flight-column"+(gate.current?" is-current":"")+(gate.estimate?" is-estimated":""));
    column.dataset.stage=String(gate.index);
    column.dataset.hue=gate.index==="exit"?"6":String(Math.min(i,5));
    addBar(column,gate,"upper");addBar(column,gate,"lower");
    columns.append(column);
    const state=gate.current?"当前档":gate.status==="FILLED"?"已成交":gate.status==="PARTIAL"?"部分成交":
      gate.status==="SKIPPED"?"已跳过":gate.estimate?"预估":null;
    const heading=el("div",gate.current?"is-current":"",el("strong","",gate.name),state&&el("small","",state));
    headings.append(heading);
  }
  const currentIndex=gates.findIndex(g=>g.current);
  if(bid!==null&&currentIndex>=0){
    const guide=el("div","flight-guide"), bird=el("div","flight-bird");
    bird.dataset.stage=String(gates[currentIndex].index);
    bird.style.left=(currentIndex+.5)*100/gates.length+"%";
    bird.style.top=guide.style.top=y(bid)+"%";
    bird.title="当前买一 "+decimal(bid)+" USDC / 股";
    bird.setAttribute("aria-hidden","true");
    const glyph=svg("svg",{viewBox:"0 0 43 30","aria-hidden":"true",focusable:"false"});
    glyph.append(svg("path",{d:"M9 13Q0 9 3 17L10 21",fill:"#f4be64",stroke:"#234847","stroke-width":1.6}),
      svg("ellipse",{cx:22,cy:15,rx:17,ry:11.5,fill:"#fff0ce",stroke:"#234847","stroke-width":1.8,transform:"rotate(-9 22 15)"}),
      svg("ellipse",{cx:19,cy:18,rx:8,ry:5,fill:"#edba58",stroke:"#234847","stroke-width":1.3,transform:"rotate(-19 19 18)"}),
      svg("circle",{cx:31,cy:10,r:2.7,fill:"#234847"}),svg("path",{d:"M37 13h3.5q3 0 0 4l-3.5 1z",fill:"#e59a43",stroke:"#234847","stroke-width":1.2}));
    bird.append(glyph);field.append(guide,bird);
  }
  field.append(columns);
  const marker=preview?"预估档位":bid!==null?"当前买一 "+decimal(bid):terminal?"本轮已结束":"暂无合资格买一";
  figure.append(el("div","flight-key",el("span","",marker),el("span","","上柱底端止盈 · 下柱顶端"+lowerLabel)),
    el("div","flight-layout",axis,field),headings);
  if(p.force_close||validPrice(p.locked_exit_price))figure.append(hint(validPrice(p.locked_exit_price)?"已挂卖单限价 "+asPrice(p.locked_exit_price):"强制平仓执行中"));
  return figure;
}

function restoreProjectionView(previous,current){
  const curve=previous?.querySelector(".projection-curve"), nextCurve=current.querySelector(".projection-curve");
  if(curve&&nextCurve)nextCurve.open=curve.open;
  const before=previous?.querySelector(".flight-bird"),after=current.querySelector(".flight-bird");
  if(!before||!after||!after.animate||matchMedia("(prefers-reduced-motion: reduce)").matches)return;
  if(before.style.left===after.style.left&&before.style.top===after.style.top)return;
  after.animate([{left:before.style.left,top:before.style.top},{left:after.style.left,top:after.style.top}],
    {duration:420,easing:"cubic-bezier(.16,1,.32,1)"});
}

function renderProjection(p, preview=false, reference=null, receiptOnly=false, round=null){
  const rows=Array.isArray(p.levels)?p.levels:[];
  const verified=p.accounting_verified===true;
  const quoteCurrent=p.eligible===true&&freshRoundQuote(p.quote_at_ms);
  const bid=quoteCurrent?p.bid:null, ask=quoteCurrent?p.ask:null, next=verified?p.next:null;
  const parallel=round?.buy_dispatch==="PARALLEL_LIMITS", buyReference=parallel||receiptOnly?ask:bid;
  const previewPrice=preview?p.ask??p.reference_ask:null;
  const closeReference=!receiptOnly&&!validPrice(bid)&&["CLOSED","MARKET_CLOSED","WEEKEND_CLOSED"].includes(p.phase)?p.reference_close:null;
  const marked=validPrice(previewPrice)?previewPrice:validPrice(bid)?bid:closeReference;
  const figure=el("figure","chart",el("figcaption","",el("strong","",preview?"逐档价格预估":"本轮成交与价格")));
  figure.dataset.projection=preview?"preview":"running";
  if(validPrice(previewPrice))figure.append(hint("参考卖一 "+asPrice(previewPrice)+" · "+
    when(p.reference_quote_at_ms??p.quote_at_ms)+"。确认后按所选时段重新取价。"));
  const income=preview||verified&&round?.state!=="COMPLETED"?estimatedExitDetails(p.estimated_exit,p,preview):[];
  if(preview&&income.length)figure.append(detail(income));
  figure.append(renderFlightProjection(p,round,preview));
  const curve=el("details","projection-curve",el("summary","","保本与止盈曲线"),
    el("div","legend",el("span","","含费保本价"),el("span","","目标卖价")));
  const points=rows.map((item,index)=>({
    ...item,index:item.index??index,
    ...(!preview&&(!verified||receiptOnly&&item.basis!=="ACTUAL")?{break_even:null,target:null}:{})
  }));
  const extra=verified&&(validPrice(p.break_even)||validPrice(p.target));
  const plot=[...points,...(extra&&!preview?[{index:points.length,name:"余仓",basis:"ACTUAL",break_even:p.break_even,target:p.target}]:[])];
  const numeric=[...plot.flatMap(r=>[r.break_even,r.target]),marked,next?.price].filter(validPrice).map(Number);
  if(numeric.length){
    const low=Math.min(...numeric),high=Math.max(...numeric),pad=Math.max((high-low)*.12,high*.003,.01),lo=low-pad,hi=high+pad;
    const left=42,right=225,top=12,bottom=110, x=i=>plot.length<2?(left+right)/2:left+(right-left)*i/(plot.length-1);
    const y=v=>top+(hi-Number(v))*(bottom-top)/(hi-lo);
    const distance=preview||!verified?[]:distanceBand(p,bid,buyReference);
    const graph=svg("svg",{viewBox:distance.length?"0 0 326 186":"0 0 326 139",role:"img",
      "aria-label":["价格按纵轴由低到高排列，含费保本、目标卖价及下一买档",...distance.map(m=>m.title+"，"+m.message),"数据见下表"].join("。")});
    for(let i=0;i<3;i++){const v=lo+(hi-lo)*i/2,yy=y(v);
      graph.append(svg("line",{x1:left,y1:yy,x2:right+3,y2:yy,stroke:"#d6dfd6"}),svg("text",{x:left-3,y:yy+3,"text-anchor":"end"},decimal(v)));}
    if(validPrice(marked)){
      const yy=y(marked),isBid=!preview&&validPrice(bid),color=isBid?"#106e60":"#53635c",key=isBid?"bid":"reference";
      graph.append(svg("line",{x1:left,x2:right+5,y1:yy,y2:yy,stroke:color,"stroke-dasharray":"4 3","data-price-marker":key}));
      const tag=svg("g",{"data-price-label":key});tag.append(svg("rect",{x:right+7,y:yy-12,width:87,height:24,rx:4,fill:color}),
        svg("text",{x:right+11,y:yy-2,class:"price-tag"},isBid?"现价 · 买一":preview?"参考卖一":"参考收盘"),
        svg("text",{x:right+11,y:yy+9,class:"price-tag"},decimal(marked)));
      graph.append(tag);
    }
    for(const [key,color] of [["break_even","#886a0b"],["target","#087966"]]){
      let prior=null;
      for(const [i,r] of plot.entries()){
        if(!validPrice(r[key])){prior=null;continue;}
        const xx=x(i),yy=y(r[key]),estimate=r.basis!=="ACTUAL";
        if(prior)graph.append(svg("line",{x1:prior.x,x2:xx,y1:prior.y,y2:yy,stroke:color,"stroke-width":2,"stroke-dasharray":estimate||prior.estimate?"4 3":"none"}));
        graph.append(svg("circle",{cx:xx,cy:yy,r:3.5,stroke:color,fill:estimate?"#f6f8f5":color}));
        prior={x:xx,y:yy,estimate};
      }
    }
    if(next&&validPrice(next.price)&&points.some(r=>r.index===next.index)){
      const xx=x(points.findIndex(r=>r.index===next.index)), yy=y(next.price);
      graph.append(svg("path",{d:"M"+xx+" "+yy+"l-4 6h8z",fill:"#835382","data-price-marker":"next"}));
    }
    for(const [i,r] of plot.entries())graph.append(svg("text",{x:x(i),y:131,"text-anchor":"middle"},r.name||stage(r.index)));
    if(distance.length){
      graph.append(svg("line",{x1:0,y1:139,x2:325,y2:139,stroke:"#d6dfd6"}));
      for(const m of distance){
        const g=svg("g",{"data-distance":m.side,transform:"translate("+(m.side==="buy"?3:164)+",0)"});
        g.append(svg("text",{x:0,y:155,class:"distance-title"},m.title),svg("text",{x:0,y:176,class:"distance-value"},m.message));graph.append(g);
      }
    }
    curve.append(graph);
  }else if(preview&&rows.some(r=>finite(r.trigger_drop_pct))){
    const graph=svg("svg",{viewBox:"0 0 326 92",role:"img","aria-label":"各档买入触发跌幅"});
    const peak=Math.max(...rows.map(r=>Number(r.trigger_drop_pct)),1);
    for(const [i,r] of rows.entries()){
      const x=(i+.5)*326/rows.length;
      const y=19+49*Number(r.trigger_drop_pct)/peak;
      graph.append(svg("line",{x1:x,x2:x,y1:15,y2:y,stroke:"#c3d6c7","stroke-width":2}),
        svg("circle",{cx:x,cy:y,r:3.5,fill:"#087966"}),
        svg("text",{x,y:y-6,"text-anchor":"middle"},"−"+r.trigger_drop_pct+"%"),
        svg("text",{x,y:85,"text-anchor":"middle"},stage(r.index)));
    }
    curve.append(graph,hint("暂缺参考卖一。取得报价后显示每档保本价和目标卖价。"));
  }else if(preview)curve.append(hint(p.reason||"等待首个合资格盘口"));
  figure.append(curve);
  if(!preview){
    const metrics=[["当前买一",validPrice(bid)?asPrice(bid):"—"],["当前卖一",validPrice(ask)?asPrice(ask):"—"],
      ["策略盘口",validPrice(bid)||validPrice(ask)?when(p.quote_at_ms):"暂无合资格盘口"]];
    const runtimeReference=validPrice(p.reference_ask)&&freshRoundQuote(p.reference_quote_at_ms);
    const referenceAsk=runtimeReference?p.reference_ask:reference?.ask;
    const referenceTime=runtimeReference?p.reference_quote_at_ms:reference?.at;
    if(!validPrice(bid)&&!validPrice(ask)&&validPrice(referenceAsk)&&freshRoundQuote(referenceTime)){
      if(!runtimeReference&&validPrice(reference?.bid))metrics.push(["参考买一",asPrice(reference.bid)]);
      metrics.push(["参考卖一",asPrice(referenceAsk)],
        [runtimeReference||reference?.observed?"参考盘口时间":"参考报价查询时间",when(referenceTime)]);
    }
    metrics.push(["当前含费保本价",verified?asPrice(p.break_even):"待核对"],
      ["当前目标卖价",verified?asPrice(p.target):"待核对"],
      ["下一档买价",next&&validPrice(next.price)?stage(next.index)+" · "+asPrice(next.price):verified?"—":"待核对"]);
    metrics.push(...takeProfitDetails(p),...income);
    if(!p.take_profit_order&&verified&&validPrice(p.locked_exit_price))metrics.push(["已挂卖单限价",asPrice(p.locked_exit_price)]);
    if(validPrice(bid)){
      if(validPrice(p.break_even))metrics.push(["保本价距现价",distanceTo(p.break_even,bid)]);
    }
    figure.append(detail(metrics));
    if(next&&validPrice(buyReference))figure.append(hint(parallel?
      "下沿是各档买入限价。成交以委托回执为准。":receiptOnly?
      "下档触发看卖一，止盈看买一。":"图内距离以当前买一计算。买入以合资格卖一触档为准。"));
  }
  if(rows.length){
    const tbl=el("table","");tbl.setAttribute("aria-label","逐档含费保本价和目标卖价");
    const head=el("thead","",el("tr","",...["买入档位","保本价","目标卖价"].map(title=>el("th","",title))));
    const body=el("tbody","");
    for(const r of points){
      const title=el("td","",stage(r.index),el("small","",asPrice(r.buy_price)),el("small","","买 "+decimal(r.budget)+" USDC"));
      if(!preview){
        const status=!verified&&r.status==="OPEN"?"委托待核对":label(r.status);
        title.append(el("small","",status+(r.basis==="ACTUAL"&&Number(r.filled_qty)>0?" · 已核实 "+shares(r.filled_qty)+" 股":"")));
      }
      const tr=el("tr","",title,el("td","",decimal(r.break_even)),el("td","",decimal(r.target)));
      tr.dataset.levelState=r.status||"";tr.dataset.basis=r.basis||"";body.append(tr);
    }
    tbl.append(head,body);figure.append(tbl);
    if(preview||!receiptOnly)figure.append(hint("每股价格以 USDC 计。空心点为预估，实心点按已核实成交计算。"));
  }
  return figure;
}
function strategyEditor(){
  const assets=(port.catalog||[]).filter(c=>c.buyable===true), form=strategy;
  if(!assets.some(a=>a.symbol===form.symbol))form.symbol=assets[0]?.symbol||"";
  const a=assets.find(item=>item.symbol===form.symbol);
  if(a?.overnight_supported===false)form.session="RTH";
  const sheet=el("section","panel");
  const select=el("select","stock-select");select.id="strategySymbol";select.setAttribute("aria-label","策略股票");
  for(const item of assets){const opt=el("option","",item.symbol+(item.name?" · "+item.name:""));opt.value=item.symbol;select.append(opt);}
  select.value=form.symbol;select.onchange=()=>{form.symbol=select.value;paint();};
  sheet.append(el("h3","","新建单轮策略"),select);
  const update=(name,value)=>{form[name]=value;if(name==="take_mode")form.take_value=value==="NET"?10:3;paint();};
  const field=(key,title,values,fmt=String)=>choice(title,choices(values,fmt),form[key],value=>update(key,value));
  sheet.append(choice("执行时段",[{value:"RTH",name:"盘中"},{value:"24H",name:"24 小时",disabled:a?.overnight_supported===false}],form.session,v=>update("session",v)),
    field("buy_dispatch","买入方式",Object.keys(roundDispatch),v=>roundDispatch[v]),
    field("first_drop","首买跌幅",[1,2,3,5],v=>v+"%"),field("first_amount","首买金额 · USDC",[50,100,200,300]),
    field("adds","最多补仓次数",[0,1,2,3],v=>v+" 次"));
  if(form.adds)sheet.append(field("spacing","每档再跌几个百分点",[1,2,3,5]),field("add_amount","每次补仓 · USDC",[50,100,200,300]));
  sheet.append(field("take_mode","何时卖出",["NET","PERCENT"],v=>v==="NET"?"按净赚金额":"按均价涨幅"),
    field("take_value",form.take_mode==="NET"?"整轮净赚 · USDC":"含费均价上涨",form.take_mode==="NET"?[5,10,20,50]:[1,2,3,5],v=>form.take_mode==="NET"?String(v):v+"%"));
  const parallel=form.buy_dispatch==="PARALLEL_LIMITS";
  const preview=el("section","panel",
    el("h3","",parallel?"整组含费预留上限":"本轮最多投入"),
    el("p","hero-value",decimal(roundBuyBudget(form)),el("small","","USDC")),
    hint(parallel?"确认后锁定首个合资格卖一。资金与交易规则核对通过后，合资格买入限价单按整组排队。":
      "每档触发时才使用该档预算。"),
    hint("买入结束且对账通过后，在首个合资格时段按目标限价挂出本轮剩余股数。"));
  const projected=el("div","");preview.append(projected);
  if(a){const params={...form};
    void api("round-preview?"+new URLSearchParams(params)).then(v=>{
      if(projected.isConnected)projected.replaceChildren(v.projection?renderProjection(v.projection,true,null,false,params):hint(v.reason||"暂缺推演报价"));
    }).catch(err=>{if(projected.isConnected)projected.replaceChildren(hint(err.message));});
  }
  preview.append(btn("预检策略",()=>prepare({action:"session_round",...form},()=>{closeSheet();}),"primary wide",!a));
  return el("div","strategy-grid",sheet,preview);
}
function roundCard(r){
  const p=r.projection||{}, card=el("article","receipt");
  card.dataset.round=r.id;
  card.append(row(el("strong","identity",r.symbol||"—"),el("span","badge",label(r.state))),hint(label(r.session)+" · "+text(r.id)));
  if(r.projection)card.append(renderProjection(p,false,null,false,r));
  else card.append(hint("档位数据待核实"));
  const verified=p.accounting_verified===true;
  card.append(detail([...roundDispatchDetails(r),["止盈挂单时机",takeProfitTiming[r.take_profit_timing??"ON_TOUCH"]],
    ["本轮基准",asPrice(p.anchor??r.anchor)],["锁定时间",when(r.anchor_at_ms)],
    ["本轮持有",verified&&finite(p.qty)?shares(p.qty)+" 股":"待核对"],...roundCostDetails(p),
    ["实际买入费用",verified&&finite(p.buy_fees)?decimal(p.buy_fees)+" USDC":"待核对"],
    ["实际卖出费用",verified&&finite(p.sell_fees)?decimal(p.sell_fees)+" USDC":"待核对"],
    ["下一档预算",finite(p.next?.budget)?decimal(p.next.budget)+" USDC":"—"],
    ...(r.state==="COMPLETED"?[["本轮净收益",decimal(r.net_profit)+" USDC"]]:[])]));
  if(r.reason||p.reason)card.append(hint(r.reason||p.reason));
  const controls=el("div","actions",btn("查看关联委托",()=>openRoundOrders(r.id)));
  if(r.state==="PAUSED"&&!r.stop_buys)controls.append(btn("继续等待",()=>prepare({action:"round_resume",target:r.id})));
  if(!["COMPLETED","RECONCILING"].includes(r.state)&&!r.stop_buys)controls.append(btn("停止新增买入",()=>prepare({action:"round_stop",target:r.id})));
  if(health.runtime_mode==="LIVE"&&r.state!=="COMPLETED"&&!r.force_close)
    controls.append(btn("强制平仓",()=>prepare({action:"round_close",target:r.id}),"sell"));
  controls.append(...takeProfitControls(r));
  card.append(controls);return card;
}
const terminalRoundStates=["COMPLETED","FILLED","CANCELED","CANCELLED","REJECTED","EXPIRED"];
function showRoundExecution(panel,r,reference=null){
  panel.dataset.roundTerminal=String(terminalRoundStates.includes(r.state));
  const p=r.projection, verified=p?.accounting_verified===true;
  const content=[row(el("strong","identity",text(r.symbol)),el("span","badge",label(r.state)))];
  if(r.reason||p?.reason)content.push(hint(r.reason||p.reason));
  if(p){
    const levels=Array.isArray(p.levels)?p.levels:[];
    const completedAdds=levels.filter(level=>Number(level.index)>0&&level.status==="FILLED").length;
    content.push(detail([["交易时段",label(r.session)],...roundDispatchDetails(r),
      ["止盈挂单时机",takeProfitTiming[r.take_profit_timing??"ON_TOUCH"]],
      ["已完成补仓",verified&&levels.length&&finite(r.adds)?completedAdds+" / "+r.adds+" 次":"待核对"],
      ...roundCostDetails(p),["本轮剩余持仓",verified&&finite(p.qty)?shares(p.qty)+" 股":"待核对"],
      ["锁定基准",asPrice(p.anchor??r.anchor)],["下一档预算",verified&&p.next&&finite(p.next.budget)?decimal(p.next.budget)+" USDC":"—"],
      ...(r.state==="COMPLETED"&&finite(r.net_profit)?[["本轮净收益",decimal(r.net_profit)+" USDC"]]:[])]),renderProjection(p,false,reference,true,r));
  }else content.push(hint("执行数据待核实。"));
  const controls=takeProfitControls(r);
  if(controls.length)content.push(el("div","actions",...controls));
  const body=$("sheetBody"),offset=body.scrollTop;
  const prior=panel.querySelector(".chart");
  panel.replaceChildren(...content);
  restoreProjectionView(prior,panel);
  body.scrollTop=offset;
}
function openRoundReceipt(v){
  const id=v.payload?.id||v.id, r=v.result||{};
  const panel=el("section","stack");
  panel.dataset.receiptRound=id;
  const result=r.id===id?r:{symbol:v.payload?.symbol,state:v.state,reason:r.reason};
  const reference=el("details","",el("summary","","查看回执编号"),
    detail([["交易模式",label(v.mode)],["意向编号",v.id]]));
  openSheet("单轮策略 · 执行进度",el("div","stack",panel,reference),[btn("查询订单状态",()=>queryIntent(v.id))]);
  showRoundExecution(panel,result);
  if(!result.projection?.eligible||!freshRoundQuote(result.projection.quote_at_ms))void refreshRoundReceipt();
}
let syncingRoundReceipt=false;
async function refreshRoundReceipt(){
  const panel=$("sheetBody").querySelector("[data-receipt-round]"), v=viewReceipt;
  if(!sheet.open||!panel||!session||document.hidden||confirmBusy||syncingRoundReceipt||v?.action!=="session_round"||
    v.mode!==health.runtime_mode||terminalRoundStates.includes(v.state)||panel.dataset.roundTerminal==="true"||
    panel.dataset.roundPollStopped==="true")return;
  const id=panel.dataset.receiptRound,version=sheetVersion;
  const current=()=>sheet.open&&!document.hidden&&version===sheetVersion&&v===viewReceipt&&panel.isConnected;
  syncingRoundReceipt=true;
  try{
    const result=await api("rounds/"+encodeURIComponent(id));
    if(!current())return;
    if(result.id!==id||v.payload?.symbol&&result.symbol!==v.payload.symbol)throw Error("策略编号待核实");
    showRoundExecution(panel,result);
    const p=result.projection;
    if(terminalRoundStates.includes(result.state)||!p||(p.eligible&&freshRoundQuote(p.quote_at_ms))||
      (validPrice(p.reference_ask)&&freshRoundQuote(p.reference_quote_at_ms)))return;
    const snapshot=await api("quote?symbol="+encodeURIComponent(result.symbol)).catch(()=>null);
    if(!current())return;
    const q=snapshot?.quote, observed=q?.eventTime??q?.E, at=observed??q?.requestStartedAt;
    if((q?.symbol??q?.s)===result.symbol&&validPrice(q.bidPrice)&&validPrice(q.askPrice)&&
      Number(q.askPrice)>=Number(q.bidPrice)&&freshRoundQuote(at)){
      showRoundExecution(panel,result,{bid:q.bidPrice,ask:q.askPrice,at,observed:observed!=null});
    }
  }catch(err){
    if(current()){
      if([401,403].includes(err.status))panel.dataset.roundPollStopped="true";
      panel.replaceChildren(el("p","error","执行数据暂不可用 · "+err.message));
    }
  }finally{syncingRoundReceipt=false;}
}
function renderStrategy(){
  const root=el("div","stack");
  if(!roundData.length){root.append(strategyEditor(),el("p","empty","暂无已确认策略"));return root;}
  root.append(row(el("h3","section-title","我的策略"),btn(editingStrategy?"查看运行策略":"新建单轮策略",()=>{editingStrategy=!editingStrategy;paint();})));
  if(editingStrategy)root.append(strategyEditor());
  for(const round of roundData){
    const b=btn(text(round.symbol)+" · "+label(round.state),async()=>{selectedRound=round.id;await refreshPage(false);});
    b.setAttribute("aria-pressed",String(round.id===selectedRound));
    if(round.id===selectedRound && round.detail)root.append(roundCard(round.detail));
    else root.append(b);
  }
  return root;
}

const orderKinds={all:"全部",pending:"待处理",filled:"成交"};
const orderStates={
  WAITING_QUOTE:"等待可交易盘口",LOCKED:"已锁价 · 待提交",WAITING_BAND:"等待价带",
  WAITING_SESSION:"等待交易时段",WAITING_PREFLIGHT:"等待执行条件",ACTIVATING:"激活中",
  CANCEL_PENDING:"撤单核对中",NEW:"已挂单",PENDING:"待核对",FAILED:"失败",ACTIVE:"执行中",RUNNING:"执行中",
};
const orderReasons={
  "Waiting for the confirmed trading session":"等待已确认的交易时段",
  "Waiting for a verified Binance overnight transition":"等待币安确认夜盘已开启",
  waiting_for_market_open:"等待盘中开市",waiting_for_extended:"等待可交易时段",
  quote_stale:"当前盘口已过期",
};
const orderCache=new Map(), orderDetailCache=new Map();
let orderCacheSession=null,roundError="";

function orderContext(){
  if(orderCacheSession!==session){
    orderCache.clear();orderDetailCache.clear();orderCacheSession=session;
  }
  return {session,mode:health.runtime_mode,view:orderKind,round:orderSelection};
}
function orderCacheKey({mode,view,round}){return JSON.stringify([mode,view,round]);}
function orderRequestCurrent(context,version){
  return tab==="orders"&&version===pageVersion&&context.session===session&&
    context.mode===health.runtime_mode&&context.view===orderKind&&context.round===orderSelection;
}
function orderEntrySort(a,b){
  return b.at-a.at||(a.key<b.key?1:a.key>b.key?-1:0);
}
async function readOrderPage(context,cursor){
  const params=new URLSearchParams({view:context.view});
  if(context.round)params.set("round_id",context.round);
  if(cursor)params.set("cursor",cursor);
  const result=await api("order-feed?"+params);
  if(result.runtime_mode!==context.mode||!Array.isArray(result.items)||!Array.isArray(result.drafts))
    throw Error("订单回执格式或交易模式待核对");
  const entries=new Map();
  for(const draft of result.drafts){
    if(draft?.mode!==context.mode||!draft.id)continue;
    const key=draft.order_feed_key??"intent:"+draft.id;
    entries.set(key,{key,at:Number(draft.order_feed_at_ms??Number(draft.created)*1000)||0,draft});
  }
  for(const record of result.items){
    if(!record?.key)continue;
    entries.set(record.key,{key:record.key,at:Number(record.sort_at_ms)||0,record});
  }
  return {entries:[...entries.values()].sort(orderEntrySort),cursor:result.next_cursor||null,
    warnings:Array.isArray(result.warnings)?result.warnings:[],error:""};
}
function setOrderPageError(context,error){
  const key=orderCacheKey(context);
  if([401,403].includes(error.status)){orderCache.clear();orderDetailCache.clear();}
  const previous=orderCache.get(key);
  orderCache.set(key,{...previous,error:error.message});
}
async function refreshOrders(version){
  const context=orderContext(),key=orderCacheKey(context);
  try{
    const page=await readOrderPage(context);
    if(!orderRequestCurrent(context,version))return;
    if(page.warnings.length){
      const keys=new Set(page.entries.map(entry=>entry.key));
      const prior=orderCache.get(key)?.entries??[];
      page.entries.push(...prior.filter(entry=>entry.record?.source==="external"&&!keys.has(entry.key))
        .map(entry=>({...entry,stale:true})));
      page.entries.sort(orderEntrySort);
    }
    orderCache.set(key,page);
  }catch(err){
    if(orderRequestCurrent(context,version))setOrderPageError(context,err);
  }
}
async function loadMoreOrders(){
  const context=orderContext(),version=pageVersion,key=orderCacheKey(context),previous=orderCache.get(key);
  if(!previous?.cursor||previous.error)return;
  try{
    const page=await readOrderPage(context,previous.cursor);
    if(!orderRequestCurrent(context,version))return;
    const oldKeys=new Set(previous.entries.map(entry=>entry.key));
    const firstAdditional=page.entries.find(entry=>!oldKeys.has(entry.key))?.key;
    const entries=new Map([...previous.entries,...page.entries].map(entry=>[entry.key,entry]));
    orderCache.set(key,{...page,entries:[...entries.values()].sort(orderEntrySort),
      warnings:[...new Set([...previous.warnings,...page.warnings])]});
    paint();
    const firstCard=[...$("screen").querySelectorAll("[data-order-key]")].find(card=>card.dataset.orderKey===firstAdditional);
    (firstCard?.querySelector("button")||$("screen").querySelector("[data-order-more]")||
      $("screen").querySelector(".order-filters [aria-pressed='true']"))?.focus();
  }catch(err){
    if(!orderRequestCurrent(context,version))return;
    setOrderPageError(context,err);
    paint();
    $("screen").querySelector("[data-order-retry]")?.focus();
  }
}
function orderTitle(r){
  if(r.kind==="round")return text(r.symbol)+" · 单轮策略";
  const description=r.side?label(r.side):r.kind==="schedule"?"排队委托":"委托";
  return r.symbol?r.symbol+" · "+description:description;
}
function orderState(r){
  if(["CANCELED","CANCELLED"].includes(r.state)&&r.filled)return "已撤销 · 部分成交";
  return orderStates[r.state]??(r.state?label(r.state):"状态待核对");
}
const orderAmount=(v)=>finite(v)?decimal(v)+" USDC":null;
const orderQuantity=(v)=>finite(v)?shares(v)+" 股":null;
function orderUnitPrice(v){
  return finite(v)?Number(v).toLocaleString("en-US",{minimumFractionDigits:2,maximumFractionDigits:8})+" USDC / 股":null;
}
function orderCountLabel(r){
  return [finite(r.order_count)?r.order_count+" 笔委托":null,
    finite(r.execution_count)?r.execution_count+" 笔成交":null].filter(Boolean).join(" · ");
}
function orderWarning(message){
  const warning=el("p","error order-warning",message);
  warning.setAttribute("role","status");return warning;
}
function orderMetrics(pairs){
  const valid=pairs.filter(([,v])=>v!=null&&v!=="—");
  return valid.length?el("dl","intent-metrics order-metrics",...valid.map(([k,v])=>
    el("div","",el("dt","",k),el("dd","",v)))):null;
}
function orderHeading(record){
  const r=record, complete=r.state==="COMPLETED", round=r.kind==="round";
  const name=el("div","order-name",el("strong","identity",orderTitle(r)),
    r.source==="external"?el("small","order-source","币安账户委托"):null);
  return [
    el("div","intent-title",name,el("span","badge intent-state",orderState(r))),
    round?orderMetrics([
      ["累计买入",orderQuantity(r.bought)],["累计卖出",orderQuantity(r.sold)],
      [complete?"完成时间":"剩余持仓",complete?when(r.completed_at_ms??r.sort_at_ms):orderQuantity(r.remaining)],
      ["实际净收益",complete?orderAmount(r.net_profit):null],
    ]):orderMetrics([
      ["委托股数",orderQuantity(r.quantity)],["累计已成",orderQuantity(r.filled_qty)],
      [r.pending?"剩余股数":"未成交股数",orderQuantity(r.remaining_qty)],["每股价格",orderUnitPrice(r.price)],
    ]),
    !round&&finite(r.sort_at_ms)?el("p","meta",when(r.sort_at_ms)):null,
    r.pending&&r.reason?el("p","intent-note",orderReasons[r.reason]??r.reason):null,
  ];
}
function orderControls(record,stale=false){
  if(stale||statusError||liveBlock()||health.runtime_mode!=="LIVE"||record.pending!==true)return [];
  const allowed=new Set(["session_cancel","cancel_schedule","pause","close","round_stop","round_resume","round_close",
    "session_round_early_take_profit","session_round_cancel_take_profit"]);
  return (Array.isArray(record.controls)?record.controls:[])
    .filter(control=>allowed.has(control.action)&&typeof control.target==="string"&&control.target)
    .map(({action,target})=>btn(label(action),()=>prepare({action,target}),["close","round_close"].includes(action)?"sell":""));
}
function orderFeedCard(record,stale){
  const open=btn(record.kind==="round"?(orderCountLabel(record)||"查看关联委托"):"查看委托详情",
    ()=>openOrderFeedDetail(record));
  const actions=el("div","actions order-actions",open,...orderControls(record,stale));
  const card=el("article","receipt order-card",...orderHeading(record),
    stale?el("p","meta","状态待核对 · 上次核实记录"):null,actions);
  card.dataset.orderKey=record.key;return card;
}
function draftOrderCard(v,stale){
  const p=v.payload||{}, pre=v.preview||{}, pending=v.state==="READY"&&!stale;
  const symbol=p.symbol??pre.symbol??pre.target_terms?.symbol;
  const title=[symbol,label(p.side||v.action)].filter(Boolean).join(" · ");
  const state=pending?"待确认":terminalRoundStates.includes(v.state)?intentState(v.action,v.state):"状态待核对";
  const card=el("article","receipt order-card",
    el("div","intent-title",el("strong","identity",title),el("span","badge",state)),
    el("p","meta",when(v.created)),el("div","actions order-actions",
      btn(pending?"查看预检":"按原编号查询",()=>queryIntent(v.id,v.state==="UNKNOWN"))));
  card.dataset.orderKey=v.order_feed_key??"intent:"+v.id;
  return card;
}
function orderIdentifiers(r){
  const pairs=[
    ["策略编号",r.round_id],["币安委托号",r.exchange_order_id],["客户端委托号",r.client_order_id],
    ["执行编号",r.executor_id],["委托编号",r.session_order_id],["排队编号",r.schedule_id],
  ].filter(([,value])=>value);
  return pairs.length?el("details","order-identifiers",el("summary","","查看原编号"),detail(pairs)):null;
}
function orderExecutions(r){
  const trades=Array.isArray(r.executions)?r.executions:[];
  if(!trades.length)return r.filled?hint("逐笔成交待核对"):null;
  const listing=el("ul","order-executions");
  for(const fill of trades)listing.append(el("li","",
    row(el("strong","",[label(fill.side??r.side),orderQuantity(fill.quantity)].filter(Boolean).join(" · ")),
      orderUnitPrice(fill.price)),el("small","",when(fill.at_ms)),
    fill.id?detail([["成交编号",fill.id]]):null));
  return el("section","stack",el("h3","",trades.length+" 笔成交"),listing);
}
function orderDetailBody(record,summary,error=""){
  const view=record??summary, children=Array.isArray(record?.orders)?record.orders:[];
  const detailWarnings=Array.isArray(record?.warnings)?record.warnings:[];
  const renderFees=(r)=>finite(r.fee)||r.filled?detail([["累计手续费",orderAmount(r.fee)??"待核对"]]):null;
  const display=el("div","stack",...orderHeading(view),
    ...detailWarnings.map(message=>orderWarning(String(message))),
    error?orderWarning("状态待核对 · "+error):null);
  if(view.kind==="round"){
    const count=orderCountLabel(view);
    if(count)display.append(el("h3","",count));
    const remaining=orderQuantity(view.remaining);
    if(view.state==="COMPLETED"&&remaining!=null)display.append(detail([["本轮剩余持仓",remaining]]));
    const ids=orderIdentifiers(view);
    if(ids)display.append(ids);
    for(const child of children)display.append(el("article","receipt order-child",...orderHeading(child),renderFees(child),
      orderIdentifiers(child),orderExecutions(child)));
    if(record&&!children.length&&!error&&!detailWarnings.length)display.append(el("p","empty","暂无关联委托"));
  }else{
    const order=children[0]??view;
    const fields=[renderFees(order),orderIdentifiers(order),orderExecutions(order)].filter(Boolean);
    display.append(...fields);
  }
  return display;
}
async function openOrderFeedDetail(summary){
  const context=orderContext(),key=JSON.stringify([context.mode,summary.key]),version=++sheetVersion;
  viewReceipt=null;returnDraft=null;
  const title=orderTitle(summary),prior=orderDetailCache.get(key);
  openSheet(title,prior?orderDetailBody(prior,summary):hint("正在读取委托和成交…"));
  const current=()=>version===sheetVersion&&sheet.open&&context.session===session&&context.mode===health.runtime_mode;
  try{
    const result=await api("order-feed/"+encodeURIComponent(summary.key));
    if(!current())return;
    if(result.runtime_mode!==context.mode||result.key!==summary.key||!Array.isArray(result.orders))
      throw Error("原订单编号或交易模式待核对");
    orderDetailCache.set(key,result);
    openSheet(title,orderDetailBody(result,summary),orderControls(result));
  }catch(err){
    if(!current())return;
    const unauthorized=[401,403].includes(err.status);
    if(unauthorized){setOrderPageError(context,err);paint();}
    openSheet(title,unauthorized?orderWarning("订单读取权限待核对"):orderDetailBody(prior,summary,err.message),
      [btn("重新查询",()=>openOrderFeedDetail(summary))]);
  }
}
async function openRoundOrders(roundId){
  orderSelection=roundId;orderKind="all";
  await navigate("orders");
  const context=orderContext();
  if(tab!=="orders"||context.round!==roundId)return;
  const page=orderCache.get(orderCacheKey(context));
  const record=page?.entries?.find(({record})=>record?.kind==="round"&&record.round_id===roundId)?.record;
  if(record)await openOrderFeedDetail(record);
}
function renderOrders(){
  const context=orderContext(),page=orderCache.get(orderCacheKey(context));
  const filter=el("div","choices order-filters");
  filter.setAttribute("role","group");filter.setAttribute("aria-label","订单分类");
  for(const [value,name] of Object.entries(orderKinds)){
    const button=btn(name,async()=>{
      orderKind=value;orderSelection=null;await refreshPage(false);
    });
    button.setAttribute("aria-pressed",String(value===orderKind));filter.append(button);
  }
  const root=el("div","stack",filter);
  if(orderSelection)root.append(row(hint("当前策略的关联委托"),
    btn("显示全部",async()=>{orderSelection=null;await refreshPage(false);})));
  if(page?.error)root.append(orderWarning("状态待核对 · "+page.error));
  for(const warning of page?.warnings??[])root.append(orderWarning("状态待核对 · "+warning));
  for(const entry of page?.entries??[])root.append(entry.draft
    ?draftOrderCard(entry.draft,Boolean(page.error)):orderFeedCard(entry.record,Boolean(page.error)||entry.stale));
  if(!page?.entries?.length&&!page?.error&&!page?.warnings?.length)
    root.append(el("p","empty",orderKind==="all"?"暂无订单":"暂无"+orderKinds[orderKind]+"记录"));
  if(page?.error){
    const retry=btn("重新查询",()=>refreshPage(false),"wide");
    retry.dataset.orderRetry="";root.append(retry);
  }else if(page?.cursor){
    const more=btn("加载更多",loadMoreOrders,"wide");
    more.dataset.orderMore="";root.append(more);
  }
  return root;
}
function paint(){
  if(!port)return;
  const views={holdings:renderHoldings,trade:renderCatalog,strategy:renderStrategy,orders:renderOrders};
  const v=views[tab]();
  if(tab==="strategy"&&roundError)v.append(el("p","error",roundError));
  $("screen").replaceChildren(v);
}
function navState(){
  $("title").textContent=pages[tab];
  for(const b of document.querySelectorAll(".nav [data-tab]"))b.setAttribute("aria-current",b.dataset.tab===tab?"page":"false");
}
async function refreshPage(showLoading=true){
  const version=++pageVersion, currentTab=tab;
  loadingPage=true;
  if(showLoading&&!(currentTab==="orders"&&orderCache.has(orderCacheKey(orderContext()))))
    $("screen").replaceChildren(hint("正在读取…"));
  try{
    const [h,p]=await Promise.all([api("status"),api("portfolio?window="+equityWindow).catch(err=>{
      if(currentTab!=="orders"&&currentTab!=="strategy")throw err;
      return {status:"unavailable",catalog:[],positions:null,error:err.message};
    })]);
    if(version!==pageVersion)return;
    health=h;port=p;statusError="";healthRow(true);
    if(p.error&&!riskNotice)$("notice").textContent="持仓数据待核实 · "+p.error;
    if(currentTab==="strategy"){
      roundError="";
      try{
        const rounds=collection(await api("rounds?state=all"));
        if(version!==pageVersion)return;
        const id=rounds.some(r=>r.id===selectedRound)?selectedRound:rounds.find(r=>!terminalRoundStates.includes(r.state))?.id??rounds[0]?.id;
        if(id){const detail=await api("rounds/"+encodeURIComponent(id));if(version!==pageVersion)return;
          const match=rounds.find(r=>r.id===id);if(match)match.detail=detail;}
        selectedRound=id;roundData=rounds;
      }catch(err){if(version!==pageVersion)return;roundData=[];roundError="策略数据不可用 · "+err.message;}
    }
    if(currentTab==="orders")await refreshOrders(version);
    if(version===pageVersion)paint();
  }catch(err){
    if(version!==pageVersion)return;
    if(currentTab==="orders"&&port&&health.runtime_mode){
      setOrderPageError(orderContext(),err);statusError="实盘交易状态待核实";
      healthRow(true);paint();return;
    }
    port=null;health={};statusError="实盘交易状态待核实";healthRow(true);
    $("screen").replaceChildren(el("p","error","数据不可用 · "+err.message));
  }finally{if(version===pageVersion)loadingPage=false;}
}
async function refreshStatus(){
  if(document.hidden||!session||syncingStatus||loadingPage)return;
  const version=pageVersion, token=session;
  syncingStatus=true;
  try{
    const updated=await api("status");
    if(version!==pageVersion||token!==session)return;
    const modeChanged=health.runtime_mode&&updated.runtime_mode!==health.runtime_mode;
    health=updated;statusError="";healthRow();
    if(modeChanged&&tab==="orders"){
      if(sheet.open)closeSheet();
      await refreshPage();
    }
  }catch(err){
    if(version!==pageVersion||token!==session)return;
    const expired=[401,403].includes(err.status);
    if(expired){session="";sessionStorage.removeItem("stockSession");}
    statusError=expired?err.message:"交易状态暂无法核实";
    healthRow();
    if(expired&&tab==="orders"){
      orderCache.clear();orderDetailCache.clear();
      if(sheet.open)closeSheet();
      $("screen").replaceChildren(orderWarning(statusError));
    }
  }finally{syncingStatus=false;}
}
async function navigate(next){
  if(!Object.hasOwn(pages,next))return;
  if(!sheet.open)sheetVersion++;
  tab=next;history.replaceState(null,"","#"+tab);navState();window.scrollTo(0,0);await refreshPage();
}
document.querySelectorAll(".nav [data-tab]").forEach(b=>{b.onclick=()=>{
  if(b.dataset.tab==="orders")orderSelection=null;
  return navigate(b.dataset.tab);
};});
$("refresh").onclick=()=>refreshPage();
window.addEventListener("hashchange",()=>{if(Object.hasOwn(pages,location.hash.slice(1)))void navigate(location.hash.slice(1));});
async function start(){
  navState();
  const url=new URL(location.href), launches=url.searchParams.getAll("launch"), entries=url.searchParams.getAll("entry");
  const exchanging=launches.length>0 || entries.length>0;
  if(exchanging){
    session="";sessionStorage.removeItem("stockSession");
    $("mode").textContent="验证身份";
  }
  const tg=window.Telegram?.WebApp;tg?.ready();tg?.expand();
  if(exchanging){
    if(!tg?.initData)throw Error("请从管理 Bot 私聊重新打开交易台。");
    let credentials;
    if(entries.length===1 && entries[0]==="menu" && !launches.length)credentials={entry:"menu"};
    else if(launches.length===1 && launches[0] && !entries.length)credentials={launch:launches[0]};
    else throw Error("入口无效，请从管理 Bot 私聊重新打开交易台。");
    const auth=await api("login",{...credentials,initData:tg.initData});
    if(typeof auth.session!=="string" || !auth.session)throw Error("登录未完成，请从管理员私聊重新打开。");
    session=auth.session;sessionStorage.setItem("stockSession",session);
    url.searchParams.delete("launch");url.searchParams.delete("entry");history.replaceState(null,"",url);
  }
  if(!session){$("mode").textContent="未登录";throw Error("请从管理 Bot 私聊打开「美股交易台」。");}
  await refreshPage();
}
start().catch(err=>{$("mode").textContent="未登录";showError(err);});
let syncingRound=false;
async function refreshRound(){
  if(sheet.open){await refreshRoundReceipt();return;}
  if(tab!=="strategy"||!session||!selectedRound||syncingRound||document.hidden)return;
  const id=selectedRound,version=pageVersion;
  const node=document.querySelector("article[data-round]");
  if(!node||node.dataset.round!==id)return;
  syncingRound=true;
  try{
    const updated=await api("rounds/"+encodeURIComponent(id));
    if(version!==pageVersion||id!==selectedRound||!node.isConnected)return;
    const found=roundData.find(r=>r.id===id);
    if(found){found.state=updated.state;found.detail=updated;}
    const current=roundCard(updated);
    node.replaceWith(current);
    restoreProjectionView(node,current);
  }catch(err){
    if(version===pageVersion&&id===selectedRound&&node.isConnected){
      const notice=el("article","receipt",el("strong","","策略数据待核实"),el("p","error",err.message));
      notice.dataset.round=id;node.replaceWith(notice);
    }
  }finally{syncingRound=false;}
}
setInterval(refreshRound,5000);
setInterval(refreshStatus,10000);
document.addEventListener("visibilitychange",()=>{if(!document.hidden){void refreshRound();void refreshStatus();}});

