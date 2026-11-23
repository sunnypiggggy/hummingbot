"use strict";
const $ = (id) => document.getElementById(id);
const pages = {holdings:"持仓", trade:"交易", strategy:"策略交易", orders:"订单"};
const labels = {
  LIVE:"LIVE 实盘", SHADOW:"SHADOW 只读", PAPER:"PAPER 模拟", BUY:"买入", SELL:"卖出",
  MARKET:"市价", LIMIT:"限价", RTH:"盘中", "24H":"24 小时", CLOSED:"休市", MARKET_CLOSED:"休市", MARKET_OPEN:"盘中",
  PRE_MARKET:"盘前", POST_MARKET:"盘后", OVERNIGHT:"夜盘", READY:"待确认", PREVIEW_ONLY:"只读预检",
  WAITING_ANCHOR:"等候首个合资格盘口", WAITING:"等待触发", BUYING:"买入中", EXITING:"止盈卖出中",
  RECONCILING:"待核对", UNKNOWN:"待核对", PAUSED:"已暂停", COMPLETED:"本轮已完成", QUEUED:"已排队",
  ACCEPTED:"已受理", SUBMITTED:"已提交", WORKING:"已挂单", OPEN:"已挂单", PARTIAL:"部分成交",
  PARTIALLY_FILLED:"部分成交", FILLED:"已成交", CANCELED:"已撤销", CANCELLED:"已撤销",
  EXPIRED:"已到期", REJECTED:"已拒绝", SKIPPED:"已跳过", PREPARED:"准备提交", SUBMITTING:"提交中",
  order:"普通委托", session_order:"限价委托", session_round:"单轮策略", round_stop:"停止本轮新增买入",
  round_resume:"继续等待", round_close:"强制平仓", session_cancel:"撤销剩余委托", cancel_schedule:"撤销排队计划", pause:"撤销委托",
  reduce:"减仓", close:"平仓", position:"买入并设置退出", adopt:"库存转入"
};
const text = (v) => v == null || v === "" ? "—" : String(v);
const label = (v) => labels[v] || text(v);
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
let pageVersion=0, sheetVersion=0, selectedRound=null, orderKind="intents", orderSelection=null, tradeFilter="全部", equityWindow="24h", editingStrategy=false;
let viewReceipt=null, returnDraft=null, confirmBusy=false;
const strategy={symbol:"",session:"RTH",first_drop:2,first_amount:100,spacing:3,adds:2,add_amount:50,take_mode:"NET",take_value:10};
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
  if(!response.ok)throw Error(data.error||"暂时无法读取数据（"+response.status+"）");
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
function stockId(a){return el("div","",el("strong","identity",walletCode(a)),el("p","muted",a.name||""));}
function marketPhase(v){return v==="PUBLIC_DATA_ONLY"?"时段未知":label(v);}
function healthRow(){
  const m=health.runtime_mode;
  $("mode").className="badge"+(m==="LIVE"?" live":"");
  $("mode").textContent=m?label(m):"权限未知";
  $("market").textContent="市场 "+marketPhase(port?.market_phase||health.market_phase);
  $("notice").textContent=health.paused?"交易已暂停":m==="SHADOW"?"当前为只读预检":m==="LIVE"&&(!health.live_authorized||!health.economic_requests_enabled||!health.telegram_live_enabled)?"实盘提交权限关闭":m==="LIVE"&&health.new_risk_enabled===false?"新增买入受限，已有仓位以实际可卖股数为准":"";
}
function canSend(v){return v.can_confirm===true && v.state==="READY" && v.mode===health.runtime_mode && (v.mode==="LIVE"?health.telegram_live_enabled&&health.economic_requests_enabled&&health.live_authorized:v.mode==="PAPER"&&health.telegram_paper_enabled);}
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
  let frame,timer;
  function clear(){
    window.clearTimeout(timer);
    if(frame?.contentWindow)tradingViewFrames.delete(frame.contentWindow);
    frame?.remove();
    frame=null;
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
      stage.classList.remove("loading");
      status.hidden=true;
    });
    frame.addEventListener("error",unavailable,{once:true});
    timer=window.setTimeout(unavailable,25000);
  }
  panel.addEventListener("toggle",()=>{if(panel.open)load();else clear();});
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
function equityPlot(history){
  const points=collection(history).filter(p=>finite(p.equity)&&finite(p.at_ms)).sort((a,b)=>a.at_ms-b.at_ms);
  if(points.length<2 || points[0].at_ms===points.at(-1).at_ms)return hint("权益历史暂不足以绘图");
  const values=points.map(p=>Number(p.equity)),lo=Math.min(...values),hi=Math.max(...values);
  const start=Number(points[0].at_ms),span=Number(points.at(-1).at_ms)-start;
  const line=points.map(p=>(3+294*(Number(p.at_ms)-start)/span)+","+(hi===lo?32:60-52*(Number(p.equity)-lo)/(hi-lo))).join(" ");
  const s=svg("svg",{class:"equity-plot",viewBox:"0 0 300 68",preserveAspectRatio:"none",role:"img","aria-label":"定时账户总权益快照走势"});
  s.append(svg("polyline",{points:line,"vector-effect":"non-scaling-stroke"}));return s;
}
const holdingChange = new Intl.NumberFormat("en-US",{
  minimumFractionDigits:2,maximumFractionDigits:2,signDisplay:"exceptZero"
});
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
          !validPrice(position.average_cost)?"成本待核实":"收益率未知"))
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
  const chart=el("section","panel dark",row(el("h3","","账户总权益"),range),el("p","hero-value",decimal(port.equity),el("small","","USDC")),equityPlot(port.history));
  const cash=el("section","panel",el("h3","","可用于下单"),el("p","hero-value",decimal(fresh?port.cash_available:null),el("small","","USDC")),detail([["资金钱包可用",decimal(fresh?port.cash_wallet_available:null)+" USDC"],["买单预留",decimal(fresh?port.cash_reserved:null)+" USDC"],["资金钱包更新",when(port.observed_at_ms)]]));
  container.append(el("div","summary",chart,cash),el("h3","section-title","我的持仓"));
  const rows=el("div","cards");
  if(!fresh)rows.append(el("p","empty","资金钱包暂不可用，持仓待核实。"));
  else if(!port.positions?.length)rows.append(el("p","empty","资金钱包暂无美股持仓。"));
  else for(const a of port.positions){
    const identity=stockId(a);
    if(a.wallet_symbol&&walletCode(a)!==a.symbol)identity.append(hint("交易代码 "+a.symbol));
    const item=port.catalog?.find(c=>c.symbol===a.symbol)||{};
    const sellable=finite(a.manual_sellable)?Number(a.manual_sellable):null;
    const canSell=sellable>0;
    const sell=btn("卖出",()=>openTicket(a.symbol,"SELL"),"sell",!canSell);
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
        ...(canSell?[["可卖",shares(sellable)+" 股"]]:[])]),
      strategy,research({...item,...a}),el("div","holding-actions",el("div","actions",
        btn("补仓",()=>openTicket(a.symbol,"BUY"),"buy",item.buyable!==true),sell),sellNote)));
  }
  container.append(rows);return container;
}
function renderCatalog(){
  const card=el("div","stack");const catalog=port.catalog||[];
  card.append(choice("标的",choices(["全部","个股","ETF"]),tradeFilter,(v)=>{tradeFilter=v;paint();}));
  for(const a of catalog.filter(a=>tradeFilter==="全部"||((a.kind||a.type||"").toUpperCase()==="ETF")=== (tradeFilter==="ETF"))){
    const held=port.positions?.find(p=>p.symbol===a.symbol);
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
  const a=[...(port.catalog||[]),...(port.positions||[])].find(a=>a.symbol===d.symbol)||{};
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
    const held=port.positions?.find(p=>p.symbol===d.symbol);
    const averageAfter=buy&&validPrice(held?.average_cost)&&validPrice(held.total)&&validPrice(selected.shares)
      &&finite(selected.principal)&&finite(selected.fee)
      ?(Number(held.total)*Number(held.average_cost)+Number(selected.principal)+Number(selected.fee))/(Number(held.total)+Number(selected.shares)):null;
    body.append(el("p","progress-caption",buy?"买后可用 "+decimal(selected.remaining)+" USDC":"卖后可用 "+shares(selected.remaining)+" 股"),
      detail([["预计本金",decimal(selected.principal)+" USDC"],["预计股数",shares(selected.shares)+" 股"],["预计费用",decimal(selected.fee)+" USDC"],
        ...(d.kind==="LIMIT"?[["参考限价",asPrice(t.indicative_price)]]:[]),
        ...(buy&&held?[["预计买后平均成本",validPrice(averageAfter)?asPrice(averageAfter):"待成本与报价核实"]]:[])]));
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
async function queryIntent(id){
  const version=++sheetVersion;
  openSheet("查询订单状态",hint("正在按原编号查询…"));
  try{const result=await api("intents/"+encodeURIComponent(id));
    if(version===sheetVersion&&sheet.open)receipt(result);
  }catch(err){if(version===sheetVersion)openSheet("查询订单状态",el("div","",hint("意向编号 "+id),hint(err.message)),[btn("按原编号重查",()=>queryIntent(id))]);}
}
function receipt(v){
  viewReceipt=v;const p=v.payload||{}, pre=v.preview||{}, r=v.result||{}, raw=pre.target_terms||pre.request||p;
  const terms=p.target?raw:p,est=pre.estimate||{},desk=pre.desk;
  const force=v.action==="round_close";
  const body=el("div","stack",row(el("strong","identity",text(terms.symbol||r.symbol||pre.symbol)),el("span","badge",label(v.state))),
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
  if(terms.first_drop!=null)pairs.push(["首买","跌 "+terms.first_drop+"% · "+terms.first_amount+" USDC"],
    ["补仓","每跌 "+terms.spacing+" 个百分点 · "+terms.add_amount+" USDC · 最多 "+terms.adds+" 次"],
    ["止盈",terms.take_mode==="NET"?"净赚 "+terms.take_value+" USDC":"含费均价上涨 "+terms.take_value+"%"]);
  if(p.target)pairs.push(["原编号",p.target]);
  if(r.state)pairs.push(["执行状态",label(r.state)]);
  if(r.locked_price)pairs.push(["锁定限价",asPrice(r.locked_price)]);
  if(r.quantity)pairs.push(["委托股数",shares(r.quantity)+" 股"]);
  if(r.cumulative_base!=null)pairs.push(["已成交",shares(r.cumulative_base)+" 股"]);
  if(finite(r.quantity)&&finite(r.cumulative_base))pairs.push(["剩余",shares(Math.max(0,Number(r.quantity)-Number(r.cumulative_base)))+" 股"]);
  if(r.exchange_order_id)pairs.push(["币安委托号",r.exchange_order_id]);
  if(force){
    const round=r.id?r:pre;
    const estimate=round.projection?.accounting_verified===false?null:(round.projection?.qty??round.qty);
    pairs.push(["本轮待卖股数",finite(estimate)?shares(estimate)+" 股":"待核对"]);
    if(v.can_confirm)body.append(hint("确认后停止补仓，核清本轮挂单，再按合资格盘口限价卖出本轮剩余股数。撤单期间的新成交计入最终股数，休市或缺少报价时等待。"));
  }
  if(pairs.length)body.append(detail(pairs));
  if(v.action==="session_round"&&pre.projection)body.append(renderProjection(pre.projection,true));
  if(r.reason||pre.reason)body.append(hint(r.reason||pre.reason));
  for(const f of v.fills||[])body.append(hint(label(f.side)+" · "+shares(f.quantity)+" 股 · 费用 "+decimal(f.fees)+" USDC"));
  const opts=[];
  if(force&&v.state==="READY")opts.push(btn("取消",closeSheet));
  else if(returnDraft&&["READY","PREVIEW_ONLY","EXPIRED"].includes(v.state))opts.push(btn("返回修改",returnDraft));
  if(v.can_confirm && canSend(v) && (!v.expires||Number(v.expires)>Date.now()/1000)){
    const confirm=btn(force?"确认强制平仓":"确认"+label(v.mode)+" · "+label(v.action),async()=>{
      if(confirmBusy)return;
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
      }finally{confirmBusy=false;}
    },force?"sell":"primary");opts.push(confirm);
  }else if(v.state==="EXPIRED"&&returnDraft)body.append(hint("预检已过期，请返回修改后重新预检。"));
  else if(v.state==="PREVIEW_ONLY")body.append(hint("当前模式只允许预检。"));
  if(!v.can_confirm)opts.push(btn("查询订单状态",()=>queryIntent(v.id)));
  if(v.action==="session_order"&&["ACCEPTED","QUEUED","PARTIAL"].includes(v.state))opts.push(btn("撤销余量",()=>prepare({action:"session_cancel",target:v.id})));
  openSheet(label(v.action)+(v.can_confirm?" · 复核":" · 回执"),body,opts);
}

const stage=(i)=>Number(i)===0?"首买":"补仓 "+i;
const validPrice=(v)=>finite(v)&&Number(v)>0;
function distanceTo(price, from){
  if(!validPrice(price)||!validPrice(from))return "—";
  const diff=Number(price)-Number(from);
  return signed(diff)+" USDC（"+signed(100*diff/Number(from))+"%）";
}
function distanceBand(p,bid){
  if(!validPrice(bid))return [];
  const markers=[];
  function add(side,title,price){
    if(!validPrice(price))return;
    const buy=side==="buy";
    const difference=buy?Number(bid)-Number(price):Number(price)-Number(bid);
    const percent=difference/Number(bid)*100;
    const message=difference===0?(buy?"已到档价 · 0%":"已到目标 · 0%"):difference<0?(buy?"已低于档价 · 0%":"已高于目标 · 0%"):
      "还需"+(buy?"跌 ":"涨 ")+(percent<.01?"<0.01":decimal(percent))+"%";
    markers.push({side,title,message});
  }
  if(p.next)add("buy","距下档 · "+stage(p.next.index),p.next.price);
  if(validPrice(p.qty))add("sell","距目标卖价",p.target);
  return markers;
}
function renderProjection(p, preview=false){
  const rows=Array.isArray(p.levels)?p.levels:[], bid=p.eligible===false?null:p.bid;
  const previewPrice=preview?p.ask??p.reference_ask:null;
  const ref=validPrice(previewPrice)?previewPrice:
    !validPrice(bid)&&["CLOSED","MARKET_CLOSED","WEEKEND_CLOSED"].includes(p.phase)?p.reference_close:null;
  const marked=validPrice(previewPrice)?previewPrice:validPrice(bid)?bid:ref;
  const figure=el("figure","chart",el("figcaption","",el("strong","",preview?"逐档价格预估":"本轮成交与价格")));
  figure.dataset.projection=preview?"preview":"running";
  if(validPrice(previewPrice))figure.append(hint("参考卖一 "+asPrice(previewPrice)+" · "+
    when(p.reference_quote_at_ms??p.quote_at_ms)+"。确认后按所选时段重新取价。"));
  figure.append(el("div","legend",el("span","","含费保本价"),el("span","","目标卖价")));
  const points=rows.map((item,index)=>({...item,index:item.index??index}));
  const extra=validPrice(p.break_even)||validPrice(p.target);
  const plot=[...points,...(extra&&!preview?[{index:points.length,name:"余仓",basis:"ACTUAL",break_even:p.break_even,target:p.target}]:[])];
  const numeric=[...plot.flatMap(r=>[r.break_even,r.target]),marked,p.next?.price].filter(validPrice).map(Number);
  if(numeric.length){
    const low=Math.min(...numeric),high=Math.max(...numeric),pad=Math.max((high-low)*.12,high*.003,.01),lo=low-pad,hi=high+pad;
    const left=42,right=225,top=12,bottom=110, x=i=>plot.length<2?(left+right)/2:left+(right-left)*i/(plot.length-1);
    const y=v=>top+(hi-Number(v))*(bottom-top)/(hi-lo);
    const distance=preview?[]:distanceBand(p,bid);
    const graph=svg("svg",{viewBox:distance.length?"0 0 326 186":"0 0 326 139",role:"img",
      "aria-label":["价格按纵轴由低到高排列，含费保本、目标卖价及下一买档",...distance.map(m=>m.title+"，"+m.message),"数据见下表"].join("。")});
    for(let i=0;i<3;i++){const v=lo+(hi-lo)*i/2,yy=y(v);
      graph.append(svg("line",{x1:left,y1:yy,x2:right+3,y2:yy,stroke:"#d6dfd6"}),svg("text",{x:left-3,y:yy+3,"text-anchor":"end"},decimal(v)));}
    if(validPrice(marked)){
      const yy=y(marked),isBid=!preview&&validPrice(bid),color=isBid?"#106e60":"#53635c",key=isBid?"bid":"reference";
      graph.append(svg("line",{x1:left,x2:right+5,y1:yy,y2:yy,stroke:color,"stroke-dasharray":"4 3","data-price-marker":key}));
      const tag=svg("g",{"data-price-label":key});tag.append(svg("rect",{x:right+7,y:yy-12,width:87,height:24,rx:4,fill:color}),
        svg("text",{x:right+11,y:yy-2,class:"price-tag"},isBid?"现价 · 买一":preview?"参考卖一":"参考收盘"),svg("text",{x:right+11,y:yy+9,class:"price-tag"},decimal(marked)));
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
    const n=p.next;
    if(n&&validPrice(n.price)&&points.some(r=>r.index===n.index)){
      const xx=x(points.findIndex(r=>r.index===n.index)), yy=y(n.price);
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
    figure.append(graph);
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
    figure.append(graph,hint("暂缺参考卖一。取得报价后显示每档保本价和目标卖价。"));
  }else figure.append(hint(p.reason||"等待首个合资格盘口"));
  if(!preview){
    const metrics=[["现价 · 买一",validPrice(bid)?asPrice(bid):"暂无有效报价"],["报价时间",when(p.quote_at_ms)],
      ["当前含费保本价",asPrice(p.break_even)],["当前目标卖价",asPrice(p.target)],
      ["下一档买价",p.next?stage(p.next.index)+" · "+asPrice(p.next.price):"—"]];
    if(validPrice(p.locked_exit_price))metrics.push(["已挂卖单限价",asPrice(p.locked_exit_price)]);
    if(validPrice(bid)){
      if(validPrice(p.break_even))metrics.push(["保本价距现价",distanceTo(p.break_even,bid)]);
    }
    figure.append(detail(metrics));
    if(validPrice(bid)&&p.next)figure.append(hint("图内距离以当前买一计算。买入以合资格卖一触档为准。"));
  }
  if(rows.length){
    const tbl=el("table","");tbl.setAttribute("aria-label","逐档含费保本价和目标卖价");
    const head=el("thead","",el("tr","",...["买入档位","保本价","目标卖价"].map(title=>el("th","",title))));
    const body=el("tbody","");
    for(const r of rows){
      const title=el("td","",stage(r.index),el("small","",asPrice(r.buy_price)),el("small","","买 "+decimal(r.budget)+" USDC"));
      if(!preview)title.append(el("small","",label(r.status)+(Number(r.filled_qty)>0?" · 已成 "+shares(r.filled_qty)+" 股":"")));
      const tr=el("tr","",title,el("td","",decimal(r.break_even)),el("td","",decimal(r.target)));
      tr.dataset.levelState=r.status||"";tr.dataset.basis=r.basis||"";body.append(tr);
    }
    tbl.append(head,body);figure.append(tbl,hint("每股价格以 USDC 计。空心点为预估，实心点按已核实成交计算。"));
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
    field("first_drop","首买跌幅",[1,2,3,5],v=>v+"%"),field("first_amount","首买金额 · USDC",[50,100,200,300]),
    field("adds","最多补仓次数",[0,1,2,3],v=>v+" 次"));
  if(form.adds)sheet.append(field("spacing","每档再跌几个百分点",[1,2,3,5]),field("add_amount","每次补仓 · USDC",[50,100,200,300]));
  sheet.append(field("take_mode","何时卖出",["NET","PERCENT"],v=>v==="NET"?"按净赚金额":"按均价涨幅"),
    field("take_value",form.take_mode==="NET"?"整轮净赚 · USDC":"含费均价上涨",form.take_mode==="NET"?[5,10,20,50]:[1,2,3,5],v=>form.take_mode==="NET"?String(v):v+"%"));
  const preview=el("section","panel",el("h3","","本轮最多投入"),el("p","hero-value",decimal(form.first_amount+form.adds*form.add_amount),el("small","","USDC")),
    hint("每档触发时才使用该档预算。止盈卖出本轮实际买到的股份。"));
  const projected=el("div","");preview.append(projected);
  if(a){const params={...form};
    void api("round-preview?"+new URLSearchParams(params)).then(v=>{
      if(projected.isConnected)projected.replaceChildren(v.projection?renderProjection(v.projection,true):hint(v.reason||"暂缺推演报价"));
    }).catch(err=>{if(projected.isConnected)projected.replaceChildren(hint(err.message));});
  }
  preview.append(btn("预检策略",()=>prepare({action:"session_round",...form},()=>{closeSheet();}),"primary wide",!a));
  return el("div","strategy-grid",sheet,preview);
}
function roundCard(r){
  const p=r.projection||{}, card=el("article","receipt");
  card.dataset.round=r.id;
  card.append(row(el("strong","identity",r.symbol||"—"),el("span","badge",label(r.state))),hint(label(r.session)+" · "+text(r.id)));
  if(r.projection)card.append(renderProjection(p));
  else card.append(hint("档位数据待核实"));
  card.append(detail([["本轮基准",asPrice(p.anchor??r.anchor)],["锁定时间",when(r.anchor_at_ms)],["本轮持有",shares(p.qty??r.qty)+" 股"],["实际买入费用",decimal(p.buy_fees)+" USDC"],["实际卖出费用",decimal(p.sell_fees)+" USDC"],
    ["下一档预算",finite(p.next?.budget)?decimal(p.next.budget)+" USDC":"—"],...(r.state==="COMPLETED"?[["本轮净收益",decimal(r.net_profit)+" USDC"]]:[])]));
  if(r.reason||p.reason)card.append(hint(r.reason||p.reason));
  const controls=el("div","actions",btn("查看关联委托",()=>{orderSelection=r.id;orderKind="session-orders";return navigate("orders");}));
  if(r.state==="PAUSED"&&!r.stop_buys)controls.append(btn("继续等待",()=>prepare({action:"round_resume",target:r.id})));
  if(!["COMPLETED","RECONCILING"].includes(r.state)&&!r.stop_buys)controls.append(btn("停止新增买入",()=>prepare({action:"round_stop",target:r.id})));
  if(health.runtime_mode==="LIVE"&&r.state!=="COMPLETED"&&!r.force_close)
    controls.append(btn("强制平仓",()=>prepare({action:"round_close",target:r.id}),"sell"));
  card.append(controls);return card;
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

const orderKinds={intents:"意向与回执","session-orders":"限价委托",open:"未结委托",scheduled:"排队",orders:"历史委托",trades:"成交",executors:"执行中"};
const orderStates={
  WAITING_QUOTE:"等待可交易盘口", LOCKED:"已锁价 · 待提交", WAITING_BAND:"等待价带",
  WAITING_SESSION:"等待交易时段", WAITING_PREFLIGHT:"等待执行条件", ACTIVATING:"激活中",
  CANCEL_PENDING:"撤单核对中", NEW:"已挂单"
};
const orderReasons={
  "Waiting for the confirmed trading session":"等待已确认的交易时段",
  "Waiting for a verified Binance overnight transition":"等待币安确认夜盘已开启",
  waiting_for_market_open:"等待盘中开市", waiting_for_extended:"等待可交易时段",
  quote_stale:"当前盘口已过期"
};
const orderMetric=(title,value)=>el("div","",el("dt","",title),el("dd","",value));
const moneyUSDC=(amount)=>decimal(amount)+" USDC";
const orderPrice=(amount)=>moneyUSDC(amount)+" / 股";
const stockShares=(amount)=>shares(amount)+" 股";
const receiptKey=(action,id)=>action+":"+id;
const hasRuntimeReceipt=r=>["session_order","session_round"].includes(r.action)
  && !["READY","PREVIEW_ONLY"].includes(r.state);
let orderRows=[],orderSnapshots=new Map(),orderError="",roundError="";

function intentRecord(v){
  const latest=orderSnapshots.get(receiptKey(v.action,v.payload?.id??v.id));
  const pre=v.preview||{},saved=v.result||{}, result=latest??saved;
  const operation=Boolean(v.payload?.target);
  const context=result.schedule||result.ledger||result.executor||result;
  const terms={...pre.target_terms,...pre.request,...result.request,...v.payload};
  const stage=!operation&&hasRuntimeReceipt(v)?(result.state||v.state):v.state;
  const kind=terms.order_type??terms.kind??(v.action==="session_order"?"LIMIT":null);
  const session=terms.session??pre.desk?.ticket?.session??result.target_session??context.target_session??pre.target_session;
  const symbol=terms.symbol??result.symbol??context.symbol??pre.symbol;
  const round=v.action==="session_round";
  const intentAction=round||operation||!terms.side?label(v.action):label(terms.side);
  const header=el("div","intent-title",el("strong","",symbol?symbol+" · "+intentAction:intentAction),
    el("span","badge intent-state",orderStates[stage]??label(stage)));
  const metrics=el("dl","intent-metrics");
  const add=(title,value)=>{if(value!=null&&value!=="")metrics.append(orderMetric(title,value));};
  if(session||kind)add(round?"交易时段":"委托方式",[session==="MARKET_OPEN"?"盘中":session&&label(session),kind&&label(kind)].filter(Boolean).join(" · "));
  if(round&&finite(terms.first_amount)){
    const addCount=Number(terms.adds);
    if(finite(terms.adds)&&(addCount===0||finite(terms.add_amount))){
      add("策略预算上限",moneyUSDC(Number(terms.first_amount)+(addCount===0?0:addCount*Number(terms.add_amount))));
    }
    add("首买规则",finite(terms.first_drop)?"跌 "+terms.first_drop+"% · "+moneyUSDC(terms.first_amount):null);
    if(addCount>0&&finite(terms.spacing)&&finite(terms.add_amount)){
      add("后续补仓","每再跌 "+terms.spacing+" 个百分点 · "+moneyUSDC(terms.add_amount)+" · 最多 "+addCount+" 次");
    }
    if(finite(terms.take_value)){
      add("止盈规则",terms.take_mode==="NET"?"净赚 "+moneyUSDC(terms.take_value):
        terms.take_mode==="PERCENT"?"较含费均价上涨 "+terms.take_value+"%":null);
    }
    const progress=result.projection;
    if(progress?.accounting_verified===true&&finite(progress.qty))add("本轮剩余持股",stockShares(progress.qty));
    if(progress?.next&&finite(progress.next.price))add("下一档买价",orderPrice(progress.next.price)+
      (finite(progress.next.budget)?" · "+moneyUSDC(progress.next.budget):""));
    if(finite(progress?.target))add("当前目标卖价",orderPrice(progress.target));
  }else{
    const inclusive=terms.market_total_budget??(v.action==="session_order"?terms.quote_budget:null);
    if(terms.side==="BUY"&&finite(inclusive))add("含费预算",moneyUSDC(inclusive));
    else if(terms.side==="BUY"&&finite(terms.quote_budget))add("买入预算",moneyUSDC(terms.quote_budget));
    const marketBudget=terms.side==="BUY"&&kind==="MARKET"&&finite(terms.quote_budget);
    const ledgerOrder=context.orders?.length===1?context.orders[0]:null;
    const ordered=marketBudget?context.quantity??ledgerOrder?.requested_base:
      context.quantity??context.requested_shares??terms.shares??terms.amount;
    if(!operation&&finite(ordered)){
      add(terms.side==="SELL"?"卖出股数":"委托股数",stockShares(ordered));
    }
    if(finite(context.locked_price))add("已锁定限价",orderPrice(context.locked_price));
    else if(finite(terms.price))add("每股限价",orderPrice(terms.price));
    else if(finite(terms.offset_pct))add("首盘口定价",Number(terms.offset_pct)===0?"按首个合资格对手价":
      "首个合资格对手价 "+(Number(terms.offset_pct)>0?"+":"")+terms.offset_pct+"%");
    const target=context.target_trading_date??context.target_date??pre.target_trading_date;
    if(target)add("目标交易日",target+"（美东）");
    const fills=v.fills?.filter(fill=>!terms.side||fill.side===terms.side);
    const filled=context.cumulative_base??(fills?.length&&fills.every(f=>finite(f.quantity))?
      fills.reduce((total,f)=>total+Number(f.quantity),0):null);
    if(!operation&&context.accounting_verified!==false&&finite(filled)){
      add("累计已成",stockShares(filled));
      if(finite(ordered))add(["CANCELED","CANCELLED","EXPIRED","REJECTED"].includes(stage)?"未成交股数":"剩余股数",
        stockShares(Math.max(0,Number(ordered)-Number(filled))));
    }
  }
  const card=el("article","receipt intent-card",header);
  if(metrics.childElementCount)card.append(metrics);
  const reason=context.reason??context.last_block_reason??result.reason??(
    ["READY","PREVIEW_ONLY"].includes(stage)?pre.reason:null);
  if(reason)card.append(el("p","intent-note",orderReasons[reason]??reason));
  const timestamp=when(context.confirmed_at_ms??result.confirmed_at_ms??v.created);
  const identification=el("details","intent-ids",el("summary","","回执详情"),
    detail([["意向编号",v.id],["交易模式",label(v.mode)],
      ...(timestamp!=="—"?[[context.confirmed_at_ms||result.confirmed_at_ms?"确认时间":"创建时间",timestamp]]:[]),
      ...(context.day_close_ms?[["交易日截止",when(context.day_close_ms)]]:[]),
      ...(hasRuntimeReceipt(v)?[["状态来源",latest?"Runtime 当前状态":"上次保存的回执"]]:[]),
      ...(context.exchange_order_id?[["币安委托号",context.exchange_order_id]]:[]),
      ...(operation?[["原编号",terms.target]]:[])]));
  const footer=el("footer","intent-controls",identification,
    btn(["READY","PREVIEW_ONLY"].includes(v.state)?"查看预检":round?"查看策略回执":"查询订单状态",
      ()=>{returnDraft=null;return queryIntent(v.id);}));
  card.append(footer);
  return card;
}

async function readIntentSnapshots(intents){
  const routes=[["session_order","session-orders"],["session_round","rounds?state=all"]].filter(([action])=>
    intents.some(v=>v.action===action&&hasRuntimeReceipt(v)&&v.mode===health.runtime_mode));
  const groups=await Promise.allSettled(routes.map(([,path])=>api(path)));
  const snapshots=new Map();
  for(const [index,group] of groups.entries()){
    if(group.status!=="fulfilled")continue;
    const [action]=routes[index];
    const ids=new Set(intents.filter(v=>v.action===action&&hasRuntimeReceipt(v)&&v.mode===health.runtime_mode)
      .map(v=>v.payload?.id??v.id));
    for(const runtime of collection(group.value)){
      if(ids.has(runtime?.id))snapshots.set(receiptKey(action,runtime.id),runtime);
    }
  }
  return snapshots;
}
function orderRecord(record){
  const r=record, p=r.request||r.request_payload||r, key=r.id??r.schedule_id??r.executor_id;
  const state=r.state??r.status??r.orderStatus;
  const total=r.quantity??r.qty??r.totalQty??r.originalQty??r.amount??p.shares,
        filled=r.cumulative_base??r.executedQty??r.cumQty??r.filledQty;
  const pairs=[["状态",label(state)],["委托股数",shares(total)],["累计已成",shares(filled)],
    ["剩余股数",finite(total)&&finite(filled)?shares(Math.max(0,Number(total)-Number(filled))):"—"]];
  if(orderKind==="trades")pairs.splice(1,3,["本笔成交",shares(r.quantity??r.qty??r.executedQty??r.filledQty)+" 股"],
    ["成交费用",text(r.commission??r.fee??r.fees)+" "+(r.commissionAsset??r.feeAsset??"")]);
  pairs.push(["每股价格",asPrice(r.locked_price??r.price??r.avgFilledPrice??r.filledPrice??r.limitPrice)],["订单编号",r.orderId??r.exchange_order_id??key]);
  if(r.executionId||r.tradeId)pairs.push(["成交编号",r.executionId??r.tradeId]);
  const roundId=p.round_id??r.round_id;
  if(roundId)pairs.push(["策略编号",roundId]);
  if(r.target_trading_date||r.target_session)pairs.push(["预计激活",r.target_trading_date??r.target_session]);
  if(r.tradingSession||p.session)pairs.push(["交易时段",label(r.tradingSession??p.session)]);
  if(r.created_at||r.executionAt||r.time)pairs.push(["时间",when(r.executionAt??r.created_at??r.time)]);
  const card=el("article","receipt",row(el("strong","",text(r.symbol??p.symbol)+" · "+label(r.side??p.side)),el("span","badge",label(state))),detail(pairs));
  const terminal=["FILLED","CANCELED","CANCELLED","COMPLETED","EXPIRED","REJECTED"].includes(state);
  if(!terminal&&key){
    if(orderKind==="session-orders"&&!roundId)card.append(btn("撤销余量",()=>prepare({action:"session_cancel",target:key})));
    if(orderKind==="scheduled")card.append(btn("撤销排队",()=>prepare({action:"cancel_schedule",target:key})));
    if(orderKind==="executors"){
      const controls=el("div","actions",btn("撤销委托",()=>prepare({action:"pause",target:key})));
      if(r.executor_type==="position_executor")controls.append(btn("平仓",()=>prepare({action:"close",target:key})));
      card.append(controls);
    }
  }
  return card;
}
function renderOrders(){
  const root=el("div","stack");
  root.append(choice("订单记录",Object.entries(orderKinds).map(([value,name])=>({value,name})),orderKind,async v=>{orderKind=v;orderSelection=null;await refreshPage(false);}));
  if(orderSelection)root.append(row(hint("策略编号 "+orderSelection),btn("显示全部",async()=>{orderSelection=null;await refreshPage(false);})));
  if(orderError){root.append(el("p","error",orderError));return root;}
  const filtered=orderSelection?orderRows.filter(r=>(r.request?.round_id??r.round_id)===orderSelection):orderRows;
  if(!filtered.length)root.append(el("p","empty","暂无"+orderKinds[orderKind]+"记录"));
  for(const r of filtered)root.append(orderKind==="intents"?intentRecord(r):orderRecord(r));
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
  if(showLoading)$("screen").replaceChildren(hint("正在读取…"));
  try{
    const [h,p]=await Promise.all([api("status"),api("portfolio?window="+equityWindow).catch(err=>{
      if(currentTab!=="orders"&&currentTab!=="strategy")throw err;
      return {status:"unavailable",catalog:[],positions:null,error:err.message};
    })]);
    if(version!==pageVersion)return;
    health=h;port=p;healthRow();
    if(p.error)$("notice").textContent="持仓数据待核实 · "+p.error;
    if(currentTab==="strategy"){
      roundError="";
      try{
        const rounds=collection(await api("rounds"));
        if(version!==pageVersion)return;
        const id=rounds.some(r=>r.id===selectedRound)?selectedRound:rounds.find(r=>r.state!=="COMPLETED")?.id??rounds[0]?.id;
        if(id){const detail=await api("rounds/"+encodeURIComponent(id));if(version!==pageVersion)return;
          const match=rounds.find(r=>r.id===id);if(match)match.detail=detail;}
        selectedRound=id;roundData=rounds;
      }catch(err){if(version!==pageVersion)return;roundData=[];roundError="策略数据不可用 · "+err.message;}
    }
    if(currentTab==="orders"){
      const kind=orderKind;orderError="";
      try{
        const records=collection(await api(kind));if(version!==pageVersion)return;
        const snapshots=kind==="intents"?await readIntentSnapshots(records):new Map();
        if(version!==pageVersion)return;
        orderRows=records;orderSnapshots=snapshots;
      }catch(err){if(version!==pageVersion)return;orderRows=[];orderSnapshots.clear();orderError="订单数据不可用 · "+err.message;}
    }
    if(version===pageVersion)paint();
  }catch(err){
    if(version!==pageVersion)return;
    port=null;health={};$("mode").className="badge";$("mode").textContent="状态未知";$("market").textContent="市场时段未知";
    $("screen").replaceChildren(el("p","error","数据不可用 · "+err.message));
  }
}
async function navigate(next){
  if(!Object.hasOwn(pages,next))return;
  if(!sheet.open)sheetVersion++;
  tab=next;history.replaceState(null,"","#"+tab);navState();window.scrollTo(0,0);await refreshPage();
}
document.querySelectorAll(".nav [data-tab]").forEach(b=>{b.onclick=()=>navigate(b.dataset.tab);});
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
  if(tab!=="strategy"||!session||!selectedRound||syncingRound||sheet.open||document.hidden)return;
  const id=selectedRound,version=pageVersion;
  const node=document.querySelector("article[data-round]");
  if(!node||node.dataset.round!==id)return;
  syncingRound=true;
  try{
    const updated=await api("rounds/"+encodeURIComponent(id));
    if(version!==pageVersion||id!==selectedRound||!node.isConnected)return;
    const found=roundData.find(r=>r.id===id);
    if(found){found.state=updated.state;found.detail=updated;}
    node.replaceWith(roundCard(updated));
  }catch(err){
    if(version===pageVersion&&id===selectedRound&&node.isConnected){
      const notice=el("article","receipt",el("strong","","策略数据待核实"),el("p","error",err.message));
      notice.dataset.round=id;node.replaceWith(notice);
    }
  }finally{syncingRound=false;}
}
setInterval(refreshRound,5000);
document.addEventListener("visibilitychange",()=>{if(!document.hidden)void refreshRound();});

