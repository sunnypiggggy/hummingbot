"use strict";
const symbol = new URLSearchParams(location.search).get("symbol") || "";
const supported = /^(NASDAQ|NYSE|AMEX):[A-Z0-9][A-Z0-9.-]{0,14}$/;
if (supported.test(symbol)) {
  const script = document.createElement("script");
  script.src = "https://s3.tradingview.com/external-embedding/embed-widget-technical-analysis.js";
  script.async = true;
  script.textContent = JSON.stringify({
    symbol, interval: "1D", showIntervalTabs: true, width: "100%", height: 400,
    displayMode: "single", locale: "zh_CN", colorTheme: "light", isTransparent: true
  });
  script.onerror = () => document.getElementById("widget").textContent = "指标暂时无法加载，可打开下方 TradingView 原页。";
  document.getElementById("widget").append(script);
}
