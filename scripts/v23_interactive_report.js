/* The report-data block and the decoder are embedded by the offline report builder. */
(async function () {
  "use strict";
  const el = id => document.getElementById(id);
  const status = el("status");
  try {
    const D = await decodeReportData(JSON.parse(el("report-data").textContent));
    const candidate = D.candidateLabel;
    const lifecycleMode = Array.isArray(D.lifecycle);
    const state = {strategy: "grid", asset: "btc", cost: 2, scope: "portfolio", layoutMode: "overlay",
      period: "full", first: 0, last: D.count - 1,
      layers: {v22: true, v23: true, v22Risk: true, v23Risk: true, exit: true, recovery: true}};
    const periods = {
      full: "完整 360 天", october_review: D.octoberGaps ? "10 月保护空档" : "10 月 13 日破位复盘",
      pre_nov: "11 月前历史", november: "11 月至截止日",
      nov12_drop: "11 月 12 日主跌", nov18_drop: "11 月 18 日主跌",
      holdout: "7–10 月历史留出", jan_feb: "2026 年 1–2 月", may_june: "2026 年 5–6 月",
      development: "开发期", pre_incident: D.candidate?.grid_history_profile ? "10/23 前验收" : "事故月前历史",
      incident: "10/23 起的事故月",
      baseline_period: "首段基准复现", spring: "4–7 月"
    };
    const colors = {v22: "#3268a8", v23: "#ae5b19", price: "#525e6b", grid: "#e5e9ef", text: "#273746"};
    const unit = () => state.strategy === "grid" ? "FDUSD" : "USDT";
    const market = () => state.asset.toUpperCase() + "-" + unit();
    const strategyName = () => state.strategy === "grid" ? "Grid" : "DCA";
    const hourly = () => D.strategyHourly?.[state.strategy] || D.hourly;
    const when = i => D.start + i * D.step;
    const wall = t => new Date((t + 28800) * 1000).toISOString().slice(0, 19);
    const displayTime = t => wall(t).replace("T", " ").slice(0, 16);
    const wallToUnix = value => {
      if (typeof value === "number") return value / 1000 - 28800;
      const s = String(value).replace(" ", "T").replace(/Z$/i, "");
      return Date.parse(s + "Z") / 1000 - 28800;
    };
    const num = (value, digits = 2) => {
      if (!Number.isFinite(value)) return "—";
      const zeroSafe = Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value;
      return zeroSafe.toLocaleString("zh-CN", {minimumFractionDigits: digits, maximumFractionDigits: digits});
    };
    const signed = (x, digits = 2) => (x >= 0.5 * 10 ** -digits ? "+" : "") + num(x, digits);
    const opts = el("period");
    opts.replaceChildren(...Object.keys(periods).filter(k => D.periods[k]).map(k => new Option(periods[k], k)));
    const custom = new Option("图中所选区间", "custom");
    custom.disabled = true;
    opts.add(custom);
    const graph = el("chart");
    const legend = el("legend-key");
    const actionButton = legend.querySelector('[data-layer="exit"]');
    const riskToggle = el("risk");
    let ready = false, painting = false, queued = false;
    if (lifecycleMode) {
      actionButton.querySelector(".swatch").classList.add("lifecycle");
      legend.querySelector('[data-layer="recovery"]').hidden = false;
      el("execution-title").textContent = "模拟清仓与恢复明细";
      el("sales").setAttribute("aria-label", "模拟清仓与恢复明细");
      el("execution-columns").replaceChildren(...["台北时间", "版本", "动作与原因", "成交数量", "成交均价", "关联清仓或恢复时间"].map(label => {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = label;
        return th;
      }));
    }

    function setPreset(name) {
      const p = D.periods[name];
      if (!p) return;
      setBounds(p.start, p.end, name);
    }
    function setBounds(start, end, preset = null) {
      if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return;
      const first = Math.min(D.count - 2, Math.max(0, Math.ceil((start - D.start) / D.step)));
      const last = Math.max(first + 1, Math.min(D.count - 1, Math.floor((end - D.start) / D.step)));
      const range = preset || Object.keys(periods).find(k =>
        D.periods[k]?.start === when(first) && D.periods[k]?.end === when(last)) || "custom";
      if (first === state.first && last === state.last && range === state.period) return;
      Object.assign(state, {first, last, period: range});
      repaint();
    }
    function repaint() {
      queued = true;
      if (painting) return;
      painting = true;
      requestAnimationFrame(async () => {
        try {
          while (queued) {
            queued = false;
            await render();
          }
        } catch (err) {
          status.hidden = false;
          status.textContent = "报告显示失败：" + err.message;
          console.error(err);
        } finally { painting = false; }
      });
    }
    function calc(book, prices, a, b) {
      const equity = book.equity;
      let peak = equity[a], mdd = 0, exposure = 0;
      for (let i = a + 1; i <= b; i++) {
        peak = Math.max(peak, equity[i]);
        mdd = Math.max(mdd, 100 * (1 - equity[i] / peak));
        exposure += book.btc[i] * prices.btc[i];
      }
      const initial = equity[a], final = equity[b];
      return {initial, final, pnl: final - initial, ret: 100 * (final / initial - 1),
        mdd, exposure: exposure / (b - a)};
    }
    function localDrawdown(values, a, b) {
      const dd = new Float64Array(b - a + 1);
      let peak = values[a];
      for (let i = a; i <= b; i++) {
        peak = Math.max(values[i], peak);
        dd[i - a] = 100 * (1 - values[i] / peak);
      }
      return dd;
    }
    function amountComparison(base, test) {
      const u = unit();
      const card = (label, value, note) =>
        '<div class="metric"><div class="metric-label">' + label + '</div><div class="metric-value">' +
        value + '</div><div class="metric-note">' + note + '</div></div>';
      el("summary").innerHTML =
        card("v22 组合净收益", signed(base.pnl), u) + card("v23 组合净收益", signed(test.pnl), u + " · 较 v22 " + signed(test.pnl - base.pnl)) +
        card("v23 组合最大回撤", num(test.mdd) + "%", "v22 为 " + num(base.mdd) + "%") +
        card("v23 平均 BTC 持仓市值", num(test.exposure), u + " · v22 为 " + num(base.exposure));
      const rows = [
        ["期初权益", "initial", u], ["期末权益", "final", u], ["扣费后净收益", "pnl", u],
        ["扣费后收益率", "ret", "%"], ["区间最大回撤", "mdd", "%"], ["平均 BTC 持仓市值", "exposure", u]
      ];
      el("compare-rows").innerHTML = rows.map(([title, key, suffix]) => {
        const amount = key === "pnl" || key === "ret" ? signed : num;
        return "<tr><th scope='row'>" + title + "</th><td>" + amount(base[key]) + " " + suffix +
          "</td><td>" + amount(test[key]) + " " + suffix + "</td><td>" + signed(test[key] - base[key]) +
          " " + (suffix === "%" ? "个百分点" : suffix) + "</td></tr>";
      }).join("");
      const exact = D.metrics.filter(r => r.period === state.period && r.strategy === state.strategy && r.bps === state.cost);
      if (exact.length === 2) {
        const old = exact.find(r => r.variant === "v22"), added = exact.find(r => r.variant === "v23");
        for (const [label, key, suffix, digits] of [["成交笔数", "fills", "笔", 0], ["手续费", "fees", u, 3],
          ["滑点成本", "slippage", u, 3], ["BTC 保护覆盖", "combinedHours", "小时", 2]]) {
          el("compare-rows").insertAdjacentHTML("beforeend", "<tr><th scope='row'>" + label + "</th><td>" +
            num(old[key], digits) + " " + suffix + "</td><td>" + num(added[key], digits) + " " + suffix +
            "</td><td>" + signed(added[key] - old[key], digits) + " " + suffix + "</td></tr>");
        }
      }
    }
    let cursorIndex = D.count - 1;
    function hourAt(ts, delay = 0) {
      const h = hourly();
      return Math.max(0, Math.min(h.count - 1, Math.floor((ts - h.start - delay) / h.step)));
    }
    function protectionFor(asset) {
      const h = hourly();
      return asset === "btc" ? {v22: h.btcRisk, v23: h.btcCombined} : {v22: h.ethRisk, v23: h.ethRisk};
    }
    function readBar(index) {
      cursorIndex = Math.min(state.last, Math.max(state.first, Math.round(index)));
      const i = cursorIndex, coin = state.asset, u = unit(), ts = when(i), h = hourly();
      const versions = D.books[state.strategy][String(state.cost)];
      const price = D.prices[state.strategy][coin][i];
      const effectiveHour = hourAt(ts, h.delay);
      const scoreHour = hourAt(ts);
      const protection = protectionFor(coin);
      const read = tag => {
        const book = versions[tag];
        const active = protection[tag][effectiveHour];
        return [num(price) + " " + u, num(book.equity[i]) + " " + u, num(book[coin + "Equity"][i]) + " " + u,
          num(book[coin][i], 8) + " " + coin.toUpperCase(), num(book[coin][i] * price) + " " + u, active ? "保护中" : "未触发"];
      };
      const a = read("v22"), b = read("v23");
      const oldScore = coin === "btc" ? h.btcProb : h.ethProb, oldCut = coin === "btc" ? h.btcThreshold : h.ethThreshold;
      const newScore = coin === "btc" ? h.v23Score : h.ethV23Score, newCut = coin === "btc" ? h.v23Threshold : h.ethV23Threshold;
      a.push(num(oldScore[scoreHour], 4), num(oldCut[scoreHour], 4));
      b.push(newScore ? num(newScore[scoreHour], 4) + (coin === "eth" ? "（观察）" : "") : "沿用 v22",
        newCut ? num(newCut[scoreHour], 4) : "沿用 v22");
      const rows = ["市场价格", "组合权益", "单机器人权益", "归属持仓", "持仓市值", "执行中的模型保护",
        "模型读数 · " + displayTime(h.start + scoreHour * h.step), "该模型当周阈值"];
      if (coin === "btc" && h.v23WeakPause) {
        rows.push(lifecycleMode ? "v23 独立退出保护" : "新弱势保护", "新模型恢复阈值");
        a.push("—", "—");
        const weak = lifecycleMode ? h.v23Risk : h.v23WeakPause;
        b.push(weak[effectiveHour] ? (lifecycleMode ? "退出保护生效" : "暂停新买单") : "未触发",
          num(h.v23RecoveryThreshold[scoreHour], 4));
      }
      if (coin === "btc" && h.gridEntryConfirmed) {
        rows.push("Grid 首次停买前的弱势确认");
        a.push("—");
        b.push(h.gridEntryConfirmed[effectiveHour] ? "满足确认条件" : "等待确认");
      }
      if (coin === "btc" && D.actions[state.strategy] === "confirm") {
        rows.push("新增退出确认");
        a.push("—");
        let progress = "未启动退出确认";
        const exitEpisode = h.v23PreviousPause || h.v23Risk;
        if (exitEpisode[effectiveHour]) {
          progress = h.v23ExitConfirmed[effectiveHour] ? "已完成 " + D.confirmationHours + " 小时确认" :
            "已停买 · 连续 " + h.v23ConfirmationHours[effectiveHour] + " / " + D.confirmationHours + " 小时";
        }
        b.push(progress);
      }
      el("bar-index").min = state.first; el("bar-index").max = state.last; el("bar-index").value = i;
      el("time-reading").textContent = displayTime(ts) + " 台北";
      el("bar-index").setAttribute("aria-valuetext", displayTime(ts));
      el("bar-rows").innerHTML = rows.map((s, j) => "<tr><th scope='row'>" + s + "</th><td>" + a[j] +
        "</td><td>" + b[j] + "</td></tr>").join("");
    }
    function updateActions(sales, pauses) {
      const body = el("sale-rows");
      const action = D.actions[state.strategy];
      const events = [...sales, ...pauses].sort((l,r) => l.ts-r.ts);
      if (!events.length) {
        const note = state.asset === "eth" ? "新增保护动作发生在该策略的 BTC 交易对。" :
          action === "pause" ? "本区间没有新增暂停加仓记录。" : "本区间没有 v23 新增保护动作。";
        body.innerHTML = '<tr><td colspan="5">' + note + "</td></tr>";
        return;
      }
      body.innerHTML = events.map(event => {
        const details = event.qty === undefined ? "<td>—</td><td>—</td><td>暂停加仓生效</td>" :
          "<td>" + num(event.qty, 5) + " BTC</td><td>" + num(event.price) + " " + unit() +
          "</td><td>" + (action === "confirm" ? "确认后卖出 · " : "机器人归属库存 · ") +
          "手续费 " + num(event.fee, 4) + " " + unit() + "</td>";
        return "<tr><td><button class='event-jump' data-ts='" + event.ts + "' title='查看动作前后各一天'>" +
          displayTime(event.ts) + "</button></td><td>" + strategyName() + " · BTC-" + unit() + "</td>" + details + "</tr>";
      }).join("");
    }
    function lifecycleAction(mark) {
      return mark.action === "recovery" ? "恢复交易" : mark.qty ? "清仓成交" : "清仓核验";
    }
    function lifecycleReason(mark) {
      return ({
        V22_RISK_OFF: "v22 风控",
        BTC_PRICE_PROTECTION: "v23 BTC 风控",
        STRATEGY_DRAWDOWN: "单机器人回撤",
        STRATEGY_LOSS: "单机器人亏损",
        PORTFOLIO_DRAWDOWN: "组合回撤",
        PORTFOLIO_LOSS: "组合亏损",
        PAIR_RECOVERED: "单机器人恢复",
        PORTFOLIO_RECOVERED: "组合恢复",
        REENTRY: "重新启用",
      })[mark.reason] || "风控退出";
    }
    function lifecycleRelated(mark) {
      if (mark.relatedTs == null) return "窗口内未恢复";
      return (mark.action === "exit" ? "恢复 " : "清仓 ") + displayTime(mark.relatedTs);
    }
    function updateLifecycle(events) {
      const body = el("sale-rows");
      if (!events.length) {
        body.innerHTML = '<tr><td colspan="6">本区间没有模拟清仓或恢复记录。</td></tr>';
        return;
      }
      body.innerHTML = events.map(mark => {
        const detail = mark.qty ? num(mark.qty, 8) + " " + state.asset.toUpperCase() :
          mark.action === "exit" ? "余量 " + num(mark.residual, 8) + " " + state.asset.toUpperCase() : "—";
        return "<tr><td><button class='event-jump' data-ts='" + mark.ts + "' title='查看动作前后各一天'>" +
          displayTime(mark.ts) + "</button></td><td class='action-version " + mark.variant + "'>" + mark.variant +
          "</td><td>" + lifecycleAction(mark) + " · " + lifecycleReason(mark) + "</td><td>" + detail +
          "</td><td>" + (mark.qty ? num(mark.price) + " " + unit() : "—") +
          "</td><td>" + lifecycleRelated(mark) + "</td></tr>";
      }).join("");
    }
    // Retain both endpoints and each display bucket's extrema. Readouts always use all five-minute observations.
    function sample(first, last, value, budget, forced = []) {
      if (last < first) return [];
      if (last - first + 1 <= budget) return Array.from({length: last - first + 1}, (_, i) => first + i);
      const ix = [first, last, ...forced.filter(i => i >= first && i <= last)];
      const size = Math.ceil((last - first + 1) / Math.max(1, Math.floor(budget / 2)));
      for (let left = first; left <= last; left += size) {
        let min = left, max = left;
        const stop = Math.min(last + 1, left + size);
        for (let i = left + 1; i < stop; i++) {
          const y = value(i);
          if (y < value(min)) min = i;
          if (y > value(max)) max = i;
        }
        ix.push(min, max);
      }
      return [...new Set(ix)].sort((x, y) => x - y);
    }
    function protectionWindows(flags, native, lo, hi) {
      const h = hourly(), windows = [];
      const first = hourAt(lo, h.delay), last = hourAt(hi, h.delay);
      let start = lo, level = 0;
      function close(end) {
        if (level && start < end) windows.push({start, end, added: level === 2});
      }
      for (let i = first; i <= last; i++) {
        const next = flags[i] ? (native[i] ? 1 : 2) : 0;
        if (next === level) continue;
        const boundary = Math.max(lo, h.start + i * h.step + h.delay);
        close(boundary);
        start = boundary;
        level = next;
      }
      close(hi);
      return windows;
    }
    function syncLegend() {
      for (const button of legend.querySelectorAll("[data-layer]")) {
        button.setAttribute("aria-pressed", state.layers[button.dataset.layer]);
      }
      const {v22Risk, v23Risk} = state.layers;
      riskToggle.checked = v22Risk && v23Risk;
      riskToggle.indeterminate = v22Risk !== v23Risk;
    }
    async function render() {
      const {first, last, asset, strategy, cost} = state, h = hourly();
      const lo = when(first), hi = when(last), coins = D.prices[strategy];
      const variants = D.books[strategy][String(cost)];
      const combo = state.scope === "portfolio", basis = combo ? strategyName() + " 组合" : asset.toUpperCase() + " 单机器人";
      const base = calc(variants.v22, coins, first, last), test = calc(variants.v23, coins, first, last);
      const separate = state.layoutMode === "separate";
      const rowOf = (metric, tag) => separate ? metric * 2 + (tag === "v22" ? 1 : 2) : metric + 2;
      const hasV23Score = asset === "btc" || Boolean(h.ethV23Score);
      const action = D.actions[strategy];
      const sales = !lifecycleMode && asset === "btc" ? D.sales.filter(r => r.strategy === strategy && +r.bps === cost && r.ts >= lo && r.ts < hi) : [];
      const pauses = !lifecycleMode && asset === "btc" ? D.pauses.filter(r => r.strategy === strategy && r.ts >= lo && r.ts < hi) : [];
      const lifecycle = lifecycleMode ? D.lifecycle.filter(r => r.strategy === strategy && r.pair === market() &&
        r.bps === cost && r.ts >= lo && r.ts < hi) : [];
      el("tabs").querySelectorAll("button").forEach(b => {
        const active = b.dataset.strategy === strategy && b.dataset.asset === asset;
        b.classList.toggle("active", active); b.setAttribute("aria-pressed", active);
      });
      el("quick").querySelectorAll("button").forEach(b => {
        b.hidden = !Object.hasOwn(D.periods,b.dataset.period) ||
          (Object.hasOwn(b.dataset, "gridHistory") && !D.candidate?.grid_history_profile);
        const active = b.dataset.period === state.period;
        b.classList.toggle("active", active); b.setAttribute("aria-pressed", active);
      });
      opts.value = state.period; el("cost").value = String(cost); el("scope").value = state.scope;
      el("layout-mode").value = state.layoutMode;
      actionButton.querySelector(".legend-label").textContent = lifecycleMode ? "清仓标记" : {
        pause: "BTC 新增停买", confirm: "BTC 停买与退出", exit: "BTC 新增退出"
      }[action];
      actionButton.querySelector(".swatch").classList.toggle("pause", action === "pause");
      actionButton.disabled = !lifecycleMode && asset !== "btc";
      syncLegend();
      el("period-caption").textContent = (periods[state.period] || "自选区间") + "　" +
        displayTime(lo) + " — " + displayTime(hi) + "（台北时间）";
      amountComparison(base, test);
      if (lifecycleMode) updateLifecycle(lifecycle);
      else updateActions(sales, pauses);
      el("chart-caption").textContent = market() + " · " + basis + "权益与区间回撤 · " +
        (asset === "btc" ? "模型分数使用 BTC-FDUSD 小时收盘。深橙色时间条表示 v23 新增覆盖。" : "") +
        (asset === "btc" && action === "confirm" && hi-lo <= 7*86400 ? "价格图的橙色点线为当次退出确认的支撑价。" : "") +
        (lifecycleMode ? "▼ 清仓成交，▽ 清仓核验仅余不可交易碎仓，▲ 恢复交易。点击标记可查看该根五分钟收盘账本。"
          : "点击图例开关对应内容，点击时间条或曲线可查看五分钟账本，拖选可重算区间指标。");
      const width = graph.clientWidth || 1100;
      const budget = Math.min(2200, Math.max(550, Math.floor(width * 1.65)));
      const eventIndices = [...sales, ...pauses, ...lifecycle].map(s => Math.round((s.ts - D.start) / D.step));
      const traces = [], shapes = [];
      const panel = i => i === 1 ? "y" : "y" + i;
      function line(name, ix, time, value, row, color, extra = {}) {
        const {dash, shape, group, format, suffix, width} = extra;
        if (!ix.length) return;
        traces.push({type: "scatter", mode: "lines", name, x: ix.map(i => wall(time(i))), y: ix.map(value),
          xaxis: "x", yaxis: panel(row), legendgroup: group, visible: group ? state.layers[group] : true,
          line: {width: width || 1.6, color, dash: dash || "solid", shape: shape || "linear", simplify: false},
          hovertemplate: name + "　%{y:" + (format || ",.2f") + "}" + (suffix || "") + "<extra></extra>"});
      }
      function marketLine(name, fn, row, color, extra = {}) {
        line(name, sample(first, last, fn, budget, eventIndices), when, fn, row, color, extra);
      }
      marketLine(market() + " 价格", i => coins[asset][i], 1, colors.price);
      if (asset === "btc" && action === "confirm" && hi-lo <= 7*86400) {
        const exitEpisode = h.v23PreviousPause || h.v23Risk;
        for (const span of protectionWindows(exitEpisode,exitEpisode,lo,hi)) {
          const reference = h.v23Support[hourAt(span.start,h.delay)];
          line("v23 确认支撑", [span.start,span.end], t => t, () => reference, 1, colors.v23,
            {dash: "dot", group: "v23", suffix: " " + unit()});
        }
      }
      const versions = ["v22", "v23"];
      const metricsByVersion = versions.map(tag => {
        const book = variants[tag];
        const equity = combo ? book.equity : book[asset + "Equity"];
        const dd = localDrawdown(equity, first, last);
        return [i => equity[i], i => dd[i - first], i => book[asset][i] * coins[asset][i]];
      });
      const mergeIndices = sets => [...new Set(sets.flat())].sort((a, b) => a - b);
      ["权益", "回撤", "持仓市值"].forEach((metric, j) => {
        const ix = mergeIndices(metricsByVersion.map(fns => sample(first, last, fns[j], budget, eventIndices)));
        versions.forEach((tag, k) => {
          const label = tag === "v22" ? "v22 原生" : candidate;
          line(label + " " + metric, ix, when, metricsByVersion[k][j], rowOf(j+1, tag), colors[tag],
            {dash: k ? "dash" : "solid", width: !k && !separate ? 2.8 : 1.7, group: tag, suffix: j === 1 ? "%" : ""});
        });
      });
      const selected = asset === "btc" ? [h.btcProb, h.btcThreshold] : [h.ethProb, h.ethThreshold];
      const hourlySeries = [[selected[0], "v22 概率", colors.v22, false], [selected[1], "v22 当周阈值", "#5a7595", true]];
      if (hasV23Score) {
        hourlySeries.push([asset === "btc" ? h.v23Score : h.ethV23Score, asset === "btc" ? "v23 分数" : "v23 研究分数", colors.v23, false],
          [asset === "btc" ? h.v23Threshold : h.ethV23Threshold, h.v23RecoveryThreshold ? "v23 停买阈值" : "v23 模型阈值", "#8c5e30", true]);
        if (asset === "btc" && h.v23RecoveryThreshold) {
          hourlySeries.push([h.v23RecoveryThreshold, "v23 恢复阈值", "#bc852f", true]);
        }
      }
      const leftHour = Math.max(0, Math.floor((lo - h.start) / h.step));
      const rightHour = Math.min(h.count - 1, Math.floor((hi - h.start) / h.step));
      const hourlyIndices = mergeIndices(hourlySeries.map(([series, , , threshold]) => {
        if (!threshold) return sample(leftHour, rightHour, i => series[i], budget);
        const changes = [];
        for (let i = leftHour; i <= rightHour; i++) if (i === leftHour || i === rightHour || series[i] !== series[i - 1]) changes.push(i);
        return changes;
      }));
      for (const [series, name, color, threshold] of hourlySeries) {
        const fn = i => series[i], ix = hourlyIndices;
        line(name, ix, i => h.start + i * h.step, fn, rowOf(4, name.startsWith("v22") ? "v22" : "v23"), color,
          {dash: threshold ? "dot" : name.startsWith("v22") ? "solid" : "dash", shape: "hv", format: ".3f",
            width: !threshold && !separate && name.startsWith("v22") ? 2.8 : 1.6, group: name.startsWith("v22") ? "v22" : "v23"});
        const tailTime = h.start + rightHour * h.step;
        if (ix.length && tailTime < hi) {
          const trace = traces[traces.length - 1];
          trace.x.push(wall(hi)); trace.y.push(series[rightHour]);
        }
      }
      const protection = protectionFor(asset);
      const css = getComputedStyle(graph);
      const colorFor = name => css.getPropertyValue(name).trim();
      for (const [row, tag] of versions.entries()) {
        const layer = tag + "Risk";
        const windows = protectionWindows(protection[tag], protection.v22, lo, hi);
        const traceName = tag + " 保护期";
        const trackColor = colorFor("--" + tag + "-risk");
        const addedColor = colorFor("--v23-extra");
        traces.push({type: "bar", orientation: "h", name: traceName, xaxis: "x", yaxis: "y2",
          legendgroup: layer, visible: state.layers[layer],
          base: windows.map(w => wall(w.start)), x: windows.map(w => (w.end - w.start) * 1000),
          y: windows.map(() => 1 - row), width: lifecycleMode ? .30 : .58,
          marker: {color: windows.map(w => w.added ? addedColor : trackColor)},
          customdata: windows.map(w => [w.start, displayTime(w.start), displayTime(w.end),
            w.added ? "v23 新增覆盖" : tag === "v23" ? "沿用 v22 保护" : "v22 原生保护"]),
          hovertemplate: "%{customdata[3]}<br>%{customdata[1]} 至 %{customdata[2]}<extra></extra>"});
        if (!state.layers[layer]) continue;
        const domains = ["y domain"];
        if (tag === "v22" || hasV23Score) domains.push(panel(rowOf(4, tag)) + " domain");
        for (const w of windows) {
          const fill = tag === "v22" ? "rgba(50,104,168,.12)" : w.added ? "rgba(210,131,45,.19)" : "rgba(210,131,45,.10)";
          for (const domain of domains) {
            shapes.push({name: traceName, type: "rect", xref: "x", yref: domain,
              x0: wall(w.start), x1: wall(w.end), y0: 0, y1: 1, line: {width: 0}, fillcolor: fill, layer: "below"});
          }
        }
      }
      for (const tag of versions) {
        for (const kind of ["exit", "recovery"]) {
          const marks = lifecycle.filter(m => m.variant === tag && m.action === kind);
          if (!marks.length) continue;
          const exiting = kind === "exit";
          const name = tag + (exiting ? " 清仓" : " 恢复交易");
          const lane = (tag === "v22" ? 1 : 0) + (exiting ? .32 : -.32);
          traces.push({name, type: "scatter", mode: "markers", xaxis: "x", yaxis: "y2",
            meta: "lifecycle", legendgroup: kind, visible: state.layers[kind],
            x: marks.map(m => wall(m.ts)), y: marks.map(() => lane),
            customdata: marks.map(m => [m.ts, displayTime(m.ts), lifecycleAction(m), lifecycleReason(m),
              m.qty ? num(m.qty, 8) + " " + asset.toUpperCase() + " · " + num(m.price) + " " + unit()
                : exiting ? "核验余量 " + num(m.residual, 8) + " " + asset.toUpperCase() : "恢复时无建仓成交",
              lifecycleRelated(m)]),
            marker: {symbol: marks.map(m => exiting ? (m.qty ? "triangle-down" : "triangle-down-open") : "triangle-up"),
              size: 11, color: colors[tag], line: {width: 1, color: marks.map(m => exiting && !m.qty ? colors[tag] : "#fff")}},
            hovertemplate: tag + " %{customdata[2]} · %{customdata[1]}<br>%{customdata[3]}<br>%{customdata[4]}<br>%{customdata[5]}<extra></extra>"});
        }
      }
      if (sales.length) traces.push({name: action === "confirm" ? "v23 确认后模拟退出" : "v23 模拟退出", type: "scatter", mode: "markers", xaxis: "x", yaxis: "y",
        legendgroup: "exit", visible: state.layers.exit,
        x: sales.map(s => wall(s.ts)), y: sales.map(s => s.price), customdata: sales.map(s => [s.qty, s.fee]),
        marker: {symbol: "triangle-down", size: 13, color: "#9c4812", line: {width: 1.2, color: "white"}},
        hovertemplate: "模拟卖出 %{customdata[0]:.5f} BTC<br>成交价 %{y:,.2f}<br>手续费 %{customdata[1]:.4f} " + unit() + "<extra></extra>"});
      if (pauses.length) traces.push({name: "v23 暂停加仓生效", type: "scatter", mode: "markers", xaxis: "x", yaxis: "y",
        legendgroup: "exit", visible: state.layers.exit, x: pauses.map(e => wall(e.ts)), y: pauses.map(e => e.price),
        marker: {symbol: "square", size: 10, color: "#9c4812", line: {width: 1.2, color: "white"}},
        hovertemplate: "新增暂停加仓<br>该根开盘价 %{y:,.2f} " + unit() + "<extra></extra>"});
      const narrow = width < 650;
      const metrics = [basis + "权益 · " + unit(), basis + "区间回撤 · %",
        asset.toUpperCase() + " 持仓市值 · " + unit(), asset.toUpperCase() + (hasV23Score ? " 风险分数与阈值" : " v22 风险概率与阈值")];
      const headers = ["市场价格 · " + market(), lifecycleMode ? "保护期、清仓与恢复" : "模型保护时段", ...metrics.flatMap((m, i) => {
        if (!separate || (i === 3 && !hasV23Score)) return [m];
        return ["v22　" + m, "v23　" + m + (i === 3 && asset === "eth" ? "（研究观察）" : "")];
      })];
      const trackShare = lifecycleMode ? .102 : separate ? .055 : .084;
      const regularStride = (1 - trackShare) / (headers.length - 1);
      let upper = 1;
      const axes = headers.map((_, i) => {
        const stride = i === 1 ? trackShare : regularStride;
        const top = upper - Math.min(.020, stride * .20);
        upper -= stride;
        return [upper + .009, top];
      });
      const sharedRanges = new Map();
      if (separate) {
        for (let metric = 1; metric <= 4; metric++) {
          const pair = [rowOf(metric, "v22"), rowOf(metric, "v23")];
          let min = Infinity, max = -Infinity;
          for (const trace of traces.filter(t => pair.map(panel).includes(t.yaxis))) {
            for (const value of trace.y) { min = Math.min(min, value); max = Math.max(max, value); }
          }
          if (!Number.isFinite(min) || !Number.isFinite(max)) continue;
          const pad = Math.max((max - min) * .055, Math.abs(max) * .00005, .0001);
          const bounds = metric === 4 ? [-.03, 1.03] : metric === 2 || metric === 3 ? [0, max + pad] : [min - pad, max + pad];
          pair.forEach(r => sharedRanges.set(r, bounds));
        }
      }
      const annotations = headers.map((text, i) => ({text, xref: "paper", yref: "paper", x: 0, y: axes[i][1] + .007,
        xanchor: "left", yanchor: "bottom", showarrow: false, font: {size: narrow ? 12 : 14,
          color: text.startsWith("v22") ? colors.v22 : text.startsWith("v23") ? colors.v23 : colors.text}}));
      const layout = {autosize: true, height: separate ? (narrow ? 1580 : 1740) : (narrow ? 930 : 1040), dragmode: "zoom", hovermode: "x unified",
        paper_bgcolor: "white", plot_bgcolor: "white", font: {family: "Arial, Microsoft YaHei, sans-serif", size: narrow ? 10 : 12, color: colors.text},
        margin: {l: narrow ? 51 : 74, r: narrow ? 14 : 30, t: 45, b: 61},
        hoverlabel: {namelength: -1}, shapes, annotations, showlegend: false, barmode: "overlay",
        xaxis: {type: "date", range: [wall(lo), wall(hi)], anchor: panel(headers.length), domain: [0, 1], showgrid: false,
          nticks: narrow ? 4 : 8, tickformat: hi - lo <= 6 * 86400 ? "%m/%d %H:%M" : "%m/%d",
          hoverformat: "%Y-%m-%d %H:%M", title: {text: "台北时间"}, showspikes: true, spikemode: "across", spikecolor: "#94a3b8", spikethickness: 1}};
      axes.forEach((domain, i) => {
        const row = i + 1;
        const axis = {domain, anchor: "x", fixedrange: true, gridcolor: colors.grid, zeroline: false, nticks: 4,
          rangemode: row >= rowOf(2, "v22") && row <= rowOf(3, "v23") ? "tozero" : "normal"};
        if (row === 2) Object.assign(axis, {type: "linear", range: [-.5, 1.5], tickvals: [0, 1], ticktext: ["v23", "v22"]});
        if (sharedRanges.has(row)) axis.range = sharedRanges.get(row);
        if (!separate && row === rowOf(4, "v22")) axis.range = [-.03, 1.03];
        layout[row === 1 ? "yaxis" : "yaxis" + row] = axis;
      });
      const config = {responsive: true, displaylogo: false, scrollZoom: false, doubleClick: false,
        modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d", "resetScale2d", "pan2d"],
        toImageButtonOptions: {filename: "v23_" + strategy + "_" + asset + "_" + state.period, format: "png"}};
      await Plotly.react(graph, traces, layout, config);
      readBar(cursorIndex);
      if (!ready) {
        graph.on("plotly_relayout", ev => {
          if (ev["xaxis.autorange"] === true) return setPreset("full");
          const r = ev["xaxis.range"] || [ev["xaxis.range[0]"], ev["xaxis.range[1]"]];
          if (r[0] != null && r[1] != null) setBounds(wallToUnix(r[0]), wallToUnix(r[1]));
        });
        graph.on("plotly_doubleclick", () => { setPreset("full"); return false; });
        graph.on("plotly_click", e => {
          const point = e.points?.[0];
          if (point?.x == null) return;
          const marked = point.data.meta === "lifecycle";
          const stamp = point.data.type === "bar" || marked ? point.customdata?.[0] : wallToUnix(point.x);
          if (Number.isFinite(stamp)) {
            readBar((stamp - D.start) / D.step + (marked ? 1 : 0));
            el("bar-reader").open = true;
          }
        });
        ready = true;
      }
      status.hidden = true;
    }
    el("tabs").addEventListener("click", e => {
      const b = e.target.closest("button[data-strategy]"); if (!b) return;
      Object.assign(state, {strategy: b.dataset.strategy, asset: b.dataset.asset}); repaint();
    });
    el("quick").addEventListener("click", e => {const b = e.target.closest("button[data-period]"); if (b) setPreset(b.dataset.period);});
    opts.addEventListener("change", () => setPreset(opts.value));
    el("cost").addEventListener("change", e => { state.cost = Number(e.target.value); repaint(); });
    el("scope").addEventListener("change", e => { state.scope = e.target.value; repaint(); });
    el("layout-mode").addEventListener("change", e => { state.layoutMode = e.target.value; repaint(); });
    legend.addEventListener("click", e => {
      const button = e.target.closest("button[data-layer]");
      if (!button) return;
      const layer = button.dataset.layer;
      state.layers[layer] = !state.layers[layer];
      syncLegend();
      repaint();
    });
    riskToggle.addEventListener("change", () => {
      state.layers.v22Risk = state.layers.v23Risk = riskToggle.checked;
      syncLegend();
      repaint();
    });
    el("reset").addEventListener("click", () => setPreset("full"));
    el("bar-index").addEventListener("input", e => readBar(Number(e.target.value)));
    el("sale-rows").addEventListener("click", e => {
      const button = e.target.closest("button[data-ts]"); if (!button) return;
      const ts = Number(button.dataset.ts); setBounds(ts - 86400, ts + 86400); graph.scrollIntoView({block: "start"});
    });
    if (D.octoberGaps) {
      const detail = el("october-gaps");
      detail.hidden = false; detail.open = true;
      const body = el("gap-rows");
      body.innerHTML = D.octoberGaps.map((gap, index) =>
        "<tr><td><button class='event-jump' data-gap='" + index + "'>" +
        displayTime(gap.start) + " 至 " + displayTime(gap.end) + "</button></td><td>" + num(gap.prior_clear_hours, 0) +
        " 小时</td><td>" + num(gap.covered_hours, 0) + " 小时</td><td>" + num(gap.uncovered_hours, 0) + " 小时</td></tr>").join("");
      body.addEventListener("click", e => {
        const button = e.target.closest("button[data-gap]");
        if (!button) return;
        const gap = D.octoberGaps[Number(button.dataset.gap)];
        Object.assign(state, {asset: "btc", layers: {...state.layers, v22Risk: true, v23Risk: true}});
        setBounds(gap.start - 43200, gap.end + 43200);
        graph.scrollIntoView({block: "start"});
        repaint();
      });
    }
    let lastWidth = 0, resizeTimer = null;
    new ResizeObserver(entries => {
      const width = Math.round(entries[0].contentRect.width);
      if (Math.abs(width - lastWidth) < 4) return;
      lastWidth = width; clearTimeout(resizeTimer);
      if (ready) resizeTimer = setTimeout(repaint, 150);
    }).observe(graph);
    repaint();
  } catch (err) {
    status.hidden = false; status.textContent = "报告数据未能打开：" + err.message; console.error(err);
  }
})();
