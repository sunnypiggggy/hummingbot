"""Private-chat navigation and receipts for the shared Stock trading desk."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from management_bot.stock_desk import (
    ACTIONS, ROUND_BUY_DISPATCH, RULES, RULE_OPERATIONS, STATES, number, order_input, rows,
)


def intent_page(item):
    action, p, preview = item["action"], item["payload"], item["preview"]
    if action in RULES or action in RULE_OPERATIONS:
        return rule_receipt(item)
    original = preview.get("target_terms") or {}
    target = original or preview.get("ledger") or preview.get("request_payload") or preview
    order_type = p.get("order_type") or p.get("entry_order_type")
    scope = (
        "正式开市（RTH）"
        if order_type == "MARKET"
        else "盘前、正常及盘后" if order_type == "LIMIT" else "按当前运行规则"
    )
    lines = [
        f"{item['mode']} · {ACTIONS[action]} · {STATES[item['state']]}",
        f"意向编号 {item['id']}",
        f"股票 {p.get('symbol') or target.get('symbol') or '待核对'}",
        f"方向 {p.get('side') or {'position':'BUY','reduce':'SELL','close':'SELL','adopt':'纳管'}.get(action,'撤销')}",
        f"执行时段 {preview.get('target_session') or scope}",
        f"当前时段 {field(preview.get('market') or {},'market_phase')}",
    ]
    if item["mode"] == "SHADOW":
        lines.append("本次为只读预检；切换到实盘后需重新预检并确认。")
    elif action == "adopt":
        lines.append("确认后该批股票按指定退出规则管理，触发时可以提交实盘卖单。")
    if p.get("quote_budget") is not None:
        lines.append("固定 USDC 买入预算，激活时按最新卖一计算股数。")
    if action in {"reduce", "close"}:
        lines.append(
            f"该批次持有 {preview.get('managed_total','—')} 股 · 可用 {preview.get('managed_available','—')} 股"
        )
    if action == "close":
        lines.append("范围为此批次执行时剩余的全部股数。")
    q = preview.get("quote") or {}
    lines.append(f"预检买一 / 卖一 {field(q,'bidPrice','bid')} / {field(q,'askPrice','ask')} USD")
    if (preview.get("market") or {}).get("quote_fresh") is False:
        lines.append("Runtime 当前未确认行情新鲜度。")
    if action in {"cancel_schedule", "pause"}:
        lines.append(
            f"原委托 {field(original,'side')} · {field(original,'order_type')} · {field(original,'amount')} 股"
        )
        if original.get("order_type") == "LIMIT":
            lines.append(f"原委托限价 {field(original,'price')} USD/股")
    if preview.get("entry_mark") is not None:
        lines.append(f"纳管参考价 {preview['entry_mark']} USDC/股")
    for k, label in (
        ("target", "目标编号"),
        ("id", "委托编号"),
        ("amount", "股数"),
        ("quote_budget", "预算（USDC）"),
        ("price", "限价（USD）"),
        ("entry_price", "入场价（USD）"),
        ("cost_basis", "每股成本（USDC）"),
        ("stop_loss", "止损比例"),
        ("take_profit", "止盈比例"),
        ("time_limit", "持仓期限（秒）"),
        ("trailing_activation", "追踪启动比例"),
        ("trailing_delta", "追踪回撤比例"),
    ):
        value = p.get(
            k,
            (
                original.get(k)
                if k in {"stop_loss", "take_profit", "time_limit", "trailing_activation", "trailing_delta"}
                else None
            ),
        )
        if value is not None:
            lines.append(f"{label} {value}")
    if item["state"] == "READY":
        expiry = datetime.fromtimestamp(item["expires"], timezone.utc)
        lines.append(f"确认截止 {expiry:%H:%M:%S} UTC")
    result = item.get("result") or {}
    if (result.get("ledger") or {}).get("status"):
        lines.append("执行记录 " + str(result["ledger"]["status"]))
    if action == "cancel_schedule" and (result.get("schedule") or {}).get("status") == "ACTIVE":
        lines.append("计划已激活，本次未撤销。请从活动订单查看。")
    if result.get("reason"):
        lines.append(str(result["reason"])[:350])
    if result.get("schedule_id"):
        lines.append("计划编号 " + str(result["schedule_id"]))
    for fill in (item.get("fills") or [])[:6]:
        lines.append(
            f"{fill['side']} · {fill['status']} · 已成交 {fill['quantity']} 股"
            f" · 成交额 {fill['notional']} USDC · 手续费 {fill['fees']} USDC"
        )
    buttons = []
    if item["state"] == "READY":
        buttons.append([(f"确认{item['mode']} · {ACTIONS[action]}", "d:confirm:" + item["id"])])
    if action == "cancel_schedule" and (result.get("schedule") or {}).get("status") == "ACTIVE":
        buttons.append([("活动订单", "s:positions")])
    buttons.append([("按原编号核对", "d:view:" + item["id"]), ("返回交易意向", "d:intents")])
    return "\n".join(lines), buttons


def field(row, *keys):
    return next((str(row[k]) for k in keys if row.get(k) is not None), "—")


def rule_receipt(item):
    action, p = item["action"], item["payload"]
    result = item["result"] or {}
    preview = item["preview"]
    terms = preview.get("request", preview.get("terms", preview)) if action in RULE_OPERATIONS else p
    key = item["id"]
    session_label = "盘中" if terms.get("session") == "RTH" else "24 小时"
    parallel = terms.get("buy_dispatch") == "PARALLEL_LIMITS"
    text = [f"{item['mode']} · {ACTIONS[action]} · {STATES[item['state']]}",
            f"意向 {key} · {terms.get('symbol','—')} · {session_label}"]
    if action in RULE_OPERATIONS:
        text.append("目标编号 "+p["target"])
    if action == "round_close":
        state = result if result.get("id") else preview
        chart = state.get("projection") or {}
        remaining = "待核对" if chart.get("accounting_verified") is False else field(state, "qty")
        text.append(f"本轮待卖股数 {remaining}")
        if item["state"] == "READY":
            text.append("确认后停止补仓，核清本轮挂单，再按合资格盘口限价卖出本轮剩余股数。撤单期间的新成交计入最终股数。")
    elif "first_drop" in terms:
        if parallel:
            budget = int(terms["first_amount"]) + int(terms["adds"]) * int(terms["add_amount"])
            text += [f"买入方式 {ROUND_BUY_DISPATCH['PARALLEL_LIMITS']} · 整组预留上限 {budget} USDC（含费）",
                     f"首买限价低于基准 {terms['first_drop']}% · 预算 {terms['first_amount']} USDC。",
                     f"补仓限价每档再低 {terms['spacing']} 个百分点 · 每档 {terms['add_amount']} USDC · 共 {terms['adds']} 档。"]
        else:
            text += [f"首个可用卖一锁定后，跌 {terms['first_drop']}% 买 {terms['first_amount']} USDC。",
                     f"此后每跌 {terms['spacing']} 个百分点补 {terms['add_amount']} USDC，最多 {terms['adds']} 次。"]
        text.append(("扣费后净赚 " + str(terms["take_value"]) + " USDC" if terms["take_mode"]=="NET" else
                     "较本轮含费均价上涨 "+str(terms["take_value"])+"%")+" 时卖出本轮股数。跨日沿用基准。")
    elif "side" in terms:
        buy=terms["side"]=="BUY"
        text += [("买入 · 含费预算 "+str(terms.get("quote_budget"))+" USDC" if buy else "卖出 "+str(terms.get("shares"))+" 股"),
                 f"首个可用{'卖一' if buy else '买一'} × (1 {int(terms.get('offset_pct',0)):+d}%) · 当交易日有效"]
    if item["state"]=="READY":
        text += ["确认后锁定首个合资格卖一。资金及交易规则核对通过后，合资格买入限价单按整组排队。"
                 if parallel and action == "session_round" else "确认后开市查价并依规则提交，缺少有效盘口时等待。",
                 "确认截止 "+local_time(item["expires"]*1000)]
    indicative = preview.get("indicative_bid" if terms.get("side") == "SELL" else "indicative_ask")
    if indicative is not None and item["state"] in {"READY","PREVIEW_ONLY"}:
        text.append(f"预检参考 {indicative} USDC/股 · 确认后重新查价")
    locked_at = result.get("anchor_at_ms") or result.get("quote_at_ms")
    if locked_at:
        text.append("基准盘口时间 "+local_time(locked_at))
    for k, label in (("state","执行状态"),("anchor","首个可用对手价"),("locked_price","锁定限价"),
                     ("target_trading_date","目标交易日"),("next_buy_price","下档买价"),
                     ("next_budget","下档含费预算（USDC）"),
                     ("quantity","委托股数"),("target_price","本轮止盈价"),("qty","本轮持有股数"),
                     ("exchange_order_id","币安委托"),("cumulative_base","累计成交股数"),("cumulative_fee","实际费用")):
        if result.get(k) is not None:
            text.append(f"{label} {result[k]}")
    projection = result.get("projection") or {}
    if projection.get("accounting_verified") is True and projection.get("buy_cost") is not None:
        text.append(f"本轮含费买入 {projection['buy_cost']} USDC")
        try:
            bought = sum(
                (number(level.get("filled_qty"), "成交股数") for level in projection.get("levels", [])
                 if level.get("basis") == "ACTUAL"),
                Decimal(0),
            )
            if bought:
                cost = number(projection["buy_cost"], "含费成本")
                text.append(f"本轮买入均价 {cost / bought:.2f} USDC/股")
        except ValueError:
            pass
    if result.get("reason"):
        text.append(str(result["reason"])[:300])
    for child in (result.get("children") or [])[-3:]:
        text.append(f"{child['day']} · {'买入' if child['side']=='BUY' else '卖出'} · "
                    f"限价 {child['price']} · 已成 {child['cumulative_base']} 股 · "
                    f"{child.get('exchange_order_id') or child['id']}")
    buttons = []
    if item["can_confirm"]:
        buttons.append([(f"确认{item['mode']} · {ACTIONS[action]}", "d:confirm:"+key)])
    if action in RULES and result.get("id") and item["state"] in {"QUEUED","ACCEPTED","PARTIAL","UNKNOWN"}:
        if action=="session_order":
            buttons.append([("撤销委托余量","d:ruleop:session_cancel:"+key)])
        else:
            if not result.get("stop_buys"):
                buttons.append([("停止后续买入","d:ruleop:round_stop:"+key)])
            if not result.get("force_close") and result.get("state")!="COMPLETED":
                buttons.append([("强制平仓","d:ruleop:round_close:"+key)])
            if result.get("state")=="PAUSED" and not result.get("stop_buys"):
                buttons.append([("恢复观察","d:ruleop:round_resume:"+key)])
    buttons.append([("查询订单状态","d:view:"+key),("返回意向","d:intents")])
    return "\n".join(text),buttons


def rule_editor(bot, data, user_id, chat_id, message_id):
    parts=data.split(":")
    if parts[1]=="ruleop":
        _,_,op,target=parts
        if op not in RULE_OPERATIONS:
            raise ValueError("未知操作")
        return intent_page(bot.stock_desk.prepare(bot.stocks,user_id,op,{"target":target}))
    if parts[1]=="rule":
        action=parts[2]
        if action not in RULES:
            raise ValueError("未知交易类型")
        session=bot.store.create_session(user_id,chat_id,action,message_id)
        sid=session["session_id"]
        symbols=bot._enabled_symbols()
        return "选择交易股票", [[(v,f"d:rf:{sid}:symbol:{v}") for v in symbols[i:i+3]]
                                 for i in range(0,len(symbols),3)]+[[("返回","m:stock")]]
    _,_,sid,name,value=parts
    session=bot.store.get_session(sid)
    if not session or (session["user_id"],session["chat_id"],session["message_id"])!=(user_id,chat_id,message_id) or session["flow"] not in RULES:
        raise ValueError("设置已过期，请重新选择")
    action=session["flow"]
    values={"session":["RTH","24H"],"side":["BUY","SELL"],"offset_pct":[-5,-3,-2,-1,0,1,2,3,5],
            "first_drop":[1,2,3,5],"first_amount":[50,100,200,300],"spacing":[1,2,3,5],
            "adds":[0,1,2,3],"add_amount":[50,100,200,300],"take_mode":["NET","PERCENT"],
            "buy_dispatch":list(ROUND_BUY_DISPATCH)}
    defaults={"session":"24H","side":"BUY","amount":"100","offset_pct":"0","first_drop":"2","first_amount":"100",
              "spacing":"3","adds":"2","add_amount":"50","take_mode":"NET","take_value":"10",
              "buy_dispatch":"PARALLEL_LIMITS"}
    form={**defaults,**session["payload"]}
    values["amount"]=[50,100,200,300] if form["side"]=="BUY" else [0.25,0.5,1,2]
    values["take_value"]=[5,10,20,50] if form["take_mode"]=="NET" else [1,2,3,5]
    labels={"session":"时段","side":"方向","amount":"含费预算" if form["side"]=="BUY" else "卖出股数","offset_pct":"偏移 %",
            "first_drop":"首跌 %","first_amount":"首买 USDC","spacing":"档距","adds":"补仓次数",
            "add_amount":"每档 USDC","take_mode":"止盈方式","take_value":"目标","buy_dispatch":"买入方式"}
    display={**ROUND_BUY_DISPATCH,"NET":"净赚 USDC","PERCENT":"均价涨幅 %","RTH":"盘中","24H":"24 小时"}
    keys=("session","side","amount","offset_pct") if action=="session_order" else ("session","buy_dispatch","first_drop","first_amount","spacing","adds","add_amount","take_mode","take_value")
    if name=="symbol" and value in bot._enabled_symbols():
        form["symbol"]=value
    elif name=="edit" and value in keys:
        return labels[value], [[(display.get(v,str(v)),f"d:rf:{sid}:{value}:{v}") for v in values[value][i:i+3]]
                            for i in range(0,len(values[value]),3)]
    elif name in keys and value in [str(v) for v in values[name]]:
        form[name]=value
        if name=="side":
            form["amount"]="100" if value=="BUY" else "1"
        if name=="take_mode":
            form["take_value"]="10" if value=="NET" else "3"
    elif name=="preview":
        payload=order_input(bot.stocks,action,form)
        intent=bot.stock_desk.prepare(bot.stocks,user_id,action,payload,key="r-"+sid)
        bot.store.delete_session(sid)
        return intent_page(intent)
    else:
        raise ValueError("选择无效，请重新打开")
    bot.store.update_session(sid,payload=form)
    buttons=[(labels[k]+" "+display.get(form[k],form[k]),f"d:rf:{sid}:edit:{k}") for k in keys]
    return (form["symbol"]+" · "+ACTIONS[action],
            [buttons[i:i+2] for i in range(0,len(buttons),2)]+[[("预检","d:rf:"+sid+":preview:-"),("返回","m:stock")]])


def local_time(value):
    try:
        return datetime.fromtimestamp(float(value) / 1000, timezone(timedelta(hours=8))).strftime(
            "%Y-%m-%d %H:%M:%S UTC+8"
        )
    except (TypeError, ValueError, OSError, OverflowError):
        return str(value or "—")


def browse(bot, name, page=0):
    owner, client = bot.settings.admin_user_id, bot.stocks
    bottom = [[("返回美股菜单", "m:stock")]]
    if name == "intents":
        items = bot.stock_desk.recent(owner)
    elif name == "account":
        snapshot = client.account_positions()
        if snapshot.get("status") != "fresh":
            return "币安账户持仓数据不可用\n" + field(snapshot, "reason", "status"), bottom
        items = rows(snapshot)
    elif name == "managed":
        items = rows(client.positions())
    elif name in {"open", "orders", "trades"}:
        items = rows(client.history(name))
    elif name in {"4h", "24h", "7d"}:
        p = client.performance(name)
        return (
            f"账户权益 · {name}\n权益 {field(p,'equity')} USDC\n区间权益变化 {field(p,'window_equity_change')} USDC"
            f"\n变化率 {field(p,'window_return_pct')} %\n数据状态 {field(p,'status')}"
            f"\n账户范围 {field(p,'scope')}\n采集时间 {local_time(p.get('observed_at_ms'))}",
            [[(w, "d:b:" + w + ":0") for w in ("4h", "24h", "7d")]] + bottom,
        )
    else:
        raise ValueError("未知清单")
    titles = {
        "intents": "交易意向",
        "account": "币安账户持仓",
        "managed": "已纳管批次",
        "open": "未结委托",
        "orders": "订单历史",
        "trades": "逐笔成交",
    }
    last = max(0, (len(items) - 1) // 6)
    page = max(0, min(last, page))
    lines, buttons = [f"{titles[name]} · 第 {page+1}/{last+1} 页"], []
    if name == "account":
        lines += [f"来源 {field(snapshot,'source')} · 采集 {local_time(snapshot.get('observed_at_ms'))}"]
    for row in items[page * 6 : page * 6 + 6]:
        symbol = field(row, "symbol", "asset")
        if name == "intents":
            title = f"{row['mode']} {ACTIONS[row['action']]} {STATES[row['state']]} · {row['id']}"
            buttons.append([(title, "d:view:" + row["id"])])
        elif name == "account":
            lines.append(
                f"{symbol} · 总持有 {field(row,'total')} 股 · 可用 {field(row,'available','free')} 股"
                f" · 锁定 {field(row,'locked')} · 冻结 {field(row,'freeze')} · 提取中 {field(row,'withdrawing')}"
            )
            buttons.append([("逐笔纳管 " + symbol, "d:adopt:" + symbol)])
        elif name == "managed":
            lines.append(
                f"{symbol} · {field(row,'owner_id','executor_id')}\n持有 {field(row,'total_base','total')} 股 · 可用 {field(row,'available_base','available')} 股"
            )
        else:
            lines.append(
                f"{symbol} {field(row,'side')} · {field(row,'orderId','order_id','id','tradeId')}"
                f"\n{field(row,'status','orderStatus')} · {field(row,'quantity','qty','filledQty','executedQty')} 股"
                f" · 价格 {field(row,'price','avgFilledPrice','limitPrice')} USD"
            )
            if name == "trades":
                lines.append(
                    f"成交编号 {field(row,'executionId','tradeId')} · {local_time(row.get('executionAt'))}"
                )
    if not items:
        lines.append("当前没有记录。")
    if last:
        buttons.append(
            [("上一页", f"d:b:{name}:{max(page-1,0)}"), ("下一页", f"d:b:{name}:{min(last,page+1)}")]
        )
    return "\n".join(lines), buttons + bottom


def adopt_input(bot, session, text):
    vals = [v.strip() for v in text.split(",")]
    if len(vals) not in {4, 5, 7}:
        raise ValueError("请按提示输入股数、每股成本、止损%、天数，可选止盈%和追踪条件")
    form = dict(
        zip(
            (
                "amount",
                "cost_basis",
                "stop_loss",
                "days",
                "take_profit",
                "trailing_activation",
                "trailing_delta",
            ),
            vals,
        )
    )
    form["symbol"] = session["payload"]["symbol"]
    p = order_input(bot.stocks, "adopt", form)
    item = bot.stock_desk.prepare(bot.stocks, session["user_id"], "adopt", p)
    bot.store.delete_session(session["session_id"])
    return intent_page(item)
