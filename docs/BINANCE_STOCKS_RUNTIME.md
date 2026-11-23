# Binance Stocks 专用 Executor Runtime

## 1. 安全定位

`binance-stocks-runtime` 是单一、独立的美股执行容器。它复用 Hummingbot API 的
`ExecutorService`，但不复用加密资产的 Binance connector、机器人状态或数据库。

- 仅允许 `binance_stocks`。
- 仅允许 `order_executor` 和 `position_executor`。
- REST 只绑定 OCI `127.0.0.1:8001`，通过独立 Basic Auth + SSH 隧道访问。
- PostgreSQL 复用现有实例，但使用独立数据库 `hummingbot_stocks`。
- 不挂载 Docker socket，不具备创建 Grid/DCA/其他机器人容器的能力。
- 原始 `/trading`、账户写入、持仓记录删除、Grid/DCA 等接口全部由中间件禁止。

系统不会调用 Binance 免责声明签署接口。实盘必须同时满足 `LIVE`、显式授权和
`disclaimer_confirmed=true`。Shadow 只返回验证结果；Paper 会执行完整的本地模拟成交，
但不会产生 Binance 经济订单。

## 2. 账户查询与归属口径

`GET /stocks/account-positions` 读取资金钱包的签名余额快照，返回 `EQ_` 标的的可用、
锁定、冻结、转出中股数和采集时间。快照不可用时返回 `items: null`。
`GET /stocks/managed-positions` 提供按机器人归属批次记录的股数。

`ManagedLedgerEquityPositionProvider` 不是 Binance 全账户持仓接口。它只证明：

1. 请求 ID 已写入本容器 PostgreSQL；
2. connector 生成的 `clientOrderId` 使用 `x-HBSTK` 前缀；
3. Binance 确认成交增量属于该请求；
4. SELL 数量来自相同管理批次或 OrderExecutor 的未分配管理库存。

状态始终显示：

```text
position_source=managed_ledger_non_authoritative
external_positions_unknown=true
```

账户已有股票默认属于外部库存。用户可用 `POST /stocks/adoptions/preview` 预检，
再用 `POST /stocks/adoptions` 单笔纳管。确认份额以资金钱包可用量、挂单和已归属库存为上限。
纳管在账本中登记库存转入，配置的止损、止盈及计时由只退出的仓位执行器接续管理。
外部成交仍锁存新增 BUY。无法核对的历史记录会暂停新增 BUY，已核实归属的退出继续受
卖出预留和资金钱包可用量限制。

实盘经济操作使用 `X-Stock-Expected-Mode: LIVE` 绑定预检模式。账户估值由后台采样，
`GET /stocks/account-performance?window=4h|24h|7d` 返回 Funding USDC 加正股估值及区间权益变动。
账户资金划转未核对时，权益变动不作为交易收益率。

## 3. 风险限制

| 限制 | 行为 |
|---|---|
| 单次订单/开仓 | 运行限额默认 500 USDC |
| 单标的敞口 | 运行限额默认 1000 USDC，并且不得超过该 ticker 的白名单限额 |
| 管理敞口 | 管理持仓 MTM + 未成交 BUY 本金不超过 2000 USDC |
| 日内净亏损 | Binance `tradingDate` 内达到 200 USDC 后只阻止新增 BUY |
| SELL | 只能使用本容器账本可用份额；不允许做空 |
| 费用 | 仅 USDC；不使用 BNB |

默认白名单为 `AAPL/TSLA/SPY/QQQ`。`exchangeInfo` 中的其他直接美股/ETF仍可查询，需先经
`/stocks/whitelist/{symbol}` 显式启用后才允许新增 BUY。删除或禁用白名单只阻止新增 BUY，
不会删除账本，也不会阻止已有管理仓位的保护性退出。不存在独立硬上限：
`operator_limits`是唯一运行限额来源，修改后无需重启；最终可设置范围取决于可信PAPER权益
（未来LIVE为Funding USDC与本容器管理持仓MTM）。费用不占用本金/持仓限额，只参与资金
充足性检查。日亏损门不会阻止撤单、SELL、止损、时间退出或追踪止盈。

## 4. Executor 请求

所有创建请求必须提供稳定 `id`。超时重试必须复用同一 ID；同一 ID 配置不同会被拒绝。

### OrderExecutor LIMIT

```json
{
  "account_name": "stocks_managed",
  "controller_id": "stocks-runtime",
  "executor_config": {
    "id": "order-aapl-20260821-01",
    "type": "order_executor",
    "connector_name": "binance_stocks",
    "trading_pair": "AAPL-USDC",
    "side": "BUY",
    "amount": "0.25",
    "price": "220.00",
    "execution_strategy": "LIMIT"
  }
}
```

此入口的固定价格 LIMIT 使用 `EXTENDED + DAY`。市价买入用 10 秒内的卖一将股数换算为币安的 `notional`。市价卖出使用 `quantity`。市价单仅在正常盘执行。

### 24 小时首报价限价单与单轮策略

Telegram 私聊和 Mini App 使用相同意向编号。普通单预检使用 `POST /stocks/session-orders/preview`，确认使用 `POST /stocks/session-orders`。买入授权含费预算，卖出授权归属股数。确认后首次合资格卖一或买一决定基准，按百分比偏移计算限价并对齐交易价位。发送前再次查询盘口并核对时段、方向、限价范围及预留。休市或报价失效时继续等待，未提交的普通单在目标交易日结束时到期。到达币安的委托使用 `tradingSession=24H`、`timeInForce=DAY`。查询 `GET /stocks/session-orders/{id}` 可读取锁价、原客户订单号、币安编号与成交进度。

单轮策略使用 `/stocks/session-rounds/preview` 预检，`POST /stocks/session-rounds` 确认，`GET /stocks/session-rounds/{id}` 查看原轮次。首个合资格卖一锁定整轮档位，各档触发时才预留资金。跨日先核对旧子单的最终成交、费用及可用余量，再续用本档剩余预算或本轮剩余股数。回执不确定时，系统按原客户订单号查证。再次运行须建立新的轮次编号。

### PositionExecutor

```json
{
  "account_name": "stocks_managed",
  "controller_id": "stocks-runtime",
  "executor_config": {
    "id": "position-aapl-20260821-01",
    "type": "position_executor",
    "connector_name": "binance_stocks",
    "trading_pair": "AAPL-USDC",
    "side": "BUY",
    "amount": "0.25",
    "entry_price": "220.00",
    "triple_barrier_config": {
      "stop_loss": "0.03",
      "take_profit": "0.05",
      "time_limit": 14400,
      "trailing_stop": {"activation_price": "0.03", "trailing_delta": "0.01"},
      "open_order_type": "LIMIT",
      "take_profit_order_type": "LIMIT",
      "stop_loss_order_type": "MARKET",
      "time_limit_order_type": "MARKET"
    }
  }
}
```

PositionExecutor 仅允许 BUY 开多，且 `stop_loss`、`time_limit` 必填。首次部分成交即开始
保护和时间计时。风险退出先确认撤销剩余入场与止盈单，再按最终剩余管理数量退出：

- RTH：MARKET。
- PRE/POST：best bid 下 1 tick 的 EXTENDED DAY LIMIT，每 5 秒查询、撤单、按剩余量追价。
- CLOSED/OVERNIGHT：`EXIT_PENDING`，下一 PRE 开始限价退出；进入 RTH 后转 MARKET。

## 5. REST 范围

### 闭市异步激活

市场阶段优先解析官方Calendar转换事件的`to`字段。该流只在阶段转换时推送，因此运行时
持久化最后可信阶段；冷启动和事件间隙由`exchange_calendars`的XNYS日历恢复，覆盖纽约
时区、DST、节假日和早收市。官方状态与XNYS冲突时仅阻止激活并告警，队列与冻结条件不丢失。

专用创建接口支持 `activation_policy`：

- `IMMEDIATE`（默认）：保持兼容；若时段不合格，由 Connector 在创建阶段拒绝。
- `QUEUE_IF_CLOSED`：时段合格时立即创建，否则先写入 PostgreSQL 计划单。

LIMIT 固定确认时的价格和股数，目标时段为下一次 `PRE_MARKET/MARKET_OPEN/POST_MARKET`。
BUY MARKET 和 Position MARKET 固定 `quote_budget`，只在 `MARKET_OPEN` 使用最新 Ask 和
动态数量精度重新计算股数；SELL MARKET 固定归属股数。排队事务会同时预留 BUY 预算与
费用，或锁定 SELL 管理库存。取消、过期及硬拒绝会原子释放预留。

状态机为：

```text
QUEUED -> WAITING_SESSION -> WAITING_PREFLIGHT -> ACTIVATING -> ACTIVE
                                                     \-> CANCELED/EXPIRED/REJECTED/FAILED
```

行情、市场状态或 API 暂时不可信时继续排队并退避重试，不创建 Executor。第一次观察到
合格时段后绑定 Binance `tradingDate`；该交易日结束仍未激活则过期。始终无法获得可信
日历时使用 7 天绝对安全上限。Position 的止损、止盈、追踪和持仓计时仍从首次成交开始。

标准 `/executors` 创建、搜索、详情、日志和性能查询保留；Executor 类型注册表只包含上述
两类。美股专用接口：

- `GET /stocks/health`
- `GET /stocks/markets`
- `GET /stocks/whitelist`
- `PUT /stocks/whitelist/{symbol}`
- `DELETE /stocks/whitelist/{symbol}`
- `GET /stocks/limits`
- `PUT /stocks/limits`
- `GET /stocks/quotes/{symbol}`
- `GET /stocks/market-status/{symbol}`
- `GET /stocks/account-summary`
- `GET /stocks/managed-positions`
- `GET /stocks/open-orders`
- `GET /stocks/order-history`
- `GET /stocks/trade-history`
- `POST /stocks/executors/preview`
- `GET /stocks/executors`
- `POST /stocks/executors`
- `POST /stocks/order-executors`
- `POST /stocks/position-executors`
- `GET /stocks/scheduled-executors`
- `GET /stocks/scheduled-executors/{schedule_id}`
- `POST /stocks/scheduled-executors/{schedule_id}/refresh`
- `POST /stocks/scheduled-executors/{schedule_id}/cancel`
- `GET /stocks/executors/{id}`
- `POST /stocks/executors/{id}/reduce`
- `POST /stocks/executors/{id}/cancel`
- `POST /stocks/executors/{id}/close`

全账户订单/成交查询会标记 `managed_by_this_runtime`。取消/关闭只能操作
`stocks_managed + binance_stocks` 的 Executor；标准 keep-position 绕过接口被禁用。

## 6. 配置与密钥

独立 Docker secret JSON：

```json
{"api_key":"...","api_secret":"..."}
```

API Key 必须禁止提现、绑定 OCI IP，并与 Grid/DCA/紧急清仓 Key 分离。Paper 默认使用仓库内
空 JSON 占位，不包含秘密。关键环境变量见 `.env.control.example`。

## 7. 发布顺序

### Paper

```bash
docker compose --profile stocks build binance-stocks-runtime
docker compose --profile stocks up -d binance-stocks-runtime
```

保持：

```text
BINANCE_STOCKS_RUNTIME_MODE=PAPER
BINANCE_STOCKS_LIVE_AUTHORIZED=false
BINANCE_STOCKS_DISCLAIMER_CONFIRMED=false
```

有状态模拟器运行完整 PRE → RTH → POST 和故障场景。Paper REST 创建请求会启动真实
Executor 生命周期，订单只进入本地 PostgreSQL 撮合器；Binance place/cancel 请求恒为0。

### Shadow 24 小时

配置独立只读/交易资格 Key 后设 `BINANCE_STOCKS_RUNTIME_MODE=SHADOW`，授权仍为 false。
Shadow 读取真实行情、Funding USDC、订单及成交，Executor 创建返回
`SHADOW_VALIDATED_NO_ORDER`。验收外部活动识别、市场时段、动态规则、500/1000/2000/200门和通知，
不得出现本前缀新经济订单。

### 实盘（另行人工授权）

本次 OCI 专库使用 `BINANCE_STOCKS_DATABASE_NAME=hummingbot_stocks_live`。
首次创建应单独执行，常驻服务保持 `BINANCE_STOCKS_DATABASE_CREATE_ENABLED=false`。
先以 `SHADOW` 验证资金、流水及权限。Mini App 由管理 Bot 的回环端口 8091 提供，
通过 `https://trading-control.sunnypiggy.website:10443/stocks/` 接入专用 Caddy HTTPS 监听。
站点模板位于 [ops/stocks-live/Caddyfile.example](../ops/stocks-live/Caddyfile.example)。

只有 Shadow 报告通过、外部活动已审计、管理账本为零且 Binance 法律确认已由用户完成后，
才能在另一次变更中同时设置：

```text
BINANCE_STOCKS_RUNTIME_MODE=LIVE
BINANCE_STOCKS_LIVE_AUTHORIZED=true
BINANCE_STOCKS_DISCLAIMER_CONFIRMED=true
```

本发布不会设置这些值。

## 8. 测试

```powershell
C:\Users\sunny\anaconda3\envs\hummingbot\python.exe -m pytest -q -p no:cacheprovider `
  test/hummingbot/connector/exchange/binance_stocks test/stocks_runtime
docker compose --profile stocks config
```

必须验收：重复经济订单、外部库存 SELL、做空、超运行单笔限额、超2000敞口、日亏损后
新增 BUY 均为 0；部分成交和退出订单的累计数量/费用重启前后一致。
