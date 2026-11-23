# 交易系统维护管理 Bot V3

## 职责边界

`sunnypiggy-trade-bot` 是独立的 Telegram 私聊管理容器。它负责展示、
向导、预检、二次确认和执行结果跟踪，不承担行情计算、策略决策、库存归属
或最终风险判断。

数据和动作链路如下：

```text
Telegram 主账号
  -> sunnypiggy-trade-bot
       -> Hummingbot API（Grid/DCA 状态、停止、启动）
       -> Binance Stocks Runtime（白名单、限额、预检、Executor）
       -> Guard JSON 合同（只读风控与库存状态）
       -> 模型审批公开目录（只读请求和证据）
       -> 模型审批决定目录（只写哈希绑定决定）

dca-live-report -> Telegram 通知频道（独立 Bot Token）
```

管理 Bot 没有 Docker socket、Binance API Key、紧急清仓凭证和通知 Bot
Token。交易所是否合法、是否有余额、行情是否新鲜以及是否触发风险限制，
均由对应权威容器再次检查。

## Telegram 交互

界面优先使用 InlineKeyboard，并编辑原消息。只有股票代码、金额、价格、
仓位参数和拒绝原因需要文本回复。会话15分钟过期；callback只包含随机短
会话ID，完整参数保存在独立SQLite。

所有可变更操作遵循：

```text
选择 -> 输入 -> 权威预检 -> 中文影响预览 -> 二次确认 -> 执行结果
```

Stock Position 的 LIMIT 向导先选择入场价，再选择退出参数。限价快捷选择和
“请输入自定义限价”页面均展示最新 Bid/Ask、中间价、买卖价差、北京时间报价/查询时间、
数据年龄和市场状态。退出参数页面将止盈/止损百分比换算为实际触发参考价、预计收益、
预计损失和盈亏比；最终确认页再次刷新行情并显示限价相对最新盘口的偏离。行情信息仅
辅助定价，Stock Runtime 仍负责最终的新鲜度、价格、资金和风险校验。

SQLite同时保存 Telegram update offset、已处理update、经济动作幂等键和
审计索引，以及异步计划ID与私聊会话的通知游标。重复回调或容器重启不会再次创建相同
订单或审批决定，也不会重复发送同一个计划状态。

Stock 向导默认发送 `QUEUE_IF_CLOSED`：确认页显示“立即执行/闭市排队”、目标时段、
冻结限价或固定 USDC 预算及有效期。菜单中的“待开市订单”可查询、刷新和撤销计划单；
不允许原地改价或改预算，修改必须撤销后重建。LIMIT 从盘前起激活，MARKET 仅在正式开市
激活。计划激活后自动转入现有 Executor 管理；排队、预检、激活、取消、过期、拒绝、失败
和 Executor 最终结果均按状态版本只通知一次。

## 盈亏与当前异常口径

“系统总览”和 `/status` 仅展示 OCI 宿主机 CPU、1/5/15分钟 Load、内存、根盘和
`extra_drive` 数据盘占用。管理容器只读挂载 `/proc/stat`、`meminfo`、`loadavg`、
`uptime` 四个指标文件，并通过两块磁盘上的空目录读取文件系统容量；不挂载宿主机
根目录或 Docker socket。显示查询时间及主机运行时间，单项指标不可用时只对该行降级。
此页不查询或显示机器人进程、交易权限、Stock或风控合同；这些信息保留在对应功能菜单。

管理Bot的盈亏页读取 `dca-live-report` 持久化的 `profit_snapshot`，统一展示
Grid和DCA四个机器人的4小时、24小时、7天及上线以来策略归属MTM。该口径
与四小时频道报告一致，不使用缺少Grid performance的Hummingbot Docker状态
响应，也不等同于交易所账户总收益。快照超过5分钟即显示数据不可用。

Stock PAPER收益独立读取 Stock Runtime 的 `GET /stocks/paper/summary`：

- 总盈亏页增加4h、24h、7d和本次Paper run累计收益，但不与FDUSD/USDT相加。
- Stock菜单提供账户收益、逐股票持仓收益和最近成交三个页面。
- 窗口不足时标明“运行期不足”；逐股票与账户收益无法对账时隐藏收益数值。
- 休市使用最后可信行情并明确标注；无行情时不把持仓按0估值。
- 行情新鲜但市场阶段暂不可判定时显示“行情已接入，等待交易时段状态”，不误报为连接故障。
- `STOCKS_PAPER_TELEGRAM_TRADING_ENABLED`只授权本地Paper Executor，和全局维护
  `TRADING_MANAGEMENT_MUTATIONS_ENABLED`相互独立。
- Stock菜单必须显示配置维护、PAPER执行、LIVE授权、Connector、市场阶段和真实经济
  请求计数的最终状态，避免用户在确认步骤才发现功能开关未启用。

“当前异常”以 `trading_status.json` 的最终交易权限为权威来源，按“交易阻塞”
和“不阻塞提醒”分组。Hummingbot `error_logs` 是滚动历史缓存，只有最近15分钟
的错误才会进入页面；相同错误会聚合，旧错误不会继续冒充当前故障。

“风控状态”同样按四个交易单元读取最终权限，不使用Guard历史状态字段推断
当前是否受限。总览展示正常交易、BUY/SELL和恢复阶段；BTC/ETH独立详情页
展示全部实际生效门控。账户整体健康值不会覆盖最终库存归属门的结论。

## 模型与参数只读合同

“模型与参数”读取 `dca-live-report` 每分钟原子生成的
`management_parameter_catalog.json`，不直接挂载机器人配置、connector配置或密钥。
页面通过Inline向导分别展示Grid、DCA、风控门，以及互相隔离的v22当前模型、
候选模型和最近3个可信实盘历史模型。配置值和运行时值同时存在时必须核对；不一致显示“配置与运行
不一致”，不能将YAML默认值描述成已生效参数。

Guard在各自状态合同的 `mechanism_parameters` 中发布脱敏阈值、冷却和恢复规则；
`trading_status.json` 继续提供实时状态和最终BUY/SELL权限。管理Bot只读展示，任何
参数修改和模型审批仍由原有独立流程处理。

当前模型页提供 Grid BTC、Grid ETH、DCA BTC、DCA ETH 四个滚动回测按钮。候选审批页另有
“查看滚动 360 天回测”。以 Bot 收到按键时最近的五分钟收盘为终点，向前取 360 天，按当时的签名周、
参数和风控回放。每对从窗口起点新建账本，图中分别列出台北查看时间和行情截止时间。
相同版本、参数及截止点的点击共用计算，所选图片在原私聊返回。候选新增周尚未开始时，图上
显示“候选新周尚无已收盘数据”。数据缺失时显示计算失败原因和上次成功截止时间。隔离运行与复核见
[滚动回测运维说明](../ops/v22_rolling/README.md)。

签署时的 PNG/PDF 仍由报告服务依据 manifest 和 SHA256 验证并写入
`model_evidence_catalog.json`。历史模型只能来自可信的实盘激活和下线记录；
被拒绝、未激活候选和参数快照不进入历史。技术哈希仅保留在后台校验及审批合同中，
Telegram参数页、模型页、审批详情和图片说明均不显示。

## Stock 接口合同

Stock Runtime提供以下受控接口：

- `GET/PUT/DELETE /stocks/whitelist[...]`
- `GET/PUT /stocks/limits`
- `POST /stocks/executors/preview`
- `GET/POST /stocks/executors`
- `POST /stocks/order-executors/preview`
- `POST /stocks/order-executors`
- `POST /stocks/position-executors/preview`
- `POST /stocks/position-executors`
- `GET /stocks/scheduled-executors`
- `GET /stocks/scheduled-executors/{schedule_id}`
- `POST /stocks/scheduled-executors/{schedule_id}/refresh`
- `POST /stocks/scheduled-executors/{schedule_id}/cancel`
- `GET /stocks/paper/summary`
- `GET /stocks/executors/{executor_id}`
- `POST /stocks/executors/{executor_id}/cancel`
- `POST /stocks/executors/{executor_id}/reduce`
- `POST /stocks/executors/{executor_id}/close`

白名单只约束新增BUY。管理Bot不再提供“停用”状态：不再允许新增该股票时，
直接从白名单删除。删除不会自动卖出已有仓位，SELL、减仓和平仓仍由归属账本
校验后执行。

异步订单通知只在 `QUEUED`、`WAITING_SESSION`、`WAITING_PREFLIGHT`、
`ACTIVATING`、`ACTIVE`、`CANCELED`、`EXPIRED`、`REJECTED`、`FAILED`
等业务状态实际转换时发送。
闭市轮询、临时预检重试和下一次尝试时间刷新不会重复通知。

活动限额保存于Stock Postgres：单笔本金、单股票本金/MTM、Stock总本金/MTM和日亏损。
不存在Compose硬上限；Telegram修改直接写PostgreSQL，最终范围由可信账户资金决定。
运行时必须满足：

```text
0 < 单笔限额 <= 单股票限额 <= 总持仓限额
```

预检业务不通过返回正常响应并保留向导，展示请求本金、当前占用、费用预留和可用额度，
可选择“修改金额/修改限额/取消”。HTTP 409仅用于同一ID不同配置或取消/激活并发；
格式错误为422，行情或数据库暂时不可用为503。

## 模型审批合同

### 近一周概率与阈值（只读）

“模型与参数”和“当前模型”均提供入口，选择 Grid/DCA、BTC/ETH 后，
每个机器人发送一张手机 PNG，叠加过去168小时线上概率实线、逐周阈值阶梯虚线。
图片上方增加同一时间轴的价格曲线：Grid 使用对应 FDUSD 交易对，DCA 使用 USDT 交易对，
取 Binance 公共接口已完成的1小时收盘价（最多每15分钟刷新，缺口断线）。保留当前恢复计数；
删除图内底部说明段落和 Telegram 图片附带描述。价格与概率分别使用独立纵轴和上下子图，
不将价格变化解释为模型状态切换；行情查询失败保留已保存历史及最后收盘时间，不补造数据。
DCA 仍使用对应 FDUSD 模型信号，不重新计算 USDT 模型。
Report 将已提交 generation 的真实信号幂等保存到报告目录的
`model_probability_history.sqlite`（30天保留），输出 `model_probability_history.json`。
首次采集只导入可验证 generation 身份且概率/阈值同源的 `risk_audit.jsonl` 记录；
这些事件是稀疏点，不能当作连续采样。无完整证据的旧状态不回填，也不重算历史。
图显示北京时间、实际记录范围；超过一小时的信号缺口或采集中断均断线。
当前信号失效仍可查看已保存历史，但明确标记不可用；无记录不发送旧图。
Risk-Off 阴影只覆盖连续、有效且两端均为 Risk-Off 的记录，不推测缺失区间。
存储/绘图失败不改变交易门控；仅更新 Report 与管理 Bot，无新容器或挂载。
概率超过入场阈值不等于立即触发状态切换；连续确认和结构条件仍由原状态机负责。

批准与拒绝使用独立开关 `TRADING_MANAGEMENT_MODEL_APPROVAL_ENABLED`。
服务 Compose 默认开启，未通过 Compose 配置的进程默认关闭；审批中心显示实际开关状态。
该开关不开放机器人启停、白名单或限额维护，也不直接批准任何候选。
所有决定仍由 Scheduler 复核候选身份、证据及硬门槛后处理。

Scheduler将候选请求和脱敏状态原子发布到 `approval_public`。管理 Bot只挂载
这个目录并扫描 `approval-request-*.json`，展示候选、硬门槛、模型周、
有效期和证据附件哈希。批准或拒绝写入独立决定目录，决定至少绑定：

- 模型类型、candidate ID、release和model哈希；
- approval request哈希；
- Telegram user/chat/update/callback ID；
- 操作人、决定、原因和时间。

Scheduler只消费与当前待审批release完全匹配的决定，并重新执行全部硬校验。
12小时默认批准保持不变；证据缺失或硬门槛失败时不会自动批准。候选审批、
预热和失败不会覆盖当前健康runtime generation。

## 部署与运维

1. 将管理Token保存到OCI文件
   `/home/ubuntu/secrets/sunnypiggy_trade_bot_token`。容器固定以
   `UID/GID 10001`运行，因此主机文件应由运维用户持有、组设为`10001`，
   权限设为`0640`；这样只有主机运维用户和管理Bot进程可读。
2. 创建可写目录 `telegram-management-data` 和
   `results/ethbtc_forced_exit_weekly/decisions`；后者必须仅允许scheduler与
   管理Bot写入。
3. 先保持 `TRADING_MANAGEMENT_MUTATIONS_ENABLED=false` 启动
   `sunnypiggy-trade-bot`，验证私聊鉴权、状态合同和Stock预检。
4. 首次启动会删除旧webhook并丢弃Condor遗留update；之后从SQLite offset
   恢复，不再次清空消息。
5. 观察通过后再开启变更总开关。Stock真实订单仍额外要求Stock Runtime为
   `LIVE`且已独立授权，并要求默认关闭的
   `STOCKS_LIVE_TELEGRAM_TRADING_ENABLED=true`。异步功能不能绕过这层授权。

OCI生产运维可显式保持`TRADING_MANAGEMENT_MUTATIONS_ENABLED=true`，让管理员私聊中的
白名单、限额和机器人维护操作可用；模型审批使用上述独立开关。该设置不等于授权交易：所有操作仍需
二次确认和各自预检，Stocks LIVE仍需Runtime与Telegram两个独立实盘开关同时放行。

Condor迁移记录见 `CONDOR_MIGRATION_ARCHIVE.md`。

## Grid/DCA 只读状态导航

- Grid、DCA入口直接显示BTC/ETH，保留参考价取整和中文分组排版；页面只提供刷新、翻页和主菜单。控制操作统一在系统维护，旧控制回调不可执行。
- 交易端每15秒读取已有订单和执行器状态，不增加交易所请求；Report每60秒发布脱敏的`management_trading.json`。快照超过60秒、摘要超过180秒均标注陈旧。
- Grid展示实际挂单及剩余数量；DCA展示有证据的成交、交易轮次和补仓进度，未知数据不补零。
- 账户稽核及新期初会计功能已撤回；上述菜单及其只读采集链路独立保留。历史账本、成交、库存和风控状态不因撤回而重置。
# 简单稽核（资产概览）

每小时仅后台采集和更新图表，不主动发送私聊或频道消息，也不创建每小时提醒任务；只有用户点击绘图按钮才发送图片。既有四小时收益报告和真实风控告警不受影响。

主菜单末行的“简单稽核”直接显示四币账户资产、四机器人归属权益、Grid公共储备、金额差额和采集时间。两个按钮分别发送账户与机器人总额图，以及一张1440×3200、纵向四子图的机器人30天权益图。总额图上部叠加四币账户总额和机器人加储备总额，下部展示账户减机器人差额，均为USDT；核对不完整的时点不画机器人合计和差额。查询、刷新和发图不执行交易、不重新采集。

余额来自DCA Guard已有查询的脱敏快照；Report按北京时间整点记录，重启只补最近一个时段，历史至少保留90天。BTC、ETH、FDUSD按同批USDT报价估值，不假设FDUSD等于1USDT。冻结余额只计一次；Grid公共储备由同一运行快照的组合权益减两对权益核对，不重复计入。

本功能不是独立账本审计。归属、账户绑定、时间或估值缺失时，不输出完整机器人合计和差额。正差额仅表示未分配或待核实，负差额表示归属或口径待核实；不改账、不自动出售余额、不声明历史可信。新账户曲线从启用时积累，机器人图复用原始报告历史口径，缺失时断线。所有时间为北京时间，各机器人保留FDUSD/USDT原计价币。

数据位于现有报告目录 `simple_audit/`：`history.sqlite`、`summary.json`和两张PNG；管理Bot只有只读访问，无交易所凭证。采集或图表失败不影响交易和四小时报告，下一报告周期重试。部署只更新DCA Guard、Report和管理Bot，无新增容器。
