# Cardputer：Telegram 同口径近七天归属权益

本次只给现有 `dca-live-report` 的 Cardputer MQTT 消息增加可选 `equity_history`，不改 Telegram 报告、交易、Guard、资金预算或真实账本。当前资金继续由 `OperationsReportReader.profits()` 返回的 `equity` 与 `profit_observed_at` 提供；FDUSD、USDT、USDC 不合并为账户总额。

## 数据来源与时间

Telegram 频道图片的 `UnifiedTelegramReporting._queue_profit_report()` 调用 `TelegramOutbox.profit_history(strategy, pair)`，默认七天。它读取 `profit_snapshot.equity`，范围为查询时刻减七天，按 `observed_at` 排序。新增 `EquityHistoryCollector` 使用同一数据库、同一列、相同范围与排序，不使用 `mtm_quote + 200`、价格走势或交易所账户余额推导。

采集器为一次消息固定 `collected_at`，所有机器人在同一只读 SQLite WAL 快照中查询。旧当前资金 Reader 和七天历史是独立只读事务；为避免报告恰好并发写入造成当前资金与曲线末端错配，采集器把 Reader 的资金与源时间作为上界锚点。新写入的较晚样本留到下一条消息；锚点值与数据库不一致时，该机器人的历史标为不可用，其他当前信息保持。

`start_at = collected_at - 604800`、`end_at = collected_at`，单位为 UTC Unix 秒。每个非空曲线点保留真实数据库 `observed_at` 和原始 `equity` 数值，不把数据时间改成上传时间，不重算权益。设备显示时再转换为 UTC+8。

## 加法合同

原 `robot.history` 保持十二小时 MTM 差额及十二小时价格曲线。新增同级字段：

```json
{
  "equity_history": {
    "schema_version": 1,
    "robot_id": "grid:BTC-FDUSD",
    "pair": "BTC-FDUSD",
    "quote_asset": "FDUSD",
    "metric": "strategy_owned_equity_mtm",
    "source_field": "profit_snapshot.equity",
    "window_seconds": 604800,
    "start_at": 1790000000,
    "end_at": 1790604800,
    "equity_observed_at": null,
    "equity_data_state": "UNAVAILABLE",
    "data_state": "UNAVAILABLE",
    "window_complete": false,
    "equity_points": []
  }
}
```

示例仅展示格式，不是实盘资金。每个点仅包含 `ts` 和 `value`，最多 73 点。身份与币种严格一致，数值允许真实零及有限负值；布尔值、NaN、Infinity 不作为金额。嵌套非白名单字段不发布。旧消费者没有这个字段时继续使用原合同；错误的可选新历史降级为空且不可用，不丢弃当前状态、当前资金及旧历史。整个 MQTT 快照仍不得超过 65,536 字节。若仅因新增曲线超限，先把新增历史降级为空且不可用；仍超限则省略该可选字段，保留原报文。只有原报文本身也超限时才沿用原拒绝行为，不为新增图表阻断既有事实更新。

## 缺口与降采样

- 原始空／非法权益保留为 `null`。相邻观测间隔超过 300 秒时，在上一个源时间加 300 秒处插入 `null`，表示其可信期结束。这个空点是失效边界，不是数据库测量、零金额或插值。
- 最新数据已过期时，末尾同样放置失效边界。`equity_observed_at` 始终是最后一个真实非空观测；较新的空估值不能让旧金额冒充当前资金。
- 七天不足、存在空点／间隔、起末覆盖不足或选择了后缀时，`window_complete=false`。开始和结束容差均为 300 秒。历史可显示但源时间过期时使用 `STALE`；缺库／异常时间／错误锚点等为 `UNAVAILABLE`。
- 超过 73 点时确定性选取首尾、全局极值及缺口两侧，再按时间桶选取局部极值；所有有限金额仍来自真实观测。不足空间保留过多缺口时，只返回可信后缀并标记不完整，绝不跨越被省略的中断连线。

Telegram 图片保留其完整近七天列表，Cardputer 为 73 点有界降采样。因此保证来源、金额与权益口径一致，不承诺逐像素或所有局部细节相同。

## 验证与部署边界

本地测试包含真实临时 SQLite WAL、并发写入、锚点校验、原样金额／时间、极值、缺口、隐私白名单和 64 KiB 限额；原 Cardputer MQTT、十二小时历史、当前 Reader 和报告集成测试同时运行。测试不访问交易接口或生产凭证。

发布必须先升级 sh 接收端，再只更新现有 `dca-live-report`。从现场实际运行镜像 ID 派生，只复制 `cardputer_monitor/history.py`、`collector.py`、`mqtt_reporter.py`；不使用本地其他未提交交易代码重建整套服务。保留当前生效的完整 Compose、环境、命令、挂载、网络、健康检查及凭据路径，只替换报告镜像。

发布前保留旧镜像、实际运行配置与 SQLite 一致性备份；只定向 `--no-deps --force-recreate --no-build dca-live-report`。上线后以实际接受的 `sample_id` 校验每个非空点确实存在于 OCI 原 `profit_snapshot` 中，当前金额与源锚点一致；核对非目标容器未变化。若失败，定向恢复旧报告镜像及完整原配置，不改账本、不补写历史、不触发交易。

## 2026-11-16 上线记录

先完成 sh 接收端升级，再于 OCI 发布 `20261116T045817Z`，只重建 `dca-live-report`。新镜像 `sha256:3600bbd6d6b64823652cec34a959604486360889986bae1c75fc824df8042e42` 从现场原镜像派生，仅覆盖上述三个采集器文件。原命令、环境、挂载、网络、健康检查和凭据路径一致；其余 13 个运行容器的 ID、镜像、启动时间和重启计数均未变化。旧镜像、完整配置和 SQLite 一致性备份保存在服务器私有发布目录，可按原配置单独回退报告容器。

- 本地相关测试 **151 项通过**，覆盖现有报告集成、原十二小时历史和新增七天历史。
- 新报告健康检查通过，重启计数为 0；MQTT 已连接并累计收到 3 次成功发布确认，无发布错误。Telegram 待发、重试均为 0，报告正常生成。
- 对实际 broker 接受的 `sample_id=e8da4425-61d8-477f-9f55-e42cf4e6022e`，逐点回查 OCI 原数据库：全部 **271 个非空点**的时间与金额精确相等，最大数值误差 **0**；四个当前资金与对应源锚点均一致。首点、末点、全局极值和确定性降采样结果均通过。
- 四条曲线各 73 点，空点数分别为 **0、0、7、14**。两个 Grid 覆盖完整七天；两个 DCA 保留真实中断，标记不完整，不把缺口补成连线或零金额。
- 该实际完整 MQTT 报文 **55,164 字节**，包括原有价格历史。sh 持久化内容与 broker 帧一致；按同一 `sample_id` 固定的四个机器人共 16 页公网 API 返回值与点序列一致。

包含真实资金与逐点证据的文件仅保存在本地私有验收目录，不进入此文档、源码或公开发布包。设备固件编译及发布由 ADV 项目另行记录；上述验收不等同于实体设备显示验收。
