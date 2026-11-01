# SAC 同账户归属与资金预留协议

本文描述本地新增代码的行为，不表示已部署、已启用或已完成生产账户预检。

## 默认边界

- Grid 的 `shared_account_protocol_enabled` 默认 `false`，不改变既有生产配置。SAC 默认停单。
- `UnifiedInventoryLedger` 保留旧 Grid/DCA 派生归属，同时将注册所有者持久证据合并进对账；当前调用对账写入的服务仍是 DCA Guard。
- 存在已注册 SAC 后，归属缺失、过期或在途经济状态不能当作零。保留最后已结算 ETH，阻止该资产无归属清理。
- 只升级 SAC 不够：SAC 启用检查要求新 Guard 回执和实际运行 Grid 的共同预留协议心跳。生产组件没有升级时必须停单。

## 公共接口

共享对象为 `live_guard.account_inventory.UnifiedInventoryLedger`，所有金额使用十进制字符串或 `Decimal`。

| 接口 | 语义 |
|---|---|
| `publish_owner_evidence(evidence)` | 发布 ETH-FDUSD 归属、现金、单调 revision、成交游标及在途状态。返回共享规范化证据哈希。输入 producer 哈希保留为来源，不替代共享哈希。 |
| `acknowledgement(owner, revision)` | 读取 Guard 回执；版本、账户或新鲜度不匹配不得启用。 |
| `registered_owner_exit_evidence(owner, expected_base=..., expected_cash=...)` | 只读保护证据：要求历史已接受的同账户 Guard 注册握手、当前新鲜发布、真实已结算 ETH 与资金账本一致。允许当前 Guard revision 暂时落后，但不替代资产租约、查单与交易所总量核对。 |
| `shared_capabilities(expected_grid_generation=..., expected_grid_hook_sha256=...)` | 同时要求 Guard 与 Grid 新鲜心跳；Grid 证明包含实际加载方法的代码哈希、进程身份、源文件哈希及启用标志。运行审批应绑定预期 generation 和 hook 哈希。 |
| `register_allocation(owner, asset, amount, funding_reference, account_fingerprint)` | 从 Guard 最近30秒内的 FDUSD 余额证据核验未分配现金，一次登记初始资金。重复引用幂等，不能更改本金或再次充值。 |
| `reserve_quote(owner, intent_id, maximum_cost, base_asset=...)` | 原子校验自身现金、全账户未预留自由余额和冲突资产租约，再预留最大成本。 |
| `reserve_base(owner, intent_id, asset, quantity)` | 按本策略已结算 ETH 和现有持久预留校验卖出上限，并检查共同资产租约。 |
| `settle_fill(owner, intent_id, trade_id, quote_delta, fee_quote=..., base_delta=...)` | 实际成交幂等入账；`quote_delta` 已包含手续费，`fee_quote` 仅作审计，不能再次扣除。负 base delta 要有自己的卖出预留。 |
| `release_reservation` / `release_base` | 在订单最终状态与全部成交已核清后释放余量；不能仅凭撤单回调释放。 |
| `record_owned_order` / `known_order` | 持久保存完整 owner／交易对／方向／client ID，不能按 ID 前缀推断归属。 |

ACK 包含 `protocol=registered-owner-v1`、`generation`、`account_fingerprint`、`owner_key`、`pair`、`revision`、`evidence_sha256`、`accepted`、`updated_at` 和 `reason`。

普通挂单的存在不阻断 ACK；ACK 不要求账户没有开放订单。只有无归属清理沿用更严格的无在途、来源健康条件。

心跳必须重发相同经济 revision 的相同 payload，不能通过持续增加 revision 造成 Guard 永远追不上。保护触发后先查询／撤销自己的挂单，再检查出售证据；Grid 心跳掉线等普通新订单门不能单独阻止已经授权的、归属已核清的保护退出。

## Grid opt-in 的行为与限制

开启共同预留前先完成旧订单核对，并按 Grid 自身持久现金账本登记 FDUSD 现金。Grid 所有买单入口经过同一预留钩子，实际成交按交易对＋交易所 trade ID 结算，重复回报不重复扣款。重启后共享现金和自身账本不一致时停止买入，不能借账户 `free` 余额补差。

当前 Grid 的再入场 MARKET BUY 只提供基础币数量，无法给出确定的最大报价币支出。**共同预留开启时，此路径明确拒绝执行**；未开启时保留旧行为。未来恢复该路径需要单独实现有最大报价币支出边界的执行适配并验证，不得仅以参考价加少量费率当作绝对上限。

Grid 撤单／完成回调将预留标为 `TERMINAL_PENDING`，仍占用资金。仅在 REST 订单终态、交易所最终成交总量以及全部成交入账一致后释放。无法恢复旧追踪证据的订单继续保留预留，等待账本恢复；不自动重发或释放。

## 共同资产租约和跨策略订单

SAC 所有提交（包括 BUY）短持共同 ETH 租约，并在租约内完成预留、稳定订单标识登记和提交。卖单持久预留跨越挂单期间，短租约不应持有一整天。其他 Guard 持有资产租约时禁止新提交。

注册 SAC 的同交易对中，Grid Guard 仅按持久已知 Grid client ID 或严格核验的 Grid Order 数据库记录定向撤单；不能使用交易对级批量撤单。归属不明时先停止目标 Grid 容器、保持保护待处理。仍有其他策略订单时，不发送可能触碰它们的 Grid 保护市价单，报告退出待处理。

DCA Guard 的跨 USDT／FDUSD 无归属清理也不能撤销已注册共享交易对订单；有该类订单时拒绝清理。原来只作用于 DCA USDT 的普通退出路径保持原逻辑。

这些兼容条件必须在未来生产启用前核验实际加载版本；本地文件和测试通过不等于生产容器已支持。
