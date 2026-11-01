# ETH-FDUSD SAC：200 FDUSD 独立账户容器

本服务使用 ETH-FDUSD 专用 SAC 模型，每日一次决策，初始本金 200 FDUSD，利润留在本策略复投。默认配置为 **STOPPED**，没有账户绑定、凭证挂载或实盘授权；独立 Compose 网络也不通外网。配置和训练完成的 `runtime_bundle` 只读挂载，自身账本使用独立卷。构建、测试和模型训练不会开启交易。本轮没有 OCI 发布步骤。

## 资金、信号与成交

- 仅 ETH-FDUSD 现货。初始归属 ETH 为零；现有账户中的 ETH 不会自动划入 SAC。
- 目标 ETH 权重为 `0.95 × max(clip(action, -1, 1), 0)`，至少保留 5% 自有现金；调仓带宽为 2.5 个百分点。
- 每个 UTC 日期只生成一个调仓意图。输入来自此前 200 个完整日的小时行情，禁止不完整日、未来数据和填补价格。原策略的 10 项市场特征加自有币仓比例、现金比例和回撤，共 13 项。
- UTC 零点可开始减仓，1 点后可开始加仓。目标余量在当天持续使用 `LIMIT_MAKER` 维护；最短 30 秒才能改价，价格不变则保留队列位置。完成后不因价格漂移反复调仓。
- 次日先查单、补齐实际成交并撤回旧余量，确认终态后再生成新意图。任何未知订单状态保留资金预留，不能直接重发。
- 订单数量、价格和最小金额按当前交易所规则取整。达不到最小金额的剩余现金或 ETH 仍在账本中，不视作丢失或已成交。

## Maker 费用与保护退出

`LIMIT_MAKER` 保证订单不主动吃单，不保证账户适用零费率。启动预检及运行中检查该账户该交易对的 `standardCommission`、`taxCommission`、`specialCommission`，分别加上 buyer/seller 费率；两边有效 maker 费率均为零且 BNB 抵扣关闭，普通挂单才可继续。默认费用证据有效期 300 秒。费用按真实成交的金额和币种记账，不把未知费率写成零。

独立风险净值使用自有 FDUSD 加归属 ETH 按买一及退出手续费估计的净清算值。相对持久化高水位回撤达到 10%，锁定买入，撤回本策略订单并核清成交后，允许保护性 taker 卖出本策略 ETH。该阈值不是最终亏损上限。重启不清除锁定；人工风险复核也不会自动启用交易。

所有订单显式使用已被交易所规则确认支持的 `EXPIRE_TAKER`。同账户 Grid 相反订单造成冲突时，SAC 等待并显示 `EXIT_PENDING`，不得撤 Grid 订单。禁止调用交易对级批量撤单或使用账户总 ETH 清仓。

权威接口说明：[费用](https://developers.binance.com/en/docs/products/spot/faqs/commission_faq)、[自成交保护](https://developers.binance.com/en/docs/products/spot/faqs/stp_faq)。

## 同账户兼容条件

SAC SQLite 账本是本策略成交、资金和持仓事实来源，成交及待发布事件在同一事务保存。成交按 trade ID 去重，冲突证据停止继续交易。统一库存库保存注册所有者证据，Guard 对账时合并，不能仅向会被重建的 `owners` 缓存插一行。

注册证据包括账户、策略、交易对、revision、成交游标、ETH、FDUSD、预留、在途状态、时间和哈希。过期或在途证据保留最后可信数量并阻止无归属自动清理。SAC 需要收到匹配账户、revision、协议版本和运行 generation 的 Guard 回执，并确认 Grid 已加载共同资金预留协议。

200 FDUSD 必须从核实后的未分配资金登记一次；之后现金只由本策略实际成交和费用变化。Grid 与 SAC 的 FDUSD 买单使用同一事务式预留接口，卖出使用归属数量预留及共同资产租约。默认 Grid 兼容开关关闭，维持已有行为。

**当前兼容限制：**开启共同资金协议后，Grid 按 base 数量提交的 MARKET BUY 再入场会被拒绝，因为该请求无法限定跳空后的最大 FDUSD 花费。该限制不影响默认关闭协议的旧路径。未来启用 SAC 前，须一并审查 Grid 再入场行为；不能只挂上共享库就视作兼容完成。

## 模型与可复现研究

固定 SAC：学习率 0.0003，gamma 0.995，128×128 网络，batch 128，tau 0.005，replay 100000，learning starts 512，每步一次更新，自动 entropy，共 32768 步。seed 0 在训练前指定为候选，1–4 用于稳定性比较，无组合平均、无年度最佳 seed 选择、无自动周更。

真实 ETHFDUSD 数据窗口为 `[2023-08-05, 2026-10-31)` UTC，前 200 天仅用于预热。归档逐文件校验 checksum 和时间单位；缺口经公开 REST 修复后仍存在则失败，不插值、不拼接 USDT。

| 批次 | 训练 | 验证 | 评估 |
|---|---|---|---|
| 历史对照 | 2024-02-21～2025-04-23 | 2025-04-23～2025-10-23 | 2025-10-23～2026-10-23 |
| 近期候选 | 2024-02-21～2026-05-01 | 2026-05-01～2026-08-01 | 2026-08-01～2026-10-31 |

均为左闭右开 UTC 区间。使用 200 FDUSD，训练和主回测费用为单边 0.10% 加 0.02% 不利滑点；压力场景为 0.20% 加 0.05%。分别比较原小数数量对照、当前过滤器假设、过滤器加 10% 保护。当前过滤器是假设，不冒充历史过滤器重建。

历史风险回测按小时收盘检查、下一小时开盘退出；容器使用实时盘口检查，两者成交精度不同。没有历史排队证据，不产生确定的 maker 年收益。maker 可成交性、部分成交、未成交与撤单竞态另用逐笔行情回放和模拟订单验证。

模型清单绑定真实训练市场、13 维输入、特征源哈希、数据哈希、模型哈希、区间和 seed；仅近期 seed 0 可作为运行候选。哈希匹配不等于模型获得实盘授权。

## 本地验收

在仓库根目录执行，使用现有 `hummingbot` 环境。不会读取生产凭证，不启动生产服务。

```powershell
docker compose -f docker-compose.sac-eth-fdusd.yml config --quiet
python scripts/verify_eth_fdusd_sac_container.py --build
```

验收默认同时校验近期 seed 0 的 `runtime_bundle`；`--container-only` 才明确只检查容器。CPU 依赖先从官方源分段缓存并逐文件核验 SHA，生成完整哈希锁后离线构建，依赖缓存不会留在最终镜像中。慢速网络可先执行 `python scripts/pull_pinned_sac_base.py --load`；公共下载中断时保留缓存，`scripts/resume_sac_public_downloads.py` 可续传其分片，随后重跑原下载命令完成整体 SHA 校验。

验收使用临时命名容器、`--network none`、只读根文件系统和临时账本，检查模拟经济流程、默认 STOPPED、CPU 依赖和状态接口；只清理本次创建的验收容器。结果写入 `results/backtests/eth_fdusd_sac_200_20261031/container_acceptance/receipt.json`，失败不会写作通过。

默认服务可通过独立 Compose 启动查看状态：

```powershell
docker compose -f docker-compose.sac-eth-fdusd.yml up -d --no-deps sac-eth-fdusd
```

该配置仍为 STOPPED。`/status` 与 `/health` 在容器内的 8780 端口提供，默认内部网络不发布宿主端口。可在本机查看状态：

```powershell
docker compose -f docker-compose.sac-eth-fdusd.yml exec -T sac-eth-fdusd python -m sac_runtime.control --state-dir /var/lib/sac status
```

缺少模型、账户、资金登记或 Guard/Grid 回执会给出具体原因，不能自动回退 USDT 或旧模型。启用及风险复核由本地控制入口处理，状态 HTTP 接口只读。人工复核需要先核清订单及归属库存；低于最小订单金额的剩余资产继续记账，保护退出未完成时保持锁定。

研究输出位于 `results/backtests/eth_fdusd_sac_200_20261031`；包含固定协议、来源和依赖、训练计数、模型、账户结果、重复核验以及可本地查看的报告。既有研究的冻结源码和结果保持原样。
