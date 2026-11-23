# V22 周阈值与训练时序离线验证

2026-11-19 完成。建议保留原签名模型和包含并列分数的 `>=` 规则。训练验证采用 107 小时成熟口径更可靠；使用该口径生成的候选尚未表现出跨策略的交易优势。研究只使用本地模型副本和公开行情。

## 并列阈值带来的交易影响

年度窗口为 2025-10-17 至 2026-10-17 UTC。每个组合由 BTC、ETH 两腿组成。Grid 初始 420 FDUSD，含 20 FDUSD 公共储备；DCA 初始 380 USDT。下表为扣除模拟费用、滑点后的组合净收益和从连续权益峰值计算的最大回撤。所有日期窗口均为左闭右开。

| 原归档模型比较 | Grid 净收益 FDUSD | Grid 最大回撤 | DCA 净收益 USDT | DCA 最大回撤 |
|---|---:|---:|---:|---:|
| 包含阈值并列 `>=` | +5.62 | 10.35% | +22.29 | 12.25% |
| 严格超过阈值 `>` | −84.94 | 29.42% | −36.54 | 29.81% |

年度基准中，BTC 有 379 个小时分数恰等于阈值，ETH 有 242 个。BTC 的 15 次 Risk-Off 进入中有 5 次仅有依赖并列的有效候选链；ETH 的 11 次进入中有 3 次仅依赖这种候选链，另有 1 次同时存在严格过线的候选链。删除并列后，归属 V22 的真实模拟卖出笔数由 Grid 22 笔降至 16 笔、DCA 26 笔降至 20 笔。组合熔断和重入会随持仓路径变化，不能用减少的卖出笔数推算净收益。

若按资产腿统计所有风控原因的完成退出，排除并列后 Grid 从 97 次增至 151 次，DCA 从 39 次增至 52 次。只看入场和恢复都完整、只有依赖并列的有效候选且确有卖出的风险区间，Grid 有 5 段，其中 2 段到恢复价格下跌、3 段上涨；DCA 有 7 段，其中 4 段下跌、3 段上涨。部分区间两种策略同时退出。

两次 BTC 退出说明了代价的两面。2026-01-27 16:00 UTC 进入 Risk-Off 后，Grid 有一笔 V22 卖出，到恢复时 BTC 价格已跌 20.39%，期间最低跌 32.02%。2026-08-17 00:00 UTC 的同类信号也产生一笔卖出，到恢复时价格却已上涨 10.03%。价格变化从信号后 5 分钟可执行的开盘价算到恢复后的可执行开盘价，策略盈亏由归属库存和成交流水另算。[年度候选与进入次数](../results/backtests/v22_threshold_research/replay/annual/archived_reference/funnel.csv) · [逐段价格和退出成交](../results/backtests/v22_threshold_research/replay/annual/archived_reference/episodes.csv)

## 后续 28 天的独立比较

经济评分窗口为 2026-10-17 至 2026-11-14 UTC，四个市场均有连续的 8,064 根五分钟 K 线。行情延伸到 11-19 00:00 UTC，以便确认评分窗口末端的事件。所有方案以同样的资本、库存重新开始本窗口，风控状态从年度前的共同起点连续预热。签名基线采用该时段实际签名的周模型，对 10-17 前重叠时段每币 129 个小时复核，分数及阈值比较差异均为零。

| 方案 | 比较规则 | Grid 净收益 FDUSD | Grid 最大回撤 | DCA 净收益 USDT | DCA 最大回撤 |
|---|:---:|---:|---:|---:|---:|
| 原签名周 | ≥ | −22.87 | 6.12% | −27.94 | 8.08% |
| 原签名周 | > | −20.26 | 6.04% | −26.31 | 8.13% |
| 修正时序，单独留出 14 天 | ≥ | −31.30 | 8.77% | −36.49 | 10.93% |
| 修正时序，同模型取最近 14 天校准 | ≥ | −41.39 | 10.77% | −45.82 | 13.17% |
| 修正时序，同模型取最近 28 天校准 | ≥ | −41.39 | 10.77% | −45.21 | 13.01% |
| 单独留出 14 天，匹配签名训练时点的敏感性检验 | ≥ | −30.34 | 8.55% | −26.18 | 8.09% |

固定模型的 14/28 天比较共用 28 天训练留出区。两份导出中每币 9,705 个小时的分数完全相同，仅阈值可变。留出期内 BTC 达标小时数从 11 增至 32，ETH 从 51 变为 50。两币各有 4 次持续下跌起点，两种窗口都只命中 BTC 1 次、ETH 1 次，首次达标分别提前 5 小时、3 小时。对应的 `>=` 门控在起点时已生效的事件均为每币 2/4，因为更早的信号也可以持续保护持仓。

原签名 `>=` 对 BTC 的两次命中分别提前 16 和 0 小时，对 ETH 的一次命中提前 13 小时。严格 `>` 在这 28 天少亏 2.61 FDUSD 和 1.63 USDT，但 ETH 起点时已生效的保护从 2/4 降至 1/4，DCA 组合回撤也略有增加。单独留出 14 天的候选在核准的两个训练时表下，`>=` 和 `>` 各自产生相同的留出期经济结果。

主研究沿用归档内的实际训练时点，其后 4 个新周使用事前选定的提前 13 小时。事后取得的签名模型显示这 4 周实际提前 16 小时。表末单独报告匹配时点的结果，不能将候选相对签名基线的全部差异归因于成熟边界。每币仅 4 个事件也不足以确认未来表现。[各窗口和策略的完整净收益](../results/backtests/v22_threshold_research/economic_summary.csv) · [逐事件预警、提前量及跌幅](../results/backtests/v22_threshold_research/event_scores.csv) · [签名来源与重叠验证](../results/backtests/v22_threshold_research/predictions/signed_extension_audit.json)

## 训练与验收口径

- 原始状态依赖后续 72 小时行情；确认下跌起点还要看到接下来 12 个状态中的至少 9 个，最晚观察到起点之后 83 小时。在未来 24 小时内搜索起点，使预测标签最晚在信号之后 107 小时成熟。早停训练标签的观察终点严格早于早停验证，最终拟合标签的观察终点严格早于校准段。最后一个已成熟标签可恰好于训练截止时刻确认。
- 每币冻结特征、超参数与分位数沿用签名配置。实际可用校准观测为每折 230 个小时或 566 个小时。事件按独立起点计数，起点间至少 48 小时。命中包含起点前 24 小时至起点当小时的原始达标分数；门控另需连续确认及四小时结构，并延迟五分钟可执行。
- 在 58 个周截止点、116 个币种周上逐次截断真实行情重建成熟标签、事件权重及起点，差异为零。对照原年度归档，18,066 个逐小时风控状态与转换以及四组策略各十项经济指标一致。另从逐笔成交和公开收盘价重建每五分钟现金、库存及单币、组合权益，核对全部 9 组回放的净收益和最大回撤，绝对误差容限为 `1e-8`。[训练审计](../results/backtests/v22_threshold_research/label_audit.json) · [独立账本核对](../results/backtests/v22_threshold_research/ledger_validation.json)
- 成交采用原模拟器的五分钟 OHLC 触价、Maker 费率（Grid 0%，DCA 0.1%）、Taker 费率 0.1% 及 2 bp 不利滑点。交易对过滤器固定于归档快照。年度开头每币含 7 个回溯补训周（含预热），其余使用原 47 个签名周；全年固定策略参数。签名基线对照的是离线假设下的交易表现。

## 复现

在本项目根目录的 PowerShell 中运行。输入依赖是原年度归档，以及本次在 `signed_reference` 保存的只读签名包副本和经过哈希校验的 UBJ 导出。无需连接交易服务。来源为 `ethbtc-forced-exit` 的内容寻址发布 `807ee6e968cb8725a32e7897ca0e8714af5a7998c255fd5fbb5340b244319372`，joblib SHA-256 为 `646f6083be520a75bdad0a1a1645043a1af4a360aa9b0f9877a18d0ef92b2323`。模型格式转换可在匹配的 Linux 环境中运行仓库的 `scripts/export_v22_portable_models.py`。

```powershell
$studyDir = 'results/backtests/v22_threshold_research'
$annualDir = 'results/backtests/v22_365d_20261017'
$scoreDir = "$studyDir/predictions"
$scoreEnd = '2026-11-14T00:00:00Z'
python scripts/prepare_v22_threshold_inputs.py
python scripts/v22_threshold_predictions.py --end $scoreEnd
python scripts/v22_threshold_predictions.py --end $scoreEnd --native14
python scripts/v22_threshold_signed_extension.py --release-id 807ee6e968cb8725a32e7897ca0e8714af5a7998c255fd5fbb5340b244319372
python scripts/v22_threshold_signed_extension.py --native14-cutoff-sensitivity
python scripts/audit_v22_asof_labels.py --study $studyDir --output "$studyDir/label_audit.json"
foreach ($period in 'annual','holdout') {
    foreach ($variant in 'archived_reference','corrected_14d','corrected_28d','corrected_native14d') {
        $scores = @("$scoreDir/$variant.csv.gz")
        $checks = @()
        if ($variant -eq 'archived_reference') {
            if ($period -eq 'holdout') { $scores += "$scoreDir/signed_extension.csv.gz" }
            else { $checks = @('--verify-against', $annualDir) }
        }
        python scripts/v22_threshold_replay.py --window $period --inputs "$studyDir/inputs" --output "$studyDir/replay/$period/$variant" --predictions @scores @checks
        if ($LASTEXITCODE -ne 0) { throw "$period/$variant replay failed" }
    }
}
python scripts/v22_threshold_replay.py --window holdout --inputs "$studyDir/inputs" --output "$studyDir/replay/holdout/matched_native14d" --predictions "$scoreDir/sensitivity_native14d_signed_cutoffs.csv.gz"
python scripts/verify_v22_threshold_research.py
```
