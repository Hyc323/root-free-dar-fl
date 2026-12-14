# 成员 D：鲁棒聚合与防御

本目录实现同步 FedAvg 上的攻击无关鲁棒聚合。检测-过滤防御依赖成员 C 的检测器，
本轮 D 未启用；`aggregate_with_defense(..., defense='filter')` 会明确报
`NotImplementedError`，不会把未验证的过滤逻辑混入正式结果。

## 1. 方法与权重语义

| 方法 | 计算 | `weights` 含义 |
|---|---|---|
| `fedavg` | 直接调用 A 的 `aggregate_updates`，样本量加权 | 真实样本权重 |
| `mean` | 等权平均 | `1/n` |
| `median` | 逐坐标中位数；偶数客户端取中间两值平均 | `None`（没有逐客户端权重） |
| `trimmed_mean` | 逐坐标去掉两端各 `k=floor(beta*n)` 个后平均 | `None` |
| `krum` | 选 Krum 分数最小的 1 个客户端 | 选择权重：选中为 1，未选中 0 |
| `multi_krum` | 选分数最小的 `m` 个客户端后平均；默认 `m=n-f` | 选中为 `1/m`，未选中 0 |
| `norm_clip` | 将每个更新裁剪到 `clip_factor * median(norm)` 后样本量加权 | 真实样本权重（裁剪后） |

约束：

- Krum/Multi-Krum 要求 `n >= 2f + 3`；当前 `n=10, f=2` 满足。
- Multi-Krum 的 `m` 必须在 `[1, n-f]` 内；默认 `n-f=8`。
- Median / Trimmed Mean 的 `weights=None`，训练入口的 `weight` 列会留空，
  不会把虚假的 FedAvg 权重写进结果。
- `aggregate_with_defense(method='fedavg')` 与 A 的 `aggregate_updates` 输出一致，
  有单元测试保证。

## 2. 使用方式

```bash
# 单次运行：Median + Scaling 攻击
python -m experiments.train_fedavg_clients \
    --partition noniid --rounds 30 \
    --attack scaling --malicious-clients 0,1 \
    --aggregation median --run-tag median_scaling

# 批量矩阵：clean / sign_flip / scaling × 多种聚合
python -m experiments.run_defense_experiments \
    --rounds 30 --partition noniid \
    --methods fedavg,mean,median,trimmed_mean,multi_krum,norm_clip \
    --attacks none,sign_flip,scaling
```

## 3. 新增输出

每个训练结果目录新增：

```text
round_aggregation.csv     # 每轮方法、选中/排除客户端、裁剪阈值、聚合耗时
client_aggregation.csv    # 每轮每客户端的权重语义、选中标记
```

`client_updates/round_*.pt` 的顶层新增 `aggregation_info` 字段；原有
`client_updates`、`client_weights` 保留。`client_weights=None` 表示该方法
没有逐客户端权重（Median / Trimmed Mean）。

## 4. 正确性边界

- 单种子结果只作初步比较，不做统计显著性声明。
- 当前配置中的 `weight_decay` 未被训练入口应用；`experiment_config.json`
  记录 `weight_decay_applied: false`。
- 没有 C 的检测器，因此不报告 Precision / Recall / F1 / FPR / 检测延迟。
- Scaling 是通用更新缩放基线，不是完整后门攻击复现；不报告 ASR。
