# 成员 B：模型更新投毒攻击模块

本目录当前**仅实现 Sign-flipping（符号翻转）与 Scaling（更新缩放）**，直接接入 A 的同步 FedAvg 平台。默认 `--attack none` 时不施加攻击，保留原有基线流程。

本模块只包含上述两种攻击；Krum、Trimmed Mean 等鲁棒聚合方法属于防御集成工作，不在本目录实现。

## 1. 文件与职责

- `__init__.py`：导出攻击配置、攻击函数和真值写入器。
- `poisoning.py`：实现攻击变换、攻击轮次控制、强度计算、更新范数重算和攻击真值记录。
- `experiments/train_fedavg_clients.py`：在客户端本地训练完成后、服务器聚合前调用攻击模块。

攻击只修改被选中客户端上传包中的 `delta_model`，并同步重算 `update_norm`；不会把绝对模型参数当作增量乘系数，也不会修改 `client_id`、`round_id`、`global_model_version` 或 `n_samples`。

## 2. 命令行参数

| 参数 | 含义 |
|---|---|
| `--attack` | `none`（默认）、`sign_flip` 或 `scaling` |
| `--malicious-clients` | 恶意客户端 ID，逗号分隔，例如 `0,1` |
| `--attack-start-round` | 攻击起始轮，包含该轮，默认 1 |
| `--attack-end-round` | 攻击结束轮，包含该轮；0 表示持续到最后一轮 |
| `--attack-strength` | 可选强度：Sign-flipping 的 γ 或 Scaling 的 λ；不传时按攻击类型自动确定 |

当前命令行只支持上表列出的参数；旧版说明中的其他参数不属于本版本。

## 3. 两种攻击的定义

### Sign-flipping

\[
\Delta_m=-\gamma\Delta_{local}
\]

默认 γ=1。只要求攻击者能够修改自己上传的模型更新。

### Scaling

\[
\Delta_m=\lambda\Delta_{local}
\]

当前实现**不默认取反**。A 的平台按样本量加权聚合，因此未显式传入强度时：

\[
\lambda=\frac{total\_samples}{malicious\_samples}
\]

本次 Non-IID 初步实验中，总训练样本为 45000，恶意客户端 0、1 的样本合计为 6517，自动强度约为 6.905。该系数用于构造通用更新缩放基线，不代表完整复现任何论文的后门或模型替换攻击。

## 4. 运行方式

以下命令均在**项目根目录**执行，推荐使用模块方式，避免子目录直接运行导致找不到 `fl_platform`。

```powershell
# 无攻击基线
python -m experiments.train_fedavg_clients --partition noniid --rounds 3 --attack none

# Sign-flipping：客户端 0、1 全程攻击
python -m experiments.train_fedavg_clients --partition noniid --rounds 3 --attack sign_flip --malicious-clients 0,1 --attack-start-round 1 --attack-end-round 0 --attack-strength 1

# Scaling：客户端 0、1 全程攻击，强度自动按样本量计算
python -m experiments.train_fedavg_clients --partition noniid --rounds 3 --attack scaling --malicious-clients 0,1 --attack-start-round 1 --attack-end-round 0

# 顺序运行三组实验并自动生成汇总
python -m experiments.run_attack_experiments --rounds 30
```

首次运行前先准备数据和固定划分：

```powershell
python -m experiments.download_cifar10
python -m unittest discover -s tests -v
```

如果机器上的 PyTorch CUDA 构建与显卡不兼容，可先按团队统一环境修复；本次已完成的初步实验使用 CPU，不影响结果文件的生成。

## 5. 攻击真值与 C 的接口

每次训练会保存 `attack_truth.csv`，字段为：

```text
round_id, client_id, is_malicious_client, attack_active, attack_type, attack_strength
```

- `is_malicious_client`：客户端是否在恶意名单中。
- `attack_active`：该轮是否实际施加了攻击。
- 真值只用于离线评价，**检测器运行时不得读取**。

给 C 的联调包由以下命令生成：

```powershell
python -m experiments.export_c_debug_bundle --manifest "results/member_b_attack_batch_final_30rounds/batch_manifest.json"
```

检测输入位于 `for_C/detector_inputs/`；`for_C/labels/` 仅用于离线评价。当前训练生成的更新文件使用顶层 `client_updates` 字段，读取历史参考结果时应先核对其字段版本。

## 6. 结果边界

30 轮三组结果是固定数据划分、单个种子和当前训练协议下的初步对比，不是多随机种子统计结论。报告时应同时记录数据划分、客户端数、恶意客户端、攻击窗口、强度和评价指标；不要将 Scaling 结果表述为完整后门攻击复现。
