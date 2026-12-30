# Agent HPO：LLM 策略 + 工具层的 Transformer 权重头自动调参

> 日期：2026-12-30  
> 依据：`docs/ppt/agent11_prompt.md`（只读，未修改）  
> 脚本：`scripts/agent_hpo_transformer.py`  
> 设备：CUDA；随机种子 `20261229`；总耗时 **491.0 s（约 8.2 分钟）**

## 1. 任务与方案

为手写 Transformer 权重头（`scripts/train_transformer_weights.py` 中的 `TraceTransformerWeightHead`）自动选择训练配置，在 8 次试验预算内最小化验证损失 `val_loss`。

- **样本缓存（只做一次）**：
  - 训练：`data/sim/v1_full/trainval60_manifest.json` 的 48 个 train 场景中 32 个有目标场景（16 单 + 16 双），每场景 2 clean + 2 mild + 2 severe = **192 个样本**；
  - 验证：12 个 val 场景中 6 个有目标场景 ×3 档 = **18 个样本**；
  - 特征/J 图流程与 `train_transformer_weights.py` 完全一致（2 cm 网格、float16 J、种子 50000/70000）；构建缓存耗时 139.7 s。
- **工具层**：复用 `TraceTransformerWeightHead`（手写多头自注意力/Pre-LN Encoder/位置编码），本地 `_loss_batch_w` 支持 `loss_w` 参数；Adam（weight_decay=1e-4）、batch=16、seed=20261229 固定；每个 trial 按 val_loss 选最佳 epoch 状态。
- **baseline 参考**：`lr=1e-3, d_model=32, n_layers=2, n_heads=4, d_ff=128, dropout=0, loss_w=0.02, epochs=45`；单独跑一次作为曲线虚线基准（`val_loss=1.20706`，耗时 43.0 s）。

## 2. 搜索空间

| 参数 | 取值 |
|---|---|
| `lr` | `3e-4, 1e-3, 3e-3` |
| `d_model` | `16, 32, 48` |
| `n_layers` | `1, 2` |
| `n_heads` | `2, 4`（均整除 d_model） |
| `d_ff` | `64, 128, 256` |
| `dropout` | `0, 0.1` |
| `loss_w` | `0.02, 0.1` |
| `epochs` | `20, 30, 45` |

固定：`batch=16`、Adam(`weight_decay=1e-4`)、`seed=20261229`。

## 3. LLM 策略与兜底

- **有 API key 时（本次运行）**：读取 `ANTHROPIC_AUTH_TOKEN` / `ANTHROPIC_BASE_URL` / `ANTHROPIC_MODEL`（请求 `deepseek-chat`，返回 `deepseek-flash`），temperature=0；每轮把状态（trial、剩余预算、搜索空间、已试配置和 val_loss、当前最优、baseline）发给 LLM，要求严格返回 `{"action":"NEXT"|"STOP","config":{...},"reason":"..."}`；越界/非法配置做最近合法值裁剪或回退。
- **无 key / 调用失败兜底**：trial 1 用 baseline 配置，之后用固定种子随机搜索 + 当前最优附近扰动；配置来源记 `baseline` / `fallback`。
- 本次：**LLM 可用且实际使用**，8 次调用，0 次错误（`llm_used=true, llm_calls=8, llm_errors=0`）；8 次配置来源均为 `llm`。

## 4. 运行命令

```bat
cd C:\Users\pc\Desktop\毕业设计
python scripts\agent_hpo_transformer.py --max-trials 8
```

输出：`results/agent_hpo/`（`trials.csv`、`trials.jsonl`、`best_config.json`、`agent_hpo_curve.png`、`logs/`、`test_v1_clean_eval.csv`、本 README）。

## 5. Trials 表（8 次，全部由 LLM 选参）

| trial | 来源 | lr | d_model | layers | heads | d_ff | dropout | loss_w | epochs | train_loss | val_loss | best_epoch | 耗时 s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | llm | 0.001 | 32 | 2 | 4 | 128 | 0.1 | 0.1 | 30 | 1.19704 | 1.21147 | 19 | 27.2 |
| 2 | llm | 0.001 | 32 | 2 | 4 | 128 | 0.0 | 0.02 | 45 | 1.18821 | 1.20706 | 45 | 41.3 |
| 3 | llm | 0.003 | 32 | 2 | 4 | 128 | 0.0 | 0.02 | 45 | 1.18722 | 1.20528 | 45 | 37.4 |
| 4 | llm | 0.003 | 48 | 2 | 4 | 256 | 0.0 | 0.02 | 45 | 1.18470 | 1.20499 | 30 | 40.9 |
| **5** | **llm** | **0.003** | **48** | **2** | **4** | **256** | **0.1** | **0.02** | **45** | **1.18587** | **1.20257** | **39** | **42.1** |
| 6 | llm | 0.003 | 48 | 2 | 4 | 256 | 0.1 | 0.1 | 45 | 1.19826 | 1.21290 | 12 | 39.2 |
| 7 | llm | 0.003 | 48 | 2 | 4 | 256 | 0.1 | 0.02 | 30 | 1.18750 | 1.20404 | 29 | 25.2 |
| 8 | llm | 0.003 | 48 | 2 | 2 | 256 | 0.1 | 0.02 | 45 | 1.18529 | 1.20287 | 39 | 38.5 |

- **最优配置（trial 5）**：`lr=3e-3, d_model=48, n_layers=2, n_heads=4, d_ff=256, dropout=0.1, loss_w=0.02, epochs=45`；
- 最优 `val_loss = 1.20257`，baseline `val_loss = 1.20706`，相对降低约 **0.00449（0.37%）**；
- 曲线：`agent_hpo_curve.png`（蓝=每次 trial val_loss，橙=best-so-far，灰虚线=baseline；trial 6 的 loss_w=0.1 明显变差 1.21290）。

## 6. 可选测试：test_v1 clean 9 场景

时间允许，已用 `best_config` 与 baseline 各重训一次，在 `test_v1` 9 个有目标场景的 clean 数据上评估（`test_v1_clean_eval.csv`）：

| 方法 | 平均定位误差 cm |
|---|---:|
| best_config（trial 5） | 4.19 |
| baseline（原配置） | 4.08 |

- 虽然 `best_config` 的 val_loss 更低，但 test_v1 clean 平均误差略差（4.19 vs 4.08 cm）；val_loss 是 clean/mild/severe 混合的验证目标，和 clean 定位误差不一致，需要谨慎下结论；
- 分场景差异主要在 scene_0001（5.83 vs 6.32，best 更好）、scene_0007（4.49 vs 3.58，best 更差）、scene_0015（3.26 vs 2.68，best 更差）。

## 7. 结论与警告

- LLM HPO 在 8 次预算内找到了比 baseline 更低的 val_loss（1.20257 vs 1.20706），主要方向是 **更高学习率（3e-3）+ 更大 d_model/d_ff（48/256）+ 轻微 dropout（0.1）**；`loss_w=0.1`（trial 6）明显变差。
- 但 val_loss 改善幅度很小（0.37%），且在 test_v1 clean 上平均误差没有同步改善（4.19 vs 4.08 cm）；不能宣称该配置在定位指标上优于原配置。
- 本次运行无失败/无 LLM 错误；耗时 491.0 s（缓存 139.7 s + baseline 43.0 s + 8 trials 291.9 s + 可选测试约 42 s，四舍五入）。
- 注意：为保持 8 次 trial 预算，baseline 参考是独立运行，不计入 trials；trial 2 也恰好选择了 baseline 配置，因此两次数值一致（1.20706）。
