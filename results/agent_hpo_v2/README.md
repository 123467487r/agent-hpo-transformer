# HPO Agent v2：clean_val_loss 目标 + 同预算随机对照

> 日期：2026-12-30  
> 依据：`docs/ppt/agent11_prompt_v2.md`（只读，未修改）  
> 脚本：`scripts/agent_hpo_transformer_v2.py`  
> 输出：`results/agent_hpo_v2/`  
> 总耗时：**963.4 s（约 16.1 分钟）**；设备 CUDA；训练种子 `[20261229, 20261230]`

## 1. v1 → v2 改动

| 项目 | v1（`results/agent_hpo/`，保留不动） | v2（本目录） |
|---|---|---|
| 选择目标 | clean/mild/severe 混合 18 样本 val_loss | **clean_val_loss**：6 个有目标 val 场景的 clean 样本均值 |
| 随机性 | 单 seed | **2 seeds `[20261229, 20261230]` 取平均**，记录两个 seed 值与标准差 |
| 搜索空间 epochs | 20/30/45 | **10/20/30**（给 2 seeds + 随机对照留时间） |
| 同预算对照 | 无 | **固定种子随机搜索 8 trials**（同一空间、同 2 seeds、不向 LLM 暴露） |
| LLM 防坑 | 无重复约束、失败 1 次 | 禁止重复已试配置和 baseline；解析/非法配置重试 1 次再回退随机 |
| 最终测试 | 单 seed、仅 best vs baseline | best LLM、best random、baseline 各 2 seeds；`test_v1` clean 9 场景 |

> v1 与 v2 的目标函数、epochs 档位、seed 数不同，数值不能直接横比；v2 的结论以本目录内部对照为准。

## 2. clean_val_loss 定义与 baseline

- 训练：v1_full 48 train 中 32 个有目标场景（16 单 + 16 双），每场景 2 clean + 2 mild + 2 severe = 192 训练样本（流程与 `train_transformer_weights.py` 一致，2 cm 网格、float16 J，种子 50000）。
- 验证：v1_full val12 中 6 个有目标场景；**clean 样本 6 个**作为主目标；mixed 样本 18 个（clean/mild/severe）仅作参考记录。
- 每个 trial：seeds 20261229/20261230 各训练一次，**每次按 clean-val loss 选最佳 epoch 状态**；`trial_score = mean(两个 seed 的 clean_val_loss)`；同时记录 mixed val_loss（18 样本）与耗时。
- baseline 配置：`lr=1e-3, d_model=32, n_layers=2, n_heads=4, d_ff=128, dropout=0, loss_w=0.02, epochs=30`；独立跑 2 seeds（不计入 8 次预算），作为曲线虚线：
  - clean_val_loss = **0.996022 ± 0.001130**（seed1 0.996820，seed2 0.995223）
  - mixed_val_loss = 1.165882
- 固定：batch=16、Adam(weight_decay=1e-4)。

## 3. 搜索空间与策略

| 参数 | 取值 |
|---|---|
| `lr` | `3e-4, 1e-3, 3e-3` |
| `d_model` | `16, 32, 48` |
| `n_layers` | `1, 2` |
| `n_heads` | `2, 4`（均整除 d_model） |
| `d_ff` | `64, 128, 256` |
| `dropout` | `0, 0.1` |
| `loss_w` | `0.02, 0.1` |
| `epochs` | `10, 20, 30` |

- **LLM 策略**：有 `ANTHROPIC_AUTH_TOKEN`，请求 `deepseek-chat`（返回 `deepseek-flash`，temperature=0）；每轮状态只含 baseline 指标、已试 LLM trials、当前最优、剩余预算、搜索空间；禁止重复已试配置/baseline；非法/重复配置重试 1 次，再失败回退随机。**不暴露 random 结果，不暴露 test_v1/v3/OOD**。
- **随机对照**：固定 `random_seed=20261231`，对同一搜索空间的合法配置做无放回随机抽样（8 trials，2 seeds 评估），与 LLM 用同一评估函数。
- 本次：**LLM 可用且使用**，8 次调用、0 次错误；所有 LLM trial 来源均为 `llm`。

## 4. LLM 策略 trials（8 次）

| trial | lr | d_model | layers | heads | d_ff | dropout | loss_w | epochs | clean_val_loss mean±std | mixed_val_loss | best_epoch (s1/s2) | 耗时 s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| 1 | 0.001 | 32 | 2 | 4 | 128 | 0.1 | 0.1 | 30 | 1.023288 ± 0.005679 | 1.170497 | - | 49.7 |
| 2 | 0.0003 | 32 | 2 | 4 | 128 | 0.0 | 0.02 | 30 | 1.009149 ± 0.007452 | 1.169604 | - | 47.4 |
| 3 | 0.003 | 32 | 2 | 4 | 128 | 0.0 | 0.02 | 30 | 0.995197 ± 0.000345 | 1.164894 | - | 49.4 |
| 4 | 0.003 | 32 | 2 | 4 | 128 | 0.0 | 0.02 | 20 | 0.995197 ± 0.000345 | 1.164894 | - | 35.5 |
| 5 | 0.003 | 32 | 2 | 4 | 128 | 0.0 | 0.02 | 10 | 1.005267 ± 0.005703 | 1.168521 | - | 16.5 |
| 6 | 0.003 | 32 | 2 | 4 | 128 | 0.0 | 0.1 | 20 | 1.021762 ± 0.004170 | 1.170407 | - | 34.7 |
| 7 | 0.003 | 48 | 2 | 4 | 256 | 0.0 | 0.02 | 20 | 0.995189 ± 0.000529 | 1.163553 | - | 34.0 |
| **8** | **0.003** | **48** | **2** | **4** | **256** | **0.0** | **0.02** | **30** | **0.995189 ± 0.000529** | **1.163553** | - | **52.0** |

- LLM 最优：trial 8，`clean_val_loss = 0.995189 ± 0.000529`，相对 baseline 降低 **0.000833（约 0.084%）**。
- 趋势：`lr=3e-3`、`loss_w=0.02` 明显更好；`d_model=48/d_ff=256` 略有帮助；trial 4 与 trial 3、trial 8 与 trial 7 clean 值相同，是因为最佳 epoch 状态出现在 20 epoch 之前（20/30 epoch 选到了同一状态）。
- 完整 best_epoch 见 `trials_llm.csv` / `trials.jsonl`。

## 5. 随机对照 trials（8 次，固定种子）

| trial | lr | d_model | layers | heads | d_ff | dropout | loss_w | epochs | clean_val_loss mean±std | mixed_val_loss | 耗时 s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | 0.003 | 16 | 1 | 2 | 256 | 0.1 | 0.1 | 30 | 1.027012 ± 0.001909 | 1.171910 | 51.4 |
| 2 | 0.003 | 16 | 1 | 4 | 64 | 0.1 | 0.1 | 10 | 1.032079 ± 0.000437 | 1.174163 | 15.9 |
| 3 | 0.003 | 32 | 1 | 4 | 128 | 0.1 | 0.1 | 20 | 1.025850 ± 0.001335 | 1.171675 | 32.5 |
| 4 | 0.003 | 48 | 1 | 4 | 256 | 0.0 | 0.1 | 20 | 1.028897 ± 0.004937 | 1.172874 | 33.5 |
| 5 | 0.001 | 16 | 2 | 4 | 128 | 0.1 | 0.1 | 30 | 1.027153 ± 0.001350 | 1.172059 | 49.0 |
| 6 | 0.0003 | 32 | 1 | 4 | 256 | 0.0 | 0.02 | 10 | 1.024707 ± 0.001142 | 1.173703 | 19.2 |
| **7** | **0.003** | **32** | **2** | **2** | **128** | **0.0** | **0.02** | **30** | **0.995002 ± 0.000163** | **1.164801** | **52.1** |
| 8 | 0.001 | 48 | 2 | 4 | 64 | 0.0 | 0.02 | 10 | 1.011340 ± 0.003728 | 1.170059 | 17.1 |

- 随机最优：trial 7，`clean_val_loss = 0.995002 ± 0.000163`，相对 baseline 降低 **0.001020（约 0.102%）**。
- **random best（0.995002）略低于 LLM best（0.995189）**，差 0.000187；在 8 trials 小预算下 LLM 没有优于随机对照。

## 6. clean_val_loss 汇总

| 方法 | clean_val_loss mean ± std | 相对 baseline |
|---|---:|---:|
| baseline（2 seeds） | 0.996022 ± 0.001130 | — |
| **LLM 最优（trial 8）** | **0.995189 ± 0.000529** | -0.000833（-0.084%） |
| **随机最优（trial 7）** | **0.995002 ± 0.000163** | -0.001020（-0.102%） |

## 7. 最终 test_v1 clean 评估（9 个有目标场景，2 seeds 重训）

`test_v1_clean_eval.csv` 含逐场景结果；下表为 9 场景平均误差（cm）：

| 方法 | seed 20261229 | seed 20261230 | mean ± std（2 seeds） |
|---|---:|---:|---:|
| best LLM（trial 8） | 3.77 | 3.98 | **3.88 ± 0.15** |
| best random（trial 7） | 4.00 | 3.75 | **3.88 ± 0.18** |
| baseline | 3.98 | 3.93 | **3.96 ± 0.04** |

- LLM 与 random 的 test_v1 clean 误差同为 3.88 cm，均比 baseline 3.96 cm 略低 0.08 cm；
- 2 seeds 间波动约 0.15–0.18 cm（LLM/random）大于二者差距，**不能据此说 LLM 优于 random 或明显优于 baseline**；
- 相比 v1 的结论（v1 LLM best test 4.19 vs baseline 4.08 cm，反而略差），v2 改成 clean 目标 + 2 seeds 后，val 与 test 方向一致为“略好于 baseline”，但提升幅度很小（≈0.08 cm，约 2%）；
- 注：v1/v2 的 baseline 也不同（v1 epochs=45、single seed 混合 val 选模；v2 epochs=30、2 seeds clean-val 选模），不能直接数值横比。

## 8. 文件与运行

```text
results/agent_hpo_v2/
  README.md
  trials_llm.csv / trials_random.csv / trials.jsonl
  best_config.json
  agent_hpo_v2_curve.png
  test_v1_clean_eval.csv
  logs/（baseline、每个 trial × 2 seeds、final 训练日志）
```

```bat
cd C:\Users\pc\Desktop\毕业设计
python scripts\agent_hpo_transformer_v2.py --max-trials 8
```

## 9. 耗时拆分与警告

- 总耗时 **963.4 s（约 16.1 分钟）**：
  - 样本缓存 144.7 s；
  - baseline 参考 50.8 s；
  - LLM 8 trials 共 319.2 s；随机 8 trials 共 270.7 s；
  - 最终重训 3 配置 ×2 seeds + test_v1 evaluate 约 164.5 s（含在总耗时中）。
- LLM：`llm_available=true, llm_used=true, llm_calls=8, llm_errors=0`；无失败/回退。
- 局限：训练场景仅 32 个有目标场景、192 样本；每 trial 2 seeds 仍少；test_v1 clean 仅 9 场景；LLM 与 random 差异小于 seed 噪声；`loss_w=0.1`、dropout 0.1 在本次明显不利，但仍只是 8 trial 的结论。
- 未修改 `docs/ppt/`、`scripts/train_transformer_weights.py`、`scripts/taskb_b1_weights.py`、`scripts/agent_hpo_transformer.py`、`results/agent_hpo/`；未重跑 gprMax。
