# HPO Agent v3：多动作 LLM Agent（数据选择 / 增强 / HPO / 诊断 / 仿真）

> 日期：2026-12-30  
> 依据：`docs/ppt/agent11_prompt_v3.md`（只读，未修改）  
> 脚本：`scripts/agent_hpo_transformer_v3.py`  
> 输出：`results/agent_hpo_v3/`  
> 总耗时：**397.5 s（约 6.6 分钟）**；设备 CUDA；seeds `[20261229, 20261230]`

## 1. v1/v2 → v3 改动

| 能力 | v1 | v2 | **v3** |
|---|---|---|---|
| 动作空间 | 仅给一组超参 | 仅给一组超参 | `SELECT_DATA / AUGMENT / SET_HPO / TRAIN_EVAL / DIAGNOSE / SIMULATE_SCENE / STOP` |
| 数据选择 | 固定 32 个有目标 train 场景 | 固定 32 个 | Agent 可从 48 train 场景池（32 有目标 + 16 空）按墙材/厚度/目标数/显式列表筛选，禁止 val12 |
| 数据增强 | 固定 2/2/2 | 固定 2/2/2 | `mode_mix` + `custom_perturbations`（noise_snr_db/jitter_ps/gain_jitter/dropout/count），按配方 hash 缓存，单次新增 ≤96、总缓存 ≤384 |
| 新数据仿真 | 无 | 无 | `SIMULATE_SCENE`：从 6 个未仿真 train 单目标候选中选 1 个调 gprMax（≤720 s 超时，relabel/check 校验），最多 1 次 |
| 诊断 | 无 | 无 | `DIAGNOSE` 返回 clean/mild/severe 分档、墙材/目标数分组、逐 val 场景、loss 三项分量、train-val gap、历史与配方摘要 |
| 记忆/预算 | 无 | 记忆简略 | memory + 禁止重复（数据配方+HPO）组合；12 actions / 6 trials / 1 simulate / 40 min 硬限制 |
| 目标 | mixed val_loss | clean_val_loss | **clean_val_loss**（6 个 clean val 样本，2 seeds 均值） |

> v1/v2 脚本与结果目录未改动；本目录独立输出。

## 2. 固定验证集与 baseline

- 验证集：`trainval60_manifest.json` 的 val12 中有目标的 6 个场景 × clean = 6 个样本；mixed val 18 个样本仅作参考；test_v1/v3/OOD 不进入 LLM 状态、不参与选择。
- 每个 trial 用 seeds `20261229, 20261230` 各训练一次，按 clean-val loss 选最佳 epoch，`trial_score = mean(2 seeds clean_val_loss)`。
- baseline（不计入 6 次 trial 预算）：默认数据配方（48 train 场景，mode_mix 2/2/2，无 custom；实际 32 个有目标场景 ×6 =192 样本）+ `lr=1e-3, d_model=32, n_layers=2, n_heads=4, d_ff=128, dropout=0, loss_w=0.02, epochs=30`：
  - clean_val_loss = **0.998230 ± 0.004275**（seed1 1.001253，seed2 0.995207）
  - mixed_val_loss = 1.210396

## 3. 搜索空间（SET_HPO）

| 参数 | 取值 |
|---|---|
| `lr` | `3e-4, 1e-3, 3e-3` |
| `d_model` | `16, 32, 48` |
| `n_layers` | `1, 2` |
| `n_heads` | `2, 4`（整除 d_model） |
| `d_ff` | `64, 128, 256` |
| `dropout` | `0, 0.1` |
| `loss_w` | `0.02, 0.1` |
| `epochs` | `10, 20, 30` |

## 4. 动作轨迹（12 步，全部由 LLM 发起）

| 步 | LLM 动作 | 执行动作 | 结果/说明 |
|---:|---|---|---|
| 1 | SET_HPO | SET_HPO | 设置 dropout=0.1, loss_w=0.1（其余 baseline） |
| 2 | TRAIN_EVAL | TRAIN_EVAL | trial 1：clean_val_loss 1.023560 ± 0.006071，比 baseline 差 |
| 3 | DIAGNOSE | DIAGNOSE | 返回分档/分组/逐场景/gap 诊断（gap≈0.174，severe 差） |
| 4 | SET_HPO | SET_HPO | 改为 loss_w=0.1, dropout=0.1, epochs=30 的邻近配置 |
| 5 | SET_HPO | SET_HPO | 再次设置 HPO（未重复当前配置，接受） |
| 6 | SET_HPO | **TRAIN_EVAL（fallback）** | LLM 重复未变化配置被拒，自动回退；trial 2：1.003103 ± 0.008550 |
| 7 | DIAGNOSE | DIAGNOSE | 返回 trial 2 诊断（gap≈0.189） |
| 8 | SET_HPO | SET_HPO | 设为 lr=3e-3, dropout=0, loss_w=0.02, epochs=30 |
| 9 | SET_HPO | **SET_HPO（fallback）** | 重复未变化配置被拒，回退；动作仍为 SET_HPO |
| 10 | SET_HPO | **TRAIN_EVAL（fallback）** | trial 3：clean_val_loss **0.997717 ± 0.001910**（最优） |
| 11 | DIAGNOSE | DIAGNOSE | 返回 trial 3 诊断 |
| 12 | SET_HPO | **SET_HPO（fallback）** | 重复配置被拒，回退；达到 max_actions=12 停止 |

- **没有使用 `SELECT_DATA`、`AUGMENT`、`SIMULATE_SCENE`**：LLM 始终只做 `SET_HPO`/`TRAIN_EVAL`/`DIAGNOSE`；数据配方保持默认（48 train 场景、2/2/2、无 custom）。
- `SIMULATE_SCENE` = **未使用（sim_used=0）**；`sim_candidates.json` 中 6 个候选（gypsum 0002/0003、plywood 0050/0051、brick 0098/0099）均未仿真；`sim_logs/README.txt` 说明未执行。
- LLM 调用了 12 次，0 次解析/API 错误；工具层共拒绝 4 次重复配置（action 6/9/10/12）并触发 fallback（fallback 在同一 action 步内完成，未增加 actions 计数）。
- 停止原因：`max_actions`（12 步用尽）；`trials_run=3`（未达 6 trials 上限）。

## 5. Trials 表（3 次实际 trial）

| trial | 数据配方 | lr | d_model | layers | heads | d_ff | dropout | loss_w | epochs | clean_val_loss mean±std | mixed_val_loss | train_loss | gap | 耗时 s | keep |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 默认 hash `eccaa51df9a0`，48 场景/192 样本/2-2-2 | 0.001 | 32 | 2 | 4 | 128 | 0.1 | 0.1 | 30 | 1.023560 ± 0.006071 | 1.210328 | 1.197123 | 0.173564 | 43.8 | True（首个） |
| 2 | 同上 | 0.001 | 32 | 2 | 4 | 128 | 0.0 | 0.02 | 20 | 1.003103 ± 0.008550 | 1.212013 | 1.191815 | 0.188712 | 28.5 | True |
| **3** | **同上** | **0.003** | **32** | **2** | **4** | **128** | **0.0** | **0.02** | **30** | **0.997717 ± 0.001910** | **1.208120** | **1.189852** | **0.192135** | **42.3** | **True** |

- `data_recipes.json` 只记录了 1 个配方（默认配方）；`best_data.json` 的 `contains_simulated_scene=false`、`simulated_scene_used=[]`。

## 6. Best_data + Best_hpo

- **best_data**：默认配方 hash `eccaa51df9a0`：48 个 train 场景（32 有目标 + 16 空），`mode_mix={clean:2, mild:2, severe:2}`，`custom=[]`，实际 192 个样本。
- **best_hpo**：`lr=3e-3, d_model=32, n_layers=2, n_heads=4, d_ff=128, dropout=0.0, loss_w=0.02, epochs=30`（trial 3）。
- **best clean_val_loss = 0.997717 ± 0.001910**；baseline **0.998230 ± 0.004275**；绝对降低 **0.000513（约 0.051%）**。

## 7. 最终 test_v1 clean 评估（9 个有目标场景，2 seeds 重训）

`test_v1_clean_eval.csv` 含逐场景结果；汇总（cm）：

| 方法 | seed 20261229 | seed 20261230 | mean ± std |
|---|---:|---:|---:|
| best_v3（默认数据 + best_hpo） | 4.67 | 4.21 | **4.44 ± 0.33** |
| baseline（默认数据 + baseline HPO） | 4.21 | 3.84 | **4.03 ± 0.26** |

- **best_v3 的 test_v1 clean 平均误差 4.44 ± 0.33 cm，比 baseline 4.03 ± 0.26 cm 差 0.41 cm**；
- 与 v2 的结论（LLM/random best 3.88 cm vs baseline 3.96 cm）相比，v3 本次由于 LLM 反复只调 HPO、未利用数据选择/增强/仿真，且只完成 3 个 trial，结果更差；
- 没有新仿真场景，因此不存在“新仿真场景贡献”可报告（`sim_used=0`）。

## 8. 耗时拆分与限制/失败记录

- 总耗时 **397.5 s（约 6.6 分钟）**：validation 样本缓存 + baseline（2 seeds）+ 3 个 trial（2 seeds）+ 10 次 LLM 调用/动作 + 最终 2 配置×2 seeds 重训与 test_v1 评估；均在 40 分钟硬限制内。
- 主要失败/警告：
  1. LLM 策略反复调用 `SET_HPO` 或重复设置同一配置，未按预期执行 `SELECT_DATA`/`AUGMENT`/`SIMULATE_SCENE`；工具拒绝重复配置后靠 fallback 才推进到 3 个 trial；
  2. 12 个 action 预算内只完成 3 个 trial（上限 6）；
  3. `best_hpo` 的 val 指标略好于 baseline（0.05%），但 test_v1 clean 误差反而变差（4.44 vs 4.03 cm）；说明 2 个 seed、9 个测试场景的噪声与 val/test 不完全一致仍主导结论；
  4. 数据选择/增强/仿真工具虽然已实现并通过代码路径（缓存按配方 hash、样本上限 96/384、仿真候选与 720 s 超时等），但本次 LLM 未选用，因此没有实际数据配方变化或新场景贡献；
  5. 未修改 `docs/ppt/`、既有训练脚本、v1/v2 脚本与结果；未重跑已有场景 gprMax。

## 9. 输出文件

```text
results/agent_hpo_v3/
  README.md
  actions.jsonl             每步动作 + 原始 LLM 动作/错误 + prompt/response/usage
  trials.csv                3 次 trial 的数据配方/HPO/指标/耗时/keep
  data_recipes.json         已评估数据配方（本次只有默认配方）
  best_config.json          best_hpo + baseline + 最终 test 评估 + 预算/耗时
  best_data.json            best 数据配方（默认 48 场景/192 样本）
  agent_hpo_v3_curve.png    clean_val_loss vs trial + best-so-far + baseline
  sim_candidates.json       6 个未仿真的 train 单目标候选场景
  sim_logs/README.txt       未执行 SIMULATE_SCENE 的说明
  test_v1_clean_eval.csv    逐场景 test_v1 clean 误差
  logs/                     baseline/trial/final 每 seed 训练日志
```

运行命令：

```bat
cd C:\Users\pc\Desktop\毕业设计
python scripts\agent_hpo_transformer_v3.py
```
