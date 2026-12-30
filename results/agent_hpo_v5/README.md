# HPO Agent v5：按墙材分层 44/16 + 均值/最差墙材联合目标

> 日期：2026-12-30  
> 依据：`docs/ppt/agent11_prompt_v5.md`（只读，未修改）  
> 脚本：`scripts/agent_hpo_transformer_v5.py`  
> 输出：`results/agent_hpo_v5/`  
> 总耗时：**1150.6 s（约 19.2 分钟）**；设备 CUDA；seeds `[20261229, 20261230]`

## 1. v4 → v5 改动

| 项目 | v4 | **v5** |
|---|---|---|
| train/val 划分 | 原 manifest train48/val12（val 有目标 6 个，墙材分布 gypsum2/plywood2/brick1/concrete1，不含 plywood test 对齐） | **对 60 个已仿真 v1_full 场景按墙材分层重建：44 train / 16 val**；每种墙材 4 个 val = 2 单目标 + 1 双目标 + 1 空；val 12 个有目标（4 墙材各 3 个） |
| 目标函数 | clean_loc_err_cm（6 样本均值） | **score = mean_err + 0.3 × max_material_err**（12 个 clean val 样本；按墙材分组；2 seeds 均值；并列时取 clean_val_loss 小） |
| 数据选择约束 | 仅 C 墙材/厚度/目标数筛选、禁止 val | 新增 **≥3 种墙材且每种被选墙材 ≥4 场景** 的硬约束；不合格直接报错（不耗 action） |
| 缓存 | 总 384 / 单次 96 | **总 768 / 单次 128**；状态显示 `cache_used / cache_remaining / max_new_now`；超限错误给出剩余额度与调整建议 |
| fallback | 数据动作 → HPO 序列 | 数据动作（优先满足墙材覆盖）→ 未试 HPO → STOP 轮换；被拒 `AUGMENT`/`SELECT_DATA` 不耗 action |
| 仿真 | 保留，未使用 | 保留（≤1 次、720 s 超时、剩余 <15 min 拒绝）；**本次使用了 1 次**，仿真 `scene_0002` |

> v1/v2/v3/v4 脚本与结果目录未改动；本目录独立输出。

## 2. 分层划分 `split.json`

- 数据池：`trainval60_manifest.json` 的 `train48 + val12` 共 60 个已仿真场景（v1_full，4 种墙材 ×15 个）。
- 规则：每种墙材按 scene_id 排序，固定随机种子 `20261230 + material_index` 抽 2 单目标 + 1 双目标 + 1 空作为 val；其余 11 个/墙材为 train；确定性可复现，不改原 manifest。
- 结果：**train 44 / val 16**（val 12 有目标 + 4 空）：
  - `val_target_ids`（12）：`scene_0001, 0018, 0025, 0052, 0073, 0089, 0097, 0133, 0137, 0145, 0148, 0173`
  - `val_empty_ids`（4）：`scene_0007, 0091, 0143, 0175`
  - 每墙材：`total=15, val=4, val_target=3, train=11`；原始来源计数：brick 0/1/2=6/4/5、concrete=6/5/4、gypsum=5/5/5、plywood=5/5/5。
- 验证样本：val 12 个有目标场景；clean 12 个样本为主目标；mixed 36 个（clean/mild/severe 各 12）作辅助。
- baseline：默认数据配方（全部 44 train 场景，mode_mix 2/2/2，无 custom；实际 26 个有目标场景 ×6 = 156 样本）+ baseline HPO（`lr=1e-3, d_model=32, n_layers=2, n_heads=4, d_ff=128, dropout=0, loss_w=0.02, epochs=30`），2 seeds，不计入 trial 预算。

## 3. 目标定义

- 每个 epoch 在 12 个 clean val 样本（1 cm J 图，`_metrics_for_targets`）上计算定位误差：
  - `mean_err`：12 个样本平均；
  - `mat_err[m]`：按墙材 gypsum/plywood/brick/concrete 分组平均（各 3 个场景）；
  - `worst_mat` / `worst_mat_err`：最差墙材及其误差；
  - **score = mean_err + 0.3 × worst_mat_err**。
- 每个 seed 按 score 最小（并列取 clean_val_loss 小）保存最佳 epoch；`trial_score` 为 2 seeds 均值；最终 best 按 `clean_score_mean`。

## 4. 动作统计与轨迹

**动作统计（18 个有效 actions）**

| 动作 | 次数 |
|---|---:|
| `SET_HPO` | 4（3 LLM + 1 fallback） |
| `AUGMENT` | 4 |
| `TRAIN_EVAL` | 5 |
| `DIAGNOSE` | 4 |
| `SIMULATE_SCENE` | **1** |
| `SELECT_DATA` | 0 |
| `STOP` | 0 |

- 停止原因：`max_actions=18`；`duplicate_rejections=0`；`retries=2`；`fallbacks=1`；`data_action_used=true`（AUGMENT ×4、SIMULATE_SCENE ×1）；LLM 调用 20 次，0 错误。

**轨迹摘要**

| action | 动作 | 来源 | 结果摘要 |
|---:|---|---|---|
| 1 | SET_HPO | llm | lr3e-3, d48, dff256, dropout0.1 |
| 2 | AUGMENT | llm | 44 场景，mode 2/2/2 + custom(n20,j50,g0.05,d0.05,×2) → 208 样本 |
| 3 | TRAIN_EVAL | llm | trial 1：score 33.6642，mean 23.7917，worst gypsum 32.9083 |
| 4 | DIAGNOSE | llm | 返回分墙材/单双/逐场景诊断 |
| 5 | SIMULATE_SCENE | llm | **仿真 `scene_0002`**（gypsum 单目标），run_sims 325.1 s，relabel/check ok，总耗时 332.3 s；加入 pool |
| 6 | AUGMENT | llm | 44 场景，mode 3/2/1 + custom(n25,j30,g0.03,d0.02,×2) → 208 样本 |
| 7 | TRAIN_EVAL | llm | trial 2：score 33.7523，mean 23.9258，worst gypsum 32.7550 |
| 8 | DIAGNOSE | llm | 返回 trial 2 诊断 |
| 9 | SET_HPO | llm | lr1e-3, d48, dff256, dropout0.1 |
| 10 | AUGMENT | llm | 44 场景，mode 3/2/1 + 2 个 custom（+n15,j80,g0.08,d0.08,×1）→ 234 样本 |
| 11 | TRAIN_EVAL | llm | trial 3：score 31.9918，mean 21.7463，worst gypsum 33.4667 |
| 12 | DIAGNOSE | llm | 返回 trial 3 诊断 |
| 13 | AUGMENT | llm | 同配方（234 样本，cust 2 项） |
| 14 | TRAIN_EVAL | llm | trial 4：score 33.9333，mean 23.9233，worst gypsum 33.3667 |
| 15 | DIAGNOSE | llm | 返回 trial 4 诊断 |
| 16 | SET_HPO | llm | lr1e-3, d48, dff256, dropout0.1, loss_w0.1 |
| 17 | TRAIN_EVAL | llm | **trial 5：score 30.1706，mean 18.9496，worst gypsum 37.4033（最优）** |
| 18 | SET_HPO | fallback | LLM 3 次重复提交已评估 TRAIN_EVAL 被拒，fallback 设置新 HPO；达到 max_actions |

- `SELECT_DATA` 未被选中；`SIMULATE_SCENE` 使用了 1 次仿真 `scene_0002`，但**之后没有 SELECT_DATA 把 `scene_0002` 选入训练配方**，因此 `best_data.contains_simulated_scene=false`，新仿真场景未贡献到 best 配方。

## 5. Trials 表

| trial | 数据配方（hash/场景/样本/wall counts/mode/custom） | lr | d_model | layers | heads | d_ff | dropout | loss_w | epochs | **score** | **mean_err cm** | **worst mat (err cm)** | gypsum / plywood / brick / concrete cm | clean_val_loss | keep |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---|
| 1 | 455b96c0884f / 44 / 208 / 11each / 2-2-2 / n20,j50,g.05,d.05,×2 | 0.003 | 48 | 2 | 4 | 256 | 0.1 | 0.02 | 30 | 33.6642 ± 0.3413 | 23.7917 ± 0.2416 | gypsum (32.91) | 32.91 / 29.87 / 29.32 / 3.07 | 1.088793 | True |
| 2 | eda081895a3a / 44 / 208 / 11each / 3-2-1 / n25,j30,g.03,d.02,×2 | 0.003 | 48 | 2 | 4 | 256 | 0.1 | 0.02 | 30 | 33.7523 ± 0.5753 | 23.9258 ± 0.3936 | gypsum (32.76) | 32.76 / 30.01 / 29.69 / 3.25 | 1.084829 | False |
| 3 | 455b96c0884f / 44 / 208 / 11each / 2-2-2 / n20,j50,g.05,d.05,×2 | 0.001 | 48 | 2 | 4 | 256 | 0.1 | 0.02 | 30 | 31.9918 ± 2.6605 | 21.7463 ± 3.0883 | gypsum (33.47) | 33.47 / 32.56 / 17.06 / 3.90 | 1.081929 | True |
| 4 | 76769fc22c6d / 44 / 234 / 11each / 3-2-1 / 2 custom | 0.001 | 48 | 2 | 4 | 256 | 0.1 | 0.02 | 30 | 33.9333 ± 0.0872 | 23.9233 ± 0.0872 | gypsum (33.37) | 33.37 / 29.95 / 29.30 / 3.07 | 1.086542 | False |
| **5** | **76769fc22c6d / 44 / 234 / 11each / 3-2-1 / 2 custom** | **0.001** | **48** | **2** | **4** | **256** | **0.1** | **0.1** | **30** | **30.1706 ± 3.0883** | **18.9496 ± 1.3488** | **gypsum (37.40)** | **37.40 / 29.58 / 4.67 / 4.15** | 1.093906 | **True** |

- custom 明细：trial 1/3：`{n20,j50,g0.05,d0.05,count2}`；trial 2：`{n25,j30,g0.03,d0.02,count2}`；trial 4/5：`{n25,j30,g0.03,d0.02,count2}` + `{n15,j80,g0.08,d0.08,count1}`。
- 所有 trial 墙材计数 `gypsum/plywood/brick/concrete = 11/11/11/11`（44 场景）；`SELECT_DATA` 未使用，故没有 12 场景子集。

## 6. Best_data + Best_hpo

- **best_data**（`best_data.json`）：hash `76769fc22c6d`，44 个 train 场景（4 墙材各 11），234 个样本，`mode_mix={clean:3, mild:2, severe:1}`，custom 2 项：
  1. `{noise_snr_db:25, jitter_ps:30, gain_jitter:0.03, dropout:0.02, count:2}`
  2. `{noise_snr_db:15, jitter_ps:80, gain_jitter:0.08, dropout:0.08, count:1}`
  - `data_is_default=false`；`contains_simulated_scene=false`（新仿真 `scene_0002` 未选入）。
- **best_hpo**（trial 5）：`lr=1e-3, d_model=48, n_layers=2, n_heads=4, d_ff=256, dropout=0.1, loss_w=0.1, epochs=30`。

## 7. Val 12 样本分墙材结果（2 seeds）

| 方法 | score | mean_err cm | worst mat (err cm) | gypsum | plywood | brick | concrete |
|---|---:|---:|---|---:|---:|---:|---:|
| baseline（默认数据 + baseline HPO） | 33.7430 ± 0.0075 | 21.2675 | gypsum (41.5850) | 41.59 | 35.47 | 4.25 | 3.77 |
| **best_v5** | **30.1706 ± 3.0883** | **18.9496** | gypsum (37.4033) | 37.40 | 29.58 | 4.67 | 4.15 |

- score 降低 3.5724 cm（约 **10.6%**）；mean_err 降低 2.3179 cm（**10.9%**）；最差墙材 gypsum 降低 4.1817 cm（**10.1%**）。
- 注意：val 12 样本误差整体很大（gypsum/plywood 29–42 cm），远高于 test_v1（~4.7 cm），说明分层 val 场景比 test_v1 更难（v1_full 场景包含 v1 中没有的厚度/几何组合；同一场景 clean 误差也不同）；score 的下降主要来自 gypsum/plywood，brick/concrete 反而略差。

## 8. test_v1 clean 结果（9 个有目标场景，2 seeds 重训）

| 方法 | 总体 mean±std cm | gypsum (3) | brick (3) | concrete (3) |
|---|---:|---:|---:|---:|
| **best_v5** | **4.66 ± 0.03** | 4.35 | **3.71** | 5.92 |
| **baseline** | **4.68 ± 0.00** | **4.25** | 3.87 | 5.92 |

- 总体几乎持平（best 4.66 vs baseline 4.68 cm，差 0.02 cm）；按墙材：brick 略好（3.71 vs 3.87），concrete 相同（5.92），gypsum 略差（4.35 vs 4.25）；
- val score 10.6% 的改善基本没有迁移到 test_v1，说明 val 分层后的 12 个场景与 test_v1 的 9 个场景仍有分布差异（v1_full 的墙厚/目标组合不同），加上 2 seeds 与 3 场景/墙材样本很小，无法宣称泛化提升。

## 9. 是否用了 LLM/数据动作/仿真

- **LLM**：用了，20 次调用，0 错误；`llm_used=true`。
- **数据动作**：用了 `AUGMENT`（4 次），未使用 `SELECT_DATA`；`data_action_used=true`。
- **仿真**：**用了 1 次 `SIMULATE_SCENE`，仿真 `scene_0002`**（gypsum 单目标）：`run_sims.py` 325.1 s，`relabel.py`/`check_dataset.py` 均 ok，shape `[60,1326]`、25 ns、SNR 19.9 dB；`SIMULATE_SCENE` 总耗时 332.3 s；该场景已加入 pool，但未被后续 SELECT_DATA 选入 best 配方，贡献为 0（`contains_simulated_scene=false`）。

## 10. 总耗时与失败/警告

- **总耗时 1150.6 s（约 19.2 分钟）**：含 validation 1 cm 36 样本 J 图构建、baseline、5 trials（各 2 seeds）、1 次新场景仿真 332 s、最终 test_v1 评估（2 配置 ×2 seeds）；低于 40 min。
- 警告/失败：
  1. `SELECT_DATA` 未被使用（LLM 仅用 AUGMENT + SIMULATE_SCENE），所有 trial 都是 44 场景默认池，没有验证“覆盖约束/选数据”在实际决策中的效果（工具层的覆盖校验已实现，未触发拒绝）；
  2. action 18 LLM 3 次重复提交已评估 TRAIN_EVAL 被拒，fallback 设置新 HPO；retries=2，fallbacks=1；
  3. 仿真 `scene_0002` 未被使用，贡献为 0；
  4. val 与 test 差距大（val 21 cm→19 cm，test 4.68→4.66 cm），val score 改善未迁移；brick/concrete 在 val 上略变差、gypsum 在 test 上略变差；
  5. 未修改 `docs/ppt/`、已有训练脚本及 v1–v4 脚本与结果；未重跑已有场景 gprMax（只仿真了候选新场景 `scene_0002`）。
