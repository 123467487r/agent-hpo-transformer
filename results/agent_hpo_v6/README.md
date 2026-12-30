# HPO Agent v6：单目标对齐 val + 墙材宏平均/最差联合目标 + 仿真自动入配方

> 日期：2026-12-30  
> 依据：`docs/ppt/agent11_prompt_v6.md`（只读，未修改）  
> 脚本：`scripts/agent_hpo_transformer_v6.py`  
> 输出：`results/agent_hpo_v6/`  
> 总耗时：**1234.3 s（约 20.6 分钟）**；设备 CUDA；seeds `[20261229, 20261230]`

## 1. v5 → v6 改动

| 项目 | v5 | **v6** |
|---|---|---|
| 主 val 场景 | 每墙材 2 单目标 + 1 双目标 + 1 空；有目标 val 12（含 4 个双目标） | **每墙材 3 个单目标**（共 **12 个单目标**，与 test_v1 全单目标对齐） |
| 双目标场景 | 进入主 val/score，拉高 val 平均误差 | **单独 4 个双目标诊断集**（每墙材 1 个），只记录/汇报，**不参与 score/选择，不进 train pool** |
| train 池 | 44 个（含剩余单/双/空） | 44 个（含剩余单/双/空）；与 12 单目标 val + 4 双目标诊断场景共同构成 60 个已仿真场景 |
| 目标函数 | score = mean_err + 0.3 × max_material_err（12 场景混合单/双目标） | **score = macro_mean_err + 0.3 × max_material_err**（12 个单目标 clean val，4 墙材各 3 场景；macro_mean 为 4 墙材均值） |
| 重复动作 | 仅重复 SET_HPO / TRAIN_EVAL 被拒 | **AUGMENT / SELECT_DATA 配方 hash 与当前或已用配方相同 → 拒绝；TRAIN_EVAL 组合已评估 → 拒绝**；拒绝均不耗 action、不训练、不 fallback 成训练；同一步最多重试 2 次（带拒绝反馈），第 3 次才 fallback |
| fallback | 数据动作 → 未试 HPO → STOP（旧版含 TRAIN_EVAL） | **未试数据动作 → 未试 HPO → STOP** 轮换，fallback 动作也做配方去重/覆盖/缓存预检 |
| 仿真入配方 | 仿真成功只加入 pool，需再 SELECT_DATA；v5 中 `scene_0002` 未被选入 | **仿真成功后自动尝试把新场景加入当前配方**（校验单次新增 ≤128、总缓存 ≤768、覆盖 ≥3 墙材且每种 ≥4 场景）；不满足则标记 `simulated_scene_pending=true` 并提示用 SELECT_DATA 选入 |
| 缓存/预算 | 总 768 / 单次 128，max_actions=18，max_trials=6，总墙钟 ≤40 min | 沿用；`SIMULATE_SCENE` 最多 1 次、720 s 超时、剩余 <15 min 拒绝 |
| baseline | 默认 44 场景 + mode 2/2/2 + baseline HPO | 沿用，不计 trial 预算 |

> v1–v5 脚本与结果目录未改动；本目录独立输出。`data/sim/v1_full` 仅由 `SIMULATE_SCENE` 新仿真了 1 个候选场景 `scene_0003`（不重跑已有场景）。

## 2. 分层划分 `split.json`

- 数据池：`trainval60_manifest.json` 的 `train48 + val12` 共 60 个已仿真场景（4 墙材 ×15）。
- 规则：每墙材按 scene_id 排序，固定随机种子 `20261230 + material_index` 抽 **3 个单目标**为主 val、**1 个双目标**为诊断集；其余 11 个/墙材为 train。确定性可复现，不改原 manifest。
- 结果：**train 44 / val_single 12 / val_double_diag 4**。

**主 val 12 个单目标场景（4 墙材 ×3，参与 score 与选择）**
- gypsum：`scene_0001, scene_0013, scene_0025`
- plywood：`scene_0052, scene_0061, scene_0073`
- brick：`scene_0097, scene_0121, scene_0133`
- concrete：`scene_0145, scene_0148, scene_0169`
- 合并：`scene_0001, 0013, 0025, 0052, 0061, 0073, 0097, 0121, 0133, 0145, 0148, 0169`

**双目标诊断 4 场景（每墙材 1 个，仅诊断/汇报）**
- gypsum `scene_0018`、plywood `scene_0089`、brick `scene_0137`、concrete `scene_0173`

**每墙材统计**

| 墙材 | total | train | val_single | val_double_diag | 原始来源计数（n_targets 0/1/2） | 单目标 val | 双目标 diag |
|---|---:|---:|---:|---:|---|---|---|
| brick | 15 | 11 | 3 | 1 | 6/4/5 | 0097, 0121, 0133 | 0137 |
| concrete | 15 | 11 | 3 | 1 | 6/5/4 | 0145, 0148, 0169 | 0173 |
| gypsum | 15 | 11 | 3 | 1 | 5/5/5 | 0001, 0013, 0025 | 0018 |
| plywood | 15 | 11 | 3 | 1 | 5/5/5 | 0052, 0061, 0073 | 0089 |

**验证样本**
- `val_all`：12 个单目标 × (clean/mild/severe) = **36**；`val_clean`：**12**（主 score 使用 clean 12 个）。
- `val_all_loc`：12 单目标 ×3 档位 1 cm J 图 = **36**；`val_clean_loc`：**12**。
- `val_double_loc`：4 个双目标 × clean = **4**（只做最终/逐 trial 记录，不参与选择）。
- train 池 44 个场景（含剩余单/双/空；空场景不产生训练样本）。

## 3. 目标定义

- 每个 epoch 在 **12 个单目标 clean val 场景**上用 1 cm J 图与 `_metrics_for_targets` 算每场景 `clean_loc_err_cm`：
  - 每墙材 3 个场景求平均得到 `mat_err[m]`（gypsum/plywood/brick/concrete）；
  - `macro_mean = (mat_err[gypsum]+mat_err[plywood]+mat_err[brick]+mat_err[concrete]) / 4`；
  - `worst_mat / worst_mat_err = max_m mat_err[m]`；
  - **主目标 `score = macro_mean + 0.3 × worst_mat_err`**（cm，越低越好）；
  - 并列时取 `clean_val_loss` 更小。
- 每个 seed 按 score 最小保存最佳 epoch；`trial_score` = 两个 seed 的 score 均值；最终 best 按 `trial_score` 选。
- 同时记录 plain mean（12 个单目标平均；本 split 各墙材恰好 3 个，故与 macro_mean 数值相等）、各墙材误差、两个 seed 各自分数/各墙材误差、clean_val_loss（12 single clean）、mixed_val_loss（36）、train_loss、gap、best epoch、耗时；并记录 **4 个双目标诊断场景** 的定位误差（只记录，不参与选择）。

## 4. 动作统计与轨迹

**动作统计（11 个有效 actions）**

| 动作 | 次数 |
|---|---:|
| `SIMULATE_SCENE` | **1** |
| `TRAIN_EVAL` | 4 |
| `DIAGNOSE` | 3 |
| `AUGMENT` | 2 |
| `SET_HPO` | 1 |
| `SELECT_DATA` | 0 |
| `STOP` | 0 |

- 停止原因：`two_trials_no_improvement`（trial 3/4 未超过 trial 2，提前停止；未用满 18 actions/6 trials）。
- `duplicate_rejections=1`、`retries=1`、`fallbacks=0`；`data_action_used=true`（SIMULATE_SCENE ×1、AUGMENT ×2）；LLM 调用 **12 次，0 错误**。
- 重复拒绝明细：本次唯一 1 次拒绝发生在 step 10 的 **SET_HPO 重复**（LLM 第 1 次尝试把 HPO 设回 trial 2 已评估过的 baseline HPO），被拒不耗 action/不训练，带拒绝反馈重试后第 2 次改提 AUGMENT 成功。AUGMENT/SELECT_DATA 的重复配方拒绝、TRAIN_EVAL 的重复组合拒绝逻辑均已实现，但本次运行未被触发（`SELECT_DATA` 本身未使用）。

**动作轨迹**

| action | 动作 | 来源 | 关键参数 / 结果 |
|---:|---|---|---|
| 1 | `SIMULATE_SCENE` | llm | 仿真 **`scene_0003`**（gypsum_10cm 单目标）；run_sims 416.3 s，relabel/check ok；`SIMULATE_SCENE` 总 430.9 s；**自动加入当前配方**：45 场景、138 样本、gypsum12/plywood11/brick11/concrete11、hash `474caa4e871b`、`auto_added_sim_scene=true`、`simulated_scene_pending=false` |
| 2 | `TRAIN_EVAL` | llm | trial 1（45 场景，默认 mode 2/2/2，baseline HPO）：score 29.2102，macro 18.1992，worst gypsum 36.7033 |
| 3 | `DIAGNOSE` | llm | 返回分墙材/逐场景诊断（gypsum/plywood 主导误差） |
| 4 | `AUGMENT` | llm | 45 场景，mode `{clean:3,mild:2,severe:1}` + custom `{snr25,j30,g0.03,d0.02,count1}` → 161 样本，新增 46，hash `a906d9cd641d` |
| 5 | `TRAIN_EVAL` | llm | **trial 2（最优）**：score **27.1397 ± 0.3957**，macro **17.2617**，worst gypsum **32.9267**，clean_val_loss 1.144683 |
| 6 | `DIAGNOSE` | llm | 返回 trial 2 诊断（gypsum/plywood 仍主导） |
| 7 | `SET_HPO` | llm | `lr=3e-3, d_model=48, n_layers=2, n_heads=4, d_ff=256, dropout=0.1, loss_w=0.02, epochs=30` |
| 8 | `TRAIN_EVAL` | llm | trial 3（同 trial 2 数据，新 HPO）：score 27.4889，macro 17.5154，worst gypsum 33.2450（未超 trial 2） |
| 9 | `DIAGNOSE` | llm | 返回 trial 3 诊断 |
| 10 | `AUGMENT` | llm | 第 1 次尝试 SET_HPO 重复被拒（retry 1）；第 2 次成功：45 场景，mode `{clean:4,mild:2,severe:1}` + 两个 custom（n25/j30/g0.03/d0.02/×1 与 n18/j60/g0.06/d0.05/×1）→ 207 样本，新增 46，hash `5ca0e08ead00` |
| 11 | `TRAIN_EVAL` | llm | trial 4（trial 3 HPO + 新配方）：score 28.1051，macro 17.8871，worst gypsum 34.0600（未超 trial 2；连续 2 个 trial 无改进，停止） |

## 5. Trials 表

> score = macro mean + 0.3 × worst material（12 单目标 clean val，2 seeds 均值）；各墙材误差为两个 seed 的均值（每个墙材 3 个单目标场景）。`double_diag` 为 4 个双目标诊断场景平均误差，仅记录、不参与选择。

| trial | data hash / scenes / samples | mode_mix / custom | lr | d_model | layers | heads | d_ff | dropout | loss_w | epochs | **score ± std** | **macro ± std** | gypsum | plywood | brick | concrete | **worst (cm)** | double_diag (cm) | clean_val_loss | best epoch (s1/s2) | keep |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| 1 | `474caa4e871b` / 45 / 138 | 2/2/2 / 无 | 0.001 | 32 | 2 | 4 | 128 | 0.0 | 0.02 | 30 | 29.2102 ± 3.6885 | 18.1992 ± 1.7454 | 36.70 | 28.33 | 3.94 | 3.82 | gypsum 36.70 | 5.7025 | 1.149838 | 2 / 3 | True |
| **2** | **`a906d9cd641d` / 45 / 161** | **3/2/1 / 1 custom** | **0.001** | **32** | **2** | **4** | **128** | **0.0** | **0.02** | **30** | **27.1397 ± 0.3957** | **17.2617 ± 0.1921** | **32.93** | **27.80** | **4.44** | **3.88** | **gypsum 32.93** | 5.6687 | 1.144683 | 14 / 3 | **True** |
| 3 | `a906d9cd641d` / 45 / 161 | 3/2/1 / 1 custom | 0.003 | 48 | 2 | 4 | 256 | 0.1 | 0.02 | 30 | 27.4889 ± 0.1387 | 17.5154 ± 0.0701 | 33.25 | 27.76 | 4.93 | 4.13 | gypsum 33.25 | 6.0062 | 1.140695 | 16 / 8 | False |
| 4 | `5ca0e08ead00` / 45 / 207 | 4/2/1 / 2 custom | 0.003 | 48 | 2 | 4 | 256 | 0.1 | 0.02 | 30 | 28.1051 ± 0.2693 | 17.8871 ± 0.2693 | 34.06 | 27.68 | 5.10 | 4.71 | gypsum 34.06 | 6.0913 | 1.144223 | 23 / 10 | False |

- trial 2 custom：`{noise_snr_db:25, jitter_ps:30, gain_jitter:0.03, dropout:0.02, count:1}`。
- trial 4 custom：上述 + `{noise_snr_db:18, jitter_ps:60, gain_jitter:0.06, dropout:0.05, count:1}`。
- 所有 trial 墙材场景数 `gypsum/plywood/brick/concrete = 12/11/11/11`（44 train + 自动加入的仿真 `scene_0003` 属 gypsum）；全部 4 个 trial 均包含 `scene_0003`。
- 注意 trial 3 的 clean_val_loss（1.140695）略低于 trial 2（1.144683），但主目标 score 更差，因此按 score 保留 trial 2。

## 6. Best_data + Best_hpo

- **best_data**（`best_data.json`，best_trial=2，hash `a906d9cd641d`）：
  - 45 个场景 = 44 个 train 场景 + **仿真场景 `scene_0003`**；墙材计数 `{gypsum:12, plywood:11, brick:11, concrete:11}`；
  - `mode_mix = {clean:3, mild:2, severe:1}`；
  - custom 1 项：`{noise_snr_db:25, jitter_ps:30, gain_jitter:0.03, dropout:0.02, count:1}`；
  - 样本数 **161**；
  - `contains_simulated_scene=true`，`simulated_scene_used=["scene_0003"]`，`simulated_scene_id="scene_0003"`，`auto_added_sim_scene=true`，`simulated_scene_pending=false`，`data_is_default=false`。
- **best_hpo**（trial 2）：`lr=1e-3, d_model=32, n_layers=2, n_heads=4, d_ff=128, dropout=0.0, loss_w=0.02, epochs=30`（与 baseline HPO 相同；本次提升来自数据配方：仿真场景 + clean 加权 + 轻扰动增强，而非更换 HPO）。
- baseline：默认 44 场景、mode 2/2/2、无 custom、baseline HPO；hash `a587b1589c9a`。

## 7. Val 12 单目标与 4 双目标诊断结果（2 seeds 重训）

| 方法 | **score** | **macro mean cm** | plain mean cm | worst mat (cm) | gypsum | plywood | brick | concrete | clean_val_loss | double_diag (4) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| baseline | 29.3193 ± 3.6567 | 18.3083 | 18.3083 | gypsum 36.7033 | 36.70 | 28.44 | **4.27** | **3.82** | 1.151055 | 5.7638 |
| **best_v6** | **27.1397 ± 0.3957** | **17.2617** | **17.2617** | **gypsum 32.9267** | **32.93** | **27.80** | 4.44 | 3.88 | **1.144683** | **5.6688** |

- 相对 baseline：score 降低 2.1796 cm（**−7.43%**）；macro mean 降低 1.0466 cm（**−5.72%**）；最差墙材 gypsum 降低 3.7766 cm（**−10.29%**）。
- 两个 seed 的 score：baseline `31.9050 / 26.7337`（std 3.6567，seed 间波动大）；best `27.4195 / 26.8598`（std 0.3957，更稳定）。
- 分墙材：gypsum −10.3%、plywood −2.2%；brick +0.17 cm（4.27→4.44）、concrete +0.06 cm（3.82→3.88）在 val 上略变差，但仍是远低于 gypsum/plywood 的墙材。
- **双目标诊断集（4 场景，未参与选择）**：best 5.6688 vs baseline 5.7638 cm；分场景 best/baseline：`scene_0018` 4.30/4.93、`scene_0089` 8.97/9.21、`scene_0137` 5.94/5.69、`scene_0173` 3.48/3.23；分墙材 best：gypsum 4.30、plywood 8.97、brick 5.94、concrete 3.48 cm。双目标误差远低于单目标 val 均值（约 17 cm），说明 v5 中“双目标拉高 val”的判断成立；但双目标仍有 plywood 场景 `scene_0089` 约 9 cm 的最差项。

## 8. test_v1 clean 结果（9 个单目标有目标场景，2 seeds 重训）

| 方法 | 总体 mean ± std cm | gypsum (3) | brick (3) | concrete (3) |
|---|---:|---:|---:|---:|
| **best_v6** | **4.45 ± 0.09** | **4.11** | **3.65** | **5.59** |
| baseline | 4.58 ± 0.13 | 4.25 | 3.75 | 5.75 |

- 分 seed 总体均值：best `4.38 / 4.51`（seed20261229/20261230）；baseline `4.68 / 4.49`。
- 总体降低 0.13 cm（约 **−2.84%**）；三个 test 墙材均值均略好（gypsum −0.14、brick −0.10、concrete −0.16 cm），但幅度很小，且 seed 20261230 上 best 4.51 略差于 baseline 4.49；不能据此宣称大幅泛化提升。
- 与 v5 相比：v5 val score 降 10.6% 但 test 基本持平（4.66 vs 4.68）；v6 改为单目标 val + 宏平均目标后，val 降 7.43% 且 test 同向小幅下降 0.13 cm，val/test 方向更一致，但 val 绝对误差（~17 cm）仍远高于 test（~4.45 cm），分布差异仍很大。

## 9. 仿真场景是否入配方

- **用了 1 次 `SIMULATE_SCENE`，仿真 `scene_0003`**（gypsum_10cm，单目标，`split=train`）：
  - `run_sims.py` 416.3 s；`relabel.py` T1 `true_x=1.136, apex_x=1.120, apex_depth=1.109, SNR=17.9 dB`；`check_dataset.py` ok（1/1）；shape `[60,1326]`，25 ns；`SIMULATE_SCENE` payload 总耗时 430.9 s（低于 720 s 超时，action 开始前剩余时间充足）。
  - 仿真成功后**自动加入当前配方**（默认 44 场景 → 45 场景、138 样本、mode 2/2/2），`auto_added_sim_scene=true`、`simulated_scene_pending=false`；后续 AUGMENT 保留该场景。
  - **进入 best_data**：`best_data.contains_simulated_scene=true`，`simulated_scene_used=["scene_0003"]`；best_data 161 样本的 4 个 trial 都使用它。因所有 trial 都包含该场景，无法单独剥离它对分数的贡献（`scene_0003` 也属于 gypsum，故 gypsum 场景数从 11→12）。
  - 本轮 `data/sim/v1_full` 新增 1 个已仿真场景（65→66/240），未重跑任何已有场景。

## 10. 是否用了 LLM / 数据动作 / 仿真 / 耗时

- **LLM**：用了，12 次调用，0 错误；`llm_used=true`。
- **数据动作**：用了 `SIMULATE_SCENE`（1 次）+ `AUGMENT`（2 次）；`data_action_used=true`；**`SELECT_DATA` 未使用**（仿真场景已自动入配方，无需再用 SELECT_DATA）。
- **仿真**：用了 1 次（`scene_0003`），成功并进入最优配方。
- **总耗时 1234.3 s（约 20.6 分钟）**，低于 40 min 上限：包含验证 1 cm J 图构建、baseline（2 seeds）、4 个 trials（各 2 seeds）、1 次新场景仿真（430.9 s）与最终 test_v1 重训评估（2 配置 ×2 seeds）。

## 11. 失败、警告与局限

1. 提前停止：`two_trials_no_improvement`（trial 3、4 未超过 trial 2），只跑了 **4 个 trial / 11 个 actions**，未用满 18 actions / 6 trials；`SELECT_DATA` 没被使用，因此“覆盖约束选数据”的实际决策效果仍未验证。
2. 唯一一次重复拒绝是 step 10 的 `SET_HPO` 重复（1 次 retry，fallback 0）；`AUGMENT`/`SELECT_DATA` 的重复配方拒绝、`TRAIN_EVAL` 的重复组合拒绝在本轮未被触发，只通过代码逻辑/前次运行验证了拦截路径。带反馈的重试让 LLM 在第二次改提 AUGMENT，避免了 v5 中“3 次重复提交同一动作后 fallback”的浪费。
3. best HPO 仍是 baseline HPO；新 HPO（trial 3/4）在 val score 上更差（尽管 trial 3 clean_val_loss 更低），说明当前小样本下 HPO 收益不稳定，主要收益来自数据配方（仿真场景 + clean 权重 + 轻扰动）。
4. 仿真 `scene_0003` 已进入 best 配方，但只仿真了 1 个场景、且它属于 gypsum，无法分离其单独贡献；仿真一次成本约 431 s，占总耗时约 35%。
5. val 绝对误差仍大（gypsum 32.9、plywood 27.8 cm），且 val 与 test 绝对量级差距大（17 cm vs 4.45 cm）；test 改善幅度只有 0.13 cm，需在更多独立 seed/测试场景（如 test_id/OOD/v3）上复核，不能仅凭此结果宣称泛化已解决。
6. val 上 brick/concrete 略变差（+0.17/+0.06 cm），test 上则略好；双目标诊断 plywood `scene_0089` 仍约 9 cm，说明薄/弱墙材与双目标是后续改进重点。
7. 未修改 `docs/ppt/`、已有训练脚本及 v1–v5 脚本/结果；仅新增 `scripts/agent_hpo_transformer_v6.py` 与 `results/agent_hpo_v6/`；未重跑已有场景 gprMax（只仿真候选新场景 `scene_0003`）。

## 12. 输出文件

- `README.md`（本文件）
- `split.json`：train 44 / val_single 12 / val_double_diag 4 及每墙材统计/ID
- `actions.jsonl`：11 个有效 action 的完整输入/LLM 返回/重试/耗时/phase payload
- `trials.csv`：4 个 trial 的 score/macro/worst/分墙材/double_diag/val_loss/epoch 等
- `data_recipes.json`：baseline 与各 trial 的数据配方
- `best_config.json`：best trial / best_data / best_hpo / baseline / val12 / double_diag / test_v1 全量结果
- `best_data.json`：最优配方（含仿真场景 `scene_0003`）
- `agent_hpo_v6_curve.png`：左 panel score（trial vs best-so-far vs baseline），右 panel macro mean & worst-material error
- `sim_candidates.json`：仿真候选（6 个未仿真 train 单目标）
- `sim_logs/scene_0003_simulate.log`：gprMax/relabel/check 日志
- `test_v1_clean_eval.csv`：best_v6/baseline × 2 seeds × 9 场景误差明细
- `logs/`：baseline、trial_01–04、final_best_v6/final_baseline 的逐 epoch 训练/验证日志
- `run_console.log`：运行控制台日志

## 13. 复现命令

```bat
cd C:\Users\pc\Desktop\毕业设计
python scripts\agent_hpo_transformer_v6.py --out-dir results\agent_hpo_v6
```

> 复现会重新消耗 LLM 调用；`SIMULATE_SCENE` 只对 `sim_candidates.json` 中尚未仿真的候选生效（当前 `scene_0003` 已存在后会自动跳过，改选下一个候选）。
