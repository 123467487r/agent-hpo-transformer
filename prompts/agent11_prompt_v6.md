# HPO Agent v6：给另一个 Claude 窗口的执行提示（直接复制整段执行）

你在项目 `C:\Users\pc\Desktop\毕业设计` 中工作。**直接执行，不要先提问**；不要修改 `docs/ppt/` 下任何文件；不要重跑已有场景的 gprMax（仅允许 `SIMULATE_SCENE` 动作仿真 1 个候选新场景）；不要修改 `scripts/train_transformer_weights.py`、`scripts/taskb_b1_weights.py`、`scripts/agent_hpo_transformer*.py`（v1–v5）及 `results/agent_hpo*/`（v1–v5 保留作对照）。

## 背景（v5 的诊断）
- v5（`results/agent_hpo_v5/`）分层 val 16 场景里有 12 个有目标场景（每墙材 3 个，其中每墙材 1 个双目标）。双目标 NMS/匹配误差把 val 平均定位误差拉到 19–21 cm（test_v1 9 个全是单目标，只有约 4.66 cm）。
- v5 score 33.74 → 30.17（−10.6%，mean 21.27→18.95，worst gypsum 41.59→37.40），但 test_v1 clean 几乎持平（best 4.66 vs baseline 4.68 cm，差 0.02 cm）；brick/concrete 在 val 上略变差（4.67 vs 4.25、4.15 vs 3.77）。
- LLM 用了 AUGMENT（4 次）和 SIMULATE_SCENE（1 次，scene_0002 仿真 332 s 成功），但 **SELECT_DATA 次数 = 0**：`simulate_scene()` 只把新场景加入 pool，不会加入当前 recipe，所以仿真场景没进训练（`contains_simulated_scene=false`），白跑。
- trial 3 与 trial 4 数据配方+超参完全相同（重复 234 样本配方），trial 4 浪费；action 18 LLM 3 次重复提交已评估的 `TRAIN_EVAL` 被拒后 fallback。
- v6 要修：**val 只取单目标（对齐 test_v1）+ 目标改墙材宏平均 + 0.3×最差 + 仿真场景自动入配方/待入状态 + 重复配方/训练动作也拒绝不耗步**。

## 任务
新建 `scripts/agent_hpo_transformer_v6.py`（输出到 `results/agent_hpo_v6/`），沿用 v5 的模型/数据/缓存/LLM/护栏，按下面修改：

### 1. 重新分层 split（写入 `results/agent_hpo_v6/split.json`）
- 数据池仍为 `data/sim/v1_full/trainval60_manifest.json` 的 `train48 + val12` 共 60 个已仿真场景（4 墙材 × 15 个），不改原 manifest/数据目录。
- 每种墙材：
  - **主 val**：取 **3 个单目标场景**（共 4×3 = **12 个单目标场景**，clean 样本 12 个；与 test_v1 全单目标对齐）；
  - **双目标诊断集**：取 **1 个双目标场景**（共 4 个；只用于诊断/汇报，**不参与 score 与选择**，也不加入 train pool）；
  - 其余 11 个场景/材料（共 44 个）作为 train 数据池（含剩余单/双目标与空场景）。
- 选取用确定性规则（按 scene_id 排序 + 固定 seed），写入 split.json 并记录各墙材统计。val 场景禁止被 SELECT_DATA 选中；test_v1（9 个有目标，全单目标）、v3（5 个）、OOD（wet_concrete）只最终评估，不进 LLM 状态。

### 2. 目标函数：墙材宏平均 + 0.3×最差墙材（仅单目标 val）
- 每个 trial 用 seeds `[20261229, 20261230]` 各训练一次；每个 epoch 在 **12 个单目标 clean val 场景**上按 v4/v5 同一套定位误差逻辑（`_metrics_for_targets`）算每场景 `clean_loc_err_cm`：
  - 每个墙材 3 个场景求平均 `mat_err[m]`（gypsum/plywood/brick/concrete）；
  - `macro_mean = (mat_err[gypsum]+mat_err[plywood]+mat_err[brick]+mat_err[concrete]) / 4`；
  - **主目标** `score = macro_mean + 0.3 * max_m mat_err[m]`（并列时取 clean_val_loss 更小）；
  - 每个 seed 按 score 最小保存最佳 epoch 状态；`trial_score = 两个 seed 的 score 均值`。
- 同时记录：`score` mean/std、`macro_mean`、plain mean（12 场景平均）、`worst_mat`、各 `mat_err`、两个 seed 各自的分数/各墙材误差、clean_val_loss（12 单目标 clean 样本）、mixed_val_loss、train_loss、gap、best_epoch、耗时；另外计算并记录 **4 个双目标诊断场景**的定位误差（只记录、不参与选择）。
- 最终选 best 以 `trial_score` 为准。

### 3. 动作/工程 bug 修复（v5 暴露的问题）
- **重复动作拒绝（不耗 action、不训练、不 fallback 成训练）**：
  - `AUGMENT` / `SELECT_DATA` 结果与当前配方或任何已试配方完全相同（recipe hash 相同）→ 直接拒绝并说明“配方未变化/重复”，不耗步、不训练；
  - `TRAIN_EVAL` 若 `(当前 data_hash, 当前 hpo)` 已在 tried_combos 中（或与上一次已评估组合相同）→ 直接拒绝并提示换数据/超参，不耗步、不训练；
  - 同一步 LLM 最多重试 2 次（被拒动作不耗 action），第 3 次才由 fallback 选一个**未试过的有效动作**（轮换：数据动作 → 新 HPO → STOP），并记录 retries/fallbacks。
  - `SET_HPO` 重复拒绝沿用 v4/v5 行为。
- **SIMULATE_SCENE 成功后自动入配方**：
  - 仿真成功（`run_sims.py`/`relabel.py`/`check_dataset.py` 均 ok）后，把新场景加入 pool；然后尝试自动把该 `scene_id` 加入当前 `recipe.scene_ids`（按当前 mode_mix/custom 计算新增样本，检查单次新增 ≤128、总缓存 ≤768、SELECT_DATA 覆盖约束 ≥3 墙材且每种 ≥4 场景）：若满足则更新当前配方并写日志 `auto_added_sim_scene=true`；若不满足（如当前配方为空或缓存不足）则保留在 pool，状态里置 `simulated_scene_pending=true` 并提示下一步必须用 `SELECT_DATA` 把它选入。
  - 在 state/日志/README 中明确记录 `simulated_scene_id`、是否已加入当前配方、是否进入 best_data（`contains_simulated_scene`）。
- **SELECT_DATA 覆盖约束**：至少覆盖 3 种墙材、每种 ≥4 个场景；默认配方为 44 个 train 场景、mode_mix 2/2/2、无 custom；baseline = 默认配方 + baseline HPO（`lr=1e-3, d_model=32, n_layers=2, n_heads=4, d_ff=128, dropout=0, loss_w=0.02, epochs=30`），2 seeds，不计入 trial 预算。
- **缓存/预算**：总缓存 768、单次新增 128；state 显示 `cache_used/cache_remaining/max_new_now`、`data_is_default`、`wall_material_counts`、`sim_available`、`time_left_s`；`SIMULATE_SCENE` 最多 1 次、超时 720 s、剩余总时间 <15 分钟拒绝；`max_actions=18`（有效动作，被拒重试不计）、`max_train_trials=6`、总墙钟 ≤40 分钟；epochs∈{10,20,30}；其余超参空间同 v5；LLM 协议、软引导、无 key 回退、防泄漏（test 不进状态）沿用 v4/v5。

### 4. 最终测试与输出
- 选定 `best_data + best_hpo` 后，与 baseline 各用 2 seeds 重训，在 `test_v1` clean 9 场景评估：总体 mean±std，并按墙材（gypsum 3 / brick 3 / concrete 3）分别报告；同时报告 val 12 单目标场景的 score/macro mean/worst/各墙材、以及 4 个双目标诊断场景误差，便于判断 val 与 test 是否更一致。
- 输出 `results/agent_hpo_v6/`：`README.md`（v5→v6 改动、split、目标定义、动作统计与轨迹、trials 表、best_data+best_hpo、val 与 test 分墙材结果、仿真场景是否入配方、局限）、`split.json`、`actions.jsonl`、`trials.csv`、`data_recipes.json`、`best_config.json`、`best_data.json`、`agent_hpo_v6_curve.png`（score/macro/worst 与 baseline）、`sim_candidates.json`、`sim_logs/`、`test_v1_clean_eval.csv`、`logs/`。
- 只追加更新 `scripts/README.md`、`results/README.md`；不要碰 `docs/ppt/`。
- 完成后汇报：脚本路径、split 列表、动作统计与轨迹摘要（是否 SELECT_DATA、仿真场景是否进配方、重复拒绝/重试/fallback 次数）、trials 表（score、macro mean、worst、各墙材）、best_data+best_hpo、val 与 test 分墙材结果、是否用了 LLM/仿真、总耗时、失败与警告。
