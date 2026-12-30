# HPO Agent v5：给另一个 Claude 窗口的执行提示（直接复制整段执行）

你在项目 `C:\Users\pc\Desktop\毕业设计` 中工作。**直接执行，不要先提问**；不要修改 `docs/ppt/` 下任何文件；不要重跑已有场景的 gprMax；不要修改 `scripts/train_transformer_weights.py`、`scripts/taskb_b1_weights.py`、`scripts/agent_hpo_transformer*.py`（v1–v4）及 `results/agent_hpo*/`（v1–v4 保留作对照）。

## 背景（v4 的诊断）
- v4（`results/agent_hpo_v4/`）用了 AUGMENT、SELECT_DATA，6 个 trial：clean 验证定位误差 3.968 → 3.569 cm（−10.1%）；但 test_v1 clean 4.54 vs baseline 4.48 cm（未改善），且 7 次重试/3 次 fallback 是因为 AUGMENT 总样本超过 384 缓存被拒；SIMULATE_SCENE 未使用。
- 根因：v4 的 val12 有目标场景只有 6 个，其中 gypsum 2、plywood 2、brick 1、concrete 1；而 test_v1 的 9 个场景只有 gypsum/brick/concrete，**没有 plywood**。LLM 选出 12 个 plywood 场景的配方把 val 误差拉低，属于对 val 分布的过拟合，不能迁移到 test_v1。
- v5 要做：**重新按墙材分层划分 train/val（只用已仿真的 60 个 v1_full 场景，不动 v1/v3/OOD 测试）+ 目标函数加最差墙材惩罚 + 数据覆盖约束 + 缓存/预算提示修复**。

## 任务
新建 `scripts/agent_hpo_transformer_v5.py`（输出到 `results/agent_hpo_v5/`），沿用 v4 的 7 类动作、LLM/回退、日志、护栏（v4 已验证“重复 SET_HPO 不耗步”有效），按下面修改：

### 1. 重新分层 train/val（写入 `results/agent_hpo_v5/split.json`）
- 数据池：`data/sim/v1_full/trainval60_manifest.json` 的 `train48 + val12` 共 60 个已仿真场景（4 种墙材 gypsum/plywood/brick/concrete，每种 15 个）。不改数据目录、不改原 manifest。
- 按墙材分层，每种墙材取 **4 个 val 场景**：2 个单目标 + 1 个双目标 + 1 个空场景（若某材料某种数量不足则按实际并记录）；共 val 16 个场景（12 个有目标：8 单 + 4 双，make clean val = 12 个 clean 样本）。其余 11 个/材料（44 个场景）作为 train 数据池。
- 选取规则要确定、可复现（如按 scene_id 排序 + 固定 seed 随机），写入 `split.json`（train_ids、val_ids、按墙材统计）。val 场景禁止被 `SELECT_DATA` 选中；`test_v1`（9 个有目标）、`v3`（5 个）、`OOD`（wet_concrete）仍只用于最终评估，不进 LLM 状态。

### 2. 目标函数：均值 + 最差墙材惩罚
- 每个 trial 用 seeds `[20261229, 20261230]` 各训练一次；每个 epoch 在 val 的 12 个 clean 有目标样本上按现有定位误差计算方式（`_metrics_for_targets`/v4 同一逻辑）算 `clean_loc_err_cm`：
  - 按墙材分组求平均：`mat_err[m]`（m=gypsum, plywood, brick, concrete）；
  - **主目标**：`score = mean_err + 0.3 * max_m mat_err[m]`（`mean_err` 为 12 个样本的平均定位误差 cm）；
  - 并列时取 clean_val_loss 更小；每个 seed 按该主目标最小保存最佳 epoch 状态；`trial_score = 两个 seed 的 score 均值`。
- 同时记录：`mean_err`、`worst_mat`、各 `mat_err`、每 seed 值/std、clean_val_loss（12 样本）、mixed_val_loss（clean/mild/severe 共 36 样本）、train_loss、gap、best_epoch、耗时。
- 最终选 `best` 以 `trial_score` 为准；报告时同时给出 `mean_err` 与最差墙材值。

### 3. 数据选择约束（防止再出现 plywood-only 过拟合）
- `SELECT_DATA` 除原有校验外，新增：选中场景必须覆盖 **≥3 种墙材**，且每种被选中的墙材 **≥4 个场景**；否则返回明确错误（说明当前各类场景数与最少要求），不消耗 action。
- 状态里显示当前配方的墙材分布 `wall_material_counts`、`n_scenes`、`n_samples`、`data_is_default`。
- 默认训练配方：全部 44 个 train 场景、mode_mix 2/2/2、无 custom；baseline = 该默认数据 + baseline HPO（`lr=1e-3, d_model=32, n_layers=2, n_heads=4, d_ff=128, dropout=0, loss_w=0.02, epochs=30`），2 seeds，不计入 trial 预算。

### 4. 缓存与预算修复（v4 的 7 次 retry / 3 次 fallback 来源）
- 总样本缓存上限 **384 → 768**；单次新增样本上限 96 → 128；状态给 LLM 显示 `cache_used / cache_remaining / max_new_now`（按当前配方与剩余缓存计算）。
- 当 `AUGMENT`/`SELECT_DATA` 超缓存或超单次上限时，错误信息必须给出 `remaining` 与“最多还能加多少个样本/哪些参数可调”的具体建议；同一步 LLM 最多重试 2 次，仍失败才 fallback；被拒的 `AUGMENT`/`SELECT_DATA` **不消耗 action 计数**。
- fallback 不再只走 HPO 序列：按“未试过的数据动作（优先满足墙材覆盖的 AUGMENT/SELECT_DATA）→ 未试过的 HPO → STOP”轮换，并记录来源（llm/fallback）。
- `SIMULATE_SCENE` 继续保留（最多 1 次、单场景超时 720 s、剩余总时间 <15 分钟则拒绝）；状态显示 `sim_available` 与剩余秒数；是否使用由 LLM 决定（软引导，不强制）。
- 预算：`max_actions=18`（有效动作；被拒重试不计）、`max_train_trials=6`、`max_simulate=1`、总墙钟 ≤40 分钟；epochs∈{10,20,30}；其余超参空间同 v4（lr∈{3e-4,1e-3,3e-3}、d_model∈{16,32,48}、n_layers∈{1,2}、n_heads∈{2,4}、d_ff∈{64,128,256}、dropout∈{0,0.1}、loss_w∈{0.02,0.1}）；batch=16、Adam(wd=1e-4)、固定 seed。
- LLM 协议、动作示例、默认数据=baseline 的软引导、重复 SET_HPO 拒绝不耗步不训练等沿用 v4；`test_v1/v3/OOD` 不进 LLM 状态。

### 5. 最终测试与输出
- 选定 `best_data + best_hpo` 后，与 baseline 各用 2 seeds 重训，在 `test_v1` clean 9 个场景评估：总体平均定位误差 mean±std，并按墙材（gypsum 3 / brick 3 / concrete 3）分别报告；同时报告 val 12 样本的 mean / worst-material / 各墙材误差，便于看清 val 与 test 的差异。
- 输出 `results/agent_hpo_v5/`：`README.md`（v4→v5 改动、分层划分、目标定义、动作统计与轨迹、trials 表、best_data+best_hpo、val/test 分墙材结果、局限）、`split.json`、`actions.jsonl`、`trials.csv`、`data_recipes.json`、`best_config.json`、`best_data.json`、`agent_hpo_v5_curve.png`（score 与 mean/worst 曲线 + baseline）、`sim_candidates.json`、`sim_logs/`、`test_v1_clean_eval.csv`、`logs/`。
- 只追加更新 `scripts/README.md`、`results/README.md`；不要碰 `docs/ppt/`。
- 完成后汇报：脚本路径、分层 val 列表、动作统计与轨迹摘要、trials 表（score、mean、worst-material、clean_val_loss）、best_data+best_hpo、val 与 test 分墙材结果、是否用了 LLM/数据动作/仿真、总耗时、失败与警告。
