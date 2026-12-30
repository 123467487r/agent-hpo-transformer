# HPO Agent v4：给另一个 Claude 窗口的执行提示（直接复制整段执行）

你在项目 `C:\Users\pc\Desktop\毕业设计` 中工作。**直接执行，不要先提问**；不要修改 `docs/ppt/` 下任何文件；不要重跑已有场景的 gprMax；不要修改 `scripts/train_transformer_weights.py`、`scripts/taskb_b1_weights.py`、`scripts/agent_hpo_transformer.py`、`scripts/agent_hpo_transformer_v2.py`、`scripts/agent_hpo_transformer_v3.py` 以及 `results/agent_hpo/`、`results/agent_hpo_v2/`、`results/agent_hpo_v3/`。

## 背景（v3 教训）
- v3（`results/agent_hpo_v3/`）用了 12 步动作但只完成 3 个 trial：LLM 反复 `SET_HPO` 选到重复配置，工具层拒绝后在同一步 fallback 成 `TRAIN_EVAL`，`SELECT_DATA / AUGMENT / SIMULATE_SCENE` 一次都没被选中，数据配方一直是默认的 192 样本。
- v3 的 clean_val_loss 仅比 baseline 低 0.05%，但 test_v1 clean 定位误差 4.44 vs baseline 4.03 cm，说明 clean_val_loss 与最终定位指标仍不对齐。
- v4 的目标：**目标函数改成 clean 验证集上的平均定位误差（cm）**，直接和 test_v1 clean 对齐；用**软引导 + 重复配置不耗步**让 LLM 更愿意尝试数据动作，并更有效地使用预算。

## 任务
新建 `scripts/agent_hpo_transformer_v4.py`（输出到 `results/agent_hpo_v4/`），沿用 v3 的 7 类动作（`SELECT_DATA / AUGMENT / SET_HPO / TRAIN_EVAL / DIAGNOSE / SIMULATE_SCENE / STOP`）与数据/缓存/仿真/护栏实现，做以下修改：

### 1. 目标函数：clean 验证集定位误差（cm）
- 验证集固定：`data/sim/v1_full/trainval60_manifest.json` 的 `val12` 中有目标场景 × clean（6 个样本），不参与训练。
- 每个 trial 用 seeds `[20261229, 20261230]` 各训练一次；每个 epoch 结束在 6 个 clean val 样本上计算：
  - `clean_loc_err_cm`：加权 BP 图 $I=\sum_i w_i J_i$ 上按目标匹配算法（复用 `taskb_b1_weights._metrics_for_targets` 或 v3 最终测试同一套逻辑）得到的定位误差（cm），6 个样本取均值；
  - `clean_val_loss`（原损失）与 `mixed_val_loss` 仅作辅助记录。
  - 每个 seed 按 **clean_loc_err_cm 最小**（并列时取 clean_val_loss 更小）保存最佳 epoch state。
- `trial_score = 两个 seed 的 clean_loc_err_cm 均值`（主排序），同时记录 std、两个 seed 的 clean_val_loss、mixed_val_loss、train_loss、train-val gap、best_epoch、耗时。
- 最终选 `best` 以 clean_loc_err_cm 为准。

### 2. 软引导 + 重复配置不耗步（关键）
- **软引导**：系统提示与状态里明确写：
  - 可用动作及一行示例（至少给 `SELECT_DATA`、`AUGMENT`、`SIMULATE_SCENE` 各一个 JSON 示例）；
  - “当前数据配方是默认 48 场景/192 样本（即 baseline 数据）。只改 HPO 很难有大提升；建议至少尝试 1 次数据动作（SELECT_DATA / AUGMENT / SIMULATE_SCENE）后再 TRAIN_EVAL”；
  - 状态里显示 `data_is_default=true/false`、当前配方摘要（场景数/样本数/mode_mix/custom/是否含仿真场景/hash）。
- **重复配置不耗步、不 fallback 训练**：
  - 若 LLM 给出的 `SET_HPO` 配置与已评估或已设置过的 HPO/数据组合重复（或与当前配置相同），工具直接返回错误：“重复配置，请换新 HPO 或改用数据动作 SELECT_DATA/AUGMENT/SIMULATE_SCENE”，**不消耗 action 计数、不训练、不自动 fallback 成 TRAIN_EVAL**；
  - 同一 step 内最多让 LLM 重试 2 次；第 3 次仍非法/重复，才由工具 fallback 到一个合法有效动作（优先未试过的数据动作或新 HPO）并消耗该 step；记录每次重试与 fallback 原因。
  - 其他动作的 JSON 校验/裁剪/无 key 回退继续沿用 v3 护栏。

### 3. 数据动作与预算
- 动作语义同 v3：`SELECT_DATA`（从已仿真 train 场景池筛选，不得选 val）、`AUGMENT`（mode_mix + 自定义 noise_snr_db/jitter_ps/gain_jitter/dropout，配方 hash 缓存，单次新增 ≤96、总样本 ≤384）、`SIMULATE_SCENE`（候选池 4–6 个未仿真 train 单目标场景，最多 1 次，单场景超时 720 s，若剩余总时间 <15 分钟则工具拒绝）。
- 预算：`max_actions=18`（只计有效动作，被拒的重复 SET_HPO 不计）、`max_train_trials=8`、`max_simulate=1`、总墙钟时间 ≤40 分钟；LLM STOP、达到 trials/actions 上限或连续 2 次 trial 主指标无提升即停。
- 训练 epochs 档位 ∈{10,20,30}；其余超参空间与 v3 相同：lr∈{3e-4,1e-3,3e-3}、d_model∈{16,32,48}、n_layers∈{1,2}、n_heads∈{2,4}、d_ff∈{64,128,256}、dropout∈{0,0.1}、loss_w∈{0.02,0.1}；batch=16、Adam(wd=1e-4)。
- 缓存复用：数据配方 hash 缓存特征与 J 图；若新增自定义扰动样本导致缓存变大，注意内存上限并记录耗时。

### 4. LLM、诊断与记忆
- 有 `ANTHROPIC_AUTH_TOKEN`/`DEEPSEEK_API_KEY` 调 DeepSeek（同 v3）；无 key/失败回退规则策略（默认数据 + 基准/随机 HPO，保证跑完并记录来源）。
- 状态给 LLM：当前数据配方摘要、当前 HPO、历史 trials（数据配方、HPO、clean_loc_err_cm mean±std、clean_val_loss、mixed_val_loss）、当前最优、剩余 actions/trials/sim/秒数、memory（keep/discard 摘要）、可用动作与示例。
- `TRAIN_EVAL` 与 `DIAGNOSE` 返回：clean_loc_err_cm、clean_val_loss、mixed_val_loss、train_loss、gap、loss 三项分量、分档（clean/mild/severe）与按墙材/单双目标分组的定位误差/损失；给 LLM 的诊断摘要控制在合理 token 数内。
- 评估泄漏：test_v1/v3/OOD 不进 LLM 状态、不参与任何选择。

### 5. 最终测试与输出
- 选定 `best_data + best_hpo` 后，与 baseline（默认数据配方 + baseline HPO `lr=1e-3,d_model=32,n_layers=2,n_heads=4,d_ff=128,dropout=0,loss_w=0.02,epochs=30`）各用 2 seeds 重训，在 test_v1 clean 9 个有目标场景评估平均定位误差 mean±std。
- 输出 `results/agent_hpo_v4/`：
  - `README.md`：v4 改动、目标定义、动作统计（各动作次数、被拒重复次数、是否用了数据动作/仿真）、trials 表（含 clean_loc_err_cm、clean_val_loss）、best_data+best_hpo、clean val 定位误差 vs baseline、test_v1 clean 误差 mean±std、结论与局限；
  - `actions.jsonl`、`trials.csv`、`data_recipes.json`、`best_config.json`、`best_data.json`、`agent_hpo_v4_curve.png`（clean_loc_err_cm vs trial + best-so-far + baseline，可附 val_loss 小图）、`sim_candidates.json`、`sim_logs/`、`test_v1_clean_eval.csv`、`logs/`。
- 只追加更新 `scripts/README.md`、`results/README.md`；不要碰 `docs/ppt/`。
- 完成后汇报：脚本路径、动作统计与轨迹摘要、trials 表、best_data+best_hpo、clean val 定位误差 vs baseline、test_v1 clean 误差 mean±std、是否用了 LLM/数据动作/仿真、总耗时、失败与警告。
