# HPO Agent v3：给另一个 Claude 窗口的执行提示（直接复制整段执行）

你在项目 `C:\Users\pc\Desktop\毕业设计` 中工作。**直接执行，不要先提问**；不要修改 `docs/ppt/` 下任何文件；不要重跑已有场景的 gprMax；不要修改 `scripts/train_transformer_weights.py`、`scripts/taskb_b1_weights.py`、`scripts/agent_hpo_transformer.py`、`scripts/agent_hpo_transformer_v2.py`（若存在）及 `results/agent_hpo/`、`results/agent_hpo_v2/`（v1/v2 保留作对照）。

## 背景
v1（`results/agent_hpo/`）只用 LLM 调 Transformer 训练超参：8 次 trial 后 clean/mild/severe 混合 val_loss 降 0.37%，但 test_v1 clean 定位误差 4.19 vs baseline 4.08 cm 反而略差；且没让 Agent 自己挑数据、生成数据，动作空间只有“给一组超参”，结构偏简单。
v3 要做的是：**会挑数据、会生成数据（gprMax 仿真 + 脚本物理式扰动增强）、会诊断反思、带记忆和预算权衡的 Agent**。

## 任务
新建 `scripts/agent_hpo_transformer_v3.py`（输出到 `results/agent_hpo_v3/`），实现多动作 LLM Agent：
- **固定验证集**（用于选配置，不参与训练）：`data/sim/v1_full/trainval60_manifest.json` 的 `val12` 中有目标的 6 个场景 × clean（6 个样本）；每次 TRAIN_EVAL 用 seeds `[20261229, 20261230]` 训练，主目标 `clean_val_loss = 2 个 seed 的 clean val_loss 均值`（同时记录方差、mixed val_loss、train_loss）。
- **训练数据可由 Agent 自己选和生成**：
  1. `SELECT_DATA`：从已仿真的 v1_full train 场景池中选训练场景（可按墙材/厚度/目标数筛选或给显式 `scene_ids`，可设最多场景数）；不得把 val12 场景选进训练。
  2. `AUGMENT`：设置每个场景的样本配方——`mode_mix`（clean/mild/severe 各多少）以及可选的**自定义物理扰动** `custom_perturbations`（如 noise_snr_db、jitter_ps、gain_jitter、dropout，每种多少个样本）；工具层用现有扰动函数/`_apply_perturb`/`perturb_data.py` 的逻辑在缓存里现场生成特征和单道 BP 图 J（按配方 hash 缓存；单次新增样本 ≤96、总样本 ≤384，防止超时）。
  3. `SIMULATE_SCENE`：允许 Agent 调 gprMax 仿真 **1 个**新场景（最多 1 次）。启动时从 `data/sim/v1_full/config.csv` 中筛出 4–6 个“未仿真、split=train、n_targets=1”的候选场景写进 `results/agent_hpo_v3/sim_candidates.json`（覆盖不同墙材/厚度最好），工具层只接受候选清单里的 scene_id；调用项目已有 `scripts/run_sims.py`（或等价现有流程，不改原脚本）仿真该场景，完成后用 `relabel.py`/`check_dataset.py` 校验，加入可用数据池。**严格时间上限**：单场景仿真超时（如 12 分钟）则终止并标记失败，不重试；若总时间预算不足则工具直接拒绝 `SIMULATE_SCENE` 并返回原因。
- **可调模型超参**（`SET_HPO`）：`lr∈{3e-4,1e-3,3e-3}`，`d_model∈{16,32,48}`，`n_layers∈{1,2}`，`n_heads∈{2,4}`（整除 d_model），`d_ff∈{64,128,256}`，`dropout∈{0,0.1}`，`loss_w∈{0.02,0.1}`，`epochs∈{10,20,30}`；batch=16、Adam(wd=1e-4) 固定。
- **动作空间（LLM 每步只选一个动作，返回严格 JSON）**：
  - `{"action":"SELECT_DATA","scene_filter":{...}或"scene_ids":[...],"reason":"..."}`
  - `{"action":"AUGMENT","mode_mix":{"clean":2,"mild":2,"severe":2},"custom":[{"noise_snr_db":20,"jitter_ps":50,"gain_jitter":0.05,"dropout":0.05,"count":2}],"reason":"..."}`
  - `{"action":"SET_HPO","config":{...},"reason":"..."}`
  - `{"action":"TRAIN_EVAL","reason":"..."}`（用当前数据配方+当前 HPO 训练评估；计 1 次 trial）
  - `{"action":"DIAGNOSE","reason":"..."}`（不耗 trial，返回最近一次 TRAIN_EVAL 的详细诊断）
  - `{"action":"SIMULATE_SCENE","scene_id":"scene_XXXX","reason":"..."}`
  - `{"action":"STOP","reason":"..."}`
- **诊断/反思闭环**：每次 `TRAIN_EVAL` 返回：clean_val_loss(mean±std)、mixed val_loss、train_loss、best_epoch、train-val gap、loss 三项分量（cos/energy/weight）、clean/mild/severe 分档 val_loss、按墙材/目标数（单/双）分组的 val_loss、耗时；`DIAGNOSE` 额外返回逐场景误差/配置历史摘要/数据配方摘要。LLM 必须结合这些信息决定下一步（例如过拟合→加数据/加 dropout/减容量；某墙材差→增采样；高 lr 有效→保持并细化）。
- **记忆**：维护 `memory`（每个 trial 的配置/数据配方/分数/keep 或 discard 结论，压缩后放入 LLM 状态），在状态里给 LLM 看，禁止重复已评估的（数据配方+超参）组合；记录每步 prompt/response/reason。
- **预算权衡**：单次运行硬限制：`max_actions=12`、`max_train_trials=6`、`max_simulate=1`、总墙钟时间 ≤40 分钟（可在跑前先测单 trial 耗时；若单 trial > 90 s 则把 epochs 档位统一降到 10/15/20 并在 README 写明）；工具层维护剩余 actions/trials/simulate/秒数，在给 LLM 的状态里显示，超限动作直接拒绝并返回错误信息让 LLM 改选。LLM 返回 STOP、达到 trials/actions 上限或连续 2 次 trial 无提升即停。
- **LLM 与兜底**：有 `ANTHROPIC_AUTH_TOKEN`/`DEEPSEEK_API_KEY` 时调用 DeepSeek（方式同 `scripts/agent_hpo_transformer.py`），否则或失败时用固定规则策略：默认数据配方(2/2/2) + 依次尝试 baseline/高 lr/大容量等配置，保证能跑完；格式错误/越界重试 1 次再回退并记日志；**test_v1/v3/OOD 不进 LLM 状态、不参与任何选择**。
- **最终评估**：选定 `best_data + best_hpo` 后，与 baseline（默认数据配方 2/2/2 + baseline 配置 `lr=1e-3,d_model=32,n_layers=2,n_heads=4,d_ff=128,dropout=0,loss_w=0.02,epochs=30`）各用 2 seeds 重训，在 test_v1 clean 9 个有目标场景评估平均定位误差 mean±std，另报告是否新仿真了场景及其贡献。
- **输出** `results/agent_hpo_v3/`：`README.md`（v1→v3 改动、动作空间、预算、数据配方、trials 表、动作轨迹、结果、局限与失败记录）、`actions.jsonl`（每步动作+prompt/response 摘要/错误）、`trials.csv`（trial、数据配方、超参、clean_val_loss mean±std、mixed val_loss、耗时、来源）、`data_recipes.json`、`best_config.json`、`best_data.json`、`agent_hpo_v3_curve.png`（clean_val_loss vs trial + best-so-far + baseline）、`sim_candidates.json`、`sim_logs/`、`test_v1_clean_eval.csv`、`logs/`。
- **注册与汇报**：只追加更新 `scripts/README.md`、`results/README.md` 登记脚本/目录；不要碰 `docs/ppt/`。完成后汇报：脚本路径、动作轨迹摘要（含是否用了 SIMULATE_SCENE、仿真了哪个场景、耗时）、trials 表、best_data+best_hpo、clean_val_loss vs baseline、test_v1 clean 误差 mean±std、是否用了 LLM、总耗时、失败/警告。
