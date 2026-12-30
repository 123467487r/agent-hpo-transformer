# HPO Agent v4：clean 验证定位误差目标 + 软引导 + 重复 SET_HPO 不耗步

> 日期：2026-12-30  
> 依据：`docs/ppt/agent11_prompt_v4.md`（只读，未修改）  
> 脚本：`scripts/agent_hpo_transformer_v4.py`  
> 输出：`results/agent_hpo_v4/`  
> 总耗时：**765.9 s（约 12.8 分钟）**；设备 CUDA；seeds `[20261229, 20261230]`

## 1. v4 改动（相对 v3）

| 项目 | v3 | **v4** |
|---|---|---|
| 主目标 | clean_val_loss | **clean_loc_err_cm**：6 个 clean val 样本的定位误差（cm，均值）；每个 epoch 用 1 cm 网格 J 图 + `_metrics_for_targets` 计算；2 seeds 取均值；并列时按 clean_val_loss |
| 动作预算 | 12 actions / 6 trials | **18 actions（只计有效动作）/ 8 trials / 1 simulate / 40 min** |
| 重复 SET_HPO | v3 同一步立即 fallback 训练 | **重复/未变化 SET_HPO 不耗 action、不训练、不 fallback**；同一 step 最多重试 2 次，第 3 次失败才 fallback（优先数据动作或新 HPO） |
| 软引导 | 无 | 系统提示与状态写明默认数据=baseline 数据、建议至少尝试 1 次数据动作，并给出 `SELECT_DATA`/`AUGMENT`/`SIMULATE_SCENE` JSON 示例 |
| 状态 | v3 精简 | 增加 `data_is_default`、配方摘要（场景数/样本数/mode_mix/custom/hash/是否含仿真场景）、动作统计、`last_action_result`、`last_diagnosis` |
| 数据/缓存/仿真/护栏 | v3 实现 | 沿用：配方 hash 缓存、单次新增 ≤96、总缓存 ≤384、候选仿真 ≤1 次（超时 720 s、剩余 <15 min 拒绝） |

> v1/v2/v3 脚本与结果目录未改动；本目录独立输出。

## 2. 目标定义与 baseline

- 固定验证集：`trainval60_manifest.json` 的 val12 中有目标 6 场景 × clean = 6 样本；不参与训练。
- 每个 trial：seeds `20261229, 20261230` 各训练一次；每个 epoch 在 6 个 clean val 样本上计算定位误差（BP 图 `I=Σ w_i J_i`，1 cm 网格，`_metrics_for_targets`），按 **clean_loc_err_cm 最小**（并列取 clean_val_loss 小）保存最佳 epoch；`trial_score = 2 seeds 均值`。
- baseline（不计入 trial 预算）：默认数据配方（48 train 场景，mode_mix 2/2/2，无 custom；实际 32 个有目标场景 ×6 = 192 样本）+ `lr=1e-3, d_model=32, n_layers=2, n_heads=4, d_ff=128, dropout=0, loss_w=0.02, epochs=30`：
  - **clean_loc_err_cm = 3.9683 ± 0.0000 cm**（两 seed 均为 3.9683）
  - clean_val_loss = 1.011512，mixed_val_loss = 1.215075

## 3. 动作统计与轨迹

**动作统计（18 个有效 actions）**

| 动作 | 次数 | 备注 |
|---|---:|---|
| `AUGMENT` | 2 | action 1、7，生成自定义扰动样本配方 |
| `TRAIN_EVAL` | 6 | 6 个 trial（上限 8） |
| `DIAGNOSE` | 5 | 每个 trial 后的诊断 |
| `SET_HPO` | 3 | action 4（LLM）、action 10/13（fallback） |
| `SELECT_DATA` | 2 | action 14（plywood 12 场景）、action 17（concrete 12 场景） |
| `SIMULATE_SCENE` | **0** | **未使用仿真；sim_used=0**，无新场景贡献 |
| `STOP` | 0 | 达到 max_actions=18 停止 |

- duplicate_rejections=0（LLM 未重复 SET_HPO；重试主要来自 AUGMENT 触发总缓存 >384 限制）；retries=7；fallbacks=3；data_action_used=true（用了 AUGMENT + SELECT_DATA）；LLM calls=25，llm_errors=0。
- 轨迹摘要：

| action | 动作 | 来源 | 结果摘要 |
|---:|---|---|---|
| 1 | AUGMENT | llm | 48 场景，mode 3/2/1 + custom(noise25,jitter30ps,gain0.03,drop0.02,count2) → 256 样本 |
| 2 | TRAIN_EVAL | llm | trial 1：clean_loc 3.8958 ± 0.1285 cm |
| 3 | DIAGNOSE | llm | 返回分档/墙材/单双/逐场景定位误差 |
| 4 | SET_HPO | llm | lr3e-3, d_model48, d_ff256, dropout0.1, epochs30 |
| 5 | TRAIN_EVAL | llm | trial 2：3.9317 ± 0.0495 cm |
| 6 | DIAGNOSE | llm | 返回 trial 2 诊断 |
| 7 | AUGMENT | llm | 48 场景，mode 4/2/1 + custom(noise30,jitter20ps,gain0.02,drop0.01,count2) → 288 样本 |
| 8 | TRAIN_EVAL | llm | trial 3：3.8617 ± 0.1131 cm |
| 9 | DIAGNOSE | llm | 返回 trial 3 诊断 |
| 10 | SET_HPO | fallback | LLM 3 次尝试 AUGMENT 均因总缓存 >384 被拒，fallback 到新 HPO |
| 11 | TRAIN_EVAL | fallback | trial 4：3.9383 ± 0.0047 cm |
| 12 | DIAGNOSE | llm | 返回 trial 4 诊断 |
| 13 | SET_HPO | fallback | 再次 3 次 AUGMENT 超缓存被拒，fallback 到新 HPO |
| 14 | SELECT_DATA | llm | 第 1 次 AUGMENT 被拒，重试后选择 plywood 12 场景 → 72 样本（hash f22f42484b1e） |
| 15 | TRAIN_EVAL | llm | **trial 5：3.5692 ± 0.0766 cm（最优）** |
| 16 | DIAGNOSE | llm | 返回 trial 5 诊断 |
| 17 | SELECT_DATA | llm | 选择 concrete 12 场景 → 72 样本（hash 6d21c665647b） |
| 18 | TRAIN_EVAL | llm | trial 6：3.9575 ± 0.0295 cm |

## 4. Trials 表

| trial | 数据配方（hash/场景/样本/mode/custom） | lr | d_model | layers | heads | d_ff | dropout | loss_w | epochs | **clean_loc_err_cm mean±std** | clean_val_loss | mixed_val | 耗时 s | keep |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 8ab535bf7973 / 48 / 256 / 3-2-1 / n25,j30,g0.03,d0.02,×2 | 0.001 | 32 | 2 | 4 | 128 | 0.0 | 0.02 | 30 | 3.8958 ± 0.1285 | 1.023121 | 1.215897 | 61.7 | True |
| 2 | 同上 | 0.003 | 48 | 2 | 4 | 256 | 0.1 | 0.02 | 30 | 3.9317 ± 0.0495 | 1.008644 | 1.211573 | 65.9 | False |
| 3 | e333a0bbfbe4 / 48 / 288 / 4-2-1 / n30,j20,g0.02,d0.01,×2 | 0.003 | 48 | 2 | 4 | 256 | 0.1 | 0.02 | 30 | 3.8617 ± 0.1131 | 1.008917 | 1.210299 | 70.4 | True |
| 4 | 同上 | 0.003 | 32 | 2 | 4 | 128 | 0.0 | 0.02 | 30 | 3.9383 ± 0.0047 | 1.007189 | 1.212706 | 71.4 | False |
| **5** | **f22f42484b1e / 12 / 72 / 4-2-1 / n30,j20,g0.02,d0.01,×2** | **0.003** | **48** | **2** | **4** | **256** | **0.0** | **0.02** | **30** | **3.5692 ± 0.0766** | 1.012778 | 1.204861 | 24.8 | **True** |
| 6 | 6d21c665647b / 12 / 72 / 4-2-1 / n30,j20,g0.02,d0.01,×2 | 0.003 | 48 | 2 | 4 | 256 | 0.0 | 0.02 | 30 | 3.9575 ± 0.0295 | 1.025479 | 1.213540 | 26.4 | False |

- trial 5 数据配方场景：plywood 4 个厚度配置各 3 个场景共 12 个（`scene_0049/0053/0055/0061/0065/0067/0073/0077/0079/0085/0089/0091`，含单/双/空）；mode_mix `{clean:4, mild:2, severe:1}`；custom 1 项 `{noise_snr_db:30, jitter_ps:20, gain_jitter:0.02, dropout:0.01, count:2}`；共 72 样本。
- trial 6 数据配方：concrete 12 场景（`scene_0145/0149/0151/0157/0161/0163/0169/0173/0175/0181/0185/0187`），同 mode/custom。

## 5. Best_data + Best_hpo

- **best_data**（`best_data.json`）：hash `f22f42484b1e`，12 个 plywood 场景，72 个样本，`mode_mix={clean:4, mild:2, severe:1}`，`custom=[{noise_snr_db:30, jitter_ps:20, gain_jitter:0.02, dropout:0.01, count:2}]`；`data_is_default=false`；`contains_simulated_scene=false`。
- **best_hpo**：`lr=3e-3, d_model=48, n_layers=2, n_heads=4, d_ff=256, dropout=0.0, loss_w=0.02, epochs=30`。
- **best clean_loc_err_cm = 3.5692 ± 0.0766 cm**；baseline **3.9683 ± 0.0000 cm**；绝对降低 **0.3991 cm（约 10.1%）**（在 clean 验证集上）。

## 6. 最终 test_v1 clean 评估（9 个有目标场景，2 seeds 重训）

| 方法 | seed 20261229 | seed 20261230 | mean ± std |
|---|---:|---:|---:|
| **best_v4**（best_data + best_hpo） | 4.62 cm | 4.45 cm | **4.54 ± 0.12 cm** |
| **baseline**（默认数据 + baseline HPO） | 4.43 cm | 4.54 cm | **4.48 ± 0.08 cm** |

- 在 clean val 上 best_v4 定位误差明显更低（3.57 vs 3.97 cm），但 **test_v1 clean 上反而略差 0.06 cm**（4.54 vs 4.48 cm）；2 seeds 间 std 0.12/0.08 cm，差异在噪声量级；
- 未仿真新场景（sim_used=0），没有新场景贡献；数据配方变化（plywood 12 场景 + 自定义扰动 + mode 4/2/1）与 HPO（lr3e-3, d48, dff256）共同贡献了 val 定位误差的下降，但未迁移到 test_v1。

## 7. 文件与复现

```text
results/agent_hpo_v4/
  README.md
  actions.jsonl             18 步动作 + attempts（每次重试 LLM 响应/错误）+ prompt/usage
  trials.csv                6 个 trial 的 data/HPO/clean_loc_err_cm/clean_val_loss 等
  data_recipes.json         已评估的 5 个数据配方（含 baseline 默认配方）
  best_config.json          best_hpo/best_data/baseline/test 评估/动作统计/耗时
  best_data.json            best 数据配方（12 plywood 场景/72 样本）
  agent_hpo_v4_curve.png    左：clean_loc_err_cm vs trial + best-so-far + baseline；右：clean_val_loss 辅助图
  sim_candidates.json       6 个未仿真候选场景
  sim_logs/README.txt       未执行 SIMULATE_SCENE 说明
  test_v1_clean_eval.csv    逐场景 test_v1 clean 误差
  logs/                     baseline/trial/final 每 seed 训练日志
```

```bat
cd C:\Users\pc\Desktop\毕业设计
python scripts\agent_hpo_transformer_v4.py
```

## 8. 结论、局限与警告

- v4 的软引导 + 重复/缓存限制护栏使 LLM **使用了数据动作**（2 次 AUGMENT、2 次 SELECT_DATA），并完成 6 个 trial；clean 验证定位误差从 baseline 3.9683 降到 3.5692 cm（-10.1%），目标更对齐。
- 但 test_v1 clean 误差没有同步改善（4.54 vs 4.48 cm），说明 6 个 val 场景 / 2 seeds 的验证仍不足以可靠预测 9 个 test 场景；小幅差异在 seed 噪声范围内。
- LLM 多次尝试 AUGMENT 导致总样本缓存超过 384 被拒（actions 10/11/13/14 共 7 次重试），触发 3 次 fallback；后续应让状态显示更明确的 `new_samples/total_cache` 额度余量，或提高缓存上限/清理策略。
- 未使用 `SIMULATE_SCENE`（sim_used=0），没有新仿真场景；`sim_logs/README.txt` 记录未执行。
- 未修改 `docs/ppt/`、已有训练脚本及 v1/v2/v3 脚本和结果，未重跑已有场景 gprMax。
