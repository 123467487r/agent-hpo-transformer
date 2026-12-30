# HPO Agent v2：给另一个 Claude 窗口的执行提示（直接复制整段执行）

你在项目 `C:\Users\pc\Desktop\毕业设计` 中工作。**直接执行，不要先提问**；不要修改 `docs/ppt/` 下任何文件，不要重跑 gprMax，不要修改 `scripts/train_transformer_weights.py`、`scripts/taskb_b1_weights.py`、`scripts/agent_hpo_transformer.py` 等已有文件，也不要改动 `results/agent_hpo/`（v1 保留作对照）。

## 背景
v1（`results/agent_hpo/`、`scripts/agent_hpo_transformer.py`）已跑完 8 次 LLM 选参：val_loss 从 1.20706 降到 1.20257（0.37%），但 test_v1 clean 定位误差 4.19 vs baseline 4.08 cm 反而略差。原因是目标口径不一致（v1 用 clean/mild/severe 混合 val_loss，测试只看 clean）、单 seed 噪声、trial 2 重复 baseline 浪费预算、没有同预算对照。

## 任务
新建并运行 **v2**：为手写 Transformer 权重头自动选训练配置，**目标函数 F = clean 档验证集上的 val_loss**（6 个有目标 val 场景 × clean，共 6 个样本的均值，每个 trial 用 2 个随机种子取平均），并加同预算随机/规则搜索对照。

## 具体要求
1. 新建 `scripts/agent_hpo_transformer_v2.py`，复用 v1 的模型/数据/缓存/特征/J 逻辑（可 import v1 或 `train_transformer_weights.py`、`taskb_b1_weights.py`，不改它们）；输出到新目录 `results/agent_hpo_v2/`。
2. **目标口径**：每个 trial 用 seeds `[20261229, 20261230]` 各训练一次，每次按 clean-val 选最佳 epoch 状态，`trial_score = mean(clean_val_loss_seed1, clean_val_loss_seed2)`（记录两个 seed 的 clean_val_loss 和标准差）；同时记录 mixed val_loss（clean/mild/severe 18 样本）与训练耗时作参考，但**选择和汇报只以 clean_val_loss 为主目标**。
3. **搜索空间**：`lr∈{3e-4,1e-3,3e-3}`，`d_model∈{16,32,48}`，`n_layers∈{1,2}`，`n_heads∈{2,4}`（整除 d_model），`d_ff∈{64,128,256}`，`dropout∈{0,0.1}`，`loss_w∈{0.02,0.1}`，`epochs∈{10,20,30}`（档位比 v1 低，给 2 seeds + 对照留时间）；batch=16、Adam(weight_decay=1e-4) 固定。
4. **baseline 与对照**：
   - baseline 配置 = `lr=1e-3, d_model=32, n_layers=2, n_heads=4, d_ff=128, dropout=0, loss_w=0.02, epochs=30`（或 epochs 最大档，需在 README 写清并与各 trial 保持同档位口径；建议用 epochs=30），同样用 2 seeds 算 clean_val_loss，作为基线虚线（不计入 8 次 trial 预算）。
   - **同预算对照**：另跑一组“随机/规则搜索”（固定种子、同一搜索空间、同样 8 次试验、同样 2 seeds 评估），输出 `trials_random.csv` 与随机策略的 best-so-far 曲线；不对 LLM 暴露对照结果。
   - 两个策略各 8 trials，总耗时控制在 ~25 分钟内；若超时，可把 epochs 档位统一降至 10/15/20 并在 README 写明。
5. **LLM 策略与防坑**（沿用 v1 护栏并改进）：
   - 有 `ANTHROPIC_AUTH_TOKEN`/`DEEPSEEK_API_KEY` 时调用 DeepSeek（方式同 v1），否则自动回退规则/随机策略并记录来源；JSON 只允许 `{"action":"NEXT"|"STOP","config":{...},"reason":"..."}`，白名单裁剪、解析失败重试 1 次再回退。
   - 状态给 LLM：baseline 指标、已试 trials 的配置+clean_val_loss（mean±std）+mixed val_loss、当前最优、剩余预算、搜索空间；明确要求：**不要重复已试配置或 baseline 配置**；说明当前是在探索还是利用。
   - 防评估泄漏：`test_v1/v3/OOD` 不进入 LLM 状态、不参与任何 trial 选择。
6. **最终测试**：选定 best 后，best_config 与 baseline 各用 2 个 seeds 重训，在 `test_v1` clean 9 个有目标场景上评估平均定位误差（报每个 seed 及 mean±std），写 `test_v1_clean_eval.csv` 与 README；同时报告 v1 → v2 的改进点与结果对比。
7. **输出** `results/agent_hpo_v2/`：
   - `README.md`：v1→v2 改动、搜索空间、clean_val_loss 定义、baseline、LLM 与随机对照、trials 表（LLM 与随机分开）、结果（val_loss、test 定位误差 mean±std）、结论与局限（样本少、无更多 seeds、val 与 test 仍可能不完全一致等）。
   - `trials_llm.csv`、`trials_random.csv`、`trials.jsonl`（LLM prompt/response 摘要、usage、error）、`best_config.json`、`agent_hpo_v2_curve.png`（LLM vs 随机对照的 trial 分数与 best-so-far，baseline 虚线）、`logs/`、`test_v1_clean_eval.csv`。
   - 只追加更新 `scripts/README.md`、`results/README.md` 登记脚本与目录；**不要碰 `docs/ppt/`**。
8. 完成后汇报：脚本路径、LLM 与随机对照的 trials 摘要、best 配置、clean_val_loss 对比（LLM vs 随机 vs baseline）、test_v1 clean 误差（mean±std）、是否用了 LLM、总耗时、失败/警告。
