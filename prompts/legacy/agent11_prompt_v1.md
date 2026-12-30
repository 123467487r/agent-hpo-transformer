# 第 11 页 Agent 实验：给另一个 Claude 窗口的执行提示（直接复制整段）

你在项目 `C:\Users\pc\Desktop\毕业设计` 中工作。**直接执行，不要先提问**；不要修改 `docs/ppt/` 下任何文件（`main.tex`、`config.md`、`原理问答.md` 都不要动），不要重跑 gprMax，不要修改 `scripts/train_transformer_weights.py`、`scripts/taskb_b1_weights.py` 等已有文件。

## 任务
实现并运行一个“LLM 策略 + 工具层”的自动调参 Agent（HPO），为手写 Transformer 权重头（`results/benchmarks/taskB/b1_transformer/`，训练脚本 `scripts/train_transformer_weights.py`，说明见该目录 README）自动选择训练配置，在预算内最小化验证损失 `val_loss`（评分标准 F = 验证集损失，越低越好）。

## 核心方案
- **状态 s**：历史试验的压缩表（trial、关键配置、train_loss、val_loss、耗时）、当前最优、剩余预算。
- **策略 π**：LLM（DeepSeek chat，temperature=0）读状态，输出下一组配置和理由；没有 API key 或调用失败时，自动回退到规则/随机策略。
- **工具层**：校验并裁剪配置 → 调用训练（固定 seed、GPU、复用已有模型与数据流程）→ 在验证集算 val_loss → 写回状态与日志。
- **预算**：`--max-trials` 默认 8；LLM 返回 STOP、达到预算或连续 3 次无提升即停。
- **输出**：最优配置、试验曲线（val_loss vs trial，标 best-so-far 与初始配置）、完整日志。

## 要求
1. 新建 `scripts/agent_hpo_transformer.py`：
   - 复用 `train_transformer_weights.py` 里的 `TraceTransformerWeightHead`、`_loss_batch`、`train_one` 思路，以及 `taskb_b1_weights.py` 的 `_apply_perturb / _residual / _trace_features / _compute_J`；**不要改原脚本**。
   - 先一次性缓存训练/验证样本（训练：32 个有目标 train 场景，clean/mild/severe 各 2 个随机扰动，共 192 样本；验证：6 个有目标 val 场景 × 3 = 18 样本；场景清单用 `data/sim/v1_full/trainval60_manifest.json`，种子/流程与 `train_transformer_weights.py` 保持一致），避免每次 trial 重算特征与 J 图。
   - 搜索空间（离散白名单）：`lr∈{3e-4,1e-3,3e-3}`，`d_model∈{16,32,48}`，`n_layers∈{1,2}`，`n_heads∈{2,4}`（需整除 d_model），`d_ff∈{64,128,256}`，`dropout∈{0,0.1}`，`loss_w∈{0.02,0.1}`，`epochs∈{20,30,45}`；`batch=16`、Adam(`weight_decay=1e-4`)、`seed=20261229` 固定。
   - **防幻觉/防乱输出**：LLM 只能返回 JSON `{"action":"NEXT"|"STOP","config":{...},"reason":"..."}`；配置必须逐项落在白名单内：越界数值裁剪到最近合法值，非法键忽略，缺项用 baseline 补齐；JSON 解析失败/超时重试 1 次，仍失败则回退到规则策略并把原始响应写入日志。
   - **LLM 策略**：若环境变量有 `ANTHROPIC_AUTH_TOKEN` 或 `DEEPSEEK_API_KEY`，参考 `scripts/agent_autofocus.py` 的调用方式（`base=os.environ.get("ANTHROPIC_BASE_URL","https://api.deepseek.com/anthropic")`，`model=os.environ.get("ANTHROPIC_MODEL","deepseek-chat")`，temperature=0）。给 LLM 的状态只含压缩后的历史表、当前最优、剩余预算、搜索空间，并提示它决定“探索新配置”还是“在最优附近细调”。
   - **无 key / 调用失败兜底**：trial 1 用 baseline 配置（`lr=1e-3,d_model=32,n_layers=2,n_heads=4,d_ff=128,dropout=0,loss_w=0.02,epochs=45`），之后用固定种子随机搜索 + 在当前最优附近扰动；记录配置来源（`llm` / `fallback` / `baseline`）。
   - **防评估泄漏/刷指标**：配置选择只允许看 `val_loss`；`test_v1`、`v3`、`OOD` 不进入 LLM 状态、不参与任何 trial 选择，只在选定 `best_config` 后做一次最终评估（若时间允许）。不要为了结果好看而改动验证集或泄漏测试信息。
   - **防误差累积/可复现**：每次 trial 独立记录（配置、train_loss、val_loss、耗时、来源、错误信息）；日志写 `trials.jsonl`（含每轮 prompt/response 摘要或错误）；固定 seed；预算与总时长有硬限制（总运行 ≤20 分钟：先测单 trial 耗时，若太慢把 `epochs` 档位整体降低如 10/15/20 并在 README 写明）。
   - **不做额外对照实验**：不要另跑同预算随机/网格对照；README 里如实写“本实验为方案验证，只与初始配置比较，未设随机策略对照，不宣称优于随机/网格”。
2. 输出目录 `results/agent_hpo/`：
   - `README.md`：方案、搜索空间、LLM/兜底策略、运行命令、trials 表、best-so-far 曲线说明、结论与耗时、局限性（无对照、样本少等）；
   - `trials.csv`、`trials.jsonl`、`best_config.json`、`agent_hpo_curve.png`（val_loss vs trial，标 best-so-far 与 baseline 虚线）。
3. 时间允许时：用 `best_config` 与 baseline 各重训 1 次，在 `test_v1` clean 9 个场景上评估平均定位误差（复用原脚本评估逻辑），写进 README；时间不够可跳过并写明。
4. 只追加更新 `scripts/README.md` 与 `results/README.md` 登记新脚本/新目录；**不要碰 `docs/ppt/`**。
5. 完成后汇报：脚本路径、trials 表（trial、来源、关键配置、val_loss）、最优配置、是否用了 LLM、总耗时、失败/警告。
