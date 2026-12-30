# Agent v6 架构说明

## 1. 模块分工

| 模块 | 作用 |
|---|---|
| `src/agent_hpo_transformer_v6.py` | Agent 主程序：维护状态、记忆、预算；执行 7 类动作；调用 LLM 或回退策略；重复动作拒绝、仿真入配方、保存 trials/曲线/最终测试（v3–v5 在 legacy/） |
| `src/train_transformer_weights.py` | 手写轻量 Transformer 权重头 `TraceTransformerWeightHead`（60 道 token → w_i）+ 训练/评估工具 |
| `src/taskb_b1_weights.py` | 单道特征、扰动、单道 BP 贡献图 J_i、损失与指标 |
| `src/run_sims.py` / `relabel.py` / `check_dataset.py` / `make_inputs.py` | `SIMULATE_SCENE` 调用的 gprMax 仿真/重标/质检流程 |
| `src/legacy/` | v1–v5 历史脚本（v1 单动作；v2 clean_val_loss+随机对照；v3 多动作；v4 定位误差；v5 分层 val） |

## 2. v6 一次运行的数据流

```text
main()
  → HPOAgentV6.__init__（预算/状态/日志/候选仿真场景 sim_candidates.json）
  → 循环（最多 12 步动作、6 次 TRIAL、1 次仿真、40 分钟）
      LLM（或 fallback）读 state：历史、诊断、记忆、预算、当前数据配方与超参
      → 返回一个动作 JSON
      → execute(action)
          SELECT_DATA / AUGMENT → 更新数据配方（按配方 hash 缓存特征与 J 图）
          SET_HPO               → 校验/裁剪超参
          TRAIN_EVAL            → 2 seeds 训练 + clean_val_loss + 分档/分墙材诊断
          DIAGNOSE              → 返回最近 trial 的详细诊断
          SIMULATE_SCENE        → 候选池选 1 个未仿真场景，调 run_sims.py 仿真
          STOP                  → 结束
      → 记录 actions.jsonl / trials.csv / 更新 memory 与 best-so-far
  → final_test()：best_data+best_hpo vs baseline，test_v1 clean 平均定位误差与分墙材报告
  → 保存 best_config.json / best_data.json / agent_hpo_v6_curve.png / README.md
```

## 3. 目录约定

- `src/` 只放可执行代码；`configs/` 放搜索空间和各版 best_config；`prompts/` 放可复制给 Claude 窗口的提示词；`docs/` 放架构说明；`results/` 放各版本结果快照（不含大模型权重与数据集）。
- 每次迭代后由项目根 `scripts/package_agent.py` 重新生成 `dist/agent-hpo-transformer/`，保证可直接 `git init && git push`。
