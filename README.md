# Agent HPO Transformer

> 一个“LLM 策略 + 工具层”的自动调参 Agent：为穿墙雷达 Transformer 权重头自动选择**训练数据配方、数据生成/增强方式与模型超参数**，在有限预算内最小化 clean 验证集定位误差（v6 主目标：墙材宏平均 + 0.3×最差墙材）。

- 来源：同济大学《人工智能与数学》期末大作业 · 毕业设计子项目（陈习亮）
- 最新版本：**v6**（单目标 clean val 对齐、墙材宏平均 + 0.3×最差墙材、重复动作不耗步、仿真场景自动入配方）；v1–v5 结果快照在 `results/`，v6 目录为其运行中/完成后的快照
- 演进：v1 单动作超参 → v2 clean_val_loss + 随机对照 → v3 多动作（数据/增强/仿真/诊断）→ v4 clean 定位误差 + 重复不耗步 → v5 分层 val + 缓存 768 → v6 单目标 val + 宏平均/最差墙材 + 仿真入配方
- 打包时间：2026-12-31 00:31

## 1. 这个项目在做什么

- 手写的轻量 Transformer 权重头读入 60 道回波特征（每道 12 维），输出每道的有界权重 w_i∈[0.5,1.5]，再加权 BP 图像 I=Σ w_i J_i。
- HPO Agent 不直接改模型权重，而是用 LLM（DeepSeek）当策略：根据历史试验、诊断信息、记忆与剩余预算，选择下一步动作——挑训练场景、生成扰动增强样本、调模型超参、训练评估、看诊断、甚至调用 gprMax 仿真 1 个新场景——自动迭代。
- 没有 API key 或 LLM 输出非法时自动回退到规则/随机策略，保证流程可跑完。

## 2. 目录结构总览

```text
agent-hpo-transformer/
├─ README.md              本文件（逐文件说明见第 4 节）
├─ requirements.txt       Python 依赖
├─ .gitignore             忽略缓存 / 密钥 / 数据
├─ src/                   可执行代码（v6 主程序 + 支撑模块 + legacy v1–v5）
├─ configs/               搜索空间 JSON + 各版本 best_config
├─ prompts/               给 Claude 窗口执行的各版本任务提示词
├─ docs/architecture.md   v6 模块分工与一次运行的数据流
├─ ppt/                   期末汇报 PPT：main.tex / main.pdf / theme/ / figs/ / config.md / 原理问答.md
└─ results/               各版本结果快照（README、trials、曲线、测试评估、日志）
```

## 3. 快速开始

```bash
pip install -r requirements.txt
# 数据不随仓库提交：需把数据放在与 src 平级或上级的 data/sim/（v1、v1_full、v3），
# 或修改 src/common.py 中的 DATA_DIR；评测/仿真还需要 gprMax 4.0.1。
# 可选：export DEEPSEEK_API_KEY=... 或 ANTHROPIC_AUTH_TOKEN=...；无 key 会自动回退规则/随机策略
python src/agent_hpo_transformer_v6.py --out-dir results/agent_hpo_v6
```

说明：`src/common.py` 默认把脚本上一级目录当作项目根，即数据路径为 `<root>/data/sim/...`。在本仓库中把 `data/` 放到 `agent-hpo-transformer/` 平级或修改 `src/common.py` 即可。

## 4. 逐文件说明

### 4.1 根目录

| 文件 | 作用 |
|---|---|
| `README.md` | 本文件：项目简介、目录、逐文件说明、版本结果摘要、设计要点 |
| `requirements.txt` | Python 依赖：torch、numpy、scipy、matplotlib、requests |
| `.gitignore` | 忽略 `__pycache__`、`.env`、`data/`、`*.npy/*.h5/*.pt`、日志等（防止误传数据和密钥） |

### 4.2 `src/`：v6 主程序与支撑模块

| 文件 | 是否 v6 必需 | 作用 |
|---|---:|---|
| `agent_hpo_transformer_v6.py` | 是 | **v6 Agent 主程序**：单目标 val（4 墙材×3）+ 宏平均/最差墙材目标；7 类动作；LLM 策略与规则兜底；重复配方/训练动作拒绝不耗步；仿真场景自动入配方或 pending；输出 `actions.jsonl`、`trials.csv`、曲线、`best_config.json`/`best_data.json`、最终 test 评估 |
| `train_transformer_weights.py` | 是 | 手写轻量 **Transformer 权重头** `TraceTransformerWeightHead`（60 道 token、4 头、2 层、25,729 参数）+ 训练/评估函数；v3 直接 import 它的模型类与样本构建函数 |
| `taskb_b1_weights.py` | 是 | 单道特征 `_trace_features`、扰动 `_apply_perturb`、单道 BP 贡献图 `_compute_J`、损失与指标函数；v6 复用这些作为工具层 |
| `taskb_benchmark.py` | 是 | 公共成像网格与指标基础（`X_COMMON`、`Y_COMMON`、`_metrics` 等），被 `train_transformer_weights.py` / `taskb_b1_weights.py` 引用 |
| `bp_dataset_3d.py` | 是 | 分层墙 Snell 走时 `_layered_time_half` 与 BP 成像；被 `taskb_b1_weights.py` 引用 |
| `perturb_data.py` | 是 | 物理式扰动函数 `_perturb`（AWGN、时间抖动、增益抖动、坏道）；v6 的 `AUGMENT` 自定义扰动调用它 |
| `perturbation_benchmark.py` | 否（间接依赖） | 扰动鲁棒性基准（生成 `perturbation_benchmark.csv/png`）；被 `taskb_b1_weights.py` 引入的依赖链引用 |
| `baseline_compare.py` | 否（间接依赖） | 传统基线对比相关函数；被 `taskb_benchmark.py` 引用 |
| `common.py` | 是 | 公共常量（光速、网格、数据路径、墙材参数等）与 CSV/场景读取辅助 |
| `run_sims.py` | 仅仿真动作需要 | gprMax 仿真驱动：`SIMULATE_SCENE` 时被 v6 调用，仿真指定 scene 并合并为 `.npy` |
| `relabel.py` | 仅仿真动作需要 | 不重跑仿真，仅用 `diff.npy` 重算目标表观顶点标签；仿真后质检流程的一步 |
| `check_dataset.py` | 仅仿真动作需要 | 数据质检（写 `check_report.csv`、画 B-scan）；仿真后质检流程的一步 |
| `make_inputs.py` | 仅重建数据需要 | 按配置生成 gprMax 输入 `.in` 与 `spec.json`（完整重造数据时才用） |
| `legacy/agent_hpo_transformer.py` | 否（历史） | **v1 Agent**：单动作循环——LLM 给一组超参 → 训练 → val_loss → 下一组（8 trials） |
| `legacy/agent_hpo_transformer_v2.py` | 否（历史） | **v2 Agent**：clean_val_loss、2 seeds、禁重复配置、加同预算随机对照 |
| `legacy/agent_hpo_transformer_v3.py` ~ `_v5.py` | 否（历史） | v3 多动作初版；v4 clean 定位误差 + 重复不耗步；v5 分层 val（含双目标）+ 缓存 768 + SIMULATE |

### 4.3 `configs/`：配置

| 文件 | 作用 |
|---|---|
| `search_space.json` | v6 搜索空间/预算/固定项：lr、d_model、层数、头数、FFN、dropout、loss_w、epochs；max_actions=18/max_trials=6/max_simulate=1/40min；v6 目标说明 |
| `best_config_v1.json` | v1 最优 HPO 配置（打包时从 `results/agent_hpo/best_config.json` 复制） |
| `best_config_v2.json` | v2 最优 HPO 配置（打包时从 `results/agent_hpo_v2/best_config.json` 复制） |
| `best_config_v3.json` ~ `best_config_v5.json` | v3–v5 最优 HPO 配置（打包时从对应 results 复制） |
| `best_config_v6.json` | v6 最优 HPO 配置（v6 跑完后由打包脚本复制；未跑时缺失） |

### 4.4 `prompts/`：给 Claude 窗口的任务提示词

| 文件 | 作用 |
|---|---|
| `agent11_prompt_v6.md` | **v6 任务书**：单目标 val 12 + 双目标诊断 4、score=墙材宏平均+0.3×最差、重复 AUGMENT/SELECT_DATA/TRAIN_EVAL 拒绝不耗步、SIMULATE 自动入配方/pending、输出与汇报 |
| `legacy/agent11_prompt_v3.md` ~ `_v5.md` | v3/v4/v5 任务书（多动作、定位误差与重复不耗步、分层 val 与缓存修复） |
| `legacy/agent11_prompt_v1.md`、`_v2.md` | v1 单动作超参搜索；v2 clean_val_loss + 随机对照 |

### 4.5 `docs/`

| 文件 | 作用 |
|---|---|
| `architecture.md` | v6 架构说明：模块分工表、一次运行的数据流（main → HPOAgentV6/v3–v6 共用流程 → 动作循环 → final_test）、目录约定 |

### 4.6 `results/`：结果快照

每个版本子目录都有 `README.md`（实验目的、数据划分、trials 表、结论与局限），其余文件如下：

| 文件 / 目录 | 版本 | 作用 |
|---|---|---|
| `agent_hpo/trials.csv` | v1 | 8 次 trial 汇总：trial、来源(llm)、val_loss、train_loss、best_epoch、耗时、reason、各超参 |
| `agent_hpo/trials.jsonl` | v1 | 每轮的 LLM prompt/response 摘要、usage、错误信息（逐行 JSON） |
| `agent_hpo/best_config.json` | v1 | v1 最优配置、baseline 配置与分数、运行统计、可选 test_v1 评估 |
| `agent_hpo/agent_hpo_curve.png` | v1 | val_loss vs trial 曲线（含 best-so-far 橙线与 baseline 虚线，标注 best trial） |
| `agent_hpo/test_v1_clean_eval.csv` | v1 | 可选测试：best_config 与 baseline 在 test_v1 clean 9 场景的逐场景定位误差 |
| `agent_hpo/logs/` | v1 | baseline + trial_01..08 每个 trial 的训练日志 CSV |
| `agent_hpo_v2/trials_llm.csv` | v2 | LLM 策略 8 个 trial：clean_val_loss mean±std、mixed val_loss、两 seed 各自的分数、best_epoch、耗时、配置、reason |
| `agent_hpo_v2/trials_random.csv` | v2 | 同预算（8 trials）固定种子随机/规则搜索对照的逐 trial 结果 |
| `agent_hpo_v2/trials.jsonl` | v2 | 每轮 LLM prompt/response/错误记录 |
| `agent_hpo_v2/best_config.json` | v2 | v2 best（LLM）、随机对照 best、baseline 配置与最终测试结果 |
| `agent_hpo_v2/agent_hpo_v2_curve.png` | v2 | LLM vs 随机对照的 clean_val_loss 曲线与 best-so-far，baseline 虚线 |
| `agent_hpo_v2/test_v1_clean_eval.csv` | v2 | 最终测试：best LLM / best random / baseline 在 test_v1 clean 上的误差（2 seeds） |
| `agent_hpo_v2/logs/` | v2 | 每个 trial × 2 seeds 的训练日志；final_* 为最终测试重训日志 |
| `agent_hpo_v3/actions.jsonl` | v3 | **动作轨迹**：每一步动作（SELECT_DATA/AUGMENT/SET_HPO/TRAIN_EVAL/DIAGNOSE/SIMULATE_SCENE/STOP）、参数、reason、执行结果、LLM prompt/response 摘要、错误 |
| `agent_hpo_v3/trials.csv` | v3 | 所有 TRAIN_EVAL 试验汇总：数据配方、超参、clean_val_loss（2 seeds mean±std）、mixed val_loss、耗时、来源 |
| `agent_hpo_v3/data_recipes.json` | v3 | 每次数据配方（所选场景、扰动配比/自定义扰动）及其摘要/缓存键 |
| `agent_hpo_v3/best_config.json` | v3 | 最优 HPO + 最优数据配方 + baseline 对比 + 最终 test_v1 clean 评估 |
| `agent_hpo_v3/best_data.json` | v3 | 最优数据配方（场景列表、mode_mix、自定义扰动） |
| `agent_hpo_v3/agent_hpo_v3_curve.png` | v3 | clean_val_loss vs trial 曲线（含 best-so-far 与 baseline） |
| `agent_hpo_v3/sim_candidates.json` | v3 | 启动时在未仿真 train 场景中筛出的 4–6 个 gprMax 仿真候选池 |
| `agent_hpo_v3/test_v1_clean_eval.csv` | v3 | 最终测试：best_data+best_hpo vs baseline 在 test_v1 clean 上的定位误差（2 seeds） |
| `agent_hpo_v3/logs/` | v3 | 各 trial × 2 seeds 与 baseline 的训练日志 |
| `agent_hpo_v3/sim_logs/` | v3 | `SIMULATE_SCENE` 动作的 gprMax 仿真/重标/质检命令日志与输出 |
| `agent_hpo_v4/` | v4 | 对齐 clean 定位误差 + 重复 SET_HPO 不耗步；README、actions.jsonl、trials.csv、best_*、曲线、test 评估、logs |
| `agent_hpo_v5/` | v5 | 墙材分层 val（44/16）+ mean+0.3×worst + 缓存 768 + SIMULATE 1 次；结果见其 README |
| `agent_hpo_v6/` | v6 | 单目标 val 12 + 双目标诊断 4 + 墙材宏平均/最差 + 仿真自动入配方；若尚未运行则目录可能不存在 |

## 5. 版本结果摘要

| 版本 | 改了什么 | 关键结果（详见 `results/` 对应 README） |
|---|---|---|
| v1 | 单动作：LLM 给一组超参 → 训练 → val_loss | 8 trials，val_loss 1.20706 → 1.20257（−0.37%）；test_v1 clean 4.19 vs baseline 4.08 cm（未同步改善） |
| v2 | 对齐 clean_val_loss（2 seeds）+ 同预算随机对照 + 禁重复配置 | 见 `results/agent_hpo_v2/README.md` |
| v3 | 多动作：自选数据 / 扰动增强 / gprMax 仿真 / 诊断 / 记忆 / 预算 | v3 运行产物见 results/agent_hpo_v3/README.md |
| v4 | clean 验证定位误差目标；重复 SET_HPO 不耗步；AUGMENT/SELECT_DATA 启用 | val 3.97→3.57 cm（−10.1%）；test_v1 4.54 vs 4.48 cm 未改善；见 results/agent_hpo_v4/README.md |
| v5 | 按墙材分层 val 44/16 + mean+0.3×worst + 缓存 768；SIMULATE 1 次 | val score −10.6%；test_v1 4.66 vs 4.68 cm 基本持平；仿真场景未入配方；见 results/agent_hpo_v5/README.md |
| v6 | 单目标 val 12（对齐 test）+ 双目标诊断 4；墙材宏平均+0.3×最差；仿真自动入配方；重复配方/训练动作拒绝不耗步 | 代码与提示词已备，结果待运行 |

## 6. 设计要点（对应课程内容）

- **受限动作空间 + 校验回退**：LLM 只能输出白名单 JSON 动作与离散超参；越界裁剪、解析失败重试 1 次后回退规则策略；无 API key 也能跑完。
- **防评估泄漏**：`test_v1/v3/OOD` 不进入 LLM 状态、不参与任何 trial 选择，只在最终评估使用一次。
- **探索/利用与预算权衡**：压缩历史 + 当前最优 + 剩余预算；最多 12 步动作、6 次 `TRAIN_EVAL`、1 次 `SIMULATE_SCENE`、≤40 分钟；工具层拒绝超限动作。
- **诊断/反思 + 记忆**：TRAIN_EVAL 返回 train–val gap、分档/分墙材/单双目标 val_loss、loss 分量；DIAGNOSE 返回逐场景细节；memory 记录 keep/discard 避免重复。
- **可复现**：固定 seed、配方 hash 缓存、actions/trials JSONL 日志、无 LLM 可复现的规则兜底策略。

## 7. 数据与密钥

- 仓库**不包含** `data/sim`、`.npy/.h5` 大数据、模型大权重与任何 API key；`.gitignore` 已排除缓存、数据与密钥文件。
- 重新生成数据需安装 gprMax 4.0.1 并运行 `src/make_inputs.py` / `src/run_sims.py`（见原项目 README）。

## 8. 每次迭代后重新封装

在开发项目根目录运行：

```bash
python scripts/package_agent.py
```

脚本会清空并重建 `dist/agent-hpo-transformer/`：同步最新源码、提示词、配置和 results 快照，生成 README/requirements/.gitignore/docs，检查明显的 API key 泄漏（`sk-...`），不拷贝数据与密钥。
