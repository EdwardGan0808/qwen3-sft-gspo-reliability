# Qwen3 实验结果索引 | Reported Results

[中文](#zh-cn) · [English](#en)

<a id="zh-cn"></a>

## 中文

本目录保存支撑主 README 结论的指标与预测记录。不同子目录对应不同实验目的，解读时应保持样本规模、采样方式与模型版本一致。

| 目录 | 实验设置 | 用途 |
|---|---|---|
| [main_evaluation](reported/main_evaluation/) | 固定 500 条验证样本，贪心解码 | 原始模型与 SFT 模型主对比 |
| [Checkpoint_screening](reported/Checkpoint_screening/) | 100 条开发样本 | 中间检查点筛选，不代替主评估 |
| [sampling_diagnostic](reported/sampling_diagnostic/) | 50 条训练提示，每条采样 8 次 | 分析采样多样性、pass@8 与组内奖励差异 |
| [gspo_pilot](reported/gspo_pilot/) | 50 步 GSPO 试验 | 验证流程，不代表完整规模的强化学习结论 |

### 阅读方式

先查看 `*_metrics.json` 中的样本数、模型、解码配置和指标，再结合对应预测记录分析失败案例。严格准确率与宽松准确率采用不同口径，不应混用；检查点筛选结果也不应与 500 条主评估结果直接排序比较。

诊断脚本位于 `src/`，仓库没有单独的 `results/reported/diagnostics/` 目录。当前文档只引用实际提交的结果。本次维护核对已有记录，没有重新训练或生成新的评测数据。

---

<a id="en"></a>

## English

This directory contains the curated results used to support the conclusions in the main README.

### main_evaluation

Greedy evaluation on the fixed 500-example validation set. These results form the primary comparison between the original model and the SFT models.

### Checkpoint_screening

Evaluation of intermediate SFT checkpoints on a 100-example development subset. These results were used only for checkpoint selection.

### sampling_diagnostic

Eight sampled rollouts per prompt on 50 training prompts. These experiments evaluate answer diversity, pass@8, mixed-reward groups, and the feasibility of subsequent GSPO/GRPO training.

### gspo_pilot

Results from an early 50-step GSPO pilot. These runs were intended to validate the reinforcement-learning pipeline and should not be treated as a conclusive large-scale GSPO experiment.

### Diagnostic scope

Diagnostic scripts live under `src/`; no separate `results/reported/diagnostics/` directory is included. Only checked-in result folders should be cited as recorded experiments.
