# Qwen3 微调与 GSPO 可靠性研究 | Qwen3 SFT and GSPO Reliability Study

[中文](#zh-cn) · [English](#en)

<a id="zh-cn"></a>

## 中文

围绕 **Qwen3-0.6B 在 GSM8K 数学任务上的表现**，构建数据准备、LoRA 监督微调、模型评估与采样诊断流程，并进行短程 GSPO 试验。研究分别考察答案正确性、输出格式和采样多样性，避免仅根据训练损失判断模型是否变好。

**技术栈：** Python、PyTorch、Transformers、LoRA、SFT、GSPO；实验硬件为 NVIDIA GeForce RTX 5070 Ti，采用 bfloat16 精度。

### 研究问题与实现

- 比较原模型、不同数据规模的 SFT 模型和中间检查点，在固定验证集上的严格／宽松准确率。
- 分别记录格式合规性、输出长度和答案正确性，分析指标之间的分化。
- 对每个提示采样多个答案，检查同组内是否存在正确与错误回答，评估组内奖励差异。
- 通过 50 步 GSPO 小规模试验检查训练流程，保留指标和预测记录供复查。

### 主要结果

以下为固定 **500 条验证样本**上的已保存结果：

| 模型 | 严格准确率 | 宽松准确率 |
|---|---:|---:|
| 原始 Qwen3-0.6B | **51.2%** | **53.6%** |
| 500 条数据 SFT | 42.8% | 43.2% |
| 2000 条数据 SFT | 45.4% | 45.4% |
| SFT checkpoint-125 | 44.8% | 44.8% |

[完整指标与预测](results/reported/main_evaluation/)支持上表。此次 SFT 改善了格式合规性并缩短回答，但**未提高数学准确率**。这表明格式更规范、验证损失更低，不能直接推导出推理能力更强。

采样诊断中存在组内正确／错误混合的回答，说明可以观察到奖励差异；短程 GSPO 试验尚未证明优于基线，因此不将其表述为完整强化学习训练的成功结论。

### 实验划分

| 实验 | 样本与用途 | 记录 |
|---|---|---|
| 主评估 | 500 条验证样本，比较模型准确率 | [main_evaluation](results/reported/main_evaluation/) |
| 检查点筛选 | 100 条开发样本，用于选择检查点 | [Checkpoint_screening](results/reported/Checkpoint_screening/) |
| 采样诊断 | 50 条训练提示，每条 8 次采样 | [sampling_diagnostic](results/reported/sampling_diagnostic/) |
| GSPO 试验 | 50 步训练流程试验，独立记录结果 | [gspo_pilot](results/reported/gspo_pilot/) |

不同样本规模与解码设置的结果不能混在同一主对比表中。更多说明见[结果目录](results/README.md)。

### 复现入口

先安装与本机 CUDA 环境匹配的 PyTorch，再安装其余依赖：

```bash
python -m pip install -r requirements.txt
python src/prepare_data.py
python src/prepare_sft_data.py
python src/train_sft.py --help
```

以原始模型的 500 条验证样本评估为例（命令在同一行执行）：

```bash
python src/evaluate_base.py --data_dir data/processed/gsm8k_sft_full --split validation --limit 500 --batch_size 2 --max_new_tokens 512
```

SFT 评估使用 `src/evaluate_sft.py` 并指定 `--adapter_path`；采样诊断使用 `src/diagnose_gspo_sampling.py`。完整示例参数见下方英文说明。

### 可复现边界

- 仓库包含训练／评估代码、指标及预测记录，不包含模型权重、LoRA adapter 或处理后的数据；需要重新准备相关产物。
- 检查点筛选、主评估、采样诊断与 GSPO 试验分别回答不同问题。
- 数据规模有限，GSM8K 也可能与模型预训练或后训练数据重叠；结论限定于本实验设置。
- 本次文档维护核对了已保存指标，没有重新运行训练或 GPU 推理；思考模式探索不属于上述主结果。

---

<a id="en"></a>

## English

This repository studies how LoRA-based supervised fine-tuning and a short GSPO pilot affect the mathematical accuracy, output-format compliance, and sampling behavior of Qwen3-0.6B on GSM8K.

### Research Questions

1. Does LoRA SFT improve mathematical reasoning accuracy?
2. How does SFT affect output-format compliance and response length?
3. Does the model exhibit sufficient group-level reward diversity for GSPO?
4. Why can validation loss improve while task accuracy declines?

### Main Findings

On a fixed 500-example validation set:

| Model | Strict Accuracy | Relaxed Accuracy |
|---|---:|---:|
| Original Qwen3-0.6B | 51.2% | 53.6% |
| SFT with 500 examples | 42.8% | 43.2% |
| SFT with 2,000 examples | 45.4% | 45.4% |
| SFT checkpoint-125 | 44.8% | 44.8% |

LoRA SFT improved format compliance and shortened model responses, but it did not improve mathematical accuracy. The original model retained substantially higher rollout and majority-vote accuracy than the selected SFT checkpoint.

The sampling diagnostic nevertheless found mixed correct and incorrect responses within many groups, indicating that a reinforcement-learning signal was technically available. A short 50-step GSPO pilot was conducted as a pipeline check, but it did not establish an improvement over the baseline. Therefore, no full-scale GSPO training was pursued.

These results illustrate that lower token-level validation loss does not necessarily correspond to higher reasoning accuracy. They also show the importance of separately measuring answer correctness, output-format compliance, and sampling diversity.

### Repository Structure

- `src/`: data preparation, training, evaluation, and diagnostic code
- `results/reported/`: selected metrics and prediction records
- `results/README.md`: description and interpretation of reported experiments
- `requirements.txt`: core project dependencies
- `requirements-lock.txt`: exact environment snapshot

### Reproduction

#### Installation

Install a CUDA-compatible version of PyTorch for your system first. Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

#### Data Preparation

```bash
python src/prepare_data.py
python src/prepare_sft_data.py
```

Generated and processed datasets are not included in this repository.

#### Base Model Evaluation

```bash
python src/evaluate_base.py \
  --data_dir data/processed/gsm8k_sft_full \
  --split validation \
  --limit 500 \
  --batch_size 2 \
  --max_new_tokens 512
```

#### SFT Training

Available training arguments can be inspected with:

```bash
python src/train_sft.py --help
```

#### SFT Evaluation

```bash
python src/evaluate_sft.py \
  --adapter_path PATH_TO_ADAPTER \
  --data_dir data/processed/gsm8k_sft_full \
  --split validation \
  --limit 500 \
  --batch_size 2 \
  --max_new_tokens 512
```

#### Sampling Diagnostic

To diagnose the original model:

```bash
python src/diagnose_gspo_sampling.py \
  --model Qwen/Qwen3-0.6B \
  --data_dir data/processed/gsm8k_sft_full \
  --split train \
  --limit 50 \
  --group_size 8 \
  --temperature 0.8 \
  --top_p 0.95 \
  --top_k 20 \
  --max_new_tokens 256 \
  --seed 42
```

To diagnose an SFT checkpoint, add:

```bash
--adapter_path PATH_TO_ADAPTER
```

### Evidence and reproducibility boundary

The main table is backed by the four `*_metrics.json` files in [main_evaluation](results/reported/main_evaluation/). Each uses 500 validation examples; strict/relaxed accuracy is reported separately. The [checkpoint screening](results/reported/Checkpoint_screening/) uses only 100 examples and should not be mixed into the main comparison.

The [GSPO pilot](results/reported/gspo_pilot/) and [sampling diagnostic](results/reported/sampling_diagnostic/) answer different questions and use different evaluation sizes. Adapters, downloaded models and processed datasets are not shipped. Reproduction requires rebuilding those artifacts; merely cloning the repository is insufficient. Metrics were cross-checked during documentation maintenance; training and GPU inference were not rerun.

### Hardware

Experiments were conducted on an NVIDIA GeForce RTX 5070 Ti using bfloat16 precision.

### Limitations

- The study uses a 0.6B-parameter model with limited reasoning capacity.
- GSM8K may overlap with the model's original pretraining or post-training data.
- The SFT datasets were relatively small.
- The GSPO results represent preliminary pipeline and pilot experiments rather than a conclusive large-scale RL study.
- Thinking-mode evaluation was exploratory and is not included in the reported comparisons.
- Results may vary across prompts, model versions, sampling parameters, and random seeds.
