# Qwen3 SFT and GSPO Reliability Study

This repository studies how LoRA-based supervised fine-tuning and a short GSPO pilot affect the mathematical accuracy, output-format compliance, and sampling behavior of Qwen3-0.6B on GSM8K.

## Research Questions

1. Does LoRA SFT improve mathematical reasoning accuracy?
2. How does SFT affect output-format compliance and response length?
3. Does the model exhibit sufficient group-level reward diversity for GSPO?
4. Why can validation loss improve while task accuracy declines?

## Main Findings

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

## Repository Structure

- `src/`: data preparation, training, evaluation, and diagnostic code
- `results/reported/`: selected metrics and prediction records
- `results/README.md`: description and interpretation of reported experiments
- `requirements.txt`: core project dependencies
- `requirements-lock.txt`: exact environment snapshot

## Reproduction

### Installation

Install a CUDA-compatible version of PyTorch for your system first. Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

### Data Preparation

```bash
python src/prepare_data.py
python src/prepare_sft_data.py
```

Generated and processed datasets are not included in this repository.

### Base Model Evaluation

```bash
python src/evaluate_base.py \
  --data_dir data/processed/gsm8k_sft_full \
  --split validation \
  --limit 500 \
  --batch_size 2 \
  --max_new_tokens 512
```

### SFT Training

Available training arguments can be inspected with:

```bash
python src/train_sft.py --help
```

### SFT Evaluation

```bash
python src/evaluate_sft.py \
  --adapter_path PATH_TO_ADAPTER \
  --data_dir data/processed/gsm8k_sft_full \
  --split validation \
  --limit 500 \
  --batch_size 2 \
  --max_new_tokens 512
```

### Sampling Diagnostic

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

## Evidence and reproducibility boundary

The main table is backed by the four `*_metrics.json` files in [main_evaluation](results/reported/main_evaluation/). Each uses 500 validation examples; strict/relaxed accuracy is reported separately. The [checkpoint screening](results/reported/Checkpoint_screening/) uses only 100 examples and should not be mixed into the main comparison.

The [GSPO pilot](results/reported/gspo_pilot/) and [sampling diagnostic](results/reported/sampling_diagnostic/) answer different questions and use different evaluation sizes. Adapters, downloaded models and processed datasets are not shipped. Reproduction requires rebuilding those artifacts; merely cloning the repository is insufficient. Metrics were cross-checked during documentation maintenance; training and GPU inference were not rerun.

## Hardware

Experiments were conducted on an NVIDIA GeForce RTX 5070 Ti using bfloat16 precision.

## Limitations

- The study uses a 0.6B-parameter model with limited reasoning capacity.
- GSM8K may overlap with the model's original pretraining or post-training data.
- The SFT datasets were relatively small.
- The GSPO results represent preliminary pipeline and pilot experiments rather than a conclusive large-scale RL study.
- Thinking-mode evaluation was exploratory and is not included in the reported comparisons.
- Results may vary across prompts, model versions, sampling parameters, and random seeds.
