# Qwen3-0.6B SFT and RL Sampling Reliability Study

This repository investigates how LoRA-based supervised fine-tuning affects the mathematical reasoning, output-format compliance, and sampling behavior of Qwen3-0.6B on GSM8K.

## Research Questions

1. Can LoRA SFT improve the mathematical accuracy of Qwen3-0.6B?
2. How does SFT affect output-format compliance and response length?
3. Does the original or SFT model provide sufficient within-group reward diversity for subsequent GSPO/GRPO training?
4. What failure modes appear when training loss improves but task accuracy declines?

## Methods

The project evaluates:

- Original Qwen3-0.6B
- LoRA SFT with different training-set sizes
- Intermediate SFT checkpoints
- Stochastic group sampling for GSPO/GRPO feasibility
- Strict and relaxed numerical-answer evaluation

The strict evaluator requires the final answer to follow:

    #### numeric_answer

The relaxed evaluator extracts the final numerical answer for diagnostic purposes when the required format is missing.

## Main Greedy Evaluation Results

Evaluation was conducted on a fixed 500-example validation set.

| Model | Strict Accuracy | Relaxed Accuracy | Format-Valid Rate |
|---|---:|---:|---:|
| Original Qwen3-0.6B | 51.2% | 53.6% | 94.2% |
| SFT with 500 examples | 42.8% | 43.2% | 95.2% |
| SFT with 2,000 examples | 45.4% | 45.4% | 95.8% |

## Sampling Diagnostic

Each model generated eight sampled responses for each of 50 training prompts.

| Starting Policy | Rollout Accuracy | Pass@8 | Majority Accuracy | Format-Valid Rate |
|---|---:|---:|---:|---:|
| Original model | 46.0% | 76.0% | 60.0% | 93.0% |
| SFT checkpoint-125 | 36.5% | 74.0% | 46.0% | 98.75% |

## Findings

LoRA SFT improved format compliance and shortened model responses, but it did not improve mathematical accuracy. The original model retained substantially higher rollout and majority-vote accuracy than the selected SFT checkpoint.

The sampling diagnostic nevertheless found mixed correct and incorrect responses within many groups, indicating that a reinforcement-learning signal was technically available. However, because the SFT checkpoint was a weaker starting policy and the A full GSPO training run was not conducted because the SFT checkpoint was a weaker starting policy than the original model.

These results illustrate that lower token-level validation loss does not necessarily correspond to higher reasoning accuracy. They also show the importance of separately measuring answer correctness, output-format compliance, and sampling diversity.

## Repository Structure

- `src/`: data preparation, training, evaluation, and diagnostic code
- `configs/`: experiment configurations
- `results/reported/`: selected metrics and representative failure cases
- `scripts/`: reproducible experiment commands
- `docs/`: experiment notes and analysis

## Reproduction

Create the environment and install dependencies:

```bash
pip install -r requirements.txt

Prepare the data:

    python src/prepare_data.py
    python src/prepare_sft_data.py

Evaluate the original model:

    python src/evaluate_base.py \
    --data_dir data/processed/gsm8k_sft_full \
    --split validation \
    --limit 500 \
    --batch_size 2 \
    --max_new_tokens 512

Run the sampling diagnostic:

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

Hardware

Experiments were conducted on an NVIDIA GeForce RTX 5070 Ti using bfloat16 precision.

Limitations

- The study uses a 0.6B-parameter model.
- GSM8K may overlap with the original model's pretraining or post-training data.
- Some SFT experiments used relatively small training subsets.
- The GSPO/GRPO component should be considered a feasibility and pilot study rather than a conclusive large-scale RL experiment.
- Results may vary across model versions, prompts, and random seeds.