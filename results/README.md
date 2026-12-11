# Reported Results

This directory contains the curated results used to support the conclusions in the main README.

## main_evaluation

Greedy evaluation on the fixed 500-example validation set. These results form the primary comparison between the original model and the SFT models.

## Checkpoint_screening

Evaluation of intermediate SFT checkpoints on a 100-example development subset. These results were used only for checkpoint selection.

## sampling_diagnostic

Eight sampled rollouts per prompt on 50 training prompts. These experiments evaluate answer diversity, pass@8, mixed-reward groups, and the feasibility of subsequent GSPO/GRPO training.

## gspo_pilot

Results from an early 50-step GSPO pilot. These runs were intended to validate the reinforcement-learning pipeline and should not be treated as a conclusive large-scale GSPO experiment.

## Diagnostic scope

Diagnostic scripts live under `src/`; no separate `results/reported/diagnostics/` directory is included. Only checked-in result folders should be cited as recorded experiments.
