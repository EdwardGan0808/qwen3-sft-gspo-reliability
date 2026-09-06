"""Evaluate Qwen3 with optional LoRA, thinking mode, and self-consistency.

Place this file at ``src/evaluate_reasoning.py`` in the project.  It intentionally
does not reuse ``common.build_prompt`` because that prompt contains ``/no_think``.
It does reuse ``common.evaluate_prediction`` so the answer parser remains
consistent with the existing base/SFT evaluations.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from datasets import Dataset, DatasetDict, load_from_disk
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import evaluate_prediction, extract_answer_after_marker


SYSTEM_PROMPT = (
    "You are a careful mathematical reasoning assistant. "
    "Solve the problem accurately and follow the final-answer format exactly."
)

USER_PROMPT_TEMPLATE = """Solve the following math problem.

Question:
{question}

After reasoning, end the response with exactly one final line in this format:
#### numeric_answer

Replace numeric_answer with the actual numeric answer. Do not write anything
after that final line."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Qwen3 using thinking/non-thinking generation and "
            "optional self-consistency."
        )
    )
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--adapter_path",
        default=None,
        help="Optional LoRA adapter. Omit this argument for the original model.",
    )
    parser.add_argument(
        "--data_dir",
        default="data/processed/gsm8k_sft_full",
    )
    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="validation",
    )
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_input_length", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use --thinking or --no-thinking. Default: --thinking.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1,
        help="Rollouts per question. Use 8 for self-consistency.",
    )
    parser.add_argument(
        "--sample",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use stochastic decoding. Required when num_samples > 1.",
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results_dir", default="results/reasoning")
    return parser.parse_args()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_split(data_dir: str, split: str, limit: int | None) -> Dataset:
    loaded = load_from_disk(data_dir)
    if isinstance(loaded, DatasetDict):
        if split not in loaded:
            raise ValueError(
                f"Split {split!r} not found. Available splits: {list(loaded.keys())}"
            )
        dataset = loaded[split]
    elif isinstance(loaded, Dataset):
        dataset = loaded
    else:
        raise TypeError(f"Unsupported dataset object: {type(loaded)!r}")

    required = {"question"}
    missing = required - set(dataset.column_names)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    if "gold_answer" not in dataset.column_names and "answer" not in dataset.column_names:
        raise ValueError("Dataset needs either 'gold_answer' or 'answer'.")

    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    return dataset


def get_gold_answer(example: dict) -> str:
    if example.get("gold_answer") is not None:
        return str(example["gold_answer"])
    extracted = extract_answer_after_marker(str(example["answer"]))
    if extracted is None:
        raise ValueError("Could not extract gold answer from the 'answer' column.")
    return extracted


def render_prompt(tokenizer, question: str, thinking: bool) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT_TEMPLATE.format(question=question),
        },
    ]
    # Crucially, the prompt has no /no_think token.  The template switch is the
    # single source of truth for thinking mode in this script.
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )


def majority_vote(normalized_answers: list[str | None]) -> tuple[str | None, int, bool]:
    valid_answers = [answer for answer in normalized_answers if answer is not None]
    if not valid_answers:
        return None, 0, False

    counts = Counter(valid_answers)
    largest_count = max(counts.values())
    tied_answers = {
        answer for answer, count in counts.items() if count == largest_count
    }
    # Deterministic tie-break: use the earliest sampled answer among the tied set.
    winner = next(answer for answer in valid_answers if answer in tied_answers)
    return winner, largest_count, len(tied_answers) > 1


def main() -> None:
    args = parse_args()
    if args.num_samples < 1:
        raise ValueError("--num_samples must be at least 1.")
    if args.num_samples > 1 and not args.sample:
        raise ValueError("Self-consistency requires sampling; remove --no-sample.")
    if args.temperature <= 0 and args.sample:
        raise ValueError("--temperature must be positive when sampling.")

    set_all_seeds(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this evaluation script.")

    data_dir = str(Path(args.data_dir).resolve())
    adapter_path = (
        str(Path(args.adapter_path).resolve()) if args.adapter_path else None
    )
    dataset = load_split(data_dir, args.split, args.limit)

    print("=" * 80)
    print("Qwen3 Reasoning / Self-Consistency Evaluation")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Adapter: {adapter_path or 'None (original model)'}")
    print(f"Data: {data_dir}")
    print(f"Split: {args.split}")
    print(f"Examples: {len(dataset)}")
    print(f"Thinking: {args.thinking}")
    print(f"Sampling: {args.sample}")
    print(f"Samples per question: {args.num_samples}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # LoRA does not change the vocabulary in this project, so always load the
    # tokenizer from the base model.  This also works when a checkpoint folder
    # contains only adapter weights and no tokenizer files.
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto",
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    records: list[dict] = []
    total_generation_seconds = 0.0

    for start in tqdm(
        range(0, len(dataset), args.batch_size),
        desc="Evaluating reasoning",
    ):
        end = min(start + args.batch_size, len(dataset))
        batch = dataset.select(range(start, end))

        prompts: list[str] = []
        for question in batch["question"]:
            rendered = render_prompt(tokenizer, question, args.thinking)
            prompts.extend([rendered] * args.num_samples)

        tokenized = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_input_length,
        )
        tokenized = {key: value.to(model.device) for key, value in tokenized.items()}
        padded_input_length = tokenized["input_ids"].shape[1]

        generation_kwargs = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": args.sample,
            "use_cache": True,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if args.sample:
            generation_kwargs.update(
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
            )

        synchronize_cuda()
        started = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(**tokenized, **generation_kwargs)
        synchronize_cuda()
        elapsed = time.perf_counter() - started
        total_generation_seconds += elapsed

        generated_only = generated[:, padded_input_length:]
        decoded = tokenizer.batch_decode(generated_only, skip_special_tokens=True)

        for local_index in range(len(batch)):
            global_index = start + local_index
            example = batch[local_index]
            gold_answer = get_gold_answer(example)
            first = local_index * args.num_samples
            last = first + args.num_samples

            rollout_records: list[dict] = []
            for rollout_index, raw_output in enumerate(decoded[first:last]):
                evaluation = evaluate_prediction(raw_output, gold_answer)
                token_ids = generated_only[first + rollout_index]
                output_tokens = int(
                    (token_ids != tokenizer.pad_token_id).sum().item()
                )
                rollout_records.append(
                    {
                        "rollout_index": rollout_index,
                        "raw_output": raw_output,
                        "normalized_prediction": evaluation[
                            "normalized_prediction"
                        ],
                        "relaxed_normalized_prediction": evaluation[
                            "relaxed_normalized_prediction"
                        ],
                        "format_valid": bool(evaluation["format_valid"]),
                        "correct": bool(evaluation["correct"]),
                        "relaxed_correct": bool(evaluation["relaxed_correct"]),
                        "output_tokens": output_tokens,
                    }
                )

            answers = [r["normalized_prediction"] for r in rollout_records]
            majority_answer, majority_count, majority_tie = majority_vote(answers)
            normalized_gold = evaluate_prediction("", gold_answer)["normalized_gold"]
            correctness = [r["correct"] for r in rollout_records]
            correct_rollouts = sum(correctness)
            mixed_rewards = 0 < correct_rollouts < args.num_samples

            records.append(
                {
                    "id": global_index,
                    "question": str(example["question"]),
                    "gold_answer": gold_answer,
                    "normalized_gold": normalized_gold,
                    "rollouts": rollout_records,
                    "first_correct": correctness[0],
                    "pass_at_k": any(correctness),
                    "correct_rollout_count": correct_rollouts,
                    "rollout_accuracy": correct_rollouts / args.num_samples,
                    "mixed_reward_group": mixed_rewards,
                    "binary_reward_variance": (
                        (correct_rollouts / args.num_samples)
                        * (1 - correct_rollouts / args.num_samples)
                    ),
                    "unique_answer_count": len({a for a in answers if a is not None}),
                    "majority_answer": majority_answer,
                    "majority_vote_count": majority_count,
                    "majority_tie": majority_tie,
                    "majority_correct": (
                        majority_answer is not None
                        and normalized_gold is not None
                        and majority_answer == normalized_gold
                    ),
                }
            )

    question_count = len(records)
    rollouts = [rollout for record in records for rollout in record["rollouts"]]
    rollout_count = len(rollouts)

    def safe_rate(numerator: float, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    first_correct = sum(record["first_correct"] for record in records)
    pass_count = sum(record["pass_at_k"] for record in records)
    majority_correct = sum(record["majority_correct"] for record in records)
    mixed_groups = sum(record["mixed_reward_group"] for record in records)
    format_valid = sum(r["format_valid"] for r in rollouts)
    rollout_correct = sum(r["correct"] for r in rollouts)

    metrics = {
        "model": args.model,
        "adapter_path": adapter_path,
        "split": args.split,
        "seed": args.seed,
        "thinking_enabled": args.thinking,
        "sampling_enabled": args.sample,
        "temperature": args.temperature if args.sample else None,
        "top_p": args.top_p if args.sample else None,
        "top_k": args.top_k if args.sample else None,
        "num_questions": question_count,
        "num_samples_per_question": args.num_samples,
        "num_rollouts": rollout_count,
        "first_sample_accuracy": safe_rate(first_correct, question_count),
        "pass_at_k": safe_rate(pass_count, question_count),
        "majority_vote_accuracy": safe_rate(majority_correct, question_count),
        "all_rollouts_accuracy": safe_rate(rollout_correct, rollout_count),
        "rollout_valid_format_rate": safe_rate(format_valid, rollout_count),
        "mixed_reward_group_count": mixed_groups,
        "mixed_reward_group_rate": safe_rate(mixed_groups, question_count),
        "mean_unique_answers_per_question": (
            mean(r["unique_answer_count"] for r in records) if records else 0.0
        ),
        "mean_binary_reward_variance": (
            mean(r["binary_reward_variance"] for r in records) if records else 0.0
        ),
        "average_output_tokens": (
            mean(r["output_tokens"] for r in rollouts) if rollouts else 0.0
        ),
        "near_token_limit_count": sum(
            r["output_tokens"] >= math.floor(args.max_new_tokens * 0.95)
            for r in rollouts
        ),
        "total_generation_seconds": total_generation_seconds,
        "average_seconds_per_rollout": safe_rate(
            total_generation_seconds, rollout_count
        ),
        "batch_size_questions": args.batch_size,
        "max_input_length": args.max_input_length,
        "max_new_tokens": args.max_new_tokens,
        "dtype": str(dtype),
        "gpu": torch.cuda.get_device_name(0),
    }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_slug = args.model.replace("/", "--")
    adapter_slug = Path(adapter_path).name if adapter_path else "base"
    mode = "think" if args.thinking else "nothink"
    decoding = "sample" if args.sample else "greedy"
    run_name = (
        f"reasoning_{model_slug}_{adapter_slug}_{args.split}_{question_count}_"
        f"{mode}_{decoding}_k{args.num_samples}_seed{args.seed}_{stamp}"
    )
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    records_path = results_dir / f"{run_name}_groups.jsonl"
    metrics_path = results_dir / f"{run_name}_metrics.json"

    with records_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("Evaluation complete")
    print("=" * 80)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\nGroups: {records_path}")
    print(f"Metrics: {metrics_path}")

    print("\nFirst three question groups:")
    for record in records[:3]:
        print("\n" + "-" * 80)
        print("Question:", record["question"])
        print("Gold:", record["normalized_gold"])
        print("Sampled answers:", [
            r["normalized_prediction"] for r in record["rollouts"]
        ])
        print("Correct rollouts:", record["correct_rollout_count"])
        print("Pass@K:", record["pass_at_k"])
        print("Majority answer:", record["majority_answer"])
        print("Majority correct:", record["majority_correct"])


if __name__ == "__main__":
    main()
