"""Diagnose whether a model has enough rollout diversity for GRPO/GSPO.

The LoRA adapter is optional.  Omitting ``--adapter_path`` evaluates the
original post-trained model, which is the important control experiment before
deciding whether RL should start from the base model or an SFT checkpoint.

Place this file in ``src/`` beside ``common.py``.
"""

from __future__ import annotations

import argparse
import json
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

from common import evaluate_prediction, extract_answer_after_marker, format_chat_prompt


ROOT_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check rollout diversity and reward signal before GSPO/GRPO."
    )
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--adapter_path",
        default=None,
        help=(
            "Optional LoRA adapter directory. Omit this argument to diagnose "
            "the original model."
        ),
    )
    parser.add_argument(
        "--data_dir",
        default=str(ROOT_DIR / "data" / "processed" / "gsm8k_sft_full"),
    )
    parser.add_argument(
        "--split", choices=["train", "validation"], default="train"
    )
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--max_input_length", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--results_dir",
        default=str(ROOT_DIR / "results" / "gspo_sampling"),
    )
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


def load_selected_split(
    data_dir: Path,
    split: str,
    limit: int,
) -> Dataset:
    loaded = load_from_disk(str(data_dir))
    if isinstance(loaded, DatasetDict):
        if split not in loaded:
            raise KeyError(
                f"Split {split!r} is unavailable. Found: {list(loaded.keys())}"
            )
        dataset = loaded[split]
    elif isinstance(loaded, Dataset):
        dataset = loaded
    else:
        raise TypeError(f"Unsupported dataset type: {type(loaded)!r}")

    if "question" not in dataset.column_names:
        raise KeyError("Dataset does not contain a 'question' column.")
    if "gold_answer" not in dataset.column_names and "answer" not in dataset.column_names:
        raise KeyError("Dataset needs either 'gold_answer' or 'answer'.")

    return dataset.select(range(min(limit, len(dataset))))


def get_gold_answer(example: dict) -> str:
    gold = example.get("gold_answer")
    if gold is not None:
        return str(gold)

    extracted = extract_answer_after_marker(str(example["answer"]))
    if extracted is None:
        raise ValueError("Could not extract a gold answer from the answer column.")
    return extracted


def majority_vote(answers: list[str | None]) -> tuple[str | None, bool]:
    valid = [answer for answer in answers if answer is not None]
    if not valid:
        return None, False

    counts = Counter(valid)
    highest_count = max(counts.values())
    tied = {answer for answer, count in counts.items() if count == highest_count}
    # Reproducible tie break: earliest sampled answer among tied answers.
    winner = next(answer for answer in valid if answer in tied)
    return winner, len(tied) > 1


def main() -> None:
    args = parse_args()

    if args.limit <= 0:
        raise ValueError("--limit must be positive.")
    if args.group_size < 2:
        raise ValueError("--group_size must be at least 2 for a group diagnostic.")
    if args.temperature <= 0:
        raise ValueError("--temperature must be positive.")
    if not 0 < args.top_p <= 1:
        raise ValueError("--top_p must be in (0, 1].")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this diagnostic.")

    set_all_seeds(args.seed)
    data_dir = Path(args.data_dir).resolve()
    adapter_path = Path(args.adapter_path).resolve() if args.adapter_path else None
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {data_dir}")
    if adapter_path is not None and not adapter_path.exists():
        raise FileNotFoundError(f"Adapter not found: {adapter_path}")

    dataset = load_selected_split(data_dir, args.split, args.limit)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    print("=" * 80)
    print("GSPO/GRPO Sampling Diagnostic")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Adapter: {adapter_path or 'None (original model)'}")
    print(f"Data: {data_dir}")
    print(f"Split: {args.split}")
    print(f"Prompts: {len(dataset)}")
    print(f"Rollouts per prompt: {args.group_size}")
    print(f"Temperature: {args.temperature}")
    print(f"Top-p: {args.top_p}")
    print(f"Top-k: {args.top_k}")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Dtype: {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("\nLoading original model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )

    if adapter_path is not None:
        print("Loading LoRA adapter...")
        model = PeftModel.from_pretrained(model, str(adapter_path))
    else:
        print("No adapter supplied; diagnosing the original model.")

    model.eval()
    model.config.use_cache = True

    records: list[dict] = []
    total_generation_seconds = 0.0

    for prompt_index in tqdm(range(len(dataset)), desc="Sampling groups"):
        example = dataset[prompt_index]
        question = str(example["question"])
        gold_answer = get_gold_answer(example)

        # This reuses the exact non-thinking prompt used by the existing base,
        # SFT and GSPO experiments.  That keeps the diagnostic comparable.
        rendered_prompt = format_chat_prompt(tokenizer, question)
        prompts = [rendered_prompt] * args.group_size
        tokenized = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_input_length,
        )
        tokenized = {
            key: value.to(model.device) for key, value in tokenized.items()
        }
        padded_input_length = tokenized["input_ids"].shape[1]

        synchronize_cuda()
        started = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **tokenized,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        synchronize_cuda()
        elapsed = time.perf_counter() - started
        total_generation_seconds += elapsed

        generated_only = generated[:, padded_input_length:]
        decoded = tokenizer.batch_decode(
            generated_only,
            skip_special_tokens=True,
        )

        rollouts: list[dict] = []
        for rollout_index, raw_output in enumerate(decoded):
            evaluation = evaluate_prediction(raw_output, gold_answer)
            token_ids = generated_only[rollout_index]
            output_tokens = int(
                (token_ids != tokenizer.pad_token_id).sum().item()
            )
            rollouts.append(
                {
                    "rollout_index": rollout_index,
                    "raw_output": raw_output,
                    "strict_prediction": evaluation["normalized_prediction"],
                    "relaxed_prediction": evaluation[
                        "relaxed_normalized_prediction"
                    ],
                    "format_valid": bool(evaluation["format_valid"]),
                    "strict_correct": bool(evaluation["correct"]),
                    "relaxed_correct": bool(evaluation["relaxed_correct"]),
                    "output_tokens": output_tokens,
                }
            )

        strict_flags = [r["strict_correct"] for r in rollouts]
        relaxed_flags = [r["relaxed_correct"] for r in rollouts]
        strict_correct_count = sum(strict_flags)
        relaxed_correct_count = sum(relaxed_flags)
        strict_answers = [r["strict_prediction"] for r in rollouts]
        relaxed_answers = [r["relaxed_prediction"] for r in rollouts]
        strict_majority, strict_tie = majority_vote(strict_answers)
        relaxed_majority, relaxed_tie = majority_vote(relaxed_answers)

        # The normalized gold value is already stored in evaluate_prediction.
        normalized_gold = evaluate_prediction("", gold_answer)["normalized_gold"]
        strict_p = strict_correct_count / args.group_size
        relaxed_p = relaxed_correct_count / args.group_size

        records.append(
            {
                "id": int(example.get("id", prompt_index)),
                "dataset_index": prompt_index,
                "question": question,
                "gold_answer": gold_answer,
                "normalized_gold": normalized_gold,
                "rollouts": rollouts,
                "strict_correct_count": strict_correct_count,
                "relaxed_correct_count": relaxed_correct_count,
                "strict_pass_at_k": any(strict_flags),
                "relaxed_pass_at_k": any(relaxed_flags),
                "strict_all_correct": all(strict_flags),
                "relaxed_all_correct": all(relaxed_flags),
                "strict_all_wrong": not any(strict_flags),
                "relaxed_all_wrong": not any(relaxed_flags),
                "strict_mixed_group": 0 < strict_correct_count < args.group_size,
                "relaxed_mixed_group": 0 < relaxed_correct_count < args.group_size,
                "strict_binary_reward_variance": strict_p * (1 - strict_p),
                "relaxed_binary_reward_variance": relaxed_p * (1 - relaxed_p),
                "strict_majority_answer": strict_majority,
                "strict_majority_tie": strict_tie,
                "strict_majority_correct": strict_majority == normalized_gold,
                "relaxed_majority_answer": relaxed_majority,
                "relaxed_majority_tie": relaxed_tie,
                "relaxed_majority_correct": relaxed_majority == normalized_gold,
                "unique_strict_answer_count": len(
                    {answer for answer in strict_answers if answer is not None}
                ),
                "unique_relaxed_answer_count": len(
                    {answer for answer in relaxed_answers if answer is not None}
                ),
            }
        )

    groups = len(records)
    rollout_records = [r for group in records for r in group["rollouts"]]
    rollout_count = len(rollout_records)

    def group_rate(field: str) -> float:
        return sum(bool(record[field]) for record in records) / groups

    metrics = {
        "model": args.model,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "starting_point": "adapter" if adapter_path else "original_model",
        "split": args.split,
        "seed": args.seed,
        "num_prompts": groups,
        "group_size": args.group_size,
        "num_rollouts": rollout_count,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
        "strict_rollout_accuracy": mean(
            r["strict_correct"] for r in rollout_records
        ),
        "relaxed_rollout_accuracy": mean(
            r["relaxed_correct"] for r in rollout_records
        ),
        "format_valid_rate": mean(r["format_valid"] for r in rollout_records),
        "strict_pass_at_k": group_rate("strict_pass_at_k"),
        "relaxed_pass_at_k": group_rate("relaxed_pass_at_k"),
        "strict_majority_vote_accuracy": group_rate(
            "strict_majority_correct"
        ),
        "relaxed_majority_vote_accuracy": group_rate(
            "relaxed_majority_correct"
        ),
        "strict_mixed_group_count": sum(
            r["strict_mixed_group"] for r in records
        ),
        "strict_mixed_group_rate": group_rate("strict_mixed_group"),
        "relaxed_mixed_group_count": sum(
            r["relaxed_mixed_group"] for r in records
        ),
        "relaxed_mixed_group_rate": group_rate("relaxed_mixed_group"),
        "strict_all_correct_group_rate": group_rate("strict_all_correct"),
        "relaxed_all_correct_group_rate": group_rate("relaxed_all_correct"),
        "strict_all_wrong_group_rate": group_rate("strict_all_wrong"),
        "relaxed_all_wrong_group_rate": group_rate("relaxed_all_wrong"),
        "mean_strict_reward_variance": mean(
            r["strict_binary_reward_variance"] for r in records
        ),
        "mean_relaxed_reward_variance": mean(
            r["relaxed_binary_reward_variance"] for r in records
        ),
        "mean_unique_strict_answers_per_group": mean(
            r["unique_strict_answer_count"] for r in records
        ),
        "mean_unique_relaxed_answers_per_group": mean(
            r["unique_relaxed_answer_count"] for r in records
        ),
        "average_output_tokens": mean(
            r["output_tokens"] for r in rollout_records
        ),
        "near_token_limit_rollouts": sum(
            r["output_tokens"] >= int(args.max_new_tokens * 0.95)
            for r in rollout_records
        ),
        "near_token_limit_rate": mean(
            r["output_tokens"] >= int(args.max_new_tokens * 0.95)
            for r in rollout_records
        ),
        "total_generation_seconds": total_generation_seconds,
        "average_seconds_per_rollout": total_generation_seconds / rollout_count,
        "dtype": str(dtype),
        "gpu": torch.cuda.get_device_name(0),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_slug = args.model.replace("/", "--")
    start_slug = adapter_path.name if adapter_path else "original"
    run_name = (
        f"gspo_sampling_{model_slug}_{start_slug}_{args.split}_"
        f"{groups}prompts_k{args.group_size}_temp{args.temperature}_"
        f"seed{args.seed}_{timestamp}"
    )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    groups_path = results_dir / f"{run_name}_groups.jsonl"
    metrics_path = results_dir / f"{run_name}_metrics.json"

    with groups_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("Sampling diagnostic complete")
    print("=" * 80)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\nGroups saved to: {groups_path}")
    print(f"Metrics saved to: {metrics_path}")

    print("\nFirst three groups:")
    for record in records[:3]:
        print("\n" + "-" * 80)
        print("Question:")
        print(record["question"])
        print("Gold:", record["normalized_gold"])
        print(
            "Strict answers:",
            [r["strict_prediction"] for r in record["rollouts"]],
        )
        print(
            "Relaxed answers:",
            [r["relaxed_prediction"] for r in record["rollouts"]],
        )
        print("Strict correct:", record["strict_correct_count"])
        print("Relaxed correct:", record["relaxed_correct_count"])
        print("Relaxed mixed group:", record["relaxed_mixed_group"])
        print("Relaxed majority:", record["relaxed_majority_answer"])
        print("Relaxed majority correct:", record["relaxed_majority_correct"])


if __name__ == "__main__":
    main()
