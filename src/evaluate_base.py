import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import SEED, evaluate_prediction, format_chat_prompt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "gsm8k_smoke"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate an unmodified Qwen3 model on the fixed GSM8K split."
    )

    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-0.6B",
        help="Hugging Face model name.",
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help="Path created by prepare_data.py.",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of examples to evaluate.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--max_input_length",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=384,
    )

    parser.add_argument(
        "--results_dir",
        type=str,
        default=str(DEFAULT_RESULTS_DIR),
    )

    return parser.parse_args()


def set_reproducible_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    args = parse_args()
    set_reproducible_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Stop here instead of evaluating on CPU."
        )

    print("=" * 80)
    print("Base Model Evaluation")
    print("=" * 80)
    print("Model:", args.model)
    print("Data:", args.data_dir)
    print("Split:", args.split)
    print("Limit:", args.limit)
    print("Batch size:", args.batch_size)
    print("Max new tokens:", args.max_new_tokens)
    print("GPU:", torch.cuda.get_device_name(0))

    dataset_dict = load_from_disk(args.data_dir)
    dataset = dataset_dict[args.split]

    actual_limit = min(args.limit, len(dataset))
    dataset = dataset.select(range(actual_limit))

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
    )

    tokenizer.padding_side = "left"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    print("Loading model with dtype:", dtype)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    model.eval()

    records = []

    print("\nStarting generation...\n")

    for start_index in tqdm(
        range(0, len(dataset), args.batch_size),
        desc="Evaluating",
    ):
        end_index = min(
            start_index + args.batch_size,
            len(dataset),
        )

        batch = dataset.select(range(start_index, end_index))

        formatted_prompts = [
            format_chat_prompt(tokenizer, question)
            for question in batch["question"]
        ]

        tokenized = tokenizer(
            formatted_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_input_length,
            add_special_tokens=False,
        )

        tokenized = {
            key: value.to(model.device)
            for key, value in tokenized.items()
        }

        padded_input_length = tokenized["input_ids"].shape[1]

        synchronize_cuda()
        batch_start_time = time.perf_counter()

        with torch.inference_mode():
            generated = model.generate(
                **tokenized,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        synchronize_cuda()
        batch_latency = time.perf_counter() - batch_start_time

        generated_only = generated[:, padded_input_length:]

        decoded_outputs = tokenizer.batch_decode(
            generated_only,
            skip_special_tokens=True,
        )

        for local_index, raw_output in enumerate(decoded_outputs):
            global_index = start_index + local_index

            question = batch["question"][local_index]
            
            if "answer" in batch.column_names:
                original_answer = batch["answer"][local_index]
            elif "completion" in batch.column_names:
                original_answer = batch["completion"][local_index]
            else:
                original_answer = None
            
            gold_answer = batch["gold_answer"][local_index]

            evaluation = evaluate_prediction(
                raw_output=raw_output,
                gold_answer=gold_answer,
            )

            output_token_count = int(
                (
                    generated_only[local_index]
                    != tokenizer.pad_token_id
                ).sum().item()
            )

            record = {
                "id": global_index,
                "model": args.model,
                "question": question,
                "original_answer": original_answer,
                "gold_answer": gold_answer,
                "raw_output": raw_output,
                
                "raw_prediction": evaluation["raw_prediction"],
                "normalized_prediction": evaluation[
                    "normalized_prediction"
                ],
                "relaxed_raw_prediction": evaluation[
                    "relaxed_raw_prediction"
                ],
                "relaxed_normalized_prediction": evaluation[
                    "relaxed_normalized_prediction"
                ],
                "format_valid": evaluation["format_valid"],
                "correct": evaluation["correct"],
                "relaxed_correct": evaluation["relaxed_correct"],
                
                "output_tokens": output_token_count,
                "latency_seconds": batch_latency / len(decoded_outputs),
            }

            records.append(record)

    total_examples = len(records)
    valid_count = sum(record["format_valid"] for record in records)
    correct_count = sum(record["correct"] for record in records)
    
    relaxed_correct_count = sum(
        record["relaxed_correct"]
        for record in records
    )

    valid_format_rate = (
        valid_count / total_examples
        if total_examples
        else 0.0
    )

    exact_match_accuracy = (
        correct_count / total_examples
        if total_examples
        else 0.0
    )

    average_output_tokens = (
        sum(record["output_tokens"] for record in records)
        / total_examples
        if total_examples
        else 0.0
    )
    relaxed_exact_match_accuracy = (
        relaxed_correct_count / total_examples
        if total_examples
        else 0.0
    )

    average_latency = (
        sum(record["latency_seconds"] for record in records)
        / total_examples
        if total_examples
        else 0.0
    )

    metrics = {
        "model": args.model,
        "split": args.split,
        "seed": SEED,
        "num_examples": total_examples,
        "valid_format_count": valid_count,
        "valid_format_rate": valid_format_rate,
        "correct_count": correct_count,
        "exact_match_accuracy": exact_match_accuracy,
        "relaxed_correct_count": relaxed_correct_count,
        "relaxed_exact_match_accuracy": relaxed_exact_match_accuracy,
        "average_output_tokens": average_output_tokens,
        "average_latency_seconds": average_latency,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "dtype": str(dtype),
        "gpu": torch.cuda.get_device_name(0),
    }

    model_slug = args.model.replace("/", "--")
    run_name = (
        f"base_{model_slug}_{args.split}_{total_examples}"
    )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = (
        results_dir / f"{run_name}_predictions.jsonl"
    )

    metrics_path = (
        results_dir / f"{run_name}_metrics.json"
    )

    with predictions_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

    with metrics_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 80)
    print("Evaluation Complete")
    print("=" * 80)
    print(json.dumps(metrics, indent=2))
    print("\nPredictions saved to:")
    print(predictions_path)
    print("\nMetrics saved to:")
    print(metrics_path)

    print("\nFirst three outputs:")

    for record in records[:3]:
        print("\n" + "-" * 80)
        print("Question:")
        print(record["question"])
        print("\nGold answer:")
        print(record["gold_answer"])
        print("\nRaw model output:")
        print(record["raw_output"])
        
        print("\nStrict extracted prediction:")
        print(record["normalized_prediction"])

        print("\nRelaxed extracted prediction:")
        print(record["relaxed_normalized_prediction"])

        print("\nStrict correct:")
        print(record["correct"])

        print("\nRelaxed correct:")
        print(record["relaxed_correct"])


if __name__ == "__main__":
    main()