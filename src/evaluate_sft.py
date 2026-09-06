import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from peft import PeftConfig, PeftModel
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)


SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
SEED = 42


if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from common import (
    evaluate_prediction,
    format_chat_prompt,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a LoRA SFT adapter on GSM8K."
        )
    )

    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-0.6B",
        help="Base model used for SFT.",
    )

    parser.add_argument(
        "--adapter_path",
        type=str,
        required=True,
        help="Path to the trained LoRA adapter.",
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(
            ROOT_DIR
            / "data"
            / "processed"
            / "gsm8k_smoke"
        ),
    )

    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        choices=[
            "train",
            "validation",
            "test",
        ],
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Maximum number of examples. "
            "If omitted, evaluate the whole split."
        ),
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
        default=512,
    )

    parser.add_argument(
        "--results_dir",
        type=str,
        default=str(ROOT_DIR / "results"),
    )

    parser.add_argument(
        "--prompt_version",
        type=str,
        default="promptv1",
    )

    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def synchronize_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def validate_adapter_directory(
    adapter_path: Path,
):
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"Adapter directory does not exist: "
            f"{adapter_path}"
        )

    config_path = (
        adapter_path / "adapter_config.json"
    )

    safetensors_path = (
        adapter_path / "adapter_model.safetensors"
    )

    binary_path = (
        adapter_path / "adapter_model.bin"
    )

    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing adapter_config.json in "
            f"{adapter_path}"
        )

    if (
        not safetensors_path.exists()
        and not binary_path.exists()
    ):
        raise FileNotFoundError(
            "Could not find adapter_model.safetensors "
            "or adapter_model.bin in "
            f"{adapter_path}"
        )


def main():
    args = parse_args()
    set_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    adapter_path = Path(
        args.adapter_path
    ).resolve()

    validate_adapter_directory(
        adapter_path
    )

    print("=" * 80)
    print("SFT Adapter Evaluation")
    print("=" * 80)

    print(f"Base model: {args.model}")
    print(f"Adapter: {adapter_path}")
    print(f"Data: {args.data_dir}")
    print(f"Split: {args.split}")
    print(f"Limit: {args.limit}")
    print(f"Batch size: {args.batch_size}")
    print(
        f"Max input length: "
        f"{args.max_input_length}"
    )
    print(
        f"Max new tokens: "
        f"{args.max_new_tokens}"
    )
    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    # --------------------------------------------------------
    # 检查adapter记录的Base模型是否一致
    # --------------------------------------------------------

    peft_config = PeftConfig.from_pretrained(
        str(adapter_path)
    )

    configured_base_model = (
        peft_config.base_model_name_or_path
    )

    print(
        "Adapter configured base model: "
        f"{configured_base_model}"
    )

    if (
        configured_base_model
        and configured_base_model != args.model
    ):
        raise ValueError(
            "Base model mismatch.\n"
            f"Command-line model: {args.model}\n"
            f"Adapter expects: {configured_base_model}"
        )

    # --------------------------------------------------------
    # 加载数据
    # --------------------------------------------------------

    dataset_dict = load_from_disk(
        args.data_dir
    )

    if args.split not in dataset_dict:
        raise KeyError(
            f"Split '{args.split}' was not found."
        )

    dataset = dataset_dict[args.split]

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError(
                "--limit must be greater than zero."
            )

        selected_count = min(
            args.limit,
            len(dataset),
        )

        dataset = dataset.select(
            range(selected_count)
        )

    if len(dataset) == 0:
        raise ValueError(
            "The selected dataset is empty."
        )

    print(
        f"Examples selected: {len(dataset)}"
    )

    # --------------------------------------------------------
    # 加载tokenizer
    # --------------------------------------------------------

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = (
            tokenizer.eos_token
        )

    # decoder-only模型批量生成使用左侧padding
    tokenizer.padding_side = "left"

    # --------------------------------------------------------
    # 加载Base模型
    # --------------------------------------------------------

    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    print(f"Dtype: {dtype}")
    print("\nLoading base model...")

    base_model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
    )

    # --------------------------------------------------------
    # 将LoRA adapter挂载到Base模型
    # --------------------------------------------------------

    print("Loading LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
        is_trainable=False,
    )

    model.config.use_cache = True
    model.eval()

    print("Adapter loaded successfully.")
    print(
        f"Active adapter: "
        f"{model.active_adapter}"
    )

    # --------------------------------------------------------
    # 分批生成并逐题评分
    # --------------------------------------------------------

    records = []

    for start_index in tqdm(
        range(
            0,
            len(dataset),
            args.batch_size,
        ),
        desc="Evaluating SFT",
    ):
        end_index = min(
            start_index + args.batch_size,
            len(dataset),
        )

        batch = dataset.select(
            range(
                start_index,
                end_index,
            )
        )

        formatted_prompts = [
            format_chat_prompt(
                tokenizer,
                question,
            )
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

        padded_input_length = (
            tokenized["input_ids"].shape[1]
        )

        synchronize_cuda()
        batch_start_time = (
            time.perf_counter()
        )

        with torch.inference_mode():
            generated = model.generate(
                **tokenized,
                max_new_tokens=(
                    args.max_new_tokens
                ),
                do_sample=False,
                use_cache=True,
                pad_token_id=(
                    tokenizer.pad_token_id
                ),
                eos_token_id=(
                    tokenizer.eos_token_id
                ),
            )

        synchronize_cuda()

        batch_latency = (
            time.perf_counter()
            - batch_start_time
        )

        generated_only = generated[
            :,
            padded_input_length:,
        ]

        decoded_outputs = (
            tokenizer.batch_decode(
                generated_only,
                skip_special_tokens=True,
            )
        )

        for (
            local_index,
            raw_output,
        ) in enumerate(decoded_outputs):
            global_index = (
                start_index
                + local_index
            )

            question = (
                batch["question"][
                    local_index
                ]
            )

            if "answer" in batch.column_names:
                original_answer = batch["answer"][local_index]
            elif "completion" in batch.column_names:
                original_answer = batch["completion"][local_index]
            else:
                original_answer = None

            gold_answer = (
                batch["gold_answer"][
                    local_index
                ]
            )

            evaluation = (
                evaluate_prediction(
                    raw_output=raw_output,
                    gold_answer=gold_answer,
                )
            )

            output_token_count = int(
                (
                    generated_only[
                        local_index
                    ]
                    != tokenizer.pad_token_id
                )
                .sum()
                .item()
            )

            record = {
                "id": global_index,
                "base_model": args.model,
                "adapter_path": str(
                    adapter_path
                ),
                "model_type": "sft_lora",
                "split": args.split,
                "question": question,
                "original_answer": (
                    original_answer
                ),
                "gold_answer": gold_answer,
                "raw_output": raw_output,
                "raw_prediction": (
                    evaluation[
                        "raw_prediction"
                    ]
                ),
                "normalized_prediction": (
                    evaluation[
                        "normalized_prediction"
                    ]
                ),
                "relaxed_raw_prediction": (
                    evaluation[
                        "relaxed_raw_prediction"
                    ]
                ),
                "relaxed_normalized_prediction": (
                    evaluation[
                        "relaxed_normalized_prediction"
                    ]
                ),
                "normalized_gold": (
                    evaluation[
                        "normalized_gold"
                    ]
                ),
                "format_valid": (
                    evaluation[
                        "format_valid"
                    ]
                ),
                "correct": (
                    evaluation["correct"]
                ),
                "relaxed_correct": (
                    evaluation[
                        "relaxed_correct"
                    ]
                ),
                "output_tokens": (
                    output_token_count
                ),
                "latency_seconds": (
                    batch_latency
                    / len(decoded_outputs)
                ),
            }

            records.append(record)

    # --------------------------------------------------------
    # 汇总整体指标
    # --------------------------------------------------------

    total_examples = len(records)

    valid_count = sum(
        record["format_valid"]
        for record in records
    )

    correct_count = sum(
        record["correct"]
        for record in records
    )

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

    relaxed_exact_match_accuracy = (
        relaxed_correct_count
        / total_examples
        if total_examples
        else 0.0
    )

    average_output_tokens = (
        sum(
            record["output_tokens"]
            for record in records
        )
        / total_examples
        if total_examples
        else 0.0
    )

    average_latency = (
        sum(
            record["latency_seconds"]
            for record in records
        )
        / total_examples
        if total_examples
        else 0.0
    )

    maximum_output_tokens = max(
        record["output_tokens"]
        for record in records
    )

    near_token_limit_count = sum(
        record["output_tokens"]
        >= args.max_new_tokens - 12
        for record in records
    )

    metrics = {
        "base_model": args.model,
        "adapter_path": str(
            adapter_path
        ),
        "model_type": "sft_lora",
        "split": args.split,
        "seed": SEED,
        "prompt_version": (
            args.prompt_version
        ),
        "thinking_enabled": False,
        "decoding": "greedy",
        "num_examples": total_examples,
        "valid_format_count": (
            valid_count
        ),
        "valid_format_rate": (
            valid_format_rate
        ),
        "correct_count": correct_count,
        "exact_match_accuracy": (
            exact_match_accuracy
        ),
        "relaxed_correct_count": (
            relaxed_correct_count
        ),
        "relaxed_exact_match_accuracy": (
            relaxed_exact_match_accuracy
        ),
        "average_output_tokens": (
            average_output_tokens
        ),
        "average_latency_seconds": (
            average_latency
        ),
        "maximum_output_tokens": (
            maximum_output_tokens
        ),
        "near_token_limit_count": (
            near_token_limit_count
        ),
        "batch_size": args.batch_size,
        "max_input_length": (
            args.max_input_length
        ),
        "max_new_tokens": (
            args.max_new_tokens
        ),
        "dtype": str(dtype),
        "gpu": torch.cuda.get_device_name(0),
    }

    # --------------------------------------------------------
    # 保存结果
    # --------------------------------------------------------

    adapter_run_name = (
        adapter_path.parent.name
        if adapter_path.name
        == "final_adapter"
        else adapter_path.name
    )

    adapter_slug = (
        adapter_run_name
        .replace("/", "--")
        .replace("\\", "--")
        .replace(" ", "_")
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_name = (
        f"sft_{adapter_slug}_"
        f"{args.split}_{total_examples}_"
        f"maxnew{args.max_new_tokens}_"
        f"{args.prompt_version}_"
        f"{timestamp}"
    )

    results_dir = Path(
        args.results_dir
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_path = (
        results_dir
        / f"{run_name}_predictions.jsonl"
    )

    metrics_path = (
        results_dir
        / f"{run_name}_metrics.json"
    )

    with predictions_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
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

    # --------------------------------------------------------
    # 打印结果
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("SFT Evaluation Complete")
    print("=" * 80)

    print(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False,
        )
    )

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

        print(
            "\nStrict extracted prediction:"
        )
        print(
            record[
                "normalized_prediction"
            ]
        )

        print(
            "\nRelaxed extracted prediction:"
        )
        print(
            record[
                "relaxed_normalized_prediction"
            ]
        )

        print("\nFormat valid:")
        print(record["format_valid"])

        print("\nStrict correct:")
        print(record["correct"])

        print("\nRelaxed correct:")
        print(record["relaxed_correct"])


if __name__ == "__main__":
    main()