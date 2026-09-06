import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


ROOT_DIR = Path(__file__).resolve().parents[1]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class CausalLMDataCollator:
    """Right-pad sequences and ignore prompt/padding tokens in the loss."""

    tokenizer: Any

    def __call__(self, features):
        batch_size = len(features)
        max_length = max(len(item["input_ids"]) for item in features)

        input_ids = torch.full(
            (batch_size, max_length),
            self.tokenizer.pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros(
            (batch_size, max_length),
            dtype=torch.long,
        )
        labels = torch.full(
            (batch_size, max_length),
            -100,
            dtype=torch.long,
        )

        for row_index, feature in enumerate(features):
            sequence_length = len(feature["input_ids"])
            input_ids[row_index, :sequence_length] = torch.tensor(
                feature["input_ids"], dtype=torch.long
            )
            attention_mask[row_index, :sequence_length] = torch.tensor(
                feature["attention_mask"], dtype=torch.long
            )
            labels[row_index, :sequence_length] = torch.tensor(
                feature["labels"], dtype=torch.long
            )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reproducible Qwen3 LoRA SFT data-scaling experiment."
    )

    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen3-0.6B"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(
            ROOT_DIR / "data" / "processed" / "gsm8k_sft_full"
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
    )
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--subset_seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument(
        "--gradient_accumulation_steps", type=int, default=8
    )
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--warmup_fraction", type=float, default=0.05)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        nargs="+",
        default=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        help=(
            "LoRA target module names separated by spaces. "
            "For a conservative run use: q_proj v_proj"
        ),
    )
    parser.add_argument(
        "--checkpoint_steps",
        type=int,
        default=0,
        help=(
            "Evaluate and save every N optimizer steps. "
            "Use 0 to evaluate/save once per epoch."
        ),
    )
    parser.add_argument(
        "--save_total_limit",
        type=int,
        default=10,
        help="Maximum number of intermediate checkpoints to retain.",
    )

    return parser.parse_args()


def encode_example(example, tokenizer, max_seq_length: int):
    prompt_ids = tokenizer(
        example["prompt"], add_special_tokens=False
    )["input_ids"]

    completion_text = example["completion"].rstrip() + tokenizer.eos_token
    completion_ids = tokenizer(
        completion_text, add_special_tokens=False
    )["input_ids"]

    total_length = len(prompt_ids) + len(completion_ids)

    if total_length > max_seq_length:
        raise ValueError(
            f"Example {example['id']} has {total_length} tokens, "
            f"exceeding max_seq_length={max_seq_length}. "
            "The script intentionally refuses to truncate a gold solution."
        )

    return {
        "input_ids": prompt_ids + completion_ids,
        "attention_mask": [1] * total_length,
        # Only assistant completion tokens contribute to SFT loss.
        "labels": [-100] * len(prompt_ids) + completion_ids,
    }


def main():
    args = parse_args()
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    if args.max_train_samples is not None and args.max_train_samples <= 0:
        raise ValueError("max_train_samples must be positive or omitted.")
    if args.max_eval_samples is not None and args.max_eval_samples <= 0:
        raise ValueError("max_eval_samples must be positive or omitted.")
    if not 0.0 <= args.warmup_fraction < 1.0:
        raise ValueError("warmup_fraction must be in [0, 1).")
    if args.checkpoint_steps < 0:
        raise ValueError("checkpoint_steps must be non-negative.")
    if args.save_total_limit <= 0:
        raise ValueError("save_total_limit must be positive.")

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not data_dir.exists():
        raise FileNotFoundError(f"Prepared dataset not found: {data_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}\n"
            "Use a new output directory so experiments are not mixed."
        )

    print("=" * 80)
    print("Qwen3 LoRA SFT Data-Scaling Experiment")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Data: {data_dir}")
    print(f"Output: {output_dir}")
    print(f"Seed: {args.seed}")
    print(f"Subset seed: {args.subset_seed}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )
    print(f"Dtype: {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
    )

    if tokenizer.eos_token is None:
        raise ValueError("Tokenizer does not define eos_token.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"EOS token: {repr(tokenizer.eos_token)}")
    print(f"EOS token ID: {tokenizer.eos_token_id}")

    dataset = load_from_disk(str(data_dir))

    if "train" not in dataset or "validation" not in dataset:
        raise KeyError(
            "Prepared dataset must contain train and validation splits."
        )

    # Every run applies the same permutation before selecting its prefix.
    # Thus 500 is nested inside 2,000, which is nested inside the full pool.
    train_dataset = dataset["train"].shuffle(seed=args.subset_seed)
    eval_dataset = dataset["validation"]

    if args.max_train_samples is not None:
        train_dataset = train_dataset.select(
            range(min(args.max_train_samples, len(train_dataset)))
        )
    if args.max_eval_samples is not None:
        eval_dataset = eval_dataset.select(
            range(min(args.max_eval_samples, len(eval_dataset)))
        )

    print(f"Train examples: {len(train_dataset)}")
    print(f"Validation examples: {len(eval_dataset)}")

    def tokenize_record(example):
        return encode_example(
            example=example,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
        )

    tokenized_train = train_dataset.map(
        tokenize_record,
        remove_columns=train_dataset.column_names,
        desc="Tokenizing train",
    )
    tokenized_eval = eval_dataset.map(
        tokenize_record,
        remove_columns=eval_dataset.column_names,
        desc="Tokenizing validation",
    )

    train_lengths = [len(item["input_ids"]) for item in tokenized_train]
    eval_lengths = [len(item["input_ids"]) for item in tokenized_eval]

    print(
        "Train sequence length: "
        f"min={min(train_lengths)}, max={max(train_lengths)}, "
        f"average={sum(train_lengths) / len(train_lengths):.2f}"
    )
    print(
        "Validation sequence length: "
        f"min={min(eval_lengths)}, max={max(eval_lengths)}, "
        f"average={sum(eval_lengths) / len(eval_lengths):.2f}"
    )

    effective_batch_size = (
        args.batch_size * args.gradient_accumulation_steps
    )
    steps_per_epoch = math.ceil(
        len(tokenized_train) / effective_batch_size
    )
    estimated_total_steps = (
        args.max_steps
        if args.max_steps > 0
        else math.ceil(steps_per_epoch * args.num_train_epochs)
    )
    warmup_steps = round(
        estimated_total_steps * args.warmup_fraction
    )

    print(f"Effective batch size: {effective_batch_size}")
    print(f"Estimated optimizer steps: {estimated_total_steps}")
    print(f"Warmup steps: {warmup_steps}")
    print(f"LoRA target modules: {args.target_modules}")

    print("\nLoading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=args.target_modules,
    )
    model = get_peft_model(model, lora_config)

    print("\nLoRA parameter information:")
    model.print_trainable_parameters()

    output_dir.mkdir(parents=True, exist_ok=True)

    if args.checkpoint_steps > 0:
        eval_strategy = "steps"
        save_strategy = "steps"
        strategy_arguments = {
            "eval_steps": args.checkpoint_steps,
            "save_steps": args.checkpoint_steps,
        }
    else:
        eval_strategy = "epoch"
        save_strategy = "epoch"
        strategy_arguments = {}

    training_arguments = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        logging_first_step=True,
        eval_strategy=eval_strategy,
        save_strategy=save_strategy,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        tf32=True,
        optim="adamw_torch",
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
        **strategy_arguments,
    )

    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=CausalLMDataCollator(tokenizer=tokenizer),
    )

    print("\nStarting training...")
    train_result = trainer.train()
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)

    print("\nRunning final validation loss...")
    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)

    final_adapter_dir = output_dir / "final_adapter"
    trainer.save_model(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))
    trainer.save_state()

    training_summary = {
        "base_model": args.model,
        "data_dir": str(data_dir),
        "train_examples": len(train_dataset),
        "validation_examples": len(eval_dataset),
        "train_dataset_fingerprint": train_dataset._fingerprint,
        "validation_dataset_fingerprint": eval_dataset._fingerprint,
        "seed": args.seed,
        "subset_seed": args.subset_seed,
        "max_seq_length": args.max_seq_length,
        "num_train_epochs": args.num_train_epochs,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": (
            args.gradient_accumulation_steps
        ),
        "effective_batch_size": effective_batch_size,
        "estimated_optimizer_steps": estimated_total_steps,
        "warmup_fraction": args.warmup_fraction,
        "warmup_steps": warmup_steps,
        "learning_rate": args.learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": args.target_modules,
        "checkpoint_steps": args.checkpoint_steps,
        "save_total_limit": args.save_total_limit,
        "loss_scope": "assistant_completion_only",
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "trainer_log_history": trainer.state.log_history,
        "final_adapter_dir": str(final_adapter_dir),
    }

    summary_path = output_dir / "training_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(training_summary, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("Training complete")
    print("=" * 80)
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"Final adapter: {final_adapter_dir}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
