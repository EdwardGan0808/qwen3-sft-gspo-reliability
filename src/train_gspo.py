import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset, load_from_disk
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from common import format_chat_prompt, evaluate_prediction


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "gsm8k_smoke"
)

DEFAULT_ADAPTER_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "sft_qwen3_0.6b_lora"
    / "final_adapter"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="GSPO training from an SFT LoRA adapter."
    )

    parser.add_argument(
        "--adapter_path",
        type=str,
        default=str(DEFAULT_ADAPTER_PATH),
    )

    parser.add_argument(
        "--data_path",
        type=str,
        default=str(DEFAULT_DATA_PATH),
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "gspo_smoke"),
    )

    parser.add_argument(
        "--split",
        type=str,
        default="train",
    )

    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--max_steps",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--num_generations",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--max_completion_length",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-6,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


def completion_to_text(completion):
    """
    Convert a TRL completion into plain text.

    With string prompts, completion should normally already be a string.
    The list case is included for compatibility with conversational data.
    """
    if isinstance(completion, str):
        return completion

    if isinstance(completion, list):
        text_parts = []

        for message in completion:
            if isinstance(message, dict):
                text_parts.append(str(message.get("content", "")))
            else:
                text_parts.append(str(message))

        return "\n".join(text_parts)

    return str(completion)


def strict_accuracy_reward(
    completions,
    gold_answer,
    **kwargs,
):
    """
    Give reward 1 for a strictly correct final answer, otherwise 0.

    The answer must be supplied in the required final-line format:
        #### number
    """
    rewards = []

    for completion, gold in zip(completions, gold_answer):
        completion_text = completion_to_text(completion)

        evaluation = evaluate_prediction(
            raw_output=completion_text,
            gold_answer=str(gold),
        )

        reward = 1.0 if evaluation["correct"] else 0.0
        rewards.append(reward)

    return rewards


def prepare_training_dataset(
    dataset,
    tokenizer,
    max_train_samples,
    seed,
):
    """
    Convert each GSM8K question into the exact prompt format used during
    Base and SFT evaluation.
    """
    dataset = dataset.shuffle(seed=seed)

    if max_train_samples is not None:
        sample_count = min(max_train_samples, len(dataset))
        dataset = dataset.select(range(sample_count))

    prompts = []
    gold_answers = []
    questions = []

    for example in dataset:
        question = example["question"]
        gold_answer = str(example["gold_answer"])

        rendered_prompt = format_chat_prompt(
            tokenizer,
            question,
        )

        prompts.append(rendered_prompt)
        gold_answers.append(gold_answer)
        questions.append(question)

    return Dataset.from_dict(
        {
            "prompt": prompts,
            "question": questions,
            "gold_answer": gold_answers,
        }
    )


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training script.")

    adapter_path = Path(args.adapter_path).resolve()
    data_path = Path(args.data_path).resolve()
    output_dir = Path(args.output_dir)

    if not adapter_path.exists():
        raise FileNotFoundError(
            f"SFT adapter not found: {adapter_path}"
        )

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    # TRL requires the effective batch size to be divisible by
    # num_generations.
    effective_batch_size = (
        args.batch_size
        * args.gradient_accumulation_steps
    )

    if effective_batch_size % args.num_generations != 0:
        raise ValueError(
            "batch_size * gradient_accumulation_steps must be "
            "divisible by num_generations. "
            f"Received effective_batch_size={effective_batch_size}, "
            f"num_generations={args.num_generations}."
        )

    print("=" * 80)
    print("Qwen3 LoRA GSPO Training")
    print("=" * 80)
    print(f"SFT adapter: {adapter_path}")
    print(f"Dataset: {data_path}")
    print(f"Split: {args.split}")
    print(f"Output: {output_dir}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Number of generations: {args.num_generations}")
    print(f"Maximum steps: {args.max_steps}")
    print(f"Effective batch size: {effective_batch_size}")

    peft_config = PeftConfig.from_pretrained(
        str(adapter_path)
    )

    base_model_name = peft_config.base_model_name_or_path

    print(f"Base model: {base_model_name}")

    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    stored_dataset = load_from_disk(str(data_path))

    if args.split not in stored_dataset:
        raise ValueError(
            f"Split '{args.split}' not found. "
            f"Available splits: {list(stored_dataset.keys())}"
        )

    train_dataset = prepare_training_dataset(
        dataset=stored_dataset[args.split],
        tokenizer=tokenizer,
        max_train_samples=args.max_train_samples,
        seed=args.seed,
    )

    print(f"Training prompts: {len(train_dataset)}")

    # Check the reward function before loading the model.
    reward_test = strict_accuracy_reward(
        completions=[
            "Calculation.\n#### 4",
            "Calculation.\n#### 5",
        ],
        gold_answer=["4", "4"],
    )

    print(f"Reward-function test: {reward_test}")

    if reward_test != [1.0, 0.0]:
        raise RuntimeError(
            "Reward-function self-test failed."
        )

    print("\nLoading base model...")

    dtype = torch.bfloat16

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        dtype=dtype,
    )

    base_model.config.use_cache = False
    base_model.config.pad_token_id = tokenizer.pad_token_id

    print("Loading trainable SFT LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
        is_trainable=True,
    )

    print("\nTrainable parameter information:")
    model.print_trainable_parameters()

    training_args = GRPOConfig(
        output_dir=str(output_dir),

        # Basic optimization
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=(
            args.gradient_accumulation_steps
        ),
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant",
        warmup_steps=0,
        max_grad_norm=1.0,

        # Precision and memory
        bf16=True,
        fp16=False,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False,
        },
        use_cache=False,

        # Rollout generation
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=1.0,
        use_vllm=False,

        # GSPO
        importance_sampling_level="sequence",
        epsilon=3e-4,
        epsilon_high=4e-4,
        beta=0.0,
        loss_type="grpo",
        scale_rewards="group",
        num_iterations=1,
        mask_truncated_completions=True,

        # Dataset
        remove_unused_columns=False,
        shuffle_dataset=True,

        # Logging and saving
        logging_strategy="steps",
        logging_steps=1,
        logging_first_step=True,
        log_completions=True,
        num_completions_to_print=4,
        report_to="none",
        save_strategy="steps",
        save_steps=args.max_steps,
        save_total_limit=2,

        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=strict_accuracy_reward,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )

    print("\nStarting GSPO training...")

    train_result = trainer.train()

    final_adapter_path = output_dir / "final_adapter"

    trainer.save_model(str(final_adapter_path))
    tokenizer.save_pretrained(str(final_adapter_path))
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    summary = {
        "base_model": base_model_name,
        "initial_adapter": str(adapter_path),
        "final_adapter": str(final_adapter_path),
        "dataset": str(data_path),
        "split": args.split,
        "num_training_prompts": len(train_dataset),
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": (
            args.gradient_accumulation_steps
        ),
        "num_generations": args.num_generations,
        "learning_rate": args.learning_rate,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_completion_length": (
            args.max_completion_length
        ),
        "importance_sampling_level": "sequence",
        "epsilon": 3e-4,
        "epsilon_high": 4e-4,
        "beta": 0.0,
        "loss_type": "grpo",
        "reward": "strict_binary_accuracy",
        "train_metrics": train_result.metrics,
    }

    summary_path = output_dir / "training_summary.json"

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 80)
    print("GSPO training complete")
    print("=" * 80)
    print(f"Final adapter: {final_adapter_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()