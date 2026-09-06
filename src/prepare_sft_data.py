import argparse
import json
import re
import sys
from pathlib import Path

from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer


SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import evaluate_prediction, format_chat_prompt


CALCULATION_ANNOTATION_PATTERN = re.compile(r"<<[^<>]*>>")
FINAL_ANSWER_PATTERN = re.compile(r"####\s*([^\r\n]+)\s*$")


def clean_gsm8k_solution(answer: str) -> str:
    """Remove GSM8K's internal <<expression=result>> annotations."""
    return CALCULATION_ANNOTATION_PATTERN.sub("", answer).strip()


def extract_gsm8k_gold_answer(answer: str) -> str:
    """Read the final answer following GSM8K's #### marker."""
    match = FINAL_ANSWER_PATTERN.search(answer.strip())

    if match is None:
        raise ValueError(
            "Could not find a final answer in GSM8K solution:\n"
            f"{answer}"
        )

    return match.group(1).strip()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create a reproducible full-size GSM8K SFT dataset "
            "with a fixed validation split."
        )
    )

    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-0.6B",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="openai/gsm8k",
    )
    parser.add_argument(
        "--dataset_config",
        type=str,
        default="main",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(
            ROOT_DIR / "data" / "processed" / "gsm8k_sft_full"
        ),
    )
    parser.add_argument(
        "--validation_size",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()

    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}\n"
            "Use a new directory name. This script will not overwrite "
            "an existing prepared dataset."
        )

    print("=" * 80)
    print("Preparing Full GSM8K SFT Dataset")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(
        f"Source: {args.dataset_name} "
        f"(configuration={args.dataset_config})"
    )
    print(f"Validation size: {args.validation_size}")
    print(f"Split seed: {args.seed}")
    print(f"Output: {output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
    )

    source_dataset = load_dataset(
        args.dataset_name,
        args.dataset_config,
    )

    if "train" not in source_dataset or "test" not in source_dataset:
        raise KeyError(
            "The source dataset must contain official train and test splits."
        )

    original_train = source_dataset["train"]
    official_test = source_dataset["test"]

    if not 0 < args.validation_size < len(original_train):
        raise ValueError(
            "validation_size must be greater than zero and smaller "
            f"than the official training split ({len(original_train)})."
        )

    # Retain the source row number so every prepared example can be traced
    # back to the original GSM8K training split.
    original_train = original_train.add_column(
        "source_index",
        list(range(len(original_train))),
    )

    fixed_split = original_train.train_test_split(
        test_size=args.validation_size,
        seed=args.seed,
        shuffle=True,
    )

    # The training pool is shuffled once with a fixed seed. Consequently,
    # its first 500 examples are a subset of its first 2,000 examples.
    train_pool = fixed_split["train"].shuffle(seed=args.seed)
    validation = fixed_split["test"]

    def prepare_split(split_dataset, split_name):
        def transform_example(example, index):
            gold_answer = extract_gsm8k_gold_answer(example["answer"])
            cleaned_completion = clean_gsm8k_solution(example["answer"])

            evaluation = evaluate_prediction(
                raw_output=cleaned_completion,
                gold_answer=gold_answer,
            )

            if not evaluation["correct"]:
                raise ValueError(
                    f"Invalid cleaned solution in {split_name} row "
                    f"{index} (source_index={example['source_index']}).\n"
                    f"Gold: {gold_answer}\n"
                    f"Cleaned solution:\n{cleaned_completion}"
                )

            return {
                "id": int(example["source_index"]),
                "source_index": int(example["source_index"]),
                "question": example["question"],
                "gold_answer": gold_answer,
                "prompt": format_chat_prompt(
                    tokenizer,
                    example["question"],
                ),
                "completion": cleaned_completion,
            }

        return split_dataset.map(
            transform_example,
            with_indices=True,
            remove_columns=split_dataset.column_names,
            desc=f"Preparing {split_name}",
        )

    prepared_dataset = DatasetDict(
        {
            "train": prepare_split(train_pool, "train"),
            "validation": prepare_split(validation, "validation"),
        }
    )

    prepared_dataset.save_to_disk(str(output_dir))

    metadata = {
        "model": args.model,
        "dataset_name": args.dataset_name,
        "dataset_config": args.dataset_config,
        "output_dir": str(output_dir),
        "split_seed": args.seed,
        "official_train_examples": len(original_train),
        "prepared_train_examples": len(prepared_dataset["train"]),
        "prepared_validation_examples": len(
            prepared_dataset["validation"]
        ),
        "official_test_examples": len(official_test),
        "official_test_included": False,
        "official_test_used_for_training": False,
        "nested_training_subsets": True,
        "calculation_annotations_removed": True,
        "thinking_enabled": False,
        "prompt_version": "promptv1",
    }

    metadata_path = output_dir.parent / f"{output_dir.name}_metadata.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    print("\nDataset prepared successfully.")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))

    first_example = prepared_dataset["train"][0]
    print("\n" + "=" * 80)
    print("First training prompt")
    print("=" * 80)
    print(first_example["prompt"])
    print("\n" + "=" * 80)
    print("First training completion")
    print("=" * 80)
    print(first_example["completion"])


if __name__ == "__main__":
    main()
