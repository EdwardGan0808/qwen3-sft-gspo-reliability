import json
from pathlib import Path

from datasets import DatasetDict, load_dataset

from common import SEED, extract_gold_answer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "gsm8k_smoke"
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "gsm8k_smoke_metadata.json"

SMOKE_TRAIN_SIZE = 500
VALIDATION_SIZE = 100
SMOKE_TEST_SIZE = 200


def add_gold_answer(example):
    """Add a clean final-answer field for later evaluation."""
    example["gold_answer"] = extract_gold_answer(example["answer"])
    return example


def main():
    print("Downloading/loading GSM8K...")

    dataset = load_dataset("openai/gsm8k", "main")

    print("\nOriginal dataset:")
    print(dataset)

    # Shuffle once with a fixed seed.
    shuffled_train = dataset["train"].shuffle(seed=SEED)
    shuffled_test = dataset["test"].shuffle(seed=SEED)

    train_end = SMOKE_TRAIN_SIZE
    validation_end = SMOKE_TRAIN_SIZE + VALIDATION_SIZE

    smoke_train = shuffled_train.select(range(0, train_end))
    validation = shuffled_train.select(range(train_end, validation_end))
    smoke_test = shuffled_test.select(range(0, SMOKE_TEST_SIZE))

    smoke_train = smoke_train.map(add_gold_answer)
    validation = validation.map(add_gold_answer)
    smoke_test = smoke_test.map(add_gold_answer)

    prepared = DatasetDict(
        {
            "train": smoke_train,
            "validation": validation,
            "test": smoke_test,
        }
    )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} already exists.\n"
            "Do not overwrite a fixed experimental split accidentally.\n"
            "If you intentionally want to rebuild it, rename or remove that "
            "specific directory first."
        )

    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    prepared.save_to_disk(str(OUTPUT_DIR))

    metadata = {
        "dataset_name": "openai/gsm8k",
        "dataset_config": "main",
        "seed": SEED,
        "train_size": len(smoke_train),
        "validation_size": len(validation),
        "test_size": len(smoke_test),
        "source_train_size": len(dataset["train"]),
        "source_test_size": len(dataset["test"]),
    }

    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    print("\nPrepared dataset:")
    print(prepared)

    print("\nMetadata:")
    print(json.dumps(metadata, indent=2))

    print("\nFirst training example:")
    print("Question:")
    print(prepared["train"][0]["question"])
    print("\nOriginal answer:")
    print(prepared["train"][0]["answer"])
    print("\nExtracted gold answer:")
    print(prepared["train"][0]["gold_answer"])

    missing_gold = sum(
        example["gold_answer"] is None
        for split in prepared.values()
        for example in split
    )

    print(f"\nExamples with missing gold answers: {missing_gold}")

    if missing_gold != 0:
        raise ValueError(
            "Some gold answers could not be extracted. "
            "Check the answer-extraction function before continuing."
        )

    print(f"\nSaved fixed dataset to:\n{OUTPUT_DIR}")
    print(f"\nSaved metadata to:\n{METADATA_PATH}")


if __name__ == "__main__":
    main()