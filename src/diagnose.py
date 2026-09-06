from pathlib import Path
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


# ------------------------------------------------------------
# 让Python能够读取同一个src目录中的common.py
# ------------------------------------------------------------

SRC_DIR = Path(__file__).resolve().parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from common import format_chat_prompt


# ------------------------------------------------------------
# 基本设置
# ------------------------------------------------------------

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 768


# 使用手工编写的诊断题。
# gold_answer只用于我们人工查看，不会传给模型。
TEST_CASES = [
    {
        "name": "Very simple arithmetic",
        "question": "What is 2 plus 2?",
        "gold_answer": "4",
    },
    {
        "name": "Two-step arithmetic",
        "question": (
            "Mia has 12 apples. She buys 8 more apples "
            "and then gives 5 apples to her friend. "
            "How many apples does she have left?"
        ),
        "gold_answer": "15",
    },
    {
        "name": "Ratio problem",
        "question": (
            "The ages of Alice and Bob are in the ratio 3:5. "
            "Their total age is 64. How old will Bob be "
            "4 years from now?"
        ),
        "gold_answer": "44",
    },
]


# ------------------------------------------------------------
# 构造简化版Prompt
# ------------------------------------------------------------

def build_simple_prompt(question: str) -> str:
    return f"""Solve the following math problem. Show the calculations briefly.

Question:
{question}

End your response with a final line in this format:
#### numeric_answer

Replace numeric_answer with the actual number.
Do not write anything after the final line."""


# ------------------------------------------------------------
# 使用Qwen的chat template包装简化Prompt
# ------------------------------------------------------------

def format_simple_prompt(
    tokenizer,
    question: str,
    enable_thinking: bool,
) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a careful mathematical reasoning assistant."
            ),
        },
        {
            "role": "user",
            "content": build_simple_prompt(question),
        },
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


# ------------------------------------------------------------
# 让模型生成一条回答
# ------------------------------------------------------------

def generate_one(
    model,
    tokenizer,
    formatted_prompt: str,
    max_new_tokens: int,
) -> tuple[str, int]:
    tokenized = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        add_special_tokens=False,
    )

    tokenized = {
        key: value.to(model.device)
        for key, value in tokenized.items()
    }

    input_length = tokenized["input_ids"].shape[1]

    with torch.inference_mode():
        generated = model.generate(
            **tokenized,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_only = generated[:, input_length:]

    output_text = tokenizer.decode(
        generated_only[0],
        skip_special_tokens=True,
    )

    output_token_count = int(
        (
            generated_only[0] != tokenizer.pad_token_id
        ).sum().item()
    )

    return output_text, output_token_count


# ------------------------------------------------------------
# 主程序
# ------------------------------------------------------------

def main():
    print("=" * 80)
    print("Prompt and Thinking-Mode Diagnostic")
    print("=" * 80)

    print(f"Model: {MODEL_NAME}")
    print(f"Transformers version: {transformers.__version__}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Please check the PyTorch environment."
        )

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    print(f"Dtype: {dtype}")

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    print("Loading model...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    model.eval()

    print("\nGeneration configuration:")
    print(model.generation_config)

    for case_index, case in enumerate(TEST_CASES, start=1):
        question = case["question"]
        gold_answer = case["gold_answer"]

        # A：完全调用当前common.py中的格式
        current_prompt = format_chat_prompt(
            tokenizer,
            question,
        )

        # B：简单Prompt，关闭thinking
        simple_no_thinking_prompt = format_simple_prompt(
            tokenizer,
            question,
            enable_thinking=False,
        )

        # C：简单Prompt，开启thinking
        simple_thinking_prompt = format_simple_prompt(
            tokenizer,
            question,
            enable_thinking=True,
        )

        modes = [
            {
                "name": "A - Current common.py prompt",
                "prompt": current_prompt,
            },
            {
                "name": "B - Simple prompt, thinking disabled",
                "prompt": simple_no_thinking_prompt,
            },
            {
                "name": "C - Simple prompt, thinking enabled",
                "prompt": simple_thinking_prompt,
            },
        ]

        print("\n" + "#" * 80)
        print(f"CASE {case_index}: {case['name']}")
        print("#" * 80)

        print("\nQuestion:")
        print(question)

        print("\nExpected answer:")
        print(gold_answer)

        for mode in modes:
            print("\n" + "-" * 80)
            print(mode["name"])
            print("-" * 80)

            # 第一题打印实际送给模型的Prompt
            if case_index == 1:
                print("\nRendered prompt:")
                print(repr(mode["prompt"]))

            output_text, output_token_count = generate_one(
                model=model,
                tokenizer=tokenizer,
                formatted_prompt=mode["prompt"],
                max_new_tokens=MAX_NEW_TOKENS,
            )

            print("\nRaw model output:")
            print(output_text)

            print("\nOutput token count:")
            print(output_token_count)


if __name__ == "__main__":
    main()