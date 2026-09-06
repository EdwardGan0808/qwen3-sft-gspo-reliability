import re
from fractions import Fraction


SEED = 42

PROMPT_TEMPLATE = """Solve the following math problem carefully.

Show the necessary calculations before giving the final answer.

End your response with four hash signs, one space, and the numeric answer.

For example, if the final answer is seventy-two, write the final line as:
#### 72

Use the actual result instead of 72.
Do not write anything after the final answer line.

Question:
{question}"""


def build_prompt(question: str) -> str:
    """Insert one GSM8K question into the fixed prompt."""
    return PROMPT_TEMPLATE.format(question=question.strip())


def format_chat_prompt(tokenizer, question: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a careful mathematical reasoning assistant. "
                "Solve each problem accurately and show the necessary "
                "calculations before the final answer."
            ),
        },
        {
            "role": "user",
            "content": build_prompt(question),
        },
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


STRICT_ANSWER_PATTERN = re.compile(
    r"####[ \t]+"
    r"([-+]?\$?[\d,]+(?:\.\d+)?(?:/\d+)?)"
)

GENERAL_NUMBER_PATTERN = re.compile(
    r"[-+]?\$?[\d,]+(?:\.\d+)?(?:/\d+)?"
)


def extract_answer_after_marker(text: str):
    if not text:
        return None

    non_empty_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if not non_empty_lines:
        return None

    final_line = non_empty_lines[-1]

    match = STRICT_ANSWER_PATTERN.fullmatch(final_line)

    if match is None:
        return None

    return match.group(1)

def extract_last_number(text: str):
    """
    Relaxed extraction:
    use the last number in the response.

    This is only a diagnostic metric. It does not mean the model
    followed the required output format.
    """
    matches = GENERAL_NUMBER_PATTERN.findall(text)

    if not matches:
        return None

    return matches[-1].strip()


def normalize_numeric_answer(answer):
    """
    Normalize equivalent numeric representations.

    Examples:
        $1,200 -> 1200
        1200.0 -> 1200
        1/2    -> 1/2
    """
    if answer is None:
        return None

    cleaned = (
        str(answer)
        .strip()
        .replace("$", "")
        .replace(",", "")
        .replace(" ", "")
    )

    try:
        return str(Fraction(cleaned))
    except (ValueError, ZeroDivisionError):
        return None


def extract_gold_answer(gsm8k_answer: str):
    """Extract the official answer written after ####."""
    raw_answer = extract_answer_after_marker(gsm8k_answer)
    return normalize_numeric_answer(raw_answer)


def evaluate_prediction(raw_output: str, gold_answer: str):
    """
    Calculate both strict and relaxed correctness.

    strict:
        The model must use #### correctly.

    relaxed:
        If the format is wrong, inspect the last number as a
        diagnostic estimate.
    """
    strict_raw_prediction = extract_answer_after_marker(raw_output)

    if strict_raw_prediction is not None:
        relaxed_raw_prediction = strict_raw_prediction
    else:
        relaxed_raw_prediction = extract_last_number(raw_output)

    strict_prediction = normalize_numeric_answer(
        strict_raw_prediction
    )

    relaxed_prediction = normalize_numeric_answer(
        relaxed_raw_prediction
    )

    normalized_gold = normalize_numeric_answer(gold_answer)

    format_valid = strict_raw_prediction is not None

    strict_correct = (
        strict_prediction is not None
        and normalized_gold is not None
        and strict_prediction == normalized_gold
    )

    relaxed_correct = (
        relaxed_prediction is not None
        and normalized_gold is not None
        and relaxed_prediction == normalized_gold
    )

    return {
        "raw_prediction": strict_raw_prediction,
        "normalized_prediction": strict_prediction,
        "relaxed_raw_prediction": relaxed_raw_prediction,
        "relaxed_normalized_prediction": relaxed_prediction,
        "normalized_gold": normalized_gold,
        "format_valid": format_valid,
        "correct": strict_correct,
        "relaxed_correct": relaxed_correct,
    }