import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from model_configuration import MODEL_NAME, SEED, set_seed

TEST_FILE = Path("data/extraction_test.jsonl")

LORA_MODEL_DIR = Path("models/lora_8a")

RESULT_FILE = Path("results/extraction_evaluation.json")

FIELDS = [
    "tender_number",
    "bid_end_date",
    "emd_amount",
    "organisation",
]

MAX_NEW_TOKENS = 128

SYSTEM_PROMPT = """You are a tender information extraction system.

Extract the following fields from the tender notice:
- tender_number
- bid_end_date
- emd_amount
- organisation

Return ONLY valid JSON with exactly these four fields.
Do not add explanations or markdown.
"""


def build_prompt(text: str) -> str:
    return f"""<|im_start|>system
{SYSTEM_PROMPT}<|im_end|>
<|im_start|>user
Extract the tender fields from the following text:

{text}
<|im_end|>
<|im_start|>assistant
"""

def extract_json(text: str):
    """
    Extract the first JSON object from model output.
    Handles outputs wrapped in ```json ... ``` as well.
    """
    text = text.strip()

    text = re.sub(r"```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"```\s*", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)

    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    return None


def normalize_value(value):
    """
    Minimal normalization before exact comparison.

    We only remove surrounding whitespace and convert
    non-string values to strings.
    """
    if value is None:
        return ""

    return str(value).strip()

def load_base_model():
    print(f"Loading base model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float16,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float32,
        )

    model.eval()

    return model, tokenizer


def load_lora_model():
    print(f"Loading LoRA model: {LORA_MODEL_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(LORA_MODEL_DIR)

    if torch.cuda.is_available():
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float16,
            device_map="auto",
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float32,
        )

    model = PeftModel.from_pretrained(
        base_model,
        LORA_MODEL_DIR,
    )

    model.eval()

    return model, tokenizer

def get_input_device(model):
    """
    Get the device used by the model.
    """
    return next(model.parameters()).device


@torch.no_grad()
def generate_extraction(model, tokenizer, text):
    prompt = build_prompt(text)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    )

    device = get_input_device(model)

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=tokenizer.eos_token_id,
    )

    # Only decode newly generated tokens
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    generated_text = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return generated_text.strip()

def evaluate_model(model_name, model, tokenizer, examples):
    field_correct = {
        field: 0
        for field in FIELDS
    }

    total = len(examples)

    schema_valid = 0
    all_fields_correct = 0

    predictions = []

    for index, example in enumerate(examples, start=1):
        text = example["input"]
        expected = example["output"]

        raw_output = generate_extraction(
            model,
            tokenizer,
            text,
        )

        predicted = extract_json(raw_output)

        if isinstance(predicted, dict):
            schema_valid += 1
        else:
            predicted = {}

        field_results = {}

        all_correct = True

        for field in FIELDS:
            expected_value = normalize_value(
                expected.get(field)
            )

            predicted_value = normalize_value(
                predicted.get(field)
            )

            correct = (
                expected_value == predicted_value
            )

            field_results[field] = correct

            if correct:
                field_correct[field] += 1
            else:
                all_correct = False

        if all_correct:
            all_fields_correct += 1

        predictions.append(
            {
                "id": example.get("id", index),
                "model": model_name,
                "expected": expected,
                "prediction": predicted,
                "raw_output": raw_output,
                "field_correct": field_results,
            }
        )

        print(
            f"[{index}/{total}] "
            f"{model_name}: "
            f"{'PASS' if all_correct else 'FAIL'}"
        )

    field_exact_match = {
        field: field_correct[field] / total
        for field in FIELDS
    }

    overall_exact_match = all_fields_correct / total
    schema_valid_rate = schema_valid / total

    return {
        "model": model_name,
        "num_examples": total,
        "field_exact_match": field_exact_match,
        "overall_exact_match": overall_exact_match,
        "schema_valid_rate": schema_valid_rate,
        "predictions": predictions,
    }

def load_test_data(path: Path):
    examples = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                example = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            if "input" not in example:
                raise ValueError(
                    f"Missing 'input' on line {line_number}"
                )

            if "output" not in example:
                raise ValueError(
                    f"Missing 'output' on line {line_number}"
                )

            for field in FIELDS:
                if field not in example["output"]:
                    raise ValueError(
                        f"Missing '{field}' in output "
                        f"on line {line_number}"
                    )

            examples.append(example)

    return examples

def main():
    set_seed(SEED)

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_FILE}"
        )

    if not LORA_MODEL_DIR.exists():
        raise FileNotFoundError(
            f"LoRA model not found: {LORA_MODEL_DIR}"
        )

    RESULT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    examples = load_test_data(TEST_FILE)

    print(f"Loaded {len(examples)} test examples")

    base_model, base_tokenizer = load_base_model()

    base_results = evaluate_model(
        model_name="base",
        model=base_model,
        tokenizer=base_tokenizer,
        examples=examples,
    )

    del base_model
    del base_tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lora_model, lora_tokenizer = load_lora_model()

    lora_results = evaluate_model(
        model_name="lora",
        model=lora_model,
        tokenizer=lora_tokenizer,
        examples=examples,
    )
    improvement = {}

    for field in FIELDS:
        improvement[field] = (
            lora_results["field_exact_match"][field]
            - base_results["field_exact_match"][field]
        )

    overall_improvement = (
        lora_results["overall_exact_match"]
        - base_results["overall_exact_match"]
    )

    results = {
        "model": MODEL_NAME,
        "test_file": str(TEST_FILE),
        "num_examples": len(examples),

        "base": {
            "field_exact_match": base_results[
                "field_exact_match"
            ],
            "overall_exact_match": base_results[
                "overall_exact_match"
            ],
            "schema_valid_rate": base_results[
                "schema_valid_rate"
            ],
        },

        "lora": {
            "field_exact_match": lora_results[
                "field_exact_match"
            ],
            "overall_exact_match": lora_results[
                "overall_exact_match"
            ],
            "schema_valid_rate": lora_results[
                "schema_valid_rate"
            ],
        },

        "improvement": {
            "field_exact_match": improvement,
            "overall_exact_match": overall_improvement,
        },

        "predictions": {
            "base": base_results["predictions"],
            "lora": lora_results["predictions"],
        },

        "seed": SEED,
    }

    with RESULT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n==============================")
    print("Extraction Evaluation")
    print("==============================")

    print("\nField Exact Match:")

    print(
        f"{'Field':<20}"
        f"{'Base':>10}"
        f"{'LoRA':>10}"
        f"{'Change':>10}"
    )

    print("-" * 50)

    for field in FIELDS:
        base_score = base_results[
            "field_exact_match"
        ][field]

        lora_score = lora_results[
            "field_exact_match"
        ][field]

        change = lora_score - base_score

        print(
            f"{field:<20}"
            f"{base_score:>10.3f}"
            f"{lora_score:>10.3f}"
            f"{change:>+10.3f}"
        )

    print("\nOverall exact match:")
    print(
        f"Base: {base_results['overall_exact_match']:.3f}"
    )
    print(
        f"LoRA: {lora_results['overall_exact_match']:.3f}"
    )

    print("\nSchema-valid rate:")
    print(
        f"Base: {base_results['schema_valid_rate']:.3f}"
    )
    print(
        f"LoRA: {lora_results['schema_valid_rate']:.3f}"
    )

    print(f"\nResults saved to: {RESULT_FILE}")


if __name__ == "__main__":
    main()