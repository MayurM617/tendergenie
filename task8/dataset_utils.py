from datasets import load_dataset
from transformers import AutoTokenizer


def load_jsonl_dataset(
    train_path: str,
    val_path: str,
    model_name: str,
    max_length: int = 512,
):
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset(
        "json",
        data_files={
            "train": train_path,
            "validation": val_path,
        },
    )

    def format_example(example):
        messages = [
            {
                "role": "user",
                "content": (
                    f"{example['instruction']}\n\n"
                    f"{example['input']}"
                ),
            },
            {
                "role": "assistant",
                "content": example["output"],
            },
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        tokenized = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

        tokenized["labels"] = tokenized["input_ids"].copy()

        return tokenized

    tokenized_dataset = dataset.map(
        format_example,
        remove_columns=dataset["train"].column_names,
    )

    return tokenized_dataset, tokenizer