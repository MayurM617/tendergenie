from __future__ import annotations

import json
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from config_8b import MODEL_ID, MODELS_DIR, TASK8B_DIR

TRAIN_PATH = TASK8B_DIR / "artifacts" / "train_8b_optA.jsonl"
ADAPTER_OUT = MODELS_DIR / "lora_8b_optA"
SYSTEM_MSG = (
    "Extract JSON strictly from the NIT text with keys: "
    "tender_number, bid_end_date, emd_amount, organisation. "
    "Use null when absent or not specified. Output ONLY a single JSON object starting with { and ending with }."
)


def format_row(row: dict, tokenizer) -> dict:
    target_str = json.dumps(row["target"], ensure_ascii=False)
    prompt_msgs = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": row["nit_text"]},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": target_str}]

    prompt_txt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_txt = tokenizer.apply_chat_template(full_msgs, tokenize=False)

    prompt_ids = tokenizer(prompt_txt, truncation=True, max_length=512)["input_ids"]
    enc = tokenizer(full_txt, truncation=True, max_length=512, padding="max_length")

    labels = enc["input_ids"].copy()
    for i in range(min(len(prompt_ids), len(labels))):
        labels[i] = -100
    for i, tok_id in enumerate(enc["input_ids"]):
        if tok_id == tokenizer.pad_token_id:
            labels[i] = -100
    enc["labels"] = labels
    return enc


def main() -> None:
    rows = [json.loads(l) for l in TRAIN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, device_map="auto")

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    ds = Dataset.from_list([format_row(r, tokenizer) for r in rows])
    args = TrainingArguments(
        output_dir=str(ADAPTER_OUT / "runs"),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=5,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=4,
        logging_steps=5,
        save_strategy="no",
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        report_to="none"
    )
    Trainer(model=model, args=args, train_dataset=ds).train()

    ADAPTER_OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_OUT))
    tokenizer.save_pretrained(str(ADAPTER_OUT))
    print(f"Saved adapter -> {ADAPTER_OUT}")


if __name__ == "__main__":
    main()
