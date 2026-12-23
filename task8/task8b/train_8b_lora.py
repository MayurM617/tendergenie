from __future__ import annotations

import argparse
import json
import random
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_8b import ADAPTER_DIR, FIELDS, MODEL_ID, SPLIT_JSONL, SYSTEM_PROMPT


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_example(tokenizer: Any, row: dict[str, Any], max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    target = {f: (row.get("target") or {}).get(f) for f in FIELDS}
    target_str = json.dumps(target, ensure_ascii=False)

    prompt_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"NIT text:\n{row['nit_text']}"},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": target_str}]

    prompt_txt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_txt = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

    prompt_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_txt, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]

    input_ids = torch.tensor(full_ids, dtype=torch.long)
    labels = input_ids.clone()
    labels[: min(len(prompt_ids), len(full_ids))] = -100
    return input_ids, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    rows = [
        json.loads(line)
        for line in SPLIT_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_rows = [r for r in rows if r["split"] == "train"]
    if not train_rows:
        raise ValueError("No train rows in nit_8b_split.jsonl.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, peft_cfg)
    model.print_trainable_parameters()

    samples = [make_example(tokenizer, r, args.max_len) for r in train_rows]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(samples)))
        random.shuffle(order)
        optimizer.zero_grad()
        total_loss = 0.0

        for step_idx, sample_idx in enumerate(order, start=1):
            x, y = samples[sample_idx]
            loss = model(input_ids=x.unsqueeze(0).to(device), labels=y.unsqueeze(0).to(device)).loss
            (loss / args.grad_accum).backward()
            total_loss += float(loss.item())

            if step_idx % args.grad_accum == 0 or step_idx == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        print(f"Epoch {epoch}/{args.epochs} | loss={total_loss / len(samples):.4f}")

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    print(f"Saved 8b LoRA adapter -> {ADAPTER_DIR}")


if __name__ == "__main__":
    main()