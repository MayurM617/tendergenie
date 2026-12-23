from __future__ import annotations

import json
import re
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_8b import FIELDS, MODEL_ID, MODELS_DIR, RESULTS_DIR, TASK8B_DIR
from train_8b_lora_optA import SYSTEM_MSG

TEST_PATH = TASK8B_DIR / "artifacts" / "test_8b_optA.jsonl"
ADAPTER_OUT = MODELS_DIR / "lora_8b_optA"
REPORT_OUT = RESULTS_DIR / "task8b_optA_exact_match.json"


def parse_json_obj(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def norm(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return None if s.lower() in {"", "null", "none", "n/a", "na", "not specified"} else s


def evaluate(model, tokenizer, rows: list[dict]) -> dict:
    model.eval()
    hits = {f: 0 for f in FIELDS}
    valid_json = 0
    for r in rows:
        msgs = [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": r["nit_text"]},
        ]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = parse_json_obj(gen)
        if pred:
            valid_json += 1
        for f in FIELDS:
            gt = norm(r["target"].get(f))
            pr = norm(pred.get(f)) if f in pred else None
            hits[f] += int(gt == pr)
    n = max(1, len(rows))
    return {
        "n_rows": len(rows),
        "valid_json_rate": round(valid_json / n, 4),
        "per_field_exact_match": {f: round(hits[f] / n, 4) for f in FIELDS},
    }


def main() -> None:
    rows = [json.loads(l) for l in TEST_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, device_map="auto")
    before = evaluate(base, tokenizer, rows)

    ft = PeftModel.from_pretrained(base, str(ADAPTER_OUT))
    after = evaluate(ft, tokenizer, rows)

    report = {
        "before_lora": before,
        "after_lora": after,
        "delta_per_field": {
            f: round(after["per_field_exact_match"][f] - before["per_field_exact_match"][f], 4)
            for f in FIELDS
        },
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n| Metric / Field | Before | After | Delta | Gate | Status |")
    print("| --- | --- | --- | --- | --- | --- |")
    for k, gate in [("valid_json_rate", 0.90)] + [(f, 0.80) for f in FIELDS]:
        bv = before[k] if k == "valid_json_rate" else before["per_field_exact_match"][k]
        av = after[k] if k == "valid_json_rate" else after["per_field_exact_match"][k]
        status = "PASS" if av >= gate else "FAIL"
        print(f"| {k} | {bv:.2%} | {av:.2%} | {av-bv:+.2%} | >={gate:.0%} | {status} |")


if __name__ == "__main__":
    main()
