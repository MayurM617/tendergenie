from __future__ import annotations

import json
import re
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_8b import ADAPTER_DIR, EVAL_JSON, FIELDS, MODEL_ID, SPLIT_JSONL, SYSTEM_PROMPT


def norm_val(v: Any) -> str | None:
    if v is None:
        return None
    s = re.sub(r"\s+", " ", str(v)).strip().lower()
    return None if s in {"", "null", "none", "n/a", "na"} else s


def parse_json_obj(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.M).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    try:
        obj = json.loads(m.group(0) if m else cleaned)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def run_eval(model: Any, tokenizer: Any, rows: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    model.eval()
    hits = {f: 0 for f in FIELDS}
    all_four_hits = 0
    details: list[dict[str, Any]] = []

    for r in rows:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"NIT text:\n{r['nit_text']}"},
        ]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        raw = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        parsed = parse_json_obj(raw)
        pred = {f: parsed.get(f) for f in FIELDS}

        row_matches = {f: norm_val(pred.get(f)) == norm_val(r["target"].get(f)) for f in FIELDS}
        for f, ok in row_matches.items():
            if ok:
                hits[f] += 1
        if all(row_matches.values()):
            all_four_hits += 1

        details.append(
            {
                "id": r["id"],
                "tender_id": r["tender_id"],
                "target": r["target"],
                "pred": pred,
                "matches": row_matches,
                "raw": raw,
            }
        )

    n = max(1, len(rows))
    metrics = {f: round(hits[f] / n, 4) for f in FIELDS}
    metrics["all_4_fields_exact_match"] = round(all_four_hits / n, 4)
    return {"metrics": metrics, "rows": details}


def main() -> None:
    rows = [
        json.loads(line)
        for line in SPLIT_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_rows = [r for r in rows if r["split"] == "test"]
    if not test_rows:
        raise ValueError("No test rows in nit_8b_split.jsonl.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    base_res = run_eval(base_model, tokenizer, test_rows, device)

    ft_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR)).to(device)
    ft_res = run_eval(ft_model, tokenizer, test_rows, device)

    keys = (*FIELDS, "all_4_fields_exact_match")
    rows_tbl = [
        [
            k,
            f"{base_res['metrics'][k]:.4f}",
            f"{ft_res['metrics'][k]:.4f}",
            f"{ft_res['metrics'][k] - base_res['metrics'][k]:+.4f}",
        ]
        for k in keys
    ]
    headers = ["Field / Metric", "Base", "Post-LoRA", "Delta"]
    widths = [max(len(h), *(len(r[i]) for r in rows_tbl)) for i, h in enumerate(headers)]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = (
        lambda r: "| "
        + " | ".join(
            v.ljust(w) if i == 0 else v.rjust(w) for i, (v, w) in enumerate(zip(r, widths))
        )
        + " |"
    )
    print("\n" + "\n".join([sep, fmt(headers), sep, *(fmt(r) for r in rows_tbl), sep]))

    EVAL_JSON.write_text(
        json.dumps({"base": base_res, "post_lora": ft_res}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()