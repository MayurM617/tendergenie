
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

BASE_DIR = Path(".").resolve()
TASK5_DIR = BASE_DIR / "task5"
PAGES_DIR = TASK5_DIR / "pages_200dpi"
LABELS_JSONL = TASK5_DIR / "pages_output" / "labels.jsonl"
QNA_JSONL = TASK5_DIR / "pages_output" / "qna.jsonl"
OUT_PATH = BASE_DIR / "task6_results_gpu.jsonl"

MARKDOWN_PROMPT = (
    "Extract all readable content from this tender page as clean GitHub-flavored Markdown. "
    "Preserve headings, tables, amounts, dates, and clause numbers. Do not invent missing text."
)

DEFAULT_QUESTION = (
    "What are the key bidder requirements, eligibility rules, EMD/deposit details, "
    "or item quantities shown on this page?"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def build_label_lookup(rows: list[dict[str, Any]]) -> dict[tuple[str, int], list[str]]:
    lookup: dict[tuple[str, int], list[str]] = {}
    for row in rows:
        tender = str(row.get("tender") or row.get("tender_id") or "")
        page_raw = row.get("page")
        if not tender or page_raw is None:
            continue
        try:
            page_num = int(page_raw)
        except (TypeError, ValueError):
            continue
        lookup[(tender, page_num)] = list(row.get("labels") or [])
    return lookup


def build_qna_lookup(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_tender: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        tender = str(row.get("tender") or row.get("tender_id") or "")
        if tender and row.get("question"):
            by_tender.setdefault(tender, []).append(row)
    return by_tender


def parse_page_number(png_path: Path) -> int:
    digits = "".join(ch for ch in png_path.stem if ch.isdigit())
    return int(digits) if digits else 0


def select_balanced_pages(pages_dir: Path, total: int = 20) -> list[Path]:
    tender_dirs = sorted(d for d in pages_dir.iterdir() if d.is_dir())
    queues = [sorted(d.glob("*.png")) for d in tender_dirs]
    selected: list[Path] = []
    idx = 0
    while len(selected) < total and any(queues):
        for q in queues:
            if idx < len(q):
                selected.append(q[idx])
                if len(selected) == total:
                    break
        idx += 1
    return selected


def collect_pages(pages_dir: Path, limit: int = 20) -> list[dict[str, Any]]:
    if not pages_dir.exists():
        return []
    label_lookup = build_label_lookup(load_jsonl(LABELS_JSONL))
    qna_by_tender = build_qna_lookup(load_jsonl(QNA_JSONL))
    pngs = select_balanced_pages(pages_dir, total=limit)
    items: list[dict[str, Any]] = []
    for p in pngs:
        tender_id = p.parent.name
        page_num = parse_page_number(p)
        tender_qas = qna_by_tender.get(tender_id, [])
        question = DEFAULT_QUESTION
        for qa in tender_qas:
            if str(qa.get("page")) == str(page_num):
                question = str(qa["question"])
                break
        else:
            if tender_qas:
                question = str(tender_qas[0]["question"])
        items.append(
            {
                "tender_id": tender_id,
                "page": page_num,
                "page_file": p.name,
                "image_path": str(p),
                "labels": label_lookup.get((tender_id, page_num), []),
                "question": question,
            }
        )
    return items


def run_vlm_pass(
    model: Any,
    processor: Any,
    image: Image.Image,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 512,
) -> tuple[str, float, float]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text_prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text_prompt, images=[image], return_tensors="pt").to(device)

    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    input_len = inputs["input_ids"].shape[1]
    response = processor.batch_decode(output_ids[:, input_len:], skip_special_tokens=True)[0].strip()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    else:
        peak_gb = 0.0

    return response, time.perf_counter() - t0, peak_gb


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=dtype)
    model.to(device)
    model.eval()

    items = collect_pages(PAGES_DIR, limit=20)
    if not items:
        raise FileNotFoundError(f"No PNG pages found under {PAGES_DIR}")

    md_times, qa_times = [], []
    max_peak_gb = 0.0

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(items, start=1):
            with Image.open(item["image_path"]) as im:
                image = im.convert("RGB")

            md_text, md_sec, md_peak = run_vlm_pass(model, processor, image, MARKDOWN_PROMPT, device, 768)
            qa_text, qa_sec, qa_peak = run_vlm_pass(model, processor, image, item["question"], device, 256)

            md_times.append(md_sec)
            qa_times.append(qa_sec)
            max_peak_gb = max(max_peak_gb, md_peak, qa_peak)

            record = {
                "index": idx,
                "tender_id": item["tender_id"],
                "page": item["page"],
                "page_file": item["page_file"],
                "labels": item["labels"],
                "question": item["question"],
                "model_id": MODEL_ID,
                "markdown_sec": round(md_sec, 3),
                "qa_sec": round(qa_sec, 3),
                "peak_vram_gb": round(max(md_peak, qa_peak), 3),
                "markdown_output": md_text,
                "qa_output": qa_text,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{idx:02d}/20] {item['tender_id']}/{item['page_file']} | md={md_sec:.2f}s qa={qa_sec:.2f}s peak={max(md_peak, qa_peak):.2f}GB")

    print(f"\nSummary ({MODEL_ID}): avg_md={sum(md_times)/len(md_times):.2f}s/page, avg_qa={sum(qa_times)/len(qa_times):.2f}s/page, max_peak_vram={max_peak_gb:.2f} GB")


if __name__ == "__main__":
    main()