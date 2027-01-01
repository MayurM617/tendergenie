from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image # pyright: ignore[reportMissingImports]
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

MARKDOWN_PROMPT = (
    "Transcribe all visible text from this tender document page into clean GitHub-flavored Markdown. "
    "Preserve headings, tables, amounts, dates, and clause numbers. "
    "Do not summarize, rewrite, emit JSON, or invent missing text."
)

FALLBACK_QUESTIONS = (
    "What are the tender submission deadline, EMD/deposit details, organisation, "
    "and key bidder requirements shown on this page? Answer only from visible text; if absent, say 'Not found'.",
    "What item quantities, delivery timelines, or technical/eligibility clauses are specified on this page?",
    "What fee, payment, or bid-validity terms are visible on this page?",
)


def load_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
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
        tender = str(row.get("tender") or row.get("tender_id") or "").strip()
        page_raw = row.get("page")
        if not tender or page_raw is None:
            continue
        try:
            page_num = int(page_raw)
        except (TypeError, ValueError):
            continue
        lookup[(tender, page_num)] = list(row.get("labels") or [])
    return lookup


def build_qna_lookups(
    rows: list[dict[str, Any]],
) -> tuple[dict[tuple[str, int], str], dict[str, str]]:
    exact: dict[tuple[str, int], str] = {}
    by_tender: dict[str, str] = {}
    for row in rows:
        tender = str(row.get("tender") or row.get("tender_id") or "").strip()
        question = str(row.get("question") or "").strip()
        if not tender or not question:
            continue
        by_tender.setdefault(tender, question)
        page_raw = row.get("page")
        if page_raw is not None:
            try:
                exact[(tender, int(page_raw))] = question
            except (TypeError, ValueError):
                pass
    return exact, by_tender


def normalize_backslash_entries(pages_dir: Path) -> None:
    if not pages_dir.exists():
        return
    for p in list(pages_dir.iterdir()):
        if p.is_file() and "\\" in p.name:
            parts = [part for part in p.name.split("\\") if part]
            dest = pages_dir.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dest))


def resolve_pages_dir(base_dir: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    candidates = [
        base_dir / "task6_subset",
        base_dir / "pages_200dpi",
        base_dir.parent / "task5" / "pages_200dpi",
        Path("/content/task5/pages_200dpi"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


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
    if selected:
        return selected
    return sorted(pages_dir.rglob("*.png"))[:total]


def collect_pages(
    pages_dir: Path,
    labels_path: Path | None,
    qna_path: Path | None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    normalize_backslash_entries(pages_dir)
    if not pages_dir.exists():
        return []

    label_lookup = build_label_lookup(load_jsonl(labels_path))
    exact_qna, tender_qna = build_qna_lookups(load_jsonl(qna_path))

    pngs = select_balanced_pages(pages_dir, total=limit)
    items: list[dict[str, Any]] = []
    for idx, p in enumerate(pngs):
        tender_id = p.parent.name
        page_num = parse_page_number(p)
        question = (
            exact_qna.get((tender_id, page_num))
            or tender_qna.get(tender_id)
            or FALLBACK_QUESTIONS[idx % len(FALLBACK_QUESTIONS)]
        )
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
    max_new_tokens: int,
    repetition_penalty: float,
) -> tuple[str, float, float]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text_prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text_prompt, images=[image], return_tensors="pt").to(device)

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
    }
    if repetition_penalty > 1.0:
        gen_kwargs["repetition_penalty"] = repetition_penalty

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)

    input_len = inputs["input_ids"].shape[1]
    response = processor.batch_decode(output_ids[:, input_len:], skip_special_tokens=True)[0].strip()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    else:
        peak_gb = 0.0

    return response, time.perf_counter() - t0, peak_gb


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Evaluate SmolVLM-500M-Instruct on Task 6 tender pages.")
    parser.add_argument("--pages-dir", type=Path, default=None)
    parser.add_argument("--labels-jsonl", type=Path, default=base_dir.parent / "task5" / "pages_output" / "labels.jsonl")
    parser.add_argument("--qna-jsonl", type=Path, default=base_dir.parent / "task5" / "pages_output" / "qna.jsonl")
    parser.add_argument("--out-jsonl", type=Path, default=base_dir / "task6_results_gpu.jsonl")
    parser.add_argument("--out-json", type=Path, default=base_dir / "task6_results.json")
    parser.add_argument("--out-csv", type=Path, default=base_dir / "task6_performance_report.csv")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--md-tokens", type=int, default=768)
    parser.add_argument("--qa-tokens", type=int, default=256)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    pages_dir = resolve_pages_dir(base_dir, args.pages_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16 if device.type == "cuda"
        else torch.float32
    )

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    model.eval()

    items = collect_pages(pages_dir, args.labels_jsonl, args.qna_jsonl, limit=args.limit)
    if not items:
        raise FileNotFoundError(f"No PNG pages found under {pages_dir}")

    md_times: list[float] = []
    qa_times: list[float] = []
    max_peak_gb = 0.0
    records: list[dict[str, Any]] = []

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(items, start=1):
            with Image.open(item["image_path"]) as im:
                image = im.convert("RGB")

            md_text, md_sec, md_peak = run_vlm_pass(
                model, processor, image, MARKDOWN_PROMPT, device, args.md_tokens, args.repetition_penalty
            )
            qa_text, qa_sec, qa_peak = run_vlm_pass(
                model, processor, image, item["question"], device, args.qa_tokens, args.repetition_penalty
            )

            md_times.append(md_sec)
            qa_times.append(qa_sec)
            peak_gb = max(md_peak, qa_peak)
            max_peak_gb = max(max_peak_gb, peak_gb)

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
                "markdown_peak_gb": round(md_peak, 3),
                "qa_peak_gb": round(qa_peak, 3),
                "peak_vram_gb": round(peak_gb, 3),
                "markdown_output": md_text,
                "qa_output": qa_text,
            }
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"[{idx:02d}/{len(items):02d}] {item['tender_id']}/{item['page_file']} "
                f"| md={md_sec:.2f}s qa={qa_sec:.2f}s peak={peak_gb:.2f}GB"
            )

    args.out_json.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    with args.out_csv.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(
            cf,
            fieldnames=[
                "Image",
                "Markdown Time (seconds)",
                "QA Time (seconds)",
                "Markdown Peak Memory (GB)",
                "QA Peak Memory (GB)",
                "QA Answer",
            ],
        )
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "Image": f"{r['tender_id']}/{r['page_file']}",
                    "Markdown Time (seconds)": r["markdown_sec"],
                    "QA Time (seconds)": r["qa_sec"],
                    "Markdown Peak Memory (GB)": r["markdown_peak_gb"],
                    "QA Peak Memory (GB)": r["qa_peak_gb"],
                    "QA Answer": r["qa_output"],
                }
            )

    print(
        f"\nSummary ({MODEL_ID}): avg_md={sum(md_times)/len(md_times):.2f}s/page, "
        f"avg_qa={sum(qa_times)/len(qa_times):.2f}s/page, max_peak_vram={max_peak_gb:.2f} GB"
    )


if __name__ == "__main__":
    main()