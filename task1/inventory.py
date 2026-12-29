from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal, TypedDict
import pymupdf


class PageRecord(TypedDict):
    status: Literal["ok"]
    file: str
    page: int
    width: float
    height: float
    has_text_layer: bool


class SkippedRecord(TypedDict):
    status: Literal["skipped"]
    file: str
    page: int | None
    reason: str
    error: str


InventoryRow = PageRecord | SkippedRecord


def inspect_pdf(pdf_path: Path) -> list[InventoryRow]:
    rows: list[InventoryRow] = []
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        msg = f"Skipping corrupt/unreadable PDF '{pdf_path.name}': {exc}"
        print(f"[WARN] {msg}")
        rows.append(
            {
                "status": "skipped",
                "file": pdf_path.name,
                "page": None,
                "reason": "corrupt_or_unreadable_pdf",
                "error": str(exc),
            }
        )
        return rows

    try:
        for page_index in range(len(doc)):
            try:
                page = doc[page_index]
                rect = page.rect
                text = page.get_text("text").strip()
                rows.append(
                    {
                        "status": "ok",
                        "file": pdf_path.name,
                        "page": page_index + 1,
                        "width": float(rect.width),
                        "height": float(rect.height),
                        "has_text_layer": bool(text),
                    }
                )
            except Exception as page_exc:
                page_num = page_index + 1
                print(
                    f"[WARN] Failed reading page {page_num} in '{pdf_path.name}': {page_exc}"
                )
                rows.append(
                    {
                        "status": "skipped",
                        "file": pdf_path.name,
                        "page": page_num,
                        "reason": "corrupt_or_unreadable_page",
                        "error": str(page_exc),
                    }
                )
    finally:
        doc.close()

    return rows


def build_inventory(input_dir: Path, output_jsonl: Path) -> tuple[int, int]:
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    pdf_files = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    ok_pages = 0
    skipped_count = 0

    with output_jsonl.open("w", encoding="utf-8") as f:
        for pdf_path in pdf_files:
            for row in inspect_pdf(pdf_path):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if row["status"] == "ok":
                    ok_pages += 1
                else:
                    skipped_count += 1

    return ok_pages, skipped_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build JSONL PDF page inventory.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Folder containing public tender PDFs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("inventory.jsonl"),
        help="Output JSONL path (default: inventory.jsonl).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ok_pages, skipped_count = build_inventory(args.input_dir, args.output)
    print(
        f"Wrote {ok_pages} page records and {skipped_count} skipped records to {args.output}"
    )