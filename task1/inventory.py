from pathlib import Path
import json
from typing import TypedDict
import fitz


class PageRecord(TypedDict):
    file: str
    page: int
    width: float
    height: float
    has_text_layer: bool


def inspect_pdf(pdf_path: Path) -> list[PageRecord]:
    records: list[PageRecord] = []
    try:
        doc = fitz.open(pdf_path)
    except Exception as exc:
        print(f"[WARN] Skipping corrupt/unreadable PDF '{pdf_path.name}': {exc}")
        return records

    try:
        for page_index in range(len(doc)):
            try:
                page = doc[page_index]
                rect = page.rect
                text = page.get_text("text").strip()
                records.append(
                    {
                        "file": pdf_path.name,
                        "page": page_index + 1,
                        "width": float(rect.width),
                        "height": float(rect.height),
                        "has_text_layer": bool(text),
                    }
                )
            except Exception as page_exc:
                print(
                    f"[WARN] Failed reading page {page_index + 1} in '{pdf_path.name}': {page_exc}"
                )
    finally:
        doc.close()

    return records


def build_inventory(input_dir: Path, output_jsonl: Path) -> int:
    pdf_files = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    total_pages = 0
    with output_jsonl.open("w", encoding="utf-8") as f:
        for pdf_path in pdf_files:
            for row in inspect_pdf(pdf_path):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                total_pages += 1

    return total_pages


if __name__ == "__main__":
    total = build_inventory(Path(r"E:\TenderGenie\task1\sample_pdfs"), Path("inventory.jsonl"))
    print(f"Wrote {total} page records to inventory.jsonl")