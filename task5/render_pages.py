from pathlib import Path
import json
import re
import pymupdf  # PyMuPDF

RAW_DIR = Path("tenders_raw")
OUT_DIR = Path("pages_200dpi")
ANN_DIR = Path("annotations")

ALLOWED_LABELS = [
    "boq",
    "clauses",
    "stamps_signatures",
    "poor_scan",
    "form",
    "rotated",
    "other_script",
    "clean_text",
]


def slugify_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    return cleaned or "tender"


def render_tenders(dpi: int = 200) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ANN_DIR.mkdir(parents=True, exist_ok=True)
    cwd_resolved = Path.cwd().resolve()

    pdfs = sorted(
        p for p in RAW_DIR.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"
    )
    if not pdfs:
        print(f"[WARN] No PDF files found in '{RAW_DIR}'.")
        return

    for pdf_path in pdfs:
        source_name = pdf_path.name
        tender_id = slugify_name(pdf_path.stem)
        source_group = "cppp" if "cpp" in pdf_path.stem.lower() else "gem"
        tender_img_dir = OUT_DIR / tender_id
        tender_img_dir.mkdir(parents=True, exist_ok=True)

        page_entries = []
        try:
            doc = pymupdf.open(pdf_path)
        except Exception as exc:
            print(f"[WARN] Could not open '{source_name}': {exc}")
            continue

        try:
            for idx, page in enumerate(doc, start=1):
                img_path = tender_img_dir / f"page_{idx:03d}.png"
                pix = page.get_pixmap(dpi=dpi)
                pix.save(img_path)
                rel_img = img_path.resolve().relative_to(cwd_resolved).as_posix()
                page_entries.append(
                    {
                        "page": idx,
                        "image": rel_img,
                        "has_text_layer": bool(page.get_text("text").strip()),
                        "labels": [],  # Choose from ALLOWED_LABELS
                    }
                )
        finally:
            doc.close()

        annotation_payload = {
            "tender_id": tender_id,
            "source_file": source_name,
            "source_portal": source_group,
            "num_pages": len(page_entries),
            "allowed_labels": ALLOWED_LABELS,
            "pages": page_entries,
            "bidder_qas": [],  # Add 10 Q&As per tender: {"question": "", "answer": "", "page": 1, "passage": ""}
        }

        ann_file = ANN_DIR / f"{tender_id}.json"
        ann_file.write_text(
            json.dumps(annotation_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Rendered {len(page_entries)} pages for '{source_name}' -> {ann_file}")


if __name__ == "__main__":
    render_tenders(dpi=200)