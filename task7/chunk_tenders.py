import json
import re
from pathlib import Path

import pymupdf


CHUNK_SIZE = 400
OVERLAP = 100


def clean_text(text: str) -> str:
    text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[dict]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if chunk:
            chunks.append({"text": chunk, "start_word": start, "end_word": end})
        if end == len(words):
            break
        start = end - overlap
    return chunks


def extract_tender(pdf_path: Path, tender_id: str) -> list[dict]:
    records = []
    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = clean_text(page.get_text("text"))
            if not text:
                continue
            for chunk_number, chunk in enumerate(chunk_text(text), start=1):
                records.append({
                    "chunk_id": f"{tender_id}_p{page_number}_c{chunk_number}",
                    "tender_id": tender_id,
                    "page": page_number,
                    "text": chunk["text"],
                    "start_word": chunk["start_word"],
                    "end_word": chunk["end_word"],
                })
    return records


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    input_dir = base_dir / "data" / "tenders_pdf"
    chunks_path = base_dir / "data" / "chunks.jsonl"
    legacy_qna_path = base_dir / "data" / "qna_30.jsonl"
    questions_path = base_dir / "data" / "questions.jsonl"

    pdf_paths = sorted(input_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {input_dir}")

    tender_ids = [pdf.stem for pdf in pdf_paths]
    with chunks_path.open("w", encoding="utf-8") as output:
        for pdf_path in pdf_paths:
            tender_id = pdf_path.stem
            print(f"Processing {tender_id}...")
            for record in extract_tender(pdf_path, tender_id):
                output.write(json.dumps(record, ensure_ascii=False) + "\n")

    chunks = load_jsonl(chunks_path)
    chunks_by_question_key = {
        (chunk["tender_id"], chunk["page"]): chunk["chunk_id"]
        for chunk in chunks
    }
    fallback_by_tender = {}
    for chunk in chunks:
        fallback_by_tender.setdefault(chunk["tender_id"], chunk["chunk_id"])

    legacy_questions = load_jsonl(legacy_qna_path)
    questions = []
    for row in legacy_questions:
        key = (str(row["tender_id"]), int(row.get("page") or 1))
        positive_chunk_id = chunks_by_question_key.get(
            key,
            fallback_by_tender.get(str(row["tender_id"])),
        )
        if positive_chunk_id is None:
            continue
        questions.append({
            "question_id": str(row["qid"]).replace("_", "-"),
            "tender_id": str(row["tender_id"]),
            "question": str(row["question"]),
            "positive_chunk_id": positive_chunk_id,
        })

    if not questions:
        raise ValueError("No questions could be mapped to PDF chunks")

    with questions_path.open("w", encoding="utf-8") as output:
        for question in questions:
            output.write(json.dumps(question, ensure_ascii=False) + "\n")

    rich_tender_ids = [
        tender_id
        for tender_id in tender_ids
        if tender_id.startswith("GeM-Bidding-")
    ]
    if len(rich_tender_ids) >= 10:
        test_tenders = rich_tender_ids[-3:]
    elif len(rich_tender_ids) >= 3:
        test_tenders = rich_tender_ids[-3:]
    else:
        test_count = min(3, len(tender_ids))
        test_tenders = tender_ids[-test_count:] if test_count else []
    test_set = set(test_tenders)
    train_tenders = [tender_id for tender_id in tender_ids if tender_id not in test_set]

    split_path = base_dir / "data" / "split.json"
    split_path.write_text(
        json.dumps({"train_tenders": train_tenders, "test_tenders": test_tenders}, indent=2),
        encoding="utf-8",
    )

    print(f"Chunks: {len(chunks)}")
    print(f"Questions: {len(questions)}")
    print(f"Train tenders: {len(train_tenders)} | Test tenders: {len(test_tenders)}")


if __name__ == "__main__":
    main()
