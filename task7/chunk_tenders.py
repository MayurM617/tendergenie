from pathlib import Path
import json
import pymupdf
import re

CHUNK_SIZE = 300
OVERLAP = 50

def clean_text(text: str) -> str:
    text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()

def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50):
    words = text.split()

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append({
                "text": chunk,
                "start_word": start,
                "end_word" : end
            })

        if end == len(words):
            break

        start = end - overlap
    return chunks

def extract_tender(pdf_path: Path, tender_id: str):
    records = []
    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            text = clean_text(text)

            if not text:
                continue

            chunks = chunk_text( 
                text,
                chunk_size=CHUNK_SIZE,
                overlap=OVERLAP                
            )

            for chunk_number, chunk in enumerate(chunks, start=1):
                records.append({
                    "chunk_id": f"{tender_id}_p{page_number}_c{chunk_number}",
                    "tender_id": tender_id,
                    "page": page_number,
                    "text": chunk["text"],
                    "start_word": chunk["start_word"],
                    "end_word": chunk["end_word"]
                })
    return records

def main():

    input_dir = Path("data/tenders")
    output_path = Path("data/chunks.jsonl")

    with output_path.open('w', encoding="utf-8") as output:
        for pdf_path in sorted(input_dir.glob("*.pdf")):
            tender_id = pdf_path.stem
            print(f"Processing {tender_id}..")

            chunks = extract_tender(pdf_path, tender_id)

            for chunk in chunks:
                output.write(
                    json.dumps(
                        chunk,
                        ensure_ascii=False
                    ) + "\n"
                )

if __name__ == "__main__":
    main()