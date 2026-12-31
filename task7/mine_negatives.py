from pathlib import Path
import json

import torch
from sentence_transformers import SentenceTransformer


CHUNKS_FILE = Path("data/chunks.jsonl")
QUESTIONS_FILE = Path("data/questions.jsonl")
OUTPUT_FILE =  Path("data/hard_negatives.jsonl")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 20
BATCH_SIZE = 32

def load_jsonl(path: Path) -> list[dict]:
    records = []

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}"
                ) from e

    return records


def save_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

def main():
    print("Loading chunks...")
    chunks = load_jsonl(CHUNKS_FILE)

    print(f"Loaded {len(chunks)} chunks.")

    print("Loading questions...")
    questions = load_jsonl(QUESTIONS_FILE)

    print(f"Loaded {len(questions)} questions.")

    chunk_by_id = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    for question in questions:
        positive_id = question["positive_chunk_id"]

        if positive_id not in chunk_by_id:
            raise ValueError(
                f"Positive chunk not found for "
                f"{question['question_id']}: {positive_id}"
            )

    chunks_by_tender = {}

    for chunk in chunks:
        tender_id = chunk["tender_id"]

        chunks_by_tender.setdefault(tender_id, []).append(chunk)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Using device: {device}")
    print(f"Loading model: {MODEL_NAME}")

    model = SentenceTransformer(
        MODEL_NAME,
        device=device
    )

    tender_embeddings = {}
    print("\nEncoding tender chunks...")

    for tender_id, tender_chunks in chunks_by_tender.items():

        texts = [
            chunk["text"]
            for chunk in tender_chunks
        ]

        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        tender_embeddings[tender_id] = embeddings

        print(
            f"  {tender_id}: "
            f"{len(tender_chunks)} chunks encoded"
        )

    results = []

    print("\nMining hard negatives...")

    for index, question in enumerate(questions, start=1):

        question_id = question["question_id"]
        tender_id = question["tender_id"]
        question_text = question["question"]
        positive_id = question["positive_chunk_id"]

        tender_chunks = chunks_by_tender[tender_id]
        embeddings = tender_embeddings[tender_id]

        question_embedding = model.encode(
            question_text,
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        scores = torch.matmul(
            embeddings,
            question_embedding
        )

        ranked_indices = torch.argsort(
            scores,
            descending=True
        )

        negative_chunks = []

        for idx in ranked_indices.tolist():

            chunk = tender_chunks[idx]

            if chunk["chunk_id"] == positive_id:
                continue

            negative_chunks.append({
                "chunk_id": chunk["chunk_id"],
                "score": round(
                    float(scores[idx].item()),
                    6
                )
            })

            if len(negative_chunks) == TOP_K:
                break

        if len(negative_chunks) < TOP_K:
            print(
                f"WARNING: {question_id} has only "
                f"{len(negative_chunks)} possible negatives."
            )

        result = {
            "question_id": question_id,
            "tender_id": tender_id,
            "question": question_text,
            "positive_chunk_id": positive_id,
            "negative_chunks": negative_chunks
        }

        results.append(result)

        print(
            f"[{index:02d}/{len(questions)}] "
            f"{question_id}: "
            f"{len(negative_chunks)} negatives"
        )
    save_jsonl(results, OUTPUT_FILE)

    print("\nDone.")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Questions processed: {len(results)}")
    print(f"Expected negatives: {len(results) * TOP_K}")


if __name__ == "__main__":
    main()