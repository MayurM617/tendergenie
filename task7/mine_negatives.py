import json
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer


TOP_K = 20
BATCH_SIZE = 32
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    chunks = load_jsonl(base_dir / "data" / "chunks.jsonl")
    questions = load_jsonl(base_dir / "data" / "questions.jsonl")

    chunks_by_tender = {}
    for chunk in chunks:
        chunks_by_tender.setdefault(chunk["tender_id"], []).append(chunk)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)
    tender_embeddings = {}

    print(f"Using device: {device}")
    for tender_id, tender_chunks in chunks_by_tender.items():
        tender_embeddings[tender_id] = model.encode(
            [chunk["text"] for chunk in tender_chunks],
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

    results = []
    for index, question in enumerate(questions, start=1):
        tender_id = question["tender_id"]
        tender_chunks = chunks_by_tender[tender_id]
        embeddings = tender_embeddings[tender_id]
        question_embedding = model.encode(
            question["question"],
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        scores = torch.matmul(embeddings, question_embedding)
        ranked_indices = torch.argsort(scores, descending=True)

        negatives = []
        for idx in ranked_indices.tolist():
            chunk = tender_chunks[idx]
            if chunk["chunk_id"] == question["positive_chunk_id"]:
                continue
            negatives.append({"chunk_id": chunk["chunk_id"], "score": round(float(scores[idx].item()), 6)})
            if len(negatives) == TOP_K:
                break

        results.append({
            "question_id": question["question_id"],
            "tender_id": tender_id,
            "question": question["question"],
            "positive_chunk_id": question["positive_chunk_id"],
            "negative_chunks": negatives,
        })
        print(f"[{index:02d}/{len(questions):02d}] {question['question_id']}: {len(negatives)} negatives")

    output_path = base_dir / "data" / "hard_negatives.jsonl"
    with output_path.open("w", encoding="utf-8") as output:
        for result in results:
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
