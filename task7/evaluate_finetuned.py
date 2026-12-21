import json
import math
from pathlib import Path

from sentence_transformers import CrossEncoder


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def recall_at_k(ranks: list[int], k: int) -> float:
    return sum(rank <= k for rank in ranks) / len(ranks) if ranks else 0.0


def mrr_at_k(ranks: list[int], k: int) -> float:
    return sum(1.0 / rank for rank in ranks if rank <= k) / len(ranks) if ranks else 0.0


def ndcg_at_k(ranks: list[int], k: int) -> float:
    values = [1.0 / math.log2(rank + 1) if rank <= k else 0.0 for rank in ranks]
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    chunks = load_jsonl(base_dir / "data" / "chunks.jsonl")
    questions = load_jsonl(base_dir / "data" / "questions.jsonl")
    split = json.loads((base_dir / "data" / "split.json").read_text(encoding="utf-8"))
    test_tenders = set(split["test_tenders"])
    test_questions = [question for question in questions if question["tender_id"] in test_tenders]

    chunks_by_tender = {}
    for chunk in chunks:
        chunks_by_tender.setdefault(chunk["tender_id"], []).append(chunk)

    model_dir = base_dir / "models" / "finetuned_cross_encoder"
    model = CrossEncoder(str(model_dir), max_length=512)
    ranks = []
    question_results = []

    for question in test_questions:
        candidates = chunks_by_tender.get(question["tender_id"], [])
        pairs = [[question["question"], chunk["text"]] for chunk in candidates]
        scores = model.predict(pairs, batch_size=32, show_progress_bar=False)
        ranked = sorted(zip(candidates, scores), key=lambda item: float(item[1]), reverse=True)
        positive_rank = next(
            (rank for rank, (chunk, _) in enumerate(ranked, start=1)
             if chunk["chunk_id"] == question["positive_chunk_id"]),
            None,
        )
        if positive_rank is None:
            raise ValueError(f"Positive chunk not found for {question['question_id']}")
        ranks.append(positive_rank)
        question_results.append({
            "question_id": question["question_id"],
            "tender_id": question["tender_id"],
            "question": question["question"],
            "positive_chunk_id": question["positive_chunk_id"],
            "rank": positive_rank,
        })
        print(f"{question['question_id']}: positive rank = {positive_rank}")

    results = {
        "model": "models/finetuned_cross_encoder",
        "test_tenders": list(test_tenders),
        "metrics": {
            "Recall@5": recall_at_k(ranks, 5),
            "MRR@10": mrr_at_k(ranks, 10),
            "NDCG@10": ndcg_at_k(ranks, 10),
        },
        "questions": question_results,
    }

    output_path = base_dir / "outputs" / "finetuned_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results["metrics"], indent=2))
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
