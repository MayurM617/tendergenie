import json
import math
from pathlib import Path

from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def recall_at_k(ranks: list[int], k: int) -> float:
    return sum(rank <= k for rank in ranks) / len(ranks) if ranks else 0.0


def mrr_at_k(ranks: list[int], k: int) -> float:
    return sum(1.0 / rank for rank in ranks if rank <= k) / len(ranks) if ranks else 0.0


def ndcg_at_k(ranks: list[int], k: int) -> float:
    values = [
        1.0 / math.log2(rank + 1) if rank <= k else 0.0
        for rank in ranks
    ]
    return sum(values) / len(values) if values else 0.0


def evaluate(base_dir: Path) -> dict:
    chunks = load_jsonl(base_dir / "data" / "chunks.jsonl")
    questions = load_jsonl(base_dir / "data" / "questions.jsonl")
    split = json.loads((base_dir / "data" / "split.json").read_text(encoding="utf-8"))
    test_tenders = set(split["test_tenders"])
    test_questions = [question for question in questions if question["tender_id"] in test_tenders]

    chunks_by_tender = {}
    for chunk in chunks:
        chunks_by_tender.setdefault(chunk["tender_id"], []).append(chunk)

    model = CrossEncoder(MODEL_NAME)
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
        top_5 = [
            {
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "score": float(score),
                "is_positive": chunk["chunk_id"] == question["positive_chunk_id"],
            }
            for rank, (chunk, score) in enumerate(ranked[:5], start=1)
        ]
        question_results.append({
            "question_id": question["question_id"],
            "tender_id": question["tender_id"],
            "question": question["question"],
            "positive_chunk_id": question["positive_chunk_id"],
            "positive_rank": positive_rank,
            "num_candidates": len(candidates),
            "top_5": top_5,
        })
        print(f"{question['question_id']} | rank={positive_rank}")

    metrics = {
        "Recall@5": recall_at_k(ranks, 5),
        "MRR@10": mrr_at_k(ranks, 10),
        "NDCG@10": ndcg_at_k(ranks, 10),
    }
    return {
        "model": MODEL_NAME,
        "evaluation": {
            "num_test_questions": len(test_questions),
            "num_evaluated_questions": len(question_results),
            "candidate_strategy": "All chunks from the corresponding test tender",
        },
        "metrics": metrics,
        "questions": question_results,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results = evaluate(base_dir)
    output_path = base_dir / "outputs" / "baseline_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results["metrics"], indent=2))
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
