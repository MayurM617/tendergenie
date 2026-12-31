import json
import math
from pathlib import Path
from sentence_transformers import CrossEncoder

CHUNKS_FILE = Path("data/chunks.jsonl")
QUESTIONS_FILE = Path("data/questions.jsonl")
SPLIT_FILE = Path("data/split.json")
RESULT_FILE = Path("outputs/baseline_results.json") 

MODEL_NAME = "BAAI/bge-reranker-base"

TOP_K_RECALL = 5
TOP_K_MRR = 10
TOP_K_NDCG = 10

def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records

def recall_at_k(ranks, k):
    """
    Recall@K:
    Fraction of questions where the positive
    chunk appears within the top K.
    """

    if not ranks:
        return 0.0

    hits = sum(1 for rank in ranks if rank <= k)

    return hits / len(ranks)


def mrr_at_k(ranks, k):
    """
    Mean Reciprocal Rank@K.
    """

    if not ranks:
        return 0.0

    reciprocal_ranks = []

    for rank in ranks:
        if rank <= k:
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def ndcg_at_k(ranks, k):
    """
    NDCG@K with one relevant document per query.

    Since there is exactly one positive chunk:

        rank 1 -> 1.0
        rank 2 -> 1/log2(3)
        rank 3 -> 1/log2(4)
        ...
        rank > K -> 0
    """

    if not ranks:
        return 0.0

    scores = []

    for rank in ranks:
        if rank <= k:
            score = 1.0 / math.log2(rank + 1)
        else:
            score = 0.0

        scores.append(score)

    return sum(scores) / len(scores)

def main():

    print("=" * 70)
    print("TASK 7 - BASELINE CROSS-ENCODER EVALUATION")
    print("=" * 70)

    print(f"\nLoading model: {MODEL_NAME}")

    model = CrossEncoder(MODEL_NAME)

    print("Model loaded.")

    print("\nLoading chunks...")

    chunks = load_jsonl(CHUNKS_FILE)

    print(f"Loaded {len(chunks)} chunks.")

    print("Loading questions...")

    questions = load_jsonl(QUESTIONS_FILE)

    print(f"Loaded {len(questions)} questions.")

    print("Loading split...")

    with open(SPLIT_FILE, "r", encoding="utf-8") as f:
        split = json.load(f)

    train_tenders = set(split["train_tenders"])
    test_tenders = set(split["test_tenders"])

    print(f"\nTrain tenders: {len(train_tenders)}")
    print(f"Test tenders:  {len(test_tenders)}")

    test_questions = [
        q for q in questions
        if q["tender_id"] in test_tenders
    ]

    print(f"\nTest questions: {len(test_questions)}")

    chunks_by_tender = {}

    for chunk in chunks:
        tender_id = chunk["tender_id"]

        if tender_id not in chunks_by_tender:
            chunks_by_tender[tender_id] = []

        chunks_by_tender[tender_id].append(chunk)

    results = []
    ranks = []

    print("\n__________Evaluating test questions__________")

    for index, question in enumerate(test_questions, start=1):

        question_id = question["question_id"]
        tender_id = question["tender_id"]
        query = question["question"]
        positive_chunk_id = question["positive_chunk_id"]

        candidates = chunks_by_tender.get(tender_id, [])

        if not candidates:
            print(
                f"\nWARNING: No chunks found for tender {tender_id}"
            )
            continue

        pairs = [
            [query, chunk["text"]]
            for chunk in candidates
        ]

        scores = model.predict(
            pairs,
            batch_size=32,
            show_progress_bar=False
        )

        ranked = sorted(
            zip(candidates, scores),
            key=lambda x: float(x[1]),
            reverse=True
        )

        positive_rank = None

        for rank, (chunk, score) in enumerate(ranked, start=1):

            if chunk["chunk_id"] == positive_chunk_id:
                positive_rank = rank
                break

        if positive_rank is None:
            print(
                f"\nWARNING: Positive chunk not found "
                f"for {question_id}"
            )
            continue

        ranks.append(positive_rank)

        top_5 = []

        for rank, (chunk, score) in enumerate(
            ranked[:5],
            start=1
        ):
            top_5.append({
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "score": float(score),
                "is_positive": (
                    chunk["chunk_id"] == positive_chunk_id
                )
            })

        top_10 = []

        for rank, (chunk, score) in enumerate(
            ranked[:10],
            start=1
        ):
            top_10.append({
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "score": float(score),
                "is_positive": (
                    chunk["chunk_id"] == positive_chunk_id
                )
            })

        result = {
            "question_id": question_id,
            "tender_id": tender_id,
            "question": query,
            "positive_chunk_id": positive_chunk_id,
            "positive_rank": positive_rank,
            "num_candidates": len(candidates),
            "top_5": top_5,
            "top_10": top_10
        }

        results.append(result)

        print(
            f"[{index:02d}/{len(test_questions):02d}] "
            f"{question_id} | "
            f"rank={positive_rank} | "
            f"candidates={len(candidates)}"
        )

    recall5 = recall_at_k(ranks, TOP_K_RECALL)
    mrr10 = mrr_at_k(ranks, TOP_K_MRR)
    ndcg10 = ndcg_at_k(ranks, TOP_K_NDCG)

    metrics = {
        "Recall@5": recall5,
        "MRR@10": mrr10,
        "NDCG@10": ndcg10
    }

    output = {
        "model": MODEL_NAME,
        "evaluation": {
            "num_test_questions": len(test_questions),
            "num_evaluated_questions": len(results),
            "candidate_strategy": (
                "All chunks from the corresponding test tender"
            )
        },
        "metrics": metrics,
        "questions": results
    }

    with open(
        RESULT_FILE,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False
        )
    print("\n__________BASELINE RESULTS__________")

    print(f"\nRecall@5 : {recall5:.4f}")
    print(f"MRR@10   : {mrr10:.4f}")
    print(f"NDCG@10  : {ndcg10:.4f}")

    print("\nPositive chunk ranks:")

    for result in results:
        print(
            f"  {result['question_id']}: "
            f"rank {result['positive_rank']}"
        )

    print("\nResults saved to:")
    print(RESULT_FILE)

    print("\nDone.")


if __name__ == "__main__":
    main()