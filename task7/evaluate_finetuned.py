import json
import math
from pathlib import Path

from sentence_transformers import CrossEncoder


chunks_file = Path("data/chunks.jsonl")
questions_file = Path("data/questions.jsonl")
split_file = Path("data/split.json")

model_dir = Path("models/finetuned_cross_encoder")
output_file = Path("outputs/finetuned_results.json")


def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


def recall_at_k(ranks, k):
    if not ranks:
        return 0.0

    hits = sum(1 for rank in ranks if rank <= k)

    return hits / len(ranks)


def mrr_at_k(ranks, k):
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

    print("\n______TASK 7 - FINE-TUNED EVALUATION_______")

    with open(split_file, "r", encoding="utf-8") as f:
        split = json.load(f)

    test_tenders = set(split["test_tenders"])

    print(f"\nTest tenders: {len(test_tenders)}")

    chunks = load_jsonl(chunks_file)
    questions = load_jsonl(questions_file)

    test_questions = [
        q for q in questions
        if q["tender_id"] in test_tenders
    ]

    test_chunks = [
        chunk for chunk in chunks
        if chunk["tender_id"] in test_tenders
    ]

    print(f"Test questions: {len(test_questions)}")
    print(f"Test chunks:    {len(test_chunks)}")

    print("\n______LOADING FINE-TUNED MODEL_______")

    model = CrossEncoder(
        str(model_dir),
        max_length=512
    )

    print("Model loaded.")

    ranks = []
    question_results = []

    print("\n______EVALUATING_______")

    for question in test_questions:

        question_id = question["question_id"]
        query = question["question"]
        positive_chunk_id = question["positive_chunk_id"]

        candidate_chunks = [
            chunk
            for chunk in test_chunks
            if chunk["tender_id"] == question["tender_id"]
        ]

        pairs = [
            [query, chunk["text"]]
            for chunk in candidate_chunks
        ]

        scores = model.predict(pairs)

        ranked = sorted(
            zip(candidate_chunks, scores),
            key=lambda x: x[1],
            reverse=True
        )

        positive_rank = None

        for rank, (chunk, score) in enumerate(ranked, start=1):

            if chunk["chunk_id"] == positive_chunk_id:
                positive_rank = rank
                break

        if positive_rank is None:
            raise ValueError(
                f"Positive chunk not found for {question_id}"
            )

        ranks.append(positive_rank)

        question_results.append({
            "question_id": question_id,
            "tender_id": question["tender_id"],
            "question": query,
            "positive_chunk_id": positive_chunk_id,
            "rank": positive_rank
        })

        print(
            f"{question_id}: "
            f"positive rank = {positive_rank}"
        )

    metrics = {
        "Recall@5": recall_at_k(ranks, 5),
        "MRR@10": mrr_at_k(ranks, 10),
        "NDCG@10": ndcg_at_k(ranks, 10)
    }

    print("\n______RESULTS_______")

    print(f"Recall@5: {metrics['Recall@5']:.4f}")
    print(f"MRR@10:   {metrics['MRR@10']:.4f}")
    print(f"NDCG@10:  {metrics['NDCG@10']:.4f}")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "model": str(model_dir),
        "test_tenders": list(test_tenders),
        "metrics": metrics,
        "questions": question_results
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to:")
    print(output_file)


if __name__ == "__main__":
    main()