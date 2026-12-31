import json
from pathlib import Path

from sentence_transformers import CrossEncoder, InputExample # pyright: ignore[reportMissingImports]
from torch.utils.data import DataLoader # pyright: ignore[reportMissingImports]


BASE_MODEL = "BAAI/bge-reranker-base"
BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 2e-5
MAX_LENGTH = 256


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    split = json.loads((base_dir / "data" / "split.json").read_text(encoding="utf-8"))
    train_tenders = set(split["train_tenders"])

    chunks = load_jsonl(base_dir / "data" / "chunks.jsonl")
    chunk_text = {chunk["chunk_id"]: chunk["text"] for chunk in chunks}
    questions = load_jsonl(base_dir / "data" / "questions.jsonl")
    train_questions = [question for question in questions if question["tender_id"] in train_tenders]
    negatives = load_jsonl(base_dir / "data" / "hard_negatives.jsonl")
    negatives_by_question = {record["question_id"]: record for record in negatives}

    examples = []
    positive_count = 0
    negative_count = 0
    for question in train_questions:
        positive_id = question["positive_chunk_id"]
        if positive_id not in chunk_text:
            raise ValueError(f"Positive chunk not found: {positive_id}")
        examples.append(InputExample(
            texts=[question["question"], chunk_text[positive_id]],
            label=1.0,
        ))
        positive_count += 1

        record = negatives_by_question.get(question["question_id"])
        if record is None:
            raise ValueError(f"No hard negatives found for {question['question_id']}")
        for negative in record["negative_chunks"]:
            negative_id = negative["chunk_id"]
            if negative_id not in chunk_text:
                continue
            examples.append(InputExample(
                texts=[question["question"], chunk_text[negative_id]],
                label=0.0,
            ))
            negative_count += 1

    print(f"Training questions: {len(train_questions)}")
    print(f"Positive pairs: {positive_count}")
    print(f"Negative pairs: {negative_count}")
    print(f"Total pairs: {len(examples)}")

    model = CrossEncoder(BASE_MODEL, num_labels=1, max_length=MAX_LENGTH)
    loader = DataLoader(examples, shuffle=True, batch_size=BATCH_SIZE)
    model_dir = base_dir / "models" / "finetuned_cross_encoder"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.fit(
        train_dataloader=loader,
        epochs=EPOCHS,
        warmup_steps=int(len(loader) * EPOCHS * 0.1),
        optimizer_params={"lr": LEARNING_RATE},
        show_progress_bar=True,
    )
    model.save(str(model_dir))
    print(f"Fine-tuned model saved to: {model_dir}")


if __name__ == "__main__":
    main()
