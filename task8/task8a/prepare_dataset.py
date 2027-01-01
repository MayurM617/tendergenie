from pathlib import Path
import json
import random


INPUT_FILE = Path("/content/task8_work/task8/common/datasft_train.jsonl")
TRAIN_FILE = Path("/content/task8_work/task8/common/datatrain.jsonl")
VAL_FILE = Path("/content/task8_work/task8/common/dataval.jsonl")

SEED = 42
VALIDATION_TENDERS = 2


def load_dataset(path: Path) -> list[dict]:
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            required_fields = {"instruction", "input", "output"}

            if set(record.keys()) != required_fields:
                raise ValueError(
                    f"Unexpected fields on line {line_number}: "
                    f"{record.keys()}"
                )

            records.append(record)

    return records


def group_by_tender(records: list[dict]) -> list[list[dict]]:
    """
    The current dataset contains 10 consecutive records per tender.
    Validate that structure before splitting.
    """

    records_per_tender = 10

    if len(records) % records_per_tender != 0:
        raise ValueError(
            f"Expected dataset size to be divisible by "
            f"{records_per_tender}, got {len(records)}"
        )

    tenders = [
        records[i:i + records_per_tender]
        for i in range(
            0,
            len(records),
            records_per_tender,
        )
    ]

    return tenders


def get_tender_id(tender: list[dict]) -> str:
    """
    Extract the GeM bid number from the tender's
    'Extract the bid number...' record.
    """

    for record in tender:
        if "bid number" in record["instruction"].lower():
            return record["output"]

    raise ValueError("Could not find bid number for tender")


def write_jsonl(
    records: list[dict],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )


def main() -> None:
    random.seed(SEED)

    records = load_dataset(INPUT_FILE)

    print(f"Total records: {len(records)}")

    tenders = group_by_tender(records)

    print(f"Total tenders: {len(tenders)}")

    tender_info = []

    for index, tender in enumerate(tenders, start=1):
        tender_id = get_tender_id(tender)

        print(
            f"Tender {index}: "
            f"{tender_id} "
            f"({len(tender)} records)"
        )

        tender_info.append(
            {
                "id": tender_id,
                "records": tender,
            }
        )

    random.shuffle(tender_info)

    validation = tender_info[:VALIDATION_TENDERS]
    training = tender_info[VALIDATION_TENDERS:]

    train_records = []

    for tender in training:
        train_records.extend(tender["records"])

    val_records = []

    for tender in validation:
        val_records.extend(tender["records"])

    write_jsonl(
        train_records,
        TRAIN_FILE,
    )

    write_jsonl(
        val_records,
        VAL_FILE,
    )

    print()
    print("Dataset split:")
    print(f"Training tenders:   {len(training)}")
    print(f"Validation tenders: {len(validation)}")
    print(f"Training records:   {len(train_records)}")
    print(f"Validation records: {len(val_records)}")

    print()
    print("Validation tenders:")

    for tender in validation:
        print(f"  {tender['id']}")


if __name__ == "__main__":
    main()