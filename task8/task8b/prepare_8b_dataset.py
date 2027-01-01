from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from typing import Any

from config_8b import ARTIFACTS_DIR, FIELDS, SOURCE_JSONL, SPLIT_JSONL


def norm_field(val: Any, keep_not_specified: bool = False) -> str | None:
    if val is None:
        return None
    s = re.sub(r"\s+", " ", str(val)).strip()
    if not s or s.lower() in {"null", "none", "n/a", "na"}:
        return None
    if not keep_not_specified and s.lower() == "not specified":
        return None
    return s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--keep-not-specified", action="store_true")
    args = parser.parse_args()

    if not SOURCE_JSONL.exists():
        raise FileNotFoundError(f"Missing source JSONL: {SOURCE_JSONL}")

    raw_rows = [
        json.loads(line)
        for line in SOURCE_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not raw_rows:
        raise ValueError(f"{SOURCE_JSONL} is empty.")

    records: list[dict[str, Any]] = []
    for i, r in enumerate(raw_rows, start=1):
        out = r.get("output") if isinstance(r.get("output"), dict) else r.get("target")
        if not isinstance(out, dict):
            continue  # Skip non-4-field rows like single-field SFT entries

        target = {f: norm_field(out.get(f), args.keep_not_specified) for f in FIELDS}
        tender_id = str(
            r.get("tender_id") or target.get("tender_number") or f"tender_{i:03d}"
        ).strip()
        nit_text = str(r.get("nit_text") or r.get("input") or "").strip()
        if not nit_text:
            continue

        records.append(
            {
                "id": str(r.get("id") or f"nit_{i:03d}"),
                "tender_id": tender_id,
                "split": str(r.get("split") or "").strip().lower(),
                "nit_text": nit_text,
                "target": target,
            }
        )

    if not records:
        raise ValueError("No valid 4-field NIT records found.")

    # If caller did not pre-assign splits, split strictly by tender_id
    if any(rec["split"] not in {"train", "test"} for rec in records):
        tenders = sorted({rec["tender_id"] for rec in records})
        if len(tenders) == 1:
            test_tenders = set()
        else:
            n_test = max(1, round(len(tenders) * args.test_ratio))
            n_test = min(n_test, len(tenders) - 1)
            test_tenders = set(tenders[-n_test:])

        for rec in records:
            rec["split"] = "test" if rec["tender_id"] in test_tenders else "train"

    train_tenders = {rec["tender_id"] for rec in records if rec["split"] == "train"}
    test_tenders = {rec["tender_id"] for rec in records if rec["split"] == "test"}
    overlap = sorted(train_tenders & test_tenders)
    if overlap:
        raise ValueError(f"Tender leakage across train/test: {overlap}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_JSONL.write_text(
        "\n".join(json.dumps(rec, ensure_ascii=False) for rec in records) + "\n",
        encoding="utf-8",
    )

    counts = Counter(rec["split"] for rec in records)
    print(
        f"Saved {len(records)} rows -> {SPLIT_JSONL} | "
        f"train={counts['train']} ({len(train_tenders)} tenders), "
        f"test={counts['test']} ({len(test_tenders)} tenders), overlap=0"
    )


if __name__ == "__main__":
    main()