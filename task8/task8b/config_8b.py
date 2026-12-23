from __future__ import annotations

import os
from pathlib import Path

TASK8_ROOT = Path(os.environ.get("TASK8_ROOT", Path(__file__).resolve().parent.parent))
TASK8B_DIR = Path(__file__).resolve().parent

DATA_DIR = TASK8_ROOT / "data"
ARTIFACTS_DIR = TASK8B_DIR / "artifacts"
MODELS_DIR = TASK8_ROOT / "models"
RESULTS_DIR = TASK8_ROOT / "results"

SRC_JSONL = DATA_DIR / "nit_json_50.jsonl"
SPLIT_JSONL = ARTIFACTS_DIR / "nit_8b_split.jsonl"
TRAIN_JSONL = ARTIFACTS_DIR / "train_8b.jsonl"
TEST_JSONL = ARTIFACTS_DIR / "test_8b.jsonl"

ADAPTER_DIR = MODELS_DIR / "lora_8b"
EVAL_JSON = RESULTS_DIR / "task8b_exact_match.json"

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
FIELDS = ("tender_number", "bid_end_date", "emd_amount", "organisation")