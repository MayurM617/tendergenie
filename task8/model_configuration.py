from pathlib import Path
import json
import random

import numpy as np
import torch


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
SEED = 42
MAX_LENGTH = 512

OUTPUT_DIR = Path("results")
MODEL_DIR = Path("models")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


def print_gpu_info() -> None:
    if not torch.cuda.is_available():
        print("CUDA is not available.")
        return

    device = torch.cuda.current_device()

    print(f"GPU: {torch.cuda.get_device_name(device)}")

    total = torch.cuda.get_device_properties(device).total_memory
    print(f"Total GPU memory: {total / (1024 ** 3):.2f} GB")