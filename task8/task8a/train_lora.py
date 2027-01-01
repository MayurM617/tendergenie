import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

from peft import (
    LoraConfig,
    get_peft_model,
)

from model_configuration import (
    MODEL_NAME,
    MAX_LENGTH,
    SEED,
    set_seed,
    save_json,
    print_gpu_info,
)

from dataset_utils import load_jsonl_dataset


TRAIN_FILE = "/content/task8_work/task8/common/datatrain_clean.jsonl"
VAL_FILE = "/content/task8_work/task8/common/dataval_clean.jsonl"

OUTPUT_DIR = "/content/task8_work/task8/task8a/models/lora_8a"
RESULT_FILE = Path("/content/task8_work/task8/task8a/results/.json")


def main():
    set_seed(SEED)

    print_gpu_info()

    use_cuda = torch.cuda.is_available()
    max_length = MAX_LENGTH if use_cuda else 256
    num_train_epochs = 3 if use_cuda else 1

    print(f"Loading model: {MODEL_NAME}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if use_cuda else torch.float32,
    )

    model.config.use_cache = False

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
    )

    model = get_peft_model(
        model,
        lora_config,
    )

    model.print_trainable_parameters()

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    dataset, tokenizer = load_jsonl_dataset(
        TRAIN_FILE,
        VAL_FILE,
        MODEL_NAME,
        max_length,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,

        num_train_epochs=num_train_epochs,

        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,

        gradient_accumulation_steps=1,

        learning_rate=2e-4,

        fp16=use_cuda,

        logging_steps=1,

        eval_strategy="epoch",
        save_strategy="epoch",

        report_to="none",

        seed=SEED,

        remove_unused_columns=False,
    )

    trainer = Trainer(
      model=model,
      args=training_args,
      train_dataset=dataset["train"],
      eval_dataset=dataset["validation"],
      processing_class=tokenizer,
      data_collator=data_collator,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()
    result = trainer.train()
    elapsed = time.perf_counter() - start_time
    metrics = trainer.evaluate()
    peak_memory = 0

    if torch.cuda.is_available():
        peak_memory = torch.cuda.max_memory_allocated()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    num_steps = result.global_step

    time_per_step = (
        elapsed / num_steps
        if num_steps > 0
        else 0
    )

    results = {
        "method": "LoRA",
        "model": MODEL_NAME,
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "trainable_percentage": (
            trainable_params / total_params * 100
        ),
        "peak_gpu_memory_gb": (
            peak_memory / (1024 ** 3)
            if peak_memory
            else None
        ),
        "training_time_seconds": elapsed,
        "global_steps": num_steps,
        "epochs": num_train_epochs,
        "time_per_step_seconds": time_per_step,
        "validation_loss": metrics.get("eval_loss"),
        "seed": SEED,
    }

    save_json(results, RESULT_FILE)

    print("\n===== LoRA Results =====")

    for key, value in results.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()