"""SFT train settings, unit-testable without torch.

`--smoke` caps steps so a tiny run validates the stack on a GPU. Heavy ML
deps live in the `ml` extra and are imported only inside train().
"""

from __future__ import annotations

SMOKE_MAX_STEPS = 4
SMOKE_MAX_TASKS = 4


def trainer_kwargs(smoke: bool, epochs: int = 2) -> dict:
    return {
        "output_dir": "/checkpoints/sft",
        "max_steps": SMOKE_MAX_STEPS if smoke else -1,
        "num_train_epochs": 1 if smoke else epochs,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "bf16": True,
        "logging_steps": 1 if smoke else 10,
        "report_to": "none",
        "dataset_kwargs": {"skip_prepare_dataset": True},
    }


def lora_config() -> dict:
    return {
        "r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "target_modules": "all-linear",
        "task_type": "CAUSAL_LM",
    }
