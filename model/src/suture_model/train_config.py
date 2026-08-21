"""SFT train settings, unit-testable without torch.

`--smoke` caps steps so a tiny run validates the stack on a GPU. Heavy ML
deps live in the `ml` extra and are imported only inside train().

L4 24GB is the Modal primary GPU. Always 4-bit QLoRA — bf16 27B VL will OOM.
Two document images are thumbnailed (see IMAGE_MAX_SIDE). Default backbone is
Qwen3-VL-8B-Instruct (Apache-2.0). Qwen3.8-27B is FULL_BASE_MODEL only.
"""

from __future__ import annotations

from pathlib import Path

# Working base: 8B VL Instruct. Qwen3.8 has no official dense VL below 27B;
# 27B stays available as FULL_BASE_MODEL for a later marathon.
DEFAULT_BASE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
FULL_BASE_MODEL = "Qwen/Qwen3.8-27B"

SMOKE_MAX_STEPS = 4
SMOKE_MAX_TASKS = 4
# Two PNGs on an L4: tighter than specula's single-image 384px thumb.
IMAGE_MAX_SIDE = 384
SMOKE_IMAGE_MAX_SIDE = 256



def resolve_model_id(explicit: str | None = None) -> str:
    """Env SUTURE_BASE_MODEL overrides; else the 8B Instruct VL default."""
    import os
    if explicit:
        return explicit
    return os.environ.get("SUTURE_BASE_MODEL", DEFAULT_BASE_MODEL)


def resume_kind(path: str) -> str:
    """adapter = saved LoRA; trainer = HF TrainerState; else fresh."""
    if not path:
        return "fresh"
    p = Path(path)
    if (p / "trainer_state.json").is_file():
        return "trainer"
    if (p / "adapter_config.json").is_file():
        return "adapter"
    return "fresh"

# TRL 1.10: thinking flags live on dataset rows, not SFTConfig.
DATASET_TRAINER_KEYS = frozenset({"chat_template_kwargs"})


def sft_config_kwargs(kwargs: dict, accepted: frozenset[str] | None = None) -> dict:
    """Keys SFTConfig will accept. chat_template_kwargs is a dataset column."""
    out = {k: v for k, v in kwargs.items() if k not in DATASET_TRAINER_KEYS}
    if accepted is not None:
        out = {k: v for k, v in out.items() if k in accepted}
    return out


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
        # Keep `images` for the VL collator; HF Trainer drops unused columns.
        "remove_unused_columns": False,
        # chunked_nll upcasts lm_head and OOMs PEFT+VLM on L4 24GB (specula).
        "loss_type": "nll",
        "max_length": 1024 if smoke else 2048,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def lora_config(*, smoke: bool = False) -> dict:
    return {
        "r": 8 if smoke else 32,
        "lora_alpha": 16 if smoke else 64,
        "lora_dropout": 0.05,
        "target_modules": "all-linear",
        "task_type": "CAUSAL_LM",
    }


RLVR_SMOKE_MAX_STEPS = 2
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def dummy_rlvr_records() -> list[dict]:
    """Smoke prompts: two images + system/user, no assistant gold."""
    from .adapter_infer import eval_messages
    rec = {
        "prompt": eval_messages(),
        "images": [TINY_PNG_B64, TINY_PNG_B64],
        "expected_verdict": '{"verdict":"PASS","discrepancies":[]}',
        "chat_template_kwargs": {"enable_thinking": False},
    }
    return [{**rec, "task_id": f"smoke-{i}"} for i in range(4)]


def rlvr_records_from_bytes(data: bytes) -> list[dict]:
    """Parse Task JSONL or RLVR prompt JSONL. Empty -> dummy. SFT rejected."""
    import json
    from .dataset_builder import _looks_like_sft, build_rlvr_prompt

    lines = [ln for ln in data.decode("utf-8").splitlines() if ln.strip()] if data else []
    if not lines:
        return dummy_rlvr_records()
    records = []
    for ln in lines:
        obj = json.loads(ln)
        if _looks_like_sft(obj):
            raise ValueError("SFT traces cannot be used as RLVR prompts")
        if "binder" in obj:
            from suture_forge.schema import Task
            rec = build_rlvr_prompt(Task.model_validate(obj))
        elif "prompt" in obj and "expected_verdict" in obj:
            expected = obj["expected_verdict"]
            if not isinstance(expected, str):
                expected = json.dumps(expected, separators=(",", ":"))
            rec = {
                "task_id": obj.get("task_id", ""),
                "prompt": obj["prompt"],
                "images": obj.get("images") or [],
                "expected_verdict": expected,
            }
        else:
            raise ValueError(f"unrecognized RLVR record keys: {sorted(obj)}")
        rec["chat_template_kwargs"] = {"enable_thinking": False}
        records.append(rec)
    return records


def grpo_kwargs(smoke: bool, iters: int = 200, group_size: int = 2,
                dynamic_sampling: bool = False) -> dict:
    """Dr. GRPO + DAPO decoupled clip. Batch size must divide by G."""
    g = 2 if smoke else group_size
    out = {
        "load_in_4bit": True,
        "loss_type": "dr_grpo",
        "epsilon": 0.2,
        "epsilon_high": 1.0,
        "num_generations": g,
        "per_device_train_batch_size": g,
        "gradient_accumulation_steps": 1 if smoke else 4,
        "gradient_checkpointing": True,
        "bf16": True,
        "max_steps": RLVR_SMOKE_MAX_STEPS if smoke else iters,
        "max_completion_length": 256 if smoke else 512,
        "max_prompt_length": 512 if smoke else 1024,
        "output_dir": "/checkpoints/rlvr",
        "scale_rewards": False,
        "remove_unused_columns": False,
        "mask_truncated_completions": True,
    }
    if dynamic_sampling:
        out["use_dynamic_sampling"] = True
    return out


def grpo_trainer_kwargs(kw: dict, accepted: set[str]) -> dict:
    skip = {"load_in_4bit"}
    return {k: v for k, v in kw.items() if k not in skip and k in accepted}


def rlvr_save_dir(checkpoint_dir: str, name: str = "rlvr-final") -> str:
    return str(Path(checkpoint_dir) / name)
