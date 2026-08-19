"""QLoRA SFT entry point (python -m suture_model.train).

Consumes forge task JSONL, builds a two-image multimodal dataset, and
fine-tunes. `--smoke` caps records and max_steps. Empty data raises
before any torch import (the cloud empty-dataset bug).

Usage:
  python -m suture_model.train --data forge/data/train.jsonl --smoke
  python -m suture_model.train --data forge/data/train.jsonl --epochs 3 \
      --out /checkpoints/sft
"""

from __future__ import annotations

import argparse
import base64
import logging
import os
from io import BytesIO
from pathlib import Path

from .train_config import (
    IMAGE_MAX_SIDE, SMOKE_IMAGE_MAX_SIDE, SMOKE_MAX_STEPS, SMOKE_MAX_TASKS,
    lora_config, trainer_kwargs,
)

_log = logging.getLogger(__name__)


def records_from_tasks(tasks_file: Path, max_tasks: int | None = None) -> list[dict]:
    """Convert forge task JSONL into two-image SFT records."""
    from suture_forge.schema import Task
    from .dataset_builder import build_record

    records = []
    for line in tasks_file.read_text().splitlines():
        if not line.strip():
            continue
        if max_tasks is not None and len(records) >= max_tasks:
            break
        task = Task.model_validate_json(line)
        rec = build_record(task)
        if rec is None:
            continue
        records.append({
            "image_binder_bytes": base64.b64decode(rec["image_binder_b64"]),
            "image_policy_bytes": base64.b64decode(rec["image_policy_b64"]),
            "prompt": rec["system"] + "\n\n" + rec["user_text"],
            "response": rec["assistant_json"],
        })
    return records


def _pil_image(image_bytes: bytes):
    from PIL import Image
    return Image.open(BytesIO(image_bytes)).convert("RGB")


def _thumb(image, max_side: int | None):
    if max_side and max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side))
    return image


def make_dataset(records: list[dict], image_max_side: int | None = None) -> list[dict]:
    """Build TRL-style vision-language rows with binder + policy images.

    Empty input raises so a misconfigured run fails loudly.
    `image_max_side` downscales both pages so two images fit L4 24GB.
    """
    if not records:
        raise ValueError("no training records (data file missing or all "
                         "sha256 checks failed)")
    rows = []
    for rec in records:
        rows.append({
            "images": [
                _thumb(_pil_image(rec["image_binder_bytes"]), image_max_side),
                _thumb(_pil_image(rec["image_policy_bytes"]), image_max_side),
            ],
            "messages": [
                {"role": "user", "content": rec["prompt"]},
                {"role": "assistant", "content": rec["response"]},
            ],
        })
    return rows


def train(smoke: bool = False, epochs: int = 2,
          data: str = "forge/data/train.jsonl", out: str = "/checkpoints/sft",
          resume: str = "", max_tasks: int | None = None) -> str:
    """QLoRA SFT on the forge dataset. Returns the adapter path.

    Heavy imports are lazy so `python -m suture_model.train --help` and
    unit tests run without torch. Zero records raise before those imports.
    """
    cap = max_tasks if max_tasks is not None else (SMOKE_MAX_TASKS if smoke else None)
    records = records_from_tasks(Path(data), max_tasks=cap)
    if not records:
        raise ValueError("no training records (data file missing or all "
                         "sha256 checks failed)")
    side = SMOKE_IMAGE_MAX_SIDE if smoke else IMAGE_MAX_SIDE
    rows = make_dataset(records, image_max_side=side)
    _log.info("built %d records from %s", len(records), data)

    from datasets import Dataset
    from transformers import (AutoModelForMultimodalLM, AutoProcessor,
                              BitsAndBytesConfig)
    from peft import LoraConfig, get_peft_model, PeftModel
    from trl import SFTConfig, SFTTrainer

    model_id = os.environ.get("SUTURE_BASE_MODEL", "Qwen/Qwen3.8-27B")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    dataset = Dataset.from_list(rows)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype="bfloat16",
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id, device_map="auto", torch_dtype="bfloat16",
        quantization_config=bnb, trust_remote_code=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(**lora_config(smoke=smoke)))

    kwargs = trainer_kwargs(smoke, epochs=epochs)
    kwargs["output_dir"] = out
    if smoke:
        kwargs["max_steps"] = SMOKE_MAX_STEPS
        kwargs["per_device_train_batch_size"] = 1
        kwargs["gradient_accumulation_steps"] = 1
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    trainer = SFTTrainer(
        model=model, processing_class=processor,
        train_dataset=dataset,
        args=SFTConfig(**kwargs),
    )
    if resume:
        trainer.train(resume_from_checkpoint=resume)
    else:
        trainer.train()

    final = f"{out}/final"
    trainer.save_model(final)
    if smoke:
        PeftModel.from_pretrained(model, final)
        _log.info("SMOKE OK")
        return "SMOKE OK"
    _log.info("TRAIN DONE -> %s", final)
    return final


def parse_args(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Suture QLoRA SFT")
    ap.add_argument("--data", default="forge/data/train.jsonl")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--out", default="/checkpoints/sft")
    ap.add_argument("--resume", default="", help="checkpoint dir to resume from")
    ap.add_argument("--max-tasks", type=int, default=None)
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = train(smoke=args.smoke, epochs=args.epochs, data=args.data,
                   out=args.out, resume=args.resume, max_tasks=args.max_tasks)
    print(result)


if __name__ == "__main__":
    main()
