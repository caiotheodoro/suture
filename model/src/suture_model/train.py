"""QLoRA SFT entry point (python -m suture_model.train).

Consumes forge task JSONL, builds a two-image multimodal dataset, and
fine-tunes. `--smoke` caps records and max_steps. Empty data raises
before any torch import (the cloud empty-dataset bug).

Usage:
  python -m suture_model.train --data forge/data/train.jsonl --smoke
  python -m suture_model.train --data forge/data/train.jsonl --dry-build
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
    lora_config, resolve_model_id, resume_kind, sft_config_kwargs, trainer_kwargs,
)

_log = logging.getLogger(__name__)

def attach_tokenizer_tokens(processor):
    """TRL 0.17 reads processing_class.pad_token; Qwen3VLProcessor has none."""
    tok = getattr(processor, "tokenizer", processor)
    for attr in ("pad_token", "eos_token", "pad_token_id", "eos_token_id"):
        if getattr(processor, attr, None) is None:
            val = getattr(tok, attr, None)
            if val is not None:
                try:
                    setattr(processor, attr, val)
                except (AttributeError, TypeError):
                    pass
    return processor



def records_from_tasks(tasks_file: Path, max_tasks: int | None = None,
                       *, require_sha: bool = True) -> list[dict]:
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
        rec = build_record(task, require_sha=require_sha)
        if rec is None:
            continue
        records.append({
            "image_binder_bytes": base64.b64decode(rec["image_binder_b64"]),
            "image_policy_bytes": base64.b64decode(rec["image_policy_b64"]),
            "system": rec["system"],
            "user_text": rec["user_text"],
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
                {"role": "system", "content": [
                    {"type": "text", "text": rec["system"]},
                ]},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "text", "text": rec["user_text"]},
                ]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": rec["response"]},
                ]},
            ],
            "chat_template_kwargs": {"enable_thinking": False},
        })
    return rows


def _load_vl_model(model_id: str, bnb):
    """Qwen3-VL uses ImageTextToText; Qwen3.8 DeltaNet uses MultimodalLM."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    mt = (getattr(cfg, "model_type", "") or "").replace("-", "_")
    kwargs = dict(
        device_map="auto", torch_dtype="bfloat16",
        quantization_config=bnb, trust_remote_code=True,
    )
    if mt in {"qwen3_vl", "qwen2_vl", "qwen2_5_vl"}:
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    from transformers import AutoModelForMultimodalLM
    return AutoModelForMultimodalLM.from_pretrained(model_id, **kwargs)


def train(smoke: bool = False, epochs: int = 2,
          data: str = "forge/data/train.jsonl", out: str = "/checkpoints/sft",
          resume: str = "", max_tasks: int | None = None,
          model: str = "", image_max_side: int | None = None,
          dry_build: bool = False) -> str:
    """QLoRA SFT on the forge dataset. Returns the adapter path.

    Heavy imports are lazy so `python -m suture_model.train --help` and
    unit tests run without torch. Zero records raise before those imports.
    """
    cap = max_tasks if max_tasks is not None else (SMOKE_MAX_TASKS if smoke else None)
    # Hashes in JSONL are Mac-side fingerprints; Linux raster differs.
    records = records_from_tasks(Path(data), max_tasks=cap, require_sha=False)
    if not records:
        raise ValueError("no training records (data file missing or all "
                         "sha256 checks failed)")
    if image_max_side is not None:
        side = image_max_side
    else:
        side = SMOKE_IMAGE_MAX_SIDE if smoke else IMAGE_MAX_SIDE
    rows = make_dataset(records, image_max_side=side)
    _log.info("built %d records from %s", len(records), data)
    if dry_build:
        return f"DRY BUILD OK n={len(rows)} out={out}"

    from datasets import Dataset
    from transformers import AutoProcessor, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, PeftModel
    from trl import SFTConfig, SFTTrainer

    model_id = resolve_model_id(model or None)
    _log.info("backbone %s", model_id)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    attach_tokenizer_tokens(processor)
    dataset = Dataset.from_list(rows)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype="bfloat16",
        bnb_4bit_use_double_quant=True,
    )
    model = _load_vl_model(model_id, bnb)
    model.config.use_cache = False
    kind = resume_kind(resume)
    if kind == "adapter":
        model = PeftModel.from_pretrained(model, resume, is_trainable=True)
        _log.info("continue adapter %s", resume)
    else:
        model = get_peft_model(model, LoraConfig(**lora_config(smoke=smoke)))

    kwargs = trainer_kwargs(smoke, epochs=epochs)
    kwargs["output_dir"] = out
    if smoke:
        kwargs["max_steps"] = SMOKE_MAX_STEPS
        kwargs["per_device_train_batch_size"] = 1
        kwargs["gradient_accumulation_steps"] = 1
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import inspect
    accepted = frozenset(inspect.signature(SFTConfig.__init__).parameters)
    trainer = SFTTrainer(
        model=model, processing_class=processor,
        train_dataset=dataset,
        args=SFTConfig(**sft_config_kwargs(kwargs, accepted)),
    )
    if kind == "trainer":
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
    ap.add_argument("--model", default="",
                    help="HF id (default: Qwen/Qwen3-VL-8B-Instruct)")
    ap.add_argument("--image-max-side", type=int, default=-1,
                    help="PNG thumb; 0 = native 640; omit = 384")
    ap.add_argument("--dry-build", action="store_true",
                    help="Build records locally; skip torch/GPU")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    side = None if args.image_max_side < 0 else args.image_max_side
    result = train(smoke=args.smoke, epochs=args.epochs, data=args.data,
                   out=args.out, resume=args.resume, max_tasks=args.max_tasks,
                   model=args.model, image_max_side=side,
                   dry_build=args.dry_build)
    print(result)


if __name__ == "__main__":
    main()
