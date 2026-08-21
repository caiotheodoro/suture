"""GRPO RLVR loop: SFT adapter + forge oracle. Shared by Modal."""

from __future__ import annotations

import argparse
from pathlib import Path

from .train_config import (
    IMAGE_MAX_SIDE, SMOKE_IMAGE_MAX_SIDE, grpo_kwargs, grpo_trainer_kwargs,
    resolve_model_id, rlvr_records_from_bytes, rlvr_save_dir,
)


def rlvr_image_side(smoke: bool) -> int:
    return SMOKE_IMAGE_MAX_SIDE if smoke else IMAGE_MAX_SIDE


def _with_pil_images(records: list[dict], max_side: int) -> list[dict]:
    import base64
    from io import BytesIO
    from PIL import Image

    out = []
    for rec in records:
        rec = dict(rec)
        items = rec.get("images") or []
        pil = []
        for item in items:
            if isinstance(item, str):
                img = Image.open(BytesIO(base64.b64decode(item))).convert("RGB")
            else:
                img = item
            if max_side and max(img.size) > max_side:
                img.thumbnail((max_side, max_side))
            pil.append(img)
        rec["images"] = pil
        rec.setdefault("chat_template_kwargs", {"enable_thinking": False})
        out.append(rec)
    return out


def run_grpo(data: bytes, smoke: bool = False,
             adapter: str = "/checkpoints/sft-vl/final",
             iters: int = 200, group_size: int = 2,
             checkpoint_dir: str = "/checkpoints",
             save_name: str = "rlvr-final",
             model: str = "",
             dynamic_sampling: bool = False) -> str:
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer

    from .rlvr_reward import oracle_reward_func
    from .train import _load_vl_model

    kw = grpo_kwargs(smoke=smoke, iters=iters, group_size=group_size,
                    dynamic_sampling=dynamic_sampling)
    records = rlvr_records_from_bytes(data)
    if smoke:
        records = (records[:4] * 4)[:4]
    records = _with_pil_images(records, rlvr_image_side(smoke))
    out_dir = str(Path(checkpoint_dir) / "rlvr")
    final_dir = rlvr_save_dir(checkpoint_dir, save_name)
    model_id = resolve_model_id(model or None)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype="bfloat16",
        bnb_4bit_use_double_quant=True,
    )
    vl = _load_vl_model(model_id, bnb)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    adapter_path = Path(adapter)
    if adapter_path.exists():
        vl = PeftModel.from_pretrained(vl, str(adapter_path), is_trainable=True)
    else:
        if not smoke:
            raise FileNotFoundError(f"SFT adapter missing: {adapter_path}")
        vl = get_peft_model(vl, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules="all-linear", task_type="CAUSAL_LM"))
    vl.config.use_cache = False
    if hasattr(vl, "enable_input_require_grads"):
        vl.enable_input_require_grads()
    tok = getattr(processor, "tokenizer", processor)
    eos_id = getattr(tok, "eos_token_id", None)
    pad_id = getattr(tok, "pad_token_id", None) or eos_id
    if hasattr(vl, "generation_config"):
        if eos_id is not None:
            vl.generation_config.eos_token_id = eos_id
        if pad_id is not None:
            vl.generation_config.pad_token_id = pad_id
    import dataclasses
    accepted = {f.name for f in dataclasses.fields(GRPOConfig)}
    cfg_kw = grpo_trainer_kwargs(kw, accepted)
    extra = {
        "output_dir": out_dir,
        "logging_steps": 1,
        "report_to": "none",
        "temperature": 0.7,
        "save_steps": max(kw["max_steps"], 1) if smoke else 20,
        "generation_kwargs": {"eos_token_id": eos_id, "pad_token_id": pad_id},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    cfg_kw.update({k: v for k, v in extra.items() if k in accepted or k == "output_dir"})
    cfg = GRPOConfig(**{k: v for k, v in cfg_kw.items()
                        if k in accepted or k == "output_dir"})
    trainer = GRPOTrainer(
        model=vl,
        reward_funcs=oracle_reward_func,
        processing_class=processor,
        args=cfg,
        train_dataset=Dataset.from_list(records),
    )
    trainer.train()
    trainer.save_model(final_dir)
    if smoke:
        print("RLVR SMOKE OK", flush=True)
        return "RLVR SMOKE OK"
    return final_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="")
    ap.add_argument("--adapter", default="/checkpoints/sft-vl/final")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--group-size", type=int, default=2)
    ap.add_argument("--dynamic-sampling", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--checkpoint-dir", default="/checkpoints")
    ap.add_argument("--save-name", default="rlvr-final")
    args = ap.parse_args()
    blob = Path(args.prompts).read_bytes() if args.prompts else b""
    print(run_grpo(blob, smoke=args.smoke, adapter=args.adapter,
                   iters=args.iters, group_size=args.group_size,
                   checkpoint_dir=args.checkpoint_dir,
                   save_name=args.save_name,
                   dynamic_sampling=args.dynamic_sampling))


if __name__ == "__main__":
    main()
