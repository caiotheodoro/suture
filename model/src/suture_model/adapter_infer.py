"""GPU generate for two-image adapter eval. CPU tests cover message shape."""

from __future__ import annotations

import base64
from io import BytesIO

from .dataset_builder import USER_PROMPT
from .schema import SYSTEM_PROMPT
from .train_config import IMAGE_MAX_SIDE, resolve_model_id

EVAL_MAX_NEW_TOKENS = 256


def eval_messages(system: str | None = None, user: str | None = None) -> list[dict]:
    """Same two-image chat shape as SFT rows, without assistant gold."""
    return [
        {"role": "system", "content": [
            {"type": "text", "text": system or SYSTEM_PROMPT},
        ]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "image"},
            {"type": "text", "text": user or USER_PROMPT},
        ]},
    ]


def _thumb_b64(b64: str, max_side: int = IMAGE_MAX_SIDE):
    from PIL import Image
    img = Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    return img


class AdapterProvider:
    """4-bit base + PEFT adapter. Weights load on first complete()."""

    name = "adapter"

    def __init__(self, adapter: str, model: str = "",
                 do_sample: bool = False, temperature: float = 0.7):
        self.adapter = adapter
        self.model_id = resolve_model_id(model or None)
        self.do_sample = do_sample
        self.temperature = temperature
        self._model = None
        self._processor = None

    def _ensure(self) -> None:
        if self._model is not None:
            return
        from pathlib import Path
        from peft import PeftModel
        from transformers import AutoProcessor, BitsAndBytesConfig
        from .train import _load_vl_model

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype="bfloat16",
            bnb_4bit_use_double_quant=True,
        )
        model = _load_vl_model(self.model_id, bnb)
        if self.adapter and Path(self.adapter).exists():
            model = PeftModel.from_pretrained(
                model, self.adapter, is_trainable=False)
        model.eval()
        processor = AutoProcessor.from_pretrained(
            self.model_id, trust_remote_code=True)
        tok = getattr(processor, "tokenizer", processor)
        eos_id = getattr(tok, "eos_token_id", None)
        pad_id = getattr(tok, "pad_token_id", None) or eos_id
        if hasattr(model, "generation_config"):
            if eos_id is not None:
                model.generation_config.eos_token_id = eos_id
            if pad_id is not None:
                model.generation_config.pad_token_id = pad_id
        self._model = model
        self._processor = processor

    def complete(self, system: str, user: str, image_binder_b64: str,
                 image_policy_b64: str) -> str:
        import torch
        self._ensure()
        images = [_thumb_b64(image_binder_b64), _thumb_b64(image_policy_b64)]
        messages = eval_messages(system, user)
        try:
            text = self._processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False,
                enable_thinking=False,
            )
        except TypeError:
            text = self._processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False,
            )
        inputs = self._processor(
            text=[text], images=images, return_tensors="pt", padding=True)
        device = next(self._model.parameters()).device
        moved = {k: (v.to(device) if hasattr(v, "to") else v)
                 for k, v in inputs.items()}
        prompt_len = moved["input_ids"].shape[-1]
        with torch.inference_mode():
            gen_kw = dict(max_new_tokens=EVAL_MAX_NEW_TOKENS,
                          do_sample=self.do_sample)
            if self.do_sample:
                gen_kw["temperature"] = self.temperature
            out = self._model.generate(**moved, **gen_kw)
        new_tokens = out[0][prompt_len:]
        tok = getattr(self._processor, "tokenizer", self._processor)
        decode = getattr(self._processor, "decode", None) or tok.decode
        return decode(new_tokens, skip_special_tokens=True)
