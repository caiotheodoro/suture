"""Modal training app (primary cloud). QLoRA SFT on Qwen/Qwen3.8-27B.

Always 4-bit QLoRA on an L4 24GB. The 28B VL model does not fit in bf16
on this GPU — even `--smoke` stays quantized. Two binder/policy images are
thumbnailed inside suture_model.train. Delegates to that module so Modal
and `python -m suture_model.train` cannot silently diverge.

Run:
  modal run cloud/modal_train.py --smoke
  modal run cloud/modal_train.py --epochs 3 --data forge/data/train.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

_CLOUD_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CLOUD_DIR.parent

_IGNORE = [".venv", "data", "*.egg-info", "__pycache__", ".pytest_cache"]
image = (
    modal.Image.from_dockerfile(str(_CLOUD_DIR / "Dockerfile"))
    .add_local_dir(_REPO_ROOT / "model", remote_path="/workspace/model",
                   copy=True, ignore=_IGNORE)
    .add_local_dir(_REPO_ROOT / "forge", remote_path="/workspace/forge",
                   copy=True, ignore=_IGNORE)
    .env({"PYTHONPATH": "/workspace/model/src:/workspace/forge/src"})
)

app = modal.App("suture-train")
vol = modal.Volume.from_name("suture-checkpoints", create_if_missing=True)
hf_cache = modal.Volume.from_name("suture-hf-cache", create_if_missing=True)


def _synthetic_tasks(n: int = 4) -> list[dict]:
    import random
    from suture_forge.generate import task as gen_task
    rng = random.Random(0)
    return [gen_task(rng, seed=0, n_discrepancies=i % 2).model_dump(mode="json")
            for i in range(n)]


@app.function(
    image=image,
    gpu="L4",
    volumes={"/checkpoints": vol, "/root/.cache/huggingface": hf_cache},
    timeout=60 * 60 * 6,
)
def train(data: bytes, smoke: bool = False, epochs: int = 2,
          resume: str = "", out: str = "/checkpoints/sft") -> str:
    """QLoRA SFT. load_in_4bit is always True. L4 24GB cannot hold bf16 27B VL."""
    import tempfile
    from suture_model.train import train as sft

    tasks = []
    if data:
        for line in data.decode("utf-8").splitlines():
            if line.strip():
                tasks.append(json.loads(line))
    if not tasks:
        tasks = _synthetic_tasks(4 if smoke else 8)

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
        tmp = Path(f.name)
    try:
        result = sft(
            smoke=smoke, epochs=epochs, data=str(tmp),
            out=out, resume=resume,
            max_tasks=(4 if smoke else None),
        )
    finally:
        tmp.unlink(missing_ok=True)
    vol.commit()
    hf_cache.commit()
    return result


@app.local_entrypoint()
def main(smoke: bool = False, epochs: int = 2,
         data: str = "forge/data/train.jsonl", resume: str = "",
         out: str = "/checkpoints/sft") -> None:
    path = Path(data)
    blob = path.read_bytes() if path.exists() else b""
    if not blob:
        print(f"WARN: {data} missing (jsonl is gitignored) — "
              "Modal will synthesize a few tasks")
    print(f"launching L4 train(smoke={smoke}, epochs={epochs}, data={data})")
    print(train.remote(blob, smoke=smoke, epochs=epochs, resume=resume, out=out))
