"""Modal parse-rate eval on a saved QLoRA adapter.

Run:
  modal run cloud/modal_eval.py --data forge/data/val.jsonl
  modal run cloud/modal_eval.py --data forge/data/val.jsonl --adapter /checkpoints/sft-limithi/final
  modal run --detach cloud/modal_eval.py --data forge/data/benchmark.jsonl \
      --adapter /checkpoints/sft-limithi/final --name sft-limithi-bench777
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

app = modal.App("suture-eval")
vol = modal.Volume.from_name("suture-checkpoints", create_if_missing=True)
hf_cache = modal.Volume.from_name("suture-hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="L4",
    volumes={"/checkpoints": vol, "/root/.cache/huggingface": hf_cache},
    timeout=60 * 60 * 6,
)
def eval_parse(data: bytes, adapter: str = "/checkpoints/sft-limithi/final",
               name: str = "eval") -> str:
    import tempfile
    from suture_model.adapter_infer import AdapterProvider
    from suture_model.benchmark_eval import run_benchmark

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        f.write(data.decode("utf-8"))
        tmp = Path(f.name)
    out = Path("/checkpoints/eval") / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    result = run_benchmark(tmp, AdapterProvider(adapter=adapter), 1, out)
    vol.commit()
    return json.dumps(result)


@app.local_entrypoint()
def main(data: str = "forge/data/val.jsonl",
         adapter: str = "/checkpoints/sft-limithi/final",
         name: str = "eval") -> None:
    path = Path(data)
    blob = path.read_bytes() if path.exists() else b""
    if not blob:
        raise FileNotFoundError(data)
    print(f"eval adapter={adapter} data={data} name={name}")
    call = eval_parse.spawn(blob, adapter, name)
    print(f"spawned {call.object_id}")
