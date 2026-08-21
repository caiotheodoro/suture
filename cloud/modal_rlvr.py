"""Modal GRPO RLVR against the forge oracle.

Run:
  modal run cloud/modal_rlvr.py --smoke --data forge/data/train.jsonl
  modal run cloud/modal_rlvr.py --data forge/data/train.jsonl --iters 50
"""

from __future__ import annotations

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

app = modal.App("suture-rlvr")
vol = modal.Volume.from_name("suture-checkpoints", create_if_missing=True)
hf_cache = modal.Volume.from_name("suture-hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="L4",
    volumes={"/checkpoints": vol, "/root/.cache/huggingface": hf_cache},
    timeout=60 * 60 * 12,
)
def rlvr(data: bytes, smoke: bool = False,
         adapter: str = "/checkpoints/sft-vl/final",
         iters: int = 50, group_size: int = 2,
         save_name: str = "rlvr-final",
         dynamic_sampling: bool = False) -> str:
    from suture_model.rlvr_train import run_grpo
    out = run_grpo(
        data, smoke=smoke, adapter=adapter, iters=iters,
        group_size=group_size, checkpoint_dir="/checkpoints",
        save_name=("rlvr-smoke" if smoke else save_name),
        dynamic_sampling=dynamic_sampling,
    )
    vol.commit()
    hf_cache.commit()
    return out


@app.local_entrypoint()
def main(smoke: bool = False, data: str = "forge/data/train.jsonl",
         adapter: str = "/checkpoints/sft-vl/final",
         iters: int = 50, group_size: int = 2,
         save_name: str = "rlvr-final", gpu: str = "L4",
         dynamic_sampling: bool = False) -> None:
    path = Path(data)
    blob = path.read_bytes() if path.exists() else b""
    print(f"GRPO smoke={smoke} adapter={adapter} data={data} gpu={gpu} G={group_size}")
    fn = rlvr.with_options(gpu=gpu) if gpu != "L4" else rlvr
    call = fn.spawn(blob, smoke=smoke, adapter=adapter, iters=iters,
                    group_size=group_size, save_name=save_name,
                    dynamic_sampling=dynamic_sampling)
    print(f"spawned {call.object_id}")
    if smoke:
        print(call.get())
