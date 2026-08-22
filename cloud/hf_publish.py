"""Upload Suture model card, gold splits, and 777 preds to Hugging Face.

Never prints HF_TOKEN. Never uploads training_args.bin or .env.
JSONL stays gitignored; this script is the public copy.

  set -a && source .env && set +a
  cd model && uv run --with huggingface_hub python ../cloud/hf_publish.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi, create_repo

ROOT = Path(__file__).resolve().parents[1]
FORGE = ROOT / "forge" / "data"
SAMPLES = ROOT / "docs" / "samples"
ADAPTER = ROOT / "adapters" / "dedhi" / "final"

MODEL_ID = "caiotheodoro/suture-8b"
DATA_ID = "caiotheodoro/suture"
EVALS_ID = "caiotheodoro/suture-evals"


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def stage_dataset(tmp: Path) -> Path:
    dest = tmp / "suture"
    (dest / "data").mkdir(parents=True)
    _copy(ROOT / "docs" / "DATASET_CARD.md", dest / "README.md")
    _copy(FORGE / "benchmark.jsonl", dest / "data" / "benchmark.jsonl")
    _copy(FORGE / "val.jsonl", dest / "data" / "validation.jsonl")
    _copy(FORGE / "train_dedhi.jsonl", dest / "data" / "train.jsonl")
    _copy(FORGE / "train.jsonl", dest / "data" / "train_seed7.jsonl")
    return dest


def stage_evals(tmp: Path) -> Path:
    dest = tmp / "suture-evals"
    (dest / "data").mkdir(parents=True)
    _copy(ROOT / "docs" / "EVALS_CARD.md", dest / "README.md")
    mapping = {
        "sft-dedhi.jsonl": "eval-sft-dedhi-bench777.jsonl",
        "sft-limithi.jsonl": "eval-sft-limithi-bench777.jsonl",
        "sft-ded.jsonl": "eval-sft-ded-bench777.jsonl",
        "luna.jsonl": "eval-luna.jsonl",
        "qwen3vl-8b-base.jsonl": "eval-8b-base-bench777.jsonl",
    }
    for name, src in mapping.items():
        _copy(FORGE / src, dest / "data" / name)
    return dest


def stage_model() -> None:
    _copy(ROOT / "docs" / "MODEL_CARD.md", ADAPTER / "README.md")
    sample_dir = ADAPTER / "samples"
    sample_dir.mkdir(exist_ok=True)
    for png in SAMPLES.glob("*.png"):
        _copy(png, sample_dir / png.name)


def upload_folder(api: HfApi, folder: Path, repo_id: str, repo_type: str,
                  message: str) -> None:
    create_repo(repo_id, exist_ok=True, private=False, repo_type=repo_type)
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=message,
        ignore_patterns=["training_args.bin", ".env"],
    )
    print(f"UPLOADED {repo_type} {repo_id}")


def ensure_collection(api: HfApi) -> None:
    title = "Suture"
    slug = None
    for col in api.list_collections(owner="caiotheodoro"):
        if col.title == title or col.slug.endswith("/suture"):
            slug = col.slug
            break
    if slug is None:
        col = api.create_collection(
            title=title,
            description=(
                "Policy-issuance QC: 8B QLoRA adapter, forge gold splits, "
                "and seed-777 predictions. Paper: github.com/caiotheodoro/suture"
            ),
            namespace="caiotheodoro",
            exists_ok=True,
        )
        slug = col.slug
    items = [
        (MODEL_ID, "model"),
        (DATA_ID, "dataset"),
        (EVALS_ID, "dataset"),
    ]
    for item_id, item_type in items:
        try:
            api.add_collection_item(slug, item_id=item_id, item_type=item_type,
                                    exists_ok=True)
        except TypeError:
            api.add_collection_item(slug, item_id=item_id, item_type=item_type)
        except Exception as exc:
            print(f"collection item {item_id}: {exc}")
    print(f"COLLECTION https://huggingface.co/collections/{slug}")


def render_samples() -> None:
    from suture_forge.generate import render_doc
    from suture_forge.schema import Binder, Policy, Task

    SAMPLES.mkdir(parents=True, exist_ok=True)
    tasks = [Task.model_validate_json(ln)
             for ln in (FORGE / "benchmark.jsonl").read_text().splitlines()
             if ln.strip()]

    def first(pred) -> Task:
        for t in tasks:
            if pred(t):
                return t
        raise SystemExit("no matching sample task")

    picks = {
        "pass": first(lambda t: t.expected.verdict == "PASS"),
        "ded_higher": first(
            lambda t: any(d.type.value == "DEDUCTIBLE_HIGHER"
                          for d in t.expected.discrepancies)),
        "ai_missing": first(
            lambda t: any(d.type.value == "AI_MISSING"
                          for d in t.expected.discrepancies)),
    }
    names = {
        "pass": ("pass_binder.png", "pass_policy.png"),
        "ded_higher": ("ded_higher_binder.png", "ded_higher_policy.png"),
        "ai_missing": ("ai_missing_binder.png", "ai_missing_policy.png"),
    }
    meta = []
    for key, task in picks.items():
        b_name, p_name = names[key]
        (SAMPLES / b_name).write_bytes(
            render_doc(task.binder, "BINDER", task.difficulty, task.task_id))
        (SAMPLES / p_name).write_bytes(
            render_doc(task.policy, "POLICY", task.difficulty, task.task_id))
        meta.append({
            "key": key,
            "task_id": task.task_id,
            "verdict": task.expected.verdict,
            "types": [d.type.value for d in task.expected.discrepancies],
        })
    (SAMPLES / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("samples", json.dumps(meta))


def main() -> None:
    import tempfile

    render_samples()
    stage_model()
    api = HfApi()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        upload_folder(api, stage_dataset(tmp_path), DATA_ID, "dataset",
                      "gold splits: benchmark 777, val, train_dedhi, seed-7")
        upload_folder(api, stage_evals(tmp_path), EVALS_ID, "dataset",
                      "seed-777 preds: dedhi, limithi, ded, luna, 8b-base")
    upload_folder(
        api, ADAPTER, MODEL_ID, "model",
        "sft-dedhi card + samples; 0.959 seed-777 recall",
    )
    ensure_collection(api)


if __name__ == "__main__":
    main()
