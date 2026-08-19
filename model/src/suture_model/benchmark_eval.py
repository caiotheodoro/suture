"""Benchmark eval: score a model provider against the golden task set.

Usage:
  python -m suture_model.benchmark_eval --tasks-file ../forge/data/benchmark.jsonl \
      --out results.jsonl --provider mock

JSONL checkpointing (CONTRACTS.md §6): rows are keyed by task_id; on resume
only tasks not already scored are run and new rows are appended. Scoring uses
suture_forge.score after to_forge_verdict (unknown type/severity dropped).

suture_forge must be importable (pytest sets ../forge/src via pyproject;
otherwise PYTHONPATH=src:../forge/src).
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

from .dataset_builder import USER_PROMPT, render_pair
from .schema import SYSTEM_PROMPT, parse, to_forge_verdict

_log = logging.getLogger(__name__)


class Provider(Protocol):
    def complete(self, system: str, user: str, image_binder_b64: str,
                 image_policy_b64: str) -> str:
        """Return the raw model answer text."""


class MockProvider:
    """Oracle-style mock: complete() returns parseable JSON.

    run_benchmark special-cases this provider to emit task.expected so
    local tests score without a network or GPU.
    """

    name = "mock"

    def complete(self, system: str, user: str, image_binder_b64: str,
                 image_policy_b64: str) -> str:
        return '{"verdict":"PASS","discrepancies":[]}'


_PROVIDERS: dict[str, type] = {
    "mock": MockProvider,
}


def make_provider(name: str) -> Provider:
    cls = _PROVIDERS.get(name)
    if cls is None:
        raise KeyError(f"unknown provider {name!r}; have {sorted(_PROVIDERS)}")
    return cls()


def _b64(img_bytes: bytes) -> str:
    return base64.b64encode(img_bytes).decode()


def _load_done_ids(out: Path) -> set[str]:
    done: set[str] = set()
    if not out.exists():
        return done
    for line in out.read_text().splitlines():
        if line.strip():
            done.add(json.loads(line)["task_id"])
    return done


def _predict_raw(task, provider: Provider) -> str:
    img_b, img_p = render_pair(task)
    if isinstance(provider, MockProvider):
        return task.expected.model_dump_json()
    return provider.complete(
        SYSTEM_PROMPT, USER_PROMPT, _b64(img_b), _b64(img_p))


def run_benchmark(tasks_jsonl: Path, provider: str | Provider,
                  concurrency: int, out: Path) -> dict:
    """Score remaining tasks, appending each row as it completes (resumable)."""
    from suture_forge.schema import Task
    from suture_forge.score import score_predictions, summarize

    name = provider if isinstance(provider, str) else getattr(provider, "name", "custom")
    provider_obj = make_provider(provider) if isinstance(provider, str) else provider

    tasks = [Task.model_validate_json(ln) for ln in
             tasks_jsonl.read_text().splitlines() if ln.strip()]
    remaining = [t for t in tasks if t.task_id not in _load_done_ids(out)]
    out.parent.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    scored = 0

    def emit(row: dict) -> None:
        nonlocal scored
        with lock:
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            scored += 1

    def score_one(t) -> None:
        raw = _predict_raw(t, provider_obj)
        parsed = parse(raw)
        emit({
            "task_id": t.task_id,
            "provider": name,
            "predicted": parsed.model_dump() if parsed else None,
            "raw": raw,
            "score": score_predictions(t.expected, to_forge_verdict(raw)),
        })

    if remaining:
        workers = max(1, concurrency)
        if workers == 1:
            for t in remaining:
                score_one(t)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for _ in ex.map(score_one, remaining):
                    pass

    all_scores = []
    if out.exists():
        for ln in out.read_text().splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if "score" in rec and isinstance(rec["score"], dict) and "total" in rec["score"]:
                all_scores.append(rec["score"])
    summary = summarize(all_scores) if all_scores else {}
    print(json.dumps({"provider": name, "scored_now": scored, "summary": summary},
                     indent=2))
    return {"summary": summary, "scored_now": scored}


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark eval (Makefile bench)")
    ap.add_argument("--tasks-file", required=True)
    ap.add_argument("--out", default="results.jsonl")
    ap.add_argument("--provider", default="mock")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    run_benchmark(Path(args.tasks_file), args.provider, args.concurrency,
                  Path(args.out))


if __name__ == "__main__":
    main()
