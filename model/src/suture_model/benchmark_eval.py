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


def _default_post(url: str, headers: dict, body: dict) -> dict:
    import urllib.error
    import urllib.request
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{url} HTTP {e.code}: {e.read().decode()[:800]}") from e


def complete_chat(model: str, system: str, user: str,
                  binder_b64: str, policy_b64: str, post=None,
                  response_format: dict | None = None) -> str:
    """OpenAI-compat /chat/completions with binder then policy PNGs."""
    import os
    base = (os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("SUTURE_LLM_BASE_URL") or "").rstrip("/")
    key = (os.environ.get("OPENAI_API_KEY")
           or os.environ.get("SUTURE_LLM_API_KEY") or "")
    if not base:
        raise NotImplementedError("set OPENAI_BASE_URL for a real provider")

    def part(b64: str) -> dict:
        return {"type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"}}

    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                part(binder_b64),
                part(policy_b64),
                {"type": "text", "text": user},
            ]},
        ],
    }
    if response_format:
        body["response_format"] = response_format
    if not model.startswith("gpt-5"):
        body["temperature"] = 0
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    data = (post or _default_post)(url, headers, body)
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    if isinstance(content, list):
        content = "".join(
            (p.get("text") or "") for p in content if isinstance(p, dict))
    return content if isinstance(content, str) else str(content)


def _thumb_png_b64(b64: str, max_side: int | None = None) -> str:
    from io import BytesIO
    from PIL import Image
    from .train_config import IMAGE_MAX_SIDE
    side = IMAGE_MAX_SIDE if max_side is None else max_side
    if not side:
        return b64
    try:
        img = Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
    except Exception:
        return b64
    img.thumbnail((side, side))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class OpenAIProvider:
    """Hosted vision chat. Binder image first, policy second."""

    def __init__(self, model: str = "gpt-5.6-luna", max_side: int | None = None,
                 json_schema: bool = False):
        self.model = model
        self.name = model
        self.max_side = max_side
        self.json_schema = json_schema

    def complete(self, system: str, user: str, image_binder_b64: str,
                 image_policy_b64: str) -> str:
        fmt = None
        if self.json_schema:
            from .distill import verdict_json_schema
            fmt = verdict_json_schema()
        return complete_chat(
            self.model, system, user,
            _thumb_png_b64(image_binder_b64, max_side=self.max_side),
            _thumb_png_b64(image_policy_b64, max_side=self.max_side),
            response_format=fmt,
        )


def make_provider(name: str) -> Provider:
    cls = _PROVIDERS.get(name)
    if cls is not None:
        return cls()
    if name == "openai" or name.startswith("gpt-"):
        return OpenAIProvider("gpt-5.6-luna" if name == "openai" else name)
    raise KeyError(f"unknown provider {name!r}; have {sorted(_PROVIDERS)}")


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
                  concurrency: int, out: Path, limit: int = 0) -> dict:
    """Score remaining tasks, appending each row as it completes (resumable)."""
    from suture_forge.schema import Task
    from suture_forge.score import score_predictions, summarize

    name = provider if isinstance(provider, str) else getattr(provider, "name", "custom")
    provider_obj = make_provider(provider) if isinstance(provider, str) else provider

    tasks = [Task.model_validate_json(ln) for ln in
             tasks_jsonl.read_text().splitlines() if ln.strip()]
    remaining = [t for t in tasks if t.task_id not in _load_done_ids(out)]
    if limit:
        remaining = remaining[:limit]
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
        try:
            raw = _predict_raw(t, provider_obj)
        except Exception as exc:
            _log.warning("provider failed %s: %s", t.task_id, exc)
            raw = ""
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
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=-1,
                    help="PNG thumb side; 0 = native; omit = 384")
    ap.add_argument("--json-schema", action="store_true")
    args = ap.parse_args()
    provider: str | object = args.provider
    if args.max_side >= 0 or args.json_schema:
        _OA = OpenAIProvider
        side = None if args.max_side < 0 else args.max_side
        name = "gpt-5.6-luna" if args.provider in ("openai", "gpt-5.6-luna") else args.provider
        provider = _OA(name, max_side=side, json_schema=args.json_schema)
    run_benchmark(Path(args.tasks_file), provider, args.concurrency,
                  Path(args.out), limit=args.limit)


if __name__ == "__main__":
    main()
