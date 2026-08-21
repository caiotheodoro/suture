"""ReST-EM / s1: sample, keep the best oracle completion, SFT."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from suture_forge.schema import Task, Verdict

from .distill import apply_label, gold_json
from .rlvr_reward import rlvr_reward

_log = logging.getLogger(__name__)


def best_oracle_trace(raws: list[str], gold: Verdict) -> str:
    if not raws:
        raise ValueError("no traces")
    return max(raws, key=lambda r: rlvr_reward(r, gold))


def label_from_samples(task: Task, raws: list[str]) -> Task:
    """Keep the best sample, but never worse than gold JSON."""
    candidates = list(raws) + [gold_json(task.expected)]
    return apply_label(task, best_oracle_trace(candidates, task.expected))


def hard_slice(tasks: list[Task], frac: float = 0.1) -> list[Task]:
    ranked = sorted(tasks, key=lambda t: (-t.difficulty, t.task_id))
    n = max(1, round(len(tasks) * frac))
    return ranked[:n]


def merge_unique(*groups: list[Task]) -> list[Task]:
    by_id: dict[str, Task] = {}
    for group in groups:
        for t in group:
            if t.seed == 777 or t.task_id.startswith("pol-777-"):
                continue
            by_id[t.task_id] = t
    return list(by_id.values())


def _load_tasks(path: Path) -> list[Task]:
    if not path.exists():
        return []
    return [Task.model_validate_json(ln) for ln in path.read_text().splitlines()
            if ln.strip()]


def _dump_tasks(tasks: list[Task], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for t in tasks:
            f.write(t.model_dump_json() + "\n")


def _append_task(task: Task, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(task.model_dump_json() + "\n")


def sample_pool(tasks: list[Task], complete_fn, group_size: int,
                out_path: Path | None = None) -> list[Task]:
    done = set()
    if out_path is not None:
        done = {t.task_id for t in _load_tasks(out_path)}
    from .dataset_builder import USER_PROMPT, render_pair
    from .schema import SYSTEM_PROMPT
    import base64

    newly = []
    pending = [t for t in tasks if t.task_id not in done]
    for i, t in enumerate(pending):
        img_b, img_p = render_pair(t)
        b64_b = base64.b64encode(img_b).decode()
        b64_p = base64.b64encode(img_p).decode()
        raws = [
            complete_fn(SYSTEM_PROMPT, USER_PROMPT, b64_b, b64_p)
            for _ in range(group_size)
        ]
        labeled = label_from_samples(t, raws)
        newly.append(labeled)
        if out_path is not None:
            _append_task(labeled, out_path)
        if (i + 1) % 10 == 0:
            _log.info("restem sampled %d/%d", i + 1, len(pending))
    return newly


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="ReST-EM sample + oracle keep")
    ap.add_argument("--tasks-file", required=True)
    ap.add_argument("--hard-from", default="",
                    help="Optional extra JSONL; keep top difficulty decile")
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hard-frac", type=float, default=0.1)
    args = ap.parse_args(argv)
    out = Path(args.out)
    tasks = _load_tasks(Path(args.tasks_file))
    if args.hard_from:
        extra = hard_slice(_load_tasks(Path(args.hard_from)), frac=args.hard_frac)
        tasks = merge_unique(tasks, extra)
    if args.limit:
        tasks = tasks[:args.limit]
    if not args.adapter:
        labeled = [label_from_samples(t, []) for t in tasks]
        _dump_tasks(labeled, out)
    else:
        from .adapter_infer import AdapterProvider
        provider = AdapterProvider(args.adapter, do_sample=True, temperature=0.7)
        sample_pool(tasks, provider.complete, args.group_size, out_path=out)
        labeled = _load_tasks(out)
    print(json.dumps({"wrote": len(labeled), "out": str(out),
                      "g": args.group_size, "prompts": len(tasks)}))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
