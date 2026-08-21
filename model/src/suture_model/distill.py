"""Teacher traces on train-only forge tasks. Never mix seed-777."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from suture_forge.schema import Task, Verdict

from .dataset_builder import convert_verdict
from .rlvr_reward import rlvr_reward
from .schema import DISCREPANCY_TYPE_IDS, SEVERITY_IDS, to_forge_verdict

_log = logging.getLogger(__name__)

EMPTY_PASS = '{"verdict":"PASS","discrepancies":[]}'
HELD_OUT_SEEDS = frozenset({777})

DISTILL_USER_PROMPT = (
    "You are shown two images in order: first the underwriting binder, then "
    "the issued policy. Diff them, then list every discrepancy type that applies. "
    "Emit only the verdict JSON."
)


def verdict_json_schema() -> dict:
    """OpenAI json_schema locking type to the 13 CONTRACTS ids."""
    disc = {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": list(DISCREPANCY_TYPE_IDS)},
            "severity": {"type": "string", "enum": list(SEVERITY_IDS)},
            "field": {"type": "string"},
            "underwriting_value": {"type": "string"},
            "policy_value": {"type": "string"},
            "citation": {"type": "string"},
            "correction": {"type": "string"},
        },
        "required": [
            "type", "severity", "field", "underwriting_value",
            "policy_value", "citation", "correction",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "verdict",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": ["PASS", "FLAG"]},
                    "discrepancies": {"type": "array", "items": disc},
                },
                "required": ["verdict", "discrepancies"],
                "additionalProperties": False,
            },
        },
    }


def gold_json(expected: Verdict) -> str:
    return json.dumps(convert_verdict(expected), separators=(",", ":"))


def choose_distill_json(teacher_raw: str, gold: Verdict) -> str:
    """Keep teacher if it beats PASS[]; else gold (citations/types teacher missed)."""
    fallback = gold_json(gold)
    if rlvr_reward(teacher_raw, gold) > rlvr_reward(EMPTY_PASS, gold):
        parsed = to_forge_verdict(teacher_raw)
        if parsed is None:
            return fallback
        return gold_json(parsed)
    return fallback


def reject_contaminated(tasks: list[Task], blocked: list[Task]) -> list[Task]:
    sigs = {t.signature for t in blocked}
    ids = {t.task_id for t in blocked}
    out = []
    for t in tasks:
        if t.seed in HELD_OUT_SEEDS or t.task_id.startswith("pol-777-"):
            continue
        if t.signature in sigs or t.task_id in ids:
            continue
        out.append(t)
    return out


def apply_label(task: Task, chosen_json: str) -> Task:
    v = to_forge_verdict(chosen_json)
    if v is None:
        return task
    return task.model_copy(update={"expected": v})


def mix_tasks(gold_train: list[Task], distill: list[Task]) -> list[Task]:
    by_id = {t.task_id: t for t in gold_train}
    for t in distill:
        if t.seed in HELD_OUT_SEEDS or t.task_id.startswith("pol-777-"):
            continue
        by_id[t.task_id] = t
    return list(by_id.values())


def _load_tasks(path: Path) -> list[Task]:
    return [Task.model_validate_json(ln) for ln in path.read_text().splitlines()
            if ln.strip()]


def _dump_tasks(tasks: list[Task], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for t in tasks:
            f.write(t.model_dump_json() + "\n")


def label_pool(tasks: list[Task], complete_fn, blocked: list[Task],
               concurrency: int = 1) -> list[Task]:
    """complete_fn(system, user, binder_b64, policy_b64) -> raw teacher text."""
    import base64
    from concurrent.futures import ThreadPoolExecutor
    from .dataset_builder import render_pair
    from .schema import SYSTEM_PROMPT

    kept = reject_contaminated(tasks, blocked)

    def one(t: Task) -> Task:
        img_b, img_p = render_pair(t)
        raw = complete_fn(
            SYSTEM_PROMPT, DISTILL_USER_PROMPT,
            base64.b64encode(img_b).decode(),
            base64.b64encode(img_p).decode(),
        )
        return apply_label(t, choose_distill_json(raw, t.expected))

    if concurrency <= 1:
        return [one(t) for t in kept]
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(one, kept))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Oracle-filter Luna traces (no 777)")
    ap.add_argument("--tasks-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocked", action="append", default=[],
                    help="Task JSONL whose signatures/ids must not leak in")
    ap.add_argument("--gold-train", default="",
                    help="If set, write mix of gold train + distill to --out")
    ap.add_argument("--provider", default="gpt-5.6-luna")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-side", type=int, default=384)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--filter-only", action="store_true",
                    help="Apply reject_contaminated without calling the teacher")
    args = ap.parse_args(argv)
    tasks = _load_tasks(Path(args.tasks_file))
    if args.limit:
        tasks = tasks[:args.limit]
    blocked: list[Task] = []
    for p in args.blocked:
        blocked.extend(_load_tasks(Path(p)))
    if args.filter_only:
        labeled = reject_contaminated(tasks, blocked)
    else:
        from .benchmark_eval import OpenAIProvider
        provider = OpenAIProvider(args.provider, max_side=args.max_side,
                                  json_schema=True)
        labeled = label_pool(tasks, provider.complete, blocked,
                             concurrency=args.concurrency)
    if args.gold_train:
        labeled = mix_tasks(_load_tasks(Path(args.gold_train)), labeled)
    _dump_tasks(labeled, Path(args.out))
    print(json.dumps({"wrote": len(labeled), "out": args.out}))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
