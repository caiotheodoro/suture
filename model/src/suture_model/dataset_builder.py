"""Multimodal SFT/RLVR dataset builder: forge Task JSONL -> chat jsonl.

Forge stores sha256 of the rendered binder and policy PNGs. This builder
re-renders via suture_forge.generate.render_doc and skips (logs) on mismatch
so training sees real pixels, not a hash.

suture_forge must be importable (pytest sets ../forge/src via pyproject;
otherwise PYTHONPATH=src:../forge/src).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
from pathlib import Path

from .schema import SYSTEM_PROMPT, VerdictOut

_log = logging.getLogger(__name__)

USER_PROMPT = (
    "You are shown two images in order: first the underwriting binder, then "
    "the issued policy. Compare them for issuance discrepancies and emit "
    "only the verdict JSON."
)


def _b64(img_bytes: bytes) -> str:
    return base64.b64encode(img_bytes).decode()

def render_pair(task):
    """Re-render binder+policy with the same difficulty/task_id the forge hashed."""
    from suture_forge.generate import render_doc
    diff = getattr(task, "difficulty", 0.5)
    tid = getattr(task, "task_id", "")
    return (
        render_doc(task.binder, "BINDER", diff, tid),
        render_doc(task.policy, "POLICY", diff, tid),
    )


def convert_verdict(verdict) -> dict:
    """forge Verdict -> model output contract (camelCase VerdictOut)."""
    return VerdictOut(
        verdict=verdict.verdict,
        discrepancies=[
            {
                "type": d.type.value,
                "severity": d.severity.value,
                "field": d.field,
                "underwriting_value": d.underwriting_value,
                "policy_value": d.policy_value,
                "citation": d.citation,
                "correction": d.correction,
            }
            for d in verdict.discrepancies
        ],
    ).model_dump()


def build_record(task) -> dict | None:
    """Re-render binder+policy, verify sha256, return an SFT chat record.

    None if either re-rendered PNG does not hash to Task.image_*_sha256
    (mismatch is logged and the task skipped, not fatal).
    """
    img_b, img_p = render_pair(task)
    sha_b = hashlib.sha256(img_b).hexdigest()
    sha_p = hashlib.sha256(img_p).hexdigest()
    if sha_b != task.image_binder_sha256:
        _log.warning("binder sha256 mismatch for %s: got %s want %s",
                     task.task_id, sha_b, task.image_binder_sha256)
        return None
    if sha_p != task.image_policy_sha256:
        _log.warning("policy sha256 mismatch for %s: got %s want %s",
                     task.task_id, sha_p, task.image_policy_sha256)
        return None
    gold = json.dumps(convert_verdict(task.expected), separators=(",", ":"))
    return {
        "task_id": task.task_id,
        "image_binder_b64": _b64(img_b),
        "image_policy_b64": _b64(img_p),
        "user_text": USER_PROMPT,
        "system": SYSTEM_PROMPT,
        "assistant_json": gold,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT},
            {"role": "assistant", "content": gold},
        ],
    }


def build(tasks_jsonl: Path, out: Path) -> dict:
    """Convert forge task JSONL into SFT chat jsonl.

    Returns stats: {"wrote", "sha_checked", "sha_mismatch"}.
    """
    from suture_forge.schema import Task

    out.parent.mkdir(parents=True, exist_ok=True)
    stats = {"wrote": 0, "sha_checked": 0, "sha_mismatch": 0}
    with open(out, "w") as f:
        for line in tasks_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            task = Task.model_validate_json(line)
            rec = build_record(task)
            stats["sha_checked"] += 1
            if rec is None:
                stats["sha_mismatch"] += 1
                continue
            f.write(json.dumps(rec) + "\n")
            stats["wrote"] += 1
    _log.info("wrote %s (%d examples)", out, stats["wrote"])
    return stats


def build_rlvr_prompt(task) -> dict:
    """Prompt-only record for GRPO. No assistant gold — not an SFT trace."""
    img_b, img_p = render_pair(task)
    return {
        "task_id": task.task_id,
        "prompt": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": USER_PROMPT},
            ]},
        ],
        "images": [_b64(img_b), _b64(img_p)],
        "expected_verdict": task.expected.model_dump_json(),
    }


def _looks_like_sft(obj: dict) -> bool:
    if "assistant_json" in obj or obj.get("assistant"):
        return True
    messages = obj.get("messages") or obj.get("prompt") or []
    if isinstance(messages, list) and any(
            isinstance(m, dict) and m.get("role") == "assistant" for m in messages):
        return True
    return False


def build_rlvr_prompts(tasks_path: str | Path, out_path: str | Path) -> int:
    from suture_forge.schema import Task

    src = Path(tasks_path)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(dest, "w") as f:
        for line in src.read_text().splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if _looks_like_sft(obj):
                raise ValueError("SFT traces cannot be used as RLVR prompts")
            task = Task.model_validate(obj)
            f.write(json.dumps(build_rlvr_prompt(task)) + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build multimodal SFT/RLVR dataset from forge JSONL")
    ap.add_argument("--tasks-file", required=True)
    ap.add_argument("--out", default="",
                    help="SFT chat JSONL (assistant gold included)")
    ap.add_argument("--rlvr-out", default="",
                    help="Write prompt-only RLVR JSONL instead of SFT")
    args = ap.parse_args()
    if args.rlvr_out:
        n = build_rlvr_prompts(args.tasks_file, args.rlvr_out)
        print(f"wrote {n} RLVR prompts to {args.rlvr_out}")
        return
    if not args.out:
        ap.error("--out is required unless --rlvr-out is set")
    stats = build(Path(args.tasks_file), Path(args.out))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
