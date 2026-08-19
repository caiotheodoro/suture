"""Dataset builder: two-image SFT records, sha256 skip, RLVR prompts."""

import base64
import hashlib
import json
import random
from pathlib import Path

import pytest

from suture_forge.generate import render_doc, task
from suture_forge.schema import Task
from suture_model.dataset_builder import (
    USER_PROMPT,
    build,
    build_record,
    build_rlvr_prompt,
    build_rlvr_prompts,
)
from suture_model.schema import SYSTEM_PROMPT, parse


def _write_tasks(path: Path, *tasks) -> None:
    path.write_text("".join(t.model_dump_json() + "\n" for t in tasks))


def test_user_prompt_mentions_binder_then_policy():
    low = USER_PROMPT.lower()
    assert "binder" in low
    assert "policy" in low
    assert "json" in low


def test_build_record_has_two_images_and_chat_gold():
    t = task(random.Random(7), seed=7, n_discrepancies=1)
    rec = build_record(t)
    assert rec is not None
    binder = base64.b64decode(rec["image_binder_b64"])
    policy = base64.b64decode(rec["image_policy_b64"])
    assert binder.startswith(b"\x89PNG")
    assert policy.startswith(b"\x89PNG")
    assert hashlib.sha256(binder).hexdigest() == t.image_binder_sha256
    assert hashlib.sha256(policy).hexdigest() == t.image_policy_sha256
    assert rec["task_id"] == t.task_id
    assert rec["system"] == SYSTEM_PROMPT
    assert rec["user_text"] == USER_PROMPT
    parsed = parse(rec["assistant_json"])
    assert parsed is not None
    assert parsed.verdict == t.expected.verdict
    roles = [m["role"] for m in rec["messages"]]
    assert roles == ["system", "user", "assistant"]


def test_build_record_skips_sha_mismatch_without_raising():
    t = task(random.Random(7), seed=7, n_discrepancies=1)
    bad = t.model_copy(update={"image_binder_sha256": "0" * 64})
    assert build_record(bad) is None
    bad_p = t.model_copy(update={"image_policy_sha256": "0" * 64})
    assert build_record(bad_p) is None


def test_build_writes_sft_jsonl_and_counts_mismatch(tmp_path: Path):
    t = task(random.Random(7), seed=7, n_discrepancies=1)
    bad = t.model_copy(update={"task_id": t.task_id + "-bad",
                               "image_binder_sha256": "0" * 64})
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t, bad)
    out = tmp_path / "sft.jsonl"

    stats = build(tasks_file, out)

    assert stats["sha_checked"] == 2
    assert stats["sha_mismatch"] == 1
    assert stats["wrote"] == 1
    rec = json.loads(out.read_text().splitlines()[0])
    assert rec["assistant_json"]
    assert rec["image_binder_b64"]
    assert rec["image_policy_b64"]


def test_build_tolerates_extra_task_fields(tmp_path: Path):
    t = task(random.Random(7), seed=7, n_discrepancies=1)
    data = json.loads(t.model_dump_json())
    data["unexpected_field"] = "ok"
    loaded = Task.model_validate(data)
    rec = build_record(loaded)
    assert rec is not None


def test_build_rlvr_prompt_has_no_assistant_gold():
    t = task(random.Random(9), seed=9, n_discrepancies=1)
    prompt = build_rlvr_prompt(t)
    roles = [turn["role"] for turn in prompt["prompt"]]
    assert roles == ["system", "user"]
    assert "assistant" not in roles
    assert "assistant_json" not in prompt
    assert "messages" not in prompt or "assistant" not in [
        m["role"] for m in prompt.get("messages", [])
    ]
    assert "expected_verdict" in prompt
    json.loads(prompt["expected_verdict"])
    assert len(prompt["images"]) == 2
    user = prompt["prompt"][1]["content"]
    assert sum(1 for part in user if part.get("type") == "image") == 2


def test_build_rlvr_prompts_from_tasks(tmp_path: Path):
    t = task(random.Random(10), seed=10, n_discrepancies=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t)
    out = tmp_path / "rlvr.jsonl"
    n = build_rlvr_prompts(tasks_file, out)
    assert n == 1
    rec = json.loads(out.read_text().splitlines()[0])
    assert rec["task_id"] == t.task_id
    assert [turn["role"] for turn in rec["prompt"]] == ["system", "user"]
    assert "assistant_json" not in rec


def test_build_rlvr_prompts_rejects_sft_jsonl(tmp_path: Path):
    sft = tmp_path / "sft.jsonl"
    sft.write_text(json.dumps({
        "task_id": "x",
        "assistant_json": '{"verdict":"PASS","discrepancies":[]}',
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "{}"},
        ],
    }) + "\n")
    with pytest.raises(ValueError, match="SFT"):
        build_rlvr_prompts(sft, tmp_path / "rlvr.jsonl")

def test_build_record_matches_sha_at_high_difficulty():
    t = task(random.Random(11), seed=11, n_discrepancies=1, difficulty=0.9)
    rec = build_record(t)
    assert rec is not None
    binder = base64.b64decode(rec["image_binder_b64"])
    assert hashlib.sha256(binder).hexdigest() == t.image_binder_sha256



def test_build_record_require_sha_false_keeps_mismatch():
    t = task(random.Random(7), seed=7, n_discrepancies=1)
    bad = t.model_copy(update={"image_binder_sha256": "0" * 64})
    rec = build_record(bad, require_sha=False)
    assert rec is not None
    assert rec["task_id"] == t.task_id
