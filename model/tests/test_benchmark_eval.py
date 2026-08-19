"""Benchmark eval: mock provider, resume checkpoint, scoring."""

import json
import random
from pathlib import Path

from suture_forge.generate import task
from suture_model.benchmark_eval import (
    MockProvider,
    _load_done_ids,
    make_provider,
    run_benchmark,
)
from suture_model.schema import parse


def _write_tasks(path: Path, *tasks) -> None:
    path.write_text("".join(t.model_dump_json() + "\n" for t in tasks))


def test_mock_provider_complete_returns_parseable_json():
    p = MockProvider()
    raw = p.complete("sys", "user", "aaa", "bbb")
    assert isinstance(raw, str)
    assert parse(raw) is not None


def test_make_provider_mock():
    p = make_provider("mock")
    assert isinstance(p, MockProvider)


def test_mock_eval_writes_scores(tmp_path: Path):
    t = task(random.Random(7), seed=7, n_discrepancies=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t)
    out = tmp_path / "results.jsonl"

    res = run_benchmark(tasks_file, "mock", 1, out)

    assert res["scored_now"] == 1
    assert res["summary"]["parse_rate"] == 1.0
    row = json.loads(out.read_text().splitlines()[0])
    assert row["task_id"] == t.task_id
    assert "score" in row
    assert row["predicted"]["verdict"] == t.expected.verdict


def test_checkpoint_resume_skips_done_ids(tmp_path: Path):
    rng = random.Random(7)
    t1 = task(rng, seed=7, n_discrepancies=1)
    t2 = task(rng, seed=8, n_discrepancies=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t1, t2)
    out = tmp_path / "results.jsonl"
    out.write_text(json.dumps({"task_id": t1.task_id, "marker": True}) + "\n")

    res = run_benchmark(tasks_file, "mock", 1, out)

    assert res["scored_now"] == 1
    rows = [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()]
    ids = [row["task_id"] for row in rows]
    assert ids.count(t1.task_id) == 1
    assert t2.task_id in ids
    kept = next(row for row in rows if row["task_id"] == t1.task_id)
    assert kept.get("marker") is True


def test_second_run_processes_zero(tmp_path: Path):
    tasks = [task(random.Random(7), seed=7, n_discrepancies=1) for _ in range(2)]
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, *tasks)
    out = tmp_path / "results.jsonl"
    first = run_benchmark(tasks_file, "mock", 2, out)
    second = run_benchmark(tasks_file, "mock", 2, out)
    assert first["scored_now"] == 2
    assert second["scored_now"] == 0


def test_load_done_ids_skips_blank_lines(tmp_path: Path):
    out = tmp_path / "results.jsonl"
    out.write_text(
        json.dumps({"task_id": "a"}) + "\n\n" + json.dumps({"task_id": "b"}) + "\n"
    )
    assert _load_done_ids(out) == {"a", "b"}
