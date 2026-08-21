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



def test_complete_chat_sends_two_image_urls(monkeypatch):
    from suture_model.benchmark_eval import complete_chat

    captured = {}

    def fake_post(url, headers, body):
        captured["url"] = url
        captured["headers"] = headers
        captured["body"] = body
        return {"choices": [{"message": {"content": '{"verdict":"PASS","discrepancies":[]}'}}]}

    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    out = complete_chat(
        "gpt-5.6-luna", "sys", "user", "Yg==", "cA==", post=fake_post)
    assert out.startswith("{")
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-test"
    user = captured["body"]["messages"][1]["content"]
    kinds = [p["type"] for p in user]
    assert kinds.count("image_url") == 2
    assert user[0]["type"] == "image_url"
    assert user[1]["type"] == "image_url"
    assert user[2]["type"] == "text"
    assert "temperature" not in captured["body"]


def test_complete_chat_sets_temperature_zero_off_gpt5(monkeypatch):
    from suture_model.benchmark_eval import complete_chat

    captured = {}

    def fake_post(url, headers, body):
        captured["body"] = body
        return {"choices": [{"message": {"content": "{}"}}]}

    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    complete_chat("gpt-4o", "s", "u", "YQ==", "Yg==", post=fake_post)
    assert captured["body"]["temperature"] == 0


def test_make_provider_gpt56_luna():
    from suture_model.benchmark_eval import OpenAIProvider, make_provider
    p = make_provider("gpt-5.6-luna")
    assert isinstance(p, OpenAIProvider)
    assert p.model == "gpt-5.6-luna"


def test_provider_error_still_emits_unparsed_row(tmp_path: Path):
    class Boom:
        name = "boom"

        def complete(self, system, user, image_binder_b64, image_policy_b64):
            raise RuntimeError("HTTP 429")

    t = task(random.Random(7), seed=7, n_discrepancies=1)
    tasks_file = tmp_path / "tasks.jsonl"
    _write_tasks(tasks_file, t)
    out = tmp_path / "results.jsonl"
    res = run_benchmark(tasks_file, Boom(), 1, out)
    assert res["scored_now"] == 1
    row = json.loads(out.read_text().splitlines()[0])
    assert row["score"]["parsed"] == 0.0



def test_complete_chat_json_schema_locks_type_enum(monkeypatch):
    from suture_model.benchmark_eval import complete_chat
    from suture_model.distill import verdict_json_schema
    from suture_model.schema import DISCREPANCY_TYPE_IDS

    captured = {}

    def fake_post(url, headers, body):
        captured["body"] = body
        return {"choices": [{"message": {"content": "{\"verdict\":\"PASS\",\"discrepancies\":[]}"}}]}

    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    complete_chat("gpt-5.6-luna", "s", "u", "YQ==", "Yg==", post=fake_post,
                  response_format=verdict_json_schema())
    rf = captured["body"]["response_format"]
    assert rf["type"] == "json_schema"
    enum = rf["json_schema"]["schema"]["properties"]["discrepancies"]["items"]["properties"]["type"]["enum"]
    assert enum == list(DISCREPANCY_TYPE_IDS)


def test_thumb_max_side_zero_keeps_native_png():
    import base64
    from suture_forge.generate import render_doc, task as gen
    from suture_model.benchmark_eval import _thumb_png_b64
    from PIL import Image
    from io import BytesIO

    t = gen(random.Random(4), seed=4, n_discrepancies=0)
    raw = render_doc(t.binder, "BINDER", t.difficulty, t.task_id)
    b64 = base64.b64encode(raw).decode()
    native = Image.open(BytesIO(raw))
    out = _thumb_png_b64(b64, max_side=0)
    got = Image.open(BytesIO(base64.b64decode(out)))
    assert got.size == native.size
    assert max(native.size) > 384
